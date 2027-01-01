"""Phase 3 tests: PEP 562 lazy imports, optional extras, Keras 3, Pandas 3.x & platform ABI."""

from __future__ import annotations

import builtins
import importlib.util
import os
import struct
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import pdkit


def test_pep562_lazy_import_does_not_pull_optional_stacks():
    """Importing pdkit and core processors must not eagerly load [voice], [dl], or [plot]."""
    code = """
import sys
import pdkit
_ = pdkit.__version__
_ = pdkit.GaitProcessor
_ = pdkit.TremorProcessor
_ = pdkit.FingerTappingProcessor
_ = pdkit.ReactionProcessor
_ = pdkit.TestResultSet
_ = pdkit.UPDRS
_ = pdkit.Clinical_UPDRS
forbidden = ("librosa", "parselmouth", "soundfile", "keras", "matplotlib")
loaded = [m for m in forbidden if m in sys.modules]
assert not loaded, f"Optional dependencies were eagerly imported: {loaded}"
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_pdkit_dir_and_unknown_attribute():
    exported = dir(pdkit)
    for expected in (
        "__version__",
        "GaitProcessor",
        "TremorProcessor",
        "FingerTappingProcessor",
        "VoiceProcessor",
        "ComprehensiveVoiceProcessor",
        "QoIProcessor",
        "voice_analysis",
    ):
        assert expected in exported

    with pytest.raises(AttributeError):
        _ = pdkit.NonExistentSymbol


def test_missing_extra_error_messages_are_actionable(monkeypatch):
    """When optional packages are unavailable, lazy accessors guide users to the right extra."""
    real_import = builtins.__import__

    def _blocking_import(name, *args, **kwargs):
        root = name.split(".")[0]
        if root in ("librosa", "soundfile", "parselmouth", "keras", "matplotlib"):
            raise ImportError(f"Simulated missing optional dependency: {name}")
        return real_import(name, *args, **kwargs)

    # Clear cached lazy attributes and modules if already imported
    saved_attrs = {}
    for sym in ("VoiceProcessor", "QoIProcessor"):
        if sym in pdkit.__dict__:
            saved_attrs[sym] = pdkit.__dict__.pop(sym)
    saved_mods = {}
    for mod_name in list(sys.modules):
        if mod_name.startswith(
            ("pdkit.voice_processor", "pdkit.qoi_processor", "pdkit.models", "matplotlib")
        ):
            saved_mods[mod_name] = sys.modules.pop(mod_name)

    try:
        monkeypatch.setattr(builtins, "__import__", _blocking_import)

        with pytest.raises(ImportError, match=r"pdkit\[voice\]"):
            _ = pdkit.VoiceProcessor

        with pytest.raises(ImportError, match=r"pdkit\[dl\]"):
            _ = pdkit.QoIProcessor

        from pdkit.gait_processor import _require_matplotlib
        from pdkit.utils import _require_pyplot

        with pytest.raises(ImportError, match=r"pdkit\[plot\]"):
            _require_matplotlib()
        with pytest.raises(ImportError, match=r"pdkit\[plot\]"):
            _require_pyplot()
    finally:
        monkeypatch.undo()
        sys.modules.update(saved_mods)
        pdkit.__dict__.update(saved_attrs)


def test_keras3_models_and_qoi_processor_import_and_build():
    """Verify pdkit.models and pdkit.QoIProcessor use Keras 3 APIs (and build if a backend exists)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "pdkit"
    models_src = (root / "models.py").read_text(encoding="utf-8")
    qoi_src = (root / "qoi_processor.py").read_text(encoding="utf-8")

    # Verify zero legacy Keras 2 subpackage imports or removed kwargs remain
    for forbidden in (
        "keras.layers.core",
        "keras.layers.convolutional",
        "keras.layers.pooling",
        "keras.layers.normalization",
        "keras.layers.merge",
        "keras.layers.advanced_activations",
        "LeakyReLU(alpha=",
    ):
        assert forbidden not in models_src, f"Legacy Keras 2 usage in models.py: {forbidden}"
    assert "from keras.optimizers import adam" not in qoi_src
    assert "adam(lr=" not in qoi_src
    assert "Adam(learning_rate=" in qoi_src

    # Verify AST parses cleanly and declares expected Keras 3 imports
    models_tree = ast.parse(models_src)
    qoi_tree = ast.parse(qoi_src)
    model_imports = {
        node.module for node in ast.walk(models_tree) if isinstance(node, ast.ImportFrom)
    }
    assert "keras.layers" in model_imports
    assert "keras.models" in model_imports
    qoi_imports = {
        node.module for node in ast.walk(qoi_tree) if isinstance(node, ast.ImportFrom)
    }
    assert "keras.optimizers" in qoi_imports

    # Run live model construction whenever a Keras 3 backend (torch/jax/tensorflow) is installed
    backend = next(
        (b for b in ("torch", "jax", "tensorflow") if importlib.util.find_spec(b) is not None),
        None,
    )
    if importlib.util.find_spec("keras") is None or backend is None:
        return

    env = os.environ.copy()
    env["KERAS_BACKEND"] = backend
    code = """
import keras
from pdkit.models import DNN, RCL, VOICE
from pdkit import QoIProcessor

assert int(keras.__version__.split('.')[0]) >= 3
dnn = DNN(input_shape=(16,), dense_layers=[8])
assert dnn is not None
voice_net = VOICE(
    input_shape=(32, 4),
    conv_layers=[[(8, 3), (2, 1), 0.1, 0.2]],
    dense_layers=[(8, 0.1, 0.2)],
)
assert voice_net is not None
qoi = QoIProcessor(input_shape=(32, 4), labels=1)
assert qoi.model is not None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_numpy2_default_int64_and_pandas_dual_support():
    """Verify NumPy 2.x default int64 (including 64-bit Windows) and Pandas 2.3/3.x support."""
    if struct.calcsize("P") * 8 == 64:
        assert np.dtype(int) == np.int64
        assert np.array([1, 2, 3]).dtype == np.int64

    pd_major, pd_minor = (int(p) for p in pd.__version__.split(".")[:2])
    assert (pd_major, pd_minor) >= (2, 3)
    assert pd_major < 4
