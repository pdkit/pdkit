"""CLI script to freeze Phase 0 lossless golden numerical parity baselines.

Usage (from repository root on the legacy baseline environment):
    python tests/parity/generate_golden.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.parity.capture import capture_environment, compute_all_parity_artifacts
from tests.parity.fixtures import FIXTURES_DIR, generate_raw_fixtures

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def main(output_dir: Path = GOLDEN_DIR) -> None:
    if not (FIXTURES_DIR / "opdc_accel.csv").exists():
        generate_raw_fixtures(FIXTURES_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)

    env_snapshot = capture_environment()
    (output_dir / "legacy_env.json").write_text(
        json.dumps(env_snapshot, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    metadata, arrays = compute_all_parity_artifacts()

    # Sanity-guard against legacy OpenBLAS DGEMM corruption (e.g. numpy 1.23.5
    # on AVX-512/modern x86_64 CPUs without OPENBLAS_CORETYPE=Haswell):
    hc1_names = metadata["voice"]["samples"]["hc_1"]["feature_names"]
    hc1_vals = arrays["voice__hc_1__measures"]
    mfcc2_val = float(hc1_vals[hc1_names.index("mean_MFCC_2 coef")])
    if abs(mfcc2_val - (-4.1235084)) > 0.1:
        raise RuntimeError(
            f"Sanity check failed: hc_1 mean_MFCC_2 coef={mfcc2_val:.6f} "
            f"(expected ~ -4.1235). Check OpenBLAS/CPU DGEMM configuration."
        )

    (output_dir / "golden_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(output_dir / "golden_arrays.npz", **arrays)

    npz_size_kb = (output_dir / "golden_arrays.npz").stat().st_size / 1024.0
    print(f"Wrote Phase 0 golden artifacts to {output_dir}")
    print(f"  - legacy_env.json ({len(env_snapshot['pip_freeze'])} packages)")
    print(f"  - golden_metadata.json ({len(metadata)} sections)")
    print(f"  - golden_arrays.npz ({len(arrays)} arrays, {npz_size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
