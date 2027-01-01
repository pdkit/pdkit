"""Safe read-only staging and PII-safe session discovery for Track B corpora.

Existing PDkit classes perform destructive or in-place filesystem side effects:
- ``TestResultSetOPDC.__init__`` calls ``os.remove()`` on duplicate recordings
  and ``.wav`` files inside the input directory.
- ``VoiceProcessor.__init__`` writes converted ``.wav`` files next to ``.raw``
  inputs.

Every golden generator or test touching ``PDKIT_DATA_DIR`` MUST stage a
disposable copy via :func:`staged_corpus`, which verifies byte-for-byte
read-only integrity of the source corpus via SHA-256 manifests before and after
execution.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

CLOUDUPDRS_REFUSAL_SENTINEL = "User selected I cannot do the test."


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_tree_manifest(root: Path) -> dict[str, str]:
    """Return a deterministic mapping of relative file paths to SHA-256 digests."""
    root = Path(root).resolve()
    manifest: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name == ".DS_Store":
            continue
        rel = p.relative_to(root).as_posix()
        manifest[rel] = _sha256_file(p)
    return manifest


def verify_tree_unchanged(root: Path, before: dict[str, str]) -> None:
    """Assert that zero files under ``root`` were created, removed, or modified."""
    after = compute_tree_manifest(root)
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    if added or removed or modified:
        raise RuntimeError(
            f"Source corpus integrity violation under {root}: "
            f"added={added[:5]} ({len(added)}), "
            f"removed={removed[:5]} ({len(removed)}), "
            f"modified={modified[:5]} ({len(modified)})"
        )


@dataclass
class SideEffects:
    """Filesystem mutations observed inside the disposable staging workspace."""

    created: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)


@dataclass
class StagedCorpus:
    """Handle to a disposable staged copy of a source corpus."""

    source_dir: Path
    staged_dir: Path
    before_manifest: dict[str, str]
    side_effects: SideEffects = field(default_factory=SideEffects)

    def record_side_effects(self) -> SideEffects:
        """Compare current staged tree against initial copy manifest."""
        after = compute_tree_manifest(self.staged_dir)
        before = self.before_manifest
        self.side_effects = SideEffects(
            created=sorted(set(after) - set(before)),
            deleted=sorted(set(before) - set(after)),
            modified=sorted(k for k in set(before) & set(after) if before[k] != after[k]),
        )
        return self.side_effects


@contextmanager
def staged_corpus(
    source_dir: Path,
    *,
    work_root: Path | None = None,
    verify_integrity: bool = True,
) -> Iterator[StagedCorpus]:
    """Copy ``source_dir`` into a disposable workspace and guard source immutability.

    Parameters
    ----------
    source_dir : Path
        Read-only source directory (e.g. ``PDKIT_DATA_DIR`` or a single cohort).
    work_root : Path, optional
        Optional parent directory for the disposable copy; uses system temp dir
        when omitted.
    verify_integrity : bool, default True
        When True, verifies source SHA-256 manifest before and after execution.
    """
    src = Path(source_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source corpus directory not found: {src}")

    before = compute_tree_manifest(src) if verify_integrity else {}
    tmp_ctx = tempfile.TemporaryDirectory(
        prefix="pdkit_staged_",
        dir=str(work_root) if work_root is not None else None,
    )
    try:
        staged_dir = Path(tmp_ctx.name) / src.name
        shutil.copytree(src, staged_dir, ignore=shutil.ignore_patterns(".DS_Store"))
        staged = StagedCorpus(
            source_dir=src,
            staged_dir=staged_dir,
            before_manifest=before if verify_integrity else compute_tree_manifest(staged_dir),
        )
        try:
            yield staged
        finally:
            staged.record_side_effects()
            if verify_integrity:
                verify_tree_unchanged(src, before)
    finally:
        tmp_ctx.cleanup()


def anonymize_session_id(cohort: str, index: int) -> str:
    """Return a deterministic, PII-free session key for public artifacts."""
    slug = cohort.lower().replace(" ", "_")
    return f"{slug}_s{index:02d}"


def is_cloudupdrs_refusal_file(path: Path) -> bool:
    """True if a cloudUPDRS CSV is a tiny participant-refusal sentinel file."""
    try:
        if path.stat().st_size > 128:
            return False
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        return CLOUDUPDRS_REFUSAL_SENTINEL in text
    except OSError:
        return False


@dataclass(frozen=True)
class SessionRecord:
    """Discovered clinical session with PII-safe reporting key."""

    cohort: str
    anon_id: str
    session_dir: Path
    files_by_modality: dict[str, list[Path]]
    anomalies: list[str]

    def summary_dict(self) -> dict[str, Any]:
        """PII-safe dictionary summary (never includes raw folder names or IMEIs)."""
        return {
            "cohort": self.cohort,
            "anon_id": self.anon_id,
            "modality_counts": {k: len(v) for k, v in sorted(self.files_by_modality.items())},
            "anomalies": list(self.anomalies),
        }


def _classify_cloudupdrs_session(session_dir: Path) -> tuple[dict[str, list[Path]], list[str]]:
    modalities: dict[str, list[Path]] = {
        "tremor": [],
        "finger_tapping": [],
        "gait_accel": [],
        "metadata": [],
    }
    anomalies: list[str] = []
    for p in sorted(session_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        name = p.name
        if name.startswith("T_-_") and name.endswith(".csv"):
            if is_cloudupdrs_refusal_file(p):
                anomalies.append("cloudupdrs_refusal_sentinel")
            else:
                modalities["tremor"].append(p)
        elif name.startswith("FT_-_") and name.endswith(".csv"):
            modalities["finger_tapping"].append(p)
        elif name.startswith("GAIT_-_") and name.endswith(".csv"):
            modalities["gait_accel"].append(p)
        elif name.startswith(("WELLBEING_", "MEDICATION_", "FREE_TEXT_")):
            modalities["metadata"].append(p)
    if not modalities["gait_accel"]:
        anomalies.append("missing_gait")
    return modalities, sorted(set(anomalies))


def _classify_opdc_session(session_dir: Path) -> tuple[dict[str, list[Path]], list[str]]:
    modalities: dict[str, list[Path]] = {
        "tremor_accel": [],
        "tremor_gyro": [],
        "gait_accel": [],
        "gait_gyro": [],
        "balance_accel": [],
        "balance_gyro": [],
        "finger_tapping": [],
        "reaction": [],
        "voice": [],
        "metadata": [],
    }
    anomalies: list[str] = []
    for p in sorted(session_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        low = p.name.lower()
        if low.endswith(".raw") and "voice" in low:
            modalities["voice"].append(p)
        elif low.endswith(".csv"):
            if "tremor" in low and "accel" in low:
                modalities["tremor_accel"].append(p)
            elif "tremor" in low and "gyro" in low:
                modalities["tremor_gyro"].append(p)
            elif "gait" in low and "accel" in low:
                modalities["gait_accel"].append(p)
                if "belt" in low:
                    anomalies.append("opdc_belt_placement")
            elif "gait" in low and "gyro" in low:
                modalities["gait_gyro"].append(p)
                if "belt" in low:
                    anomalies.append("opdc_belt_placement")
            elif "balance" in low and "accel" in low:
                modalities["balance_accel"].append(p)
                if "belt" in low:
                    anomalies.append("opdc_belt_placement")
            elif "balance" in low and "gyro" in low:
                modalities["balance_gyro"].append(p)
                if "belt" in low:
                    anomalies.append("opdc_belt_placement")
            elif "tap" in low or "dexterity" in low:
                modalities["finger_tapping"].append(p)
            elif "react" in low:
                modalities["reaction"].append(p)
        elif low.endswith(".txt"):
            modalities["metadata"].append(p)

    # Flag retry duplicates (e.g., >1 reaction or >1 voice or >4 tremor accel files)
    if (
        len(modalities["reaction"]) > 1
        or len(modalities["voice"]) > 1
        or len(modalities["tremor_accel"]) > 4
    ):
        anomalies.append("opdc_retry_duplicates")
    return modalities, sorted(set(anomalies))


def _classify_hopkinspd_session(session_dir: Path) -> tuple[dict[str, list[Path]], list[str]]:
    modalities: dict[str, list[Path]] = {
        "tremor_accel": [],
        "gait_accel": [],
        "balance_accel": [],
        "finger_tapping": [],
        "reaction": [],
        "voice": [],
        "metadata": [],
    }
    anomalies: list[str] = []
    has_numeric = False
    has_semantic = False
    for p in sorted(session_dir.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        low = p.name.lower()
        if re.search(r"(?:^|_)test[0-6]_", low):
            has_numeric = True
        if re.search(r"(?:^|_)test-", low):
            has_semantic = True

        if low.endswith(".raw"):
            modalities["voice"].append(p)
        elif low.endswith(".csv"):
            if "tap" in low or "dexterity" in low:
                modalities["finger_tapping"].append(p)
            elif "react" in low:
                modalities["reaction"].append(p)
            elif "gait" in low:
                modalities["gait_accel"].append(p)
            elif "balance" in low:
                modalities["balance_accel"].append(p)
            elif "accel" in low:
                modalities["tremor_accel"].append(p)
        elif low.endswith(".txt"):
            modalities["metadata"].append(p)

    if has_numeric:
        anomalies.append("hopkinspd_2014_numeric_schema")
    if has_semantic:
        anomalies.append("hopkinspd_2018_semantic_schema")
    return modalities, sorted(set(anomalies))


def discover_cohort_sessions(data_root: Path) -> dict[str, list[SessionRecord]]:
    """Discover sessions across ``cloudUPDRS``, ``OPDC``, and ``HopkinsPD``.

    Session directories are sorted lexicographically and assigned deterministic
    PII-free ``anon_id`` labels (e.g. ``cloudupdrs_s01``).
    """
    root = Path(data_root).resolve()
    classifiers = {
        "cloudUPDRS": _classify_cloudupdrs_session,
        "OPDC": _classify_opdc_session,
        "HopkinsPD": _classify_hopkinspd_session,
    }
    out: dict[str, list[SessionRecord]] = {}
    for cohort, classifier in classifiers.items():
        cohort_dir = root / cohort
        sessions: list[SessionRecord] = []
        if cohort_dir.is_dir():
            subdirs = sorted(
                d for d in cohort_dir.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))
            )
            for idx, sdir in enumerate(subdirs, start=1):
                modalities, anomalies = classifier(sdir)
                sessions.append(
                    SessionRecord(
                        cohort=cohort,
                        anon_id=anonymize_session_id(cohort, idx),
                        session_dir=sdir,
                        files_by_modality=modalities,
                        anomalies=anomalies,
                    )
                )
        out[cohort] = sessions
    return out
