"""CLI script to capture and verify lossless PDkit golden parity baselines.

Supports:
- Legacy Phase 0 layout (no arguments): updates ``tests/parity/golden/``.
- Versioned Track A (public) and Track B (private real-session) baselines:
  writes ``manifest.json`` (with SHA-256 checksums & ADR lineage),
  ``runtime_env.json``, ``checkpoints_metadata.json``,
  ``checkpoints_arrays.npz``, and lossless ``tables/`` (Parquet when
  ``pyarrow`` is installed, or lossless NPZ/JSON fallback).

Usage examples::

    # Public Track A v1.5.0 baseline
    python -m tests.parity.generate_golden --track public --baseline-version v1.5.0

    # Private Track B real-session baseline (never committed; .gitignore'd)
    PDKIT_DATA_DIR=../data python -m tests.parity.generate_golden \
        --track private --baseline-version v1.5.0

    # Governed ADR baseline bump updating only affected sections
    python -m tests.parity.generate_golden --track public \
        --baseline-version v1.5.0+adr0001 \
        --bump-adr docs/adr/ADR-0001-reaction-raise-time.md \
        --only reaction
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.parity.capture import (
    capture_environment,
    compute_all_parity_artifacts,
    compute_track_a_checkpoints,
    compute_track_b_real_sessions,
)
from tests.parity.fixtures import FIXTURES_DIR, generate_raw_fixtures

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
GOLDEN_PRIVATE_DIR = Path(__file__).resolve().parent / "golden_private"
ACTIVE_BASELINE_VERSION = "v1.5.0+adr0001"
SCHEMA_VERSION = "2.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    if path.suffix.lower() in {".json", ".txt", ".md", ".csv"}:
        # Normalize CRLF -> LF so Windows git checkouts match Linux/macOS hashes
        data = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(data)
        return h.hexdigest()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _current_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _has_parquet_engine() -> bool:
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


def _write_lossless_tables(
    tables: dict[str, pd.DataFrame],
    tables_dir: Path,
) -> tuple[str, list[str]]:
    """Persist DataFrames losslessly as Parquet (preferred) or JSON+NPZ fallback."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    if _has_parquet_engine():
        for name, df in sorted(tables.items()):
            out_path = tables_dir / f"{name}.parquet"
            df.to_parquet(out_path, index=False)
            written.append(out_path.name)
        return "parquet", written

    for name, df in sorted(tables.items()):
        out_path = tables_dir / f"{name}.json"
        payload = {
            "columns": list(df.columns),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
            "records": df.to_dict(orient="list"),
        }
        out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
        written.append(out_path.name)
    return "json_lossless", written


def verify_golden_manifest(golden_dir: Path) -> dict[str, Any]:
    """Verify every file listed in ``manifest.json`` matches its recorded SHA-256."""
    manifest_path = Path(golden_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Golden manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    file_hashes: dict[str, str] = manifest.get("file_sha256", {})
    for rel, expected_sha in sorted(file_hashes.items()):
        target = Path(golden_dir) / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing golden artifact listed in manifest: {target}")
        actual_sha = _sha256_file(target)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
    return manifest


def _check_openblas_canary(metadata: dict[str, Any], arrays: dict[str, np.ndarray]) -> None:
    """Guard against legacy OpenBLAS DGEMM corruption on AVX-512 x86_64 CPUs."""
    voice_samples = metadata.get("voice", {}).get("samples", {})
    if "hc_1" not in voice_samples or "voice__hc_1__measures" not in arrays:
        return
    hc1_names = voice_samples["hc_1"]["feature_names"]
    hc1_vals = arrays["voice__hc_1__measures"]
    if "mean_MFCC_2 coef" in hc1_names:
        mfcc2_val = float(hc1_vals[hc1_names.index("mean_MFCC_2 coef")])
        if abs(mfcc2_val - (-4.1235084)) > 0.1:
            raise RuntimeError(
                f"Sanity check failed: hc_1 mean_MFCC_2 coef={mfcc2_val:.6f} "
                f"(expected ~ -4.1235). Check OpenBLAS/CPU DGEMM configuration."
            )


def generate_legacy_phase0(output_dir: Path = GOLDEN_DIR) -> None:
    """Backward-compatible Phase 0 golden generator."""
    if not (FIXTURES_DIR / "opdc_accel.csv").exists():
        generate_raw_fixtures(FIXTURES_DIR)

    output_dir.mkdir(parents=True, exist_ok=True)
    env_snapshot = capture_environment()
    (output_dir / "legacy_env.json").write_text(
        json.dumps(env_snapshot, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    metadata, arrays = compute_all_parity_artifacts()
    _check_openblas_canary(metadata, arrays)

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


def generate_versioned_baseline(
    *,
    track: str,
    baseline_version: str,
    output_dir: Path,
    data_dir: Path | None = None,
    bump_adr: Path | None = None,
    base_golden_dir: Path | None = None,
    only_sections: set[str] | None = None,
    include_voice: bool = True,
) -> Path:
    """Capture a versioned, checksum-verified lossless golden baseline."""
    if track not in {"public", "private"}:
        raise ValueError(f"Unsupported track: {track!r}")

    adr_refs: list[str] = []
    if bump_adr is not None:
        adr_path = Path(bump_adr)
        if not adr_path.is_absolute():
            adr_path = (REPO_ROOT / adr_path).resolve()
        if not adr_path.is_file():
            raise FileNotFoundError(
                f"--bump-adr requires an existing ADR document, not found: {adr_path}"
            )
        try:
            adr_refs.append(adr_path.relative_to(REPO_ROOT).as_posix())
        except ValueError:
            adr_refs.append(str(adr_path))

    # Optional merge from prior baseline when doing a targeted --only ADR bump
    merged_meta: dict[str, Any] = {}
    merged_arrays: dict[str, np.ndarray] = {}
    if only_sections is not None:
        src_dir = base_golden_dir or (
            (GOLDEN_DIR if track == "public" else GOLDEN_PRIVATE_DIR) / "v1.5.0"
        )
        if (src_dir / "checkpoints_metadata.json").is_file():
            prev_manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
            adr_refs = list(dict.fromkeys(prev_manifest.get("adr_refs", []) + adr_refs))
            merged_meta = json.loads(
                (src_dir / "checkpoints_metadata.json").read_text(encoding="utf-8")
            )
            with np.load(src_dir / "checkpoints_arrays.npz") as prev_npz:
                for k in prev_npz.files:
                    merged_arrays[k] = prev_npz[k]

    if track == "public":
        new_meta, new_arrays, tables = compute_track_a_checkpoints(
            include_voice=include_voice,
            sections=only_sections,
        )
        _check_openblas_canary(new_meta, new_arrays)
    else:
        if data_dir is None:
            raise ValueError("--track private requires --data-dir or PDKIT_DATA_DIR")
        new_meta, new_arrays, tables = compute_track_b_real_sessions(
            data_dir,
            include_voice=include_voice,
            cohorts=only_sections,
        )

    if track == "private" and "cohorts" in merged_meta and "cohorts" in new_meta:
        merged_meta["cohorts"].update(new_meta["cohorts"])
    else:
        merged_meta.update(new_meta)
    merged_arrays.update(new_arrays)

    output_dir.mkdir(parents=True, exist_ok=True)
    env_snapshot = capture_environment()

    env_path = output_dir / "runtime_env.json"
    meta_path = output_dir / "checkpoints_metadata.json"
    npz_path = output_dir / "checkpoints_arrays.npz"

    env_path.write_text(json.dumps(env_snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    meta_path.write_text(
        json.dumps(merged_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    np.savez_compressed(npz_path, **merged_arrays)

    table_format, table_files = _write_lossless_tables(tables, output_dir / "tables")

    # Compute SHA-256 manifest of every written artifact
    file_sha256: dict[str, str] = {}
    for rel_path in [
        "runtime_env.json",
        "checkpoints_metadata.json",
        "checkpoints_arrays.npz",
        *[f"tables/{name}" for name in table_files],
    ]:
        file_sha256[rel_path] = _sha256_file(output_dir / rel_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "baseline_version": baseline_version,
        "track": track,
        "git_sha": _current_git_sha(),
        "pdkit_version": env_snapshot["package_versions"].get("pdkit"),
        "adr_refs": adr_refs,
        "only_sections": sorted(only_sections) if only_sections else None,
        "include_voice": include_voice,
        "table_format": table_format,
        "array_count": len(merged_arrays),
        "file_sha256": file_sha256,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    npz_size_kb = npz_path.stat().st_size / 1024.0
    print(f"Wrote {track} golden baseline '{baseline_version}' to {output_dir}")
    print(f"  - manifest.json ({len(file_sha256)} verified files, adr_refs={adr_refs})")
    print(f"  - checkpoints_arrays.npz ({len(merged_arrays)} arrays, {npz_size_kb:.1f} KiB)")
    print(f"  - tables/ ({len(table_files)} {table_format} table(s))")
    return output_dir


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        generate_legacy_phase0()
        return 0

    parser = argparse.ArgumentParser(description="Capture lossless PDkit golden parity baselines")
    parser.add_argument(
        "--track",
        choices=["legacy", "public", "private"],
        default="public",
        help="Baseline track to generate.",
    )
    parser.add_argument("--baseline-version", default="v1.5.0")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--base-golden-dir", type=Path, default=None)
    parser.add_argument("--bump-adr", type=Path, default=None)
    parser.add_argument("--only", type=str, default=None, help="Comma-separated section names")
    parser.add_argument("--skip-voice", action="store_true")
    args = parser.parse_args(argv)

    if args.track == "legacy":
        generate_legacy_phase0(args.output_dir or GOLDEN_DIR)
        return 0

    data_dir = args.data_dir
    if data_dir is None and args.track == "private":
        env_data = os.getenv("PDKIT_DATA_DIR", "").strip()
        if env_data:
            data_dir = Path(env_data)

    out_dir = args.output_dir
    if out_dir is None:
        base = GOLDEN_DIR if args.track == "public" else GOLDEN_PRIVATE_DIR
        out_dir = base / args.baseline_version

    only_sections = (
        {s.strip() for s in args.only.split(",") if s.strip()} if args.only else None
    )
    generate_versioned_baseline(
        track=args.track,
        baseline_version=args.baseline_version,
        output_dir=out_dir,
        data_dir=data_dir,
        bump_adr=args.bump_adr,
        base_golden_dir=args.base_golden_dir,
        only_sections=only_sections,
        include_voice=not args.skip_voice,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
