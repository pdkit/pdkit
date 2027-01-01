"""Automated JSON & Markdown failure-diff and agreement reporting.

Provides:
- :class:`ParityReportCollector` for accumulating Tier 1 checkpoint diffs,
  Tier 2 stratified statistical agreement evaluations, UPDRS error-budget
  checks, and Tier 3 modality benchmarks.
- CLI ``diff`` subcommand (``python -m tests.parity.reporting diff ...``) to
  generate anonymized before/after per-cohort Bland-Altman diff reports for
  governed baseline-divergence ADRs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tests.parity.statistics import (
    AgreementEvaluation,
    UPDRSBudgetEvaluation,
    compute_bland_altman,
    compute_icc_a1,
)
from tests.parity.tolerances import CheckpointDiff


def _fmt_float(val: float, spec: str = ".4g") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "N/A"
    return format(val, spec)


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to JSON-safe strings for strict JSON."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Inf" if obj > 0 else "-Inf"
        return obj
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


@dataclass
class ParityReportCollector:
    """Collects Tier 1, Tier 2, and Tier 3 parity records for a test session."""

    checkpoints: list[CheckpointDiff] = field(default_factory=list)
    agreements: list[AgreementEvaluation] = field(default_factory=list)
    updrs_budgets: list[UPDRSBudgetEvaluation] = field(default_factory=list)
    benchmarks: list[AgreementEvaluation] = field(default_factory=list)

    def add_checkpoint(self, diff: CheckpointDiff) -> None:
        self.checkpoints.append(diff)

    def add_agreement(self, evaluation: AgreementEvaluation) -> None:
        if evaluation.mode == "benchmark":
            self.benchmarks.append(evaluation)
        else:
            self.agreements.append(evaluation)

    def add_updrs_budget(self, evaluation: UPDRSBudgetEvaluation) -> None:
        self.updrs_budgets.append(evaluation)

    def earliest_failure(self) -> CheckpointDiff | None:
        for cp in self.checkpoints:
            if not cp.passed:
                return cp
        return None

    def to_dict(self) -> dict[str, Any]:
        earliest = self.earliest_failure()
        return _json_sanitize(
            {
                "summary": {
                    "checkpoints_total": len(self.checkpoints),
                    "checkpoints_failed": sum(1 for c in self.checkpoints if not c.passed),
                    "earliest_failing_checkpoint": earliest.checkpoint if earliest else None,
                    "agreements_total": len(self.agreements),
                    "agreements_failed": sum(1 for a in self.agreements if not a.passed),
                    "updrs_budgets_total": len(self.updrs_budgets),
                    "updrs_budgets_failed": sum(1 for u in self.updrs_budgets if not u.passed),
                    "benchmarks_total": len(self.benchmarks),
                },
                "checkpoints": [c.to_dict() for c in self.checkpoints],
                "agreements": [a.to_dict() for a in self.agreements],
                "updrs_budgets": [u.to_dict() for u in self.updrs_budgets],
                "benchmarks": [b.to_dict() for b in self.benchmarks],
            }
        )

    def write_json(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def render_markdown(self) -> str:
        lines: list[str] = ["# PDkit Accuracy-Parity Report", ""]
        earliest = self.earliest_failure()
        cp_failed = [c for c in self.checkpoints if not c.passed]

        lines.append("## Summary")
        lines.append(
            f"- **Tier 1 Checkpoints:** {len(self.checkpoints) - len(cp_failed)}/{len(self.checkpoints)} passed"
        )
        if earliest is not None:
            lines.append(
                f"- **Earliest Failing Checkpoint:** `{earliest.checkpoint}` "
                f"(max_abs={_fmt_float(earliest.max_abs_error, '.3e')}, "
                f"max_rel={_fmt_float(earliest.max_rel_error, '.3e')}, "
                f"bias={_fmt_float(earliest.mean_bias, '.3e')})"
            )
        if self.agreements:
            ag_pass = sum(1 for a in self.agreements if a.passed)
            lines.append(
                f"- **Tier 2 Statistical Agreement:** {ag_pass}/{len(self.agreements)} passed"
            )
        if self.updrs_budgets:
            up_pass = sum(1 for u in self.updrs_budgets if u.passed)
            lines.append(
                f"- **MDS-UPDRS Error Budgets:** {up_pass}/{len(self.updrs_budgets)} passed"
            )
        lines.append("")

        if cp_failed:
            lines.append("## Tier 1 Failing Checkpoints")
            lines.append(
                "| Checkpoint | Tier | Max Abs Err | Max Rel Err | Mean Bias | NaN Diffs | Message |"
            )
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
            for c in cp_failed:
                lines.append(
                    f"| `{c.checkpoint}` | `{c.tier}` | "
                    f"{_fmt_float(c.max_abs_error, '.3e')} | "
                    f"{_fmt_float(c.max_rel_error, '.3e')} | "
                    f"{_fmt_float(c.mean_bias, '.3e')} | "
                    f"{c.nan_mismatch_count} | {c.message} |"
                )
            lines.append("")

        if self.agreements:
            lines.append("## Tier 2 Stratified Statistical Agreement")
            lines.extend(_render_agreement_table(self.agreements))
            lines.append("")

        if self.updrs_budgets:
            lines.append("## MDS-UPDRS Software Error Budgets")
            lines.append(
                "| Cohort | Score | N | Max Drift (pts) | Budget (pts) | Ordinal Reclass | Status |"
            )
            lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
            for u in self.updrs_budgets:
                status = "PASS" if u.passed else "FAIL"
                lines.append(
                    f"| `{u.cohort}` | {u.score_name} | {u.n} | "
                    f"{_fmt_float(u.max_continuous_drift, '.4f')} | "
                    f"{_fmt_float(u.allowed_max_drift, '.4f')} | "
                    f"{u.ordinal_reclassification_count} ({u.ordinal_reclassification_rate * 100:.1f}%) | "
                    f"**{status}** |"
                )
            lines.append("")

        return "\n".join(lines) + "\n"

    def write_markdown(self, path: Path) -> None:
        path.write_text(self.render_markdown(), encoding="utf-8")

    def render_benchmark_markdown(self) -> str:
        lines = [
            "# PDkit Tier 3 Modality Benchmark Report (Informational)",
            "",
            *(_render_agreement_table(self.benchmarks)),
            "",
        ]
        return "\n".join(lines)

    def write_benchmark_markdown(self, path: Path) -> None:
        path.write_text(self.render_benchmark_markdown(), encoding="utf-8")


def _render_agreement_table(items: list[AgreementEvaluation]) -> list[str]:
    rows = [
        "| Cohort | Modality | Feature | Mode | N | Regime | ICC(A,1) [95% CI] | Mean Bias | 95% LoA | Prop. Slope p | Status |",
        "| :--- | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in items:
        if a.icc.status == "insufficient_n":
            icc_str = "N/A (N<3)"
        else:
            suffix = " *" if a.icc.status == "small_n_advisory" else ""
            icc_str = (
                f"{_fmt_float(a.icc.icc, '.4f')} "
                f"[{_fmt_float(a.icc.ci_lower, '.4f')}, {_fmt_float(a.icc.ci_upper, '.4f')}]{suffix}"
            )
        loa_str = (
            f"[{_fmt_float(a.bland_altman.loa_lower, '.3e')}, "
            f"{_fmt_float(a.bland_altman.loa_upper, '.3e')}]"
        )
        status = "INFO" if a.mode == "benchmark" else ("PASS" if a.passed else "FAIL")
        rows.append(
            f"| `{a.cohort}` | `{a.modality}` | `{a.feature}` | `{a.mode}` | {a.n} | "
            f"`{a.regime}` | {icc_str} | "
            f"{_fmt_float(a.bland_altman.mean_bias, '.3e')} | {loa_str} | "
            f"{_fmt_float(a.bland_altman.proportional_pvalue, '.3g')} | **{status}** |"
        )
    return rows


def diff_golden_directories(old_dir: Path, new_dir: Path) -> dict[str, Any]:
    """Compare two lossless golden directories (NPZ arrays) for ADR diff archiving."""
    old_npz_path = _find_npz(old_dir)
    new_npz_path = _find_npz(new_dir)
    old_data = np.load(old_npz_path)
    new_data = np.load(new_npz_path)

    all_keys = sorted(set(old_data.files) | set(new_data.files))
    entries: list[dict[str, Any]] = []
    for key in all_keys:
        if key.endswith("__isnan"):
            continue
        if key not in old_data.files:
            entries.append({"key": key, "status": "added"})
            continue
        if key not in new_data.files:
            entries.append({"key": key, "status": "removed"})
            continue
        a_old = np.asarray(old_data[key])
        a_new = np.asarray(new_data[key])
        if a_old.shape != a_new.shape:
            entries.append(
                {
                    "key": key,
                    "status": "shape_changed",
                    "old_shape": list(a_old.shape),
                    "new_shape": list(a_new.shape),
                }
            )
            continue
        if not (np.issubdtype(a_old.dtype, np.number) and np.issubdtype(a_new.dtype, np.number)):
            changed = not np.array_equal(a_old, a_new)
            entries.append({"key": key, "status": "changed" if changed else "unchanged"})
            continue

        ba = compute_bland_altman(a_old, a_new)
        icc = compute_icc_a1(a_old, a_new)
        changed = bool(ba.max_abs_error > 0.0 or not np.array_equal(np.isnan(a_old), np.isnan(a_new)))
        entries.append(
            {
                "key": key,
                "status": "changed" if changed else "unchanged",
                "n": ba.n,
                "mean_bias": ba.mean_bias,
                "loa_lower": ba.loa_lower,
                "loa_upper": ba.loa_upper,
                "max_abs_error": ba.max_abs_error,
                "max_rel_error": ba.max_rel_error,
                "icc_a1": icc.icc,
                "icc_ci_lower": icc.ci_lower,
            }
        )

    return _json_sanitize(
        {
            "old_dir": str(old_dir),
            "new_dir": str(new_dir),
            "total_keys": len(entries),
            "changed_keys": sum(1 for e in entries if e["status"] != "unchanged"),
            "entries": entries,
        }
    )


def _find_npz(golden_dir: Path) -> Path:
    for candidate in ("checkpoints_arrays.npz", "golden_arrays.npz"):
        p = golden_dir / candidate
        if p.is_file():
            return p
    raise FileNotFoundError(f"No golden NPZ found under {golden_dir}")


def render_golden_diff_markdown(diff_payload: dict[str, Any]) -> str:
    lines = [
        "# Governed Baseline Diff Report (Before vs. After)",
        "",
        f"- **Old baseline:** `{diff_payload['old_dir']}`",
        f"- **New baseline:** `{diff_payload['new_dir']}`",
        f"- **Changed keys:** {diff_payload['changed_keys']} / {diff_payload['total_keys']}",
        "",
        "| Checkpoint Key | Status | N | Mean Bias | 95% LoA | Max Abs Err | ICC(A,1) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for e in diff_payload["entries"]:
        if e["status"] == "unchanged":
            continue
        if "mean_bias" in e:
            loa = f"[{_fmt_float(e['loa_lower'], '.3e')}, {_fmt_float(e['loa_upper'], '.3e')}]"
            lines.append(
                f"| `{e['key']}` | `{e['status']}` | {e['n']} | "
                f"{_fmt_float(e['mean_bias'], '.3e')} | {loa} | "
                f"{_fmt_float(e['max_abs_error'], '.3e')} | {_fmt_float(e['icc_a1'], '.4f')} |"
            )
        else:
            lines.append(f"| `{e['key']}` | `{e['status']}` | - | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PDkit parity report utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    p_diff = sub.add_parser("diff", help="Diff two golden baseline directories")
    p_diff.add_argument("--old-golden", type=Path, required=True)
    p_diff.add_argument("--new-golden", type=Path, required=True)
    p_diff.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "diff":
        payload = diff_golden_directories(args.old_golden, args.new_golden)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(render_golden_diff_markdown(payload), encoding="utf-8")
        json_out = args.out.with_suffix(".json")
        json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote baseline diff report to {args.out} and {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
