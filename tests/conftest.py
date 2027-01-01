"""Pytest configuration supporting Pandas 2.3/3.x runs, private data gating, and parity reporting."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--parity-report-dir",
        action="store",
        default=None,
        help="Optional directory to write parity_report.json and parity_report.md.",
    )
    parser.addoption(
        "--benchmark-out",
        action="store",
        default=None,
        help="Optional Markdown output path for Tier 3 modality benchmark summaries.",
    )


def pytest_configure(config: pytest.Config) -> None:
    pd_major = int(pd.__version__.split(".")[0])
    if os.getenv("PDKIT_PANDAS3_STAGING") == "1" and pd_major < 3:
        if hasattr(pd.options.mode, "copy_on_write"):
            pd.options.mode.copy_on_write = "warn"
        if hasattr(pd.options, "future") and hasattr(pd.options.future, "infer_string"):
            pd.options.future.infer_string = True


@pytest.fixture(scope="session")
def private_data_dir() -> Path:
    """Resolve Track B real-session corpus from PDKIT_DATA_DIR.

    Skips cleanly when PDKIT_DATA_DIR is unset on public/fork runs, and fails
    loudly when PDKIT_REQUIRE_PRIVATE_DATA=1 (merge/nightly/release runners).
    """
    raw = os.getenv("PDKIT_DATA_DIR", "").strip()
    require = os.getenv("PDKIT_REQUIRE_PRIVATE_DATA", "0").strip() == "1"
    if not raw:
        msg = (
            "PDKIT_DATA_DIR is not set; skipping Track B private real-session tests. "
            "Set PDKIT_DATA_DIR=/path/to/data to run full corpus parity."
        )
        if require:
            pytest.fail(
                "PDKIT_REQUIRE_PRIVATE_DATA=1 but PDKIT_DATA_DIR is not set."
            )
        pytest.skip(msg)

    path = Path(raw).expanduser().resolve()
    if not path.is_dir():
        msg = f"PDKIT_DATA_DIR does not exist or is not a directory: {path}"
        if require:
            pytest.fail(msg)
        pytest.skip(msg)
    return path


@pytest.fixture(scope="session")
def parity_collector(request: pytest.FixtureRequest):
    """Session-scoped collector that optionally persists parity reports on teardown."""
    from tests.parity.reporting import ParityReportCollector

    collector = ParityReportCollector()
    yield collector

    report_dir = request.config.getoption("--parity-report-dir")
    if report_dir:
        out_dir = Path(report_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        collector.write_json(out_dir / "parity_report.json")
        md_path = out_dir / "parity_report.md"
        collector.write_markdown(md_path)

        gh_summary = os.getenv("GITHUB_STEP_SUMMARY", "").strip()
        if gh_summary:
            with open(gh_summary, "a", encoding="utf-8") as fh:
                fh.write("\n" + md_path.read_text(encoding="utf-8") + "\n")

    bench_out = request.config.getoption("--benchmark-out")
    if bench_out and collector.benchmarks:
        bench_path = Path(bench_out)
        bench_path.parent.mkdir(parents=True, exist_ok=True)
        collector.write_benchmark_markdown(bench_path)

