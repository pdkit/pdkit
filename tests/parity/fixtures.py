"""Deterministic raw fixtures for Phase 0 numerical parity verification.

Generates compact, reproducible raw CSV files covering OPDC loaders and
edge cases (short bouts, missing samples / NaN gaps, irregular and duplicate
timestamps, and equal-amplitude peak ties) alongside existing repository
fixtures (cloudUPDRS, mPower, HopkinsPD, and WAV audio samples).
"""

from __future__ import annotations

import math
from pathlib import Path

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Canonical mPower finger-tapping button rects matching tests/data/mpower_finger_tapping.json
MPOWER_FT_LEFT_RECT = "{{60, 380}, {80, 100}}"
MPOWER_FT_RIGHT_RECT = "{{200, 380}, {80, 100}}"


def _write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_raw_fixtures(output_dir: Path = FIXTURES_DIR) -> dict[str, Path]:
    """Generate deterministic OPDC and edge-case raw CSV fixtures.

    Uses pure Python math (zero RNG or NumPy dependency) so the raw input
    files are bit-for-bit reproducible across every Python version and OS.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. OPDC tri-axial accelerometer (seconds, x, y, z) — 10.0 s at 100 Hz
    opdc_accel = output_dir / "opdc_accel.csv"
    lines = []
    t0_s = 1700000000.0
    for i in range(1000):
        t = t0_s + i * 0.01
        sec = i * 0.01
        x = 0.25 * math.sin(2.0 * math.pi * 1.9 * sec) + 0.08 * math.cos(2.0 * math.pi * 4.8 * sec)
        y = 0.15 * math.cos(2.0 * math.pi * 1.9 * sec)
        z = 9.81 + 0.65 * math.sin(2.0 * math.pi * 3.8 * sec)
        lines.append(f"{t:.6f},{x:.8f},{y:.8f},{z:.8f}")
    _write_lines(opdc_accel, lines)
    paths["opdc_accel"] = opdc_accel

    # 2. OPDC finger tapping (seconds, x, y) + trailing footer line (skip_footer=1)
    opdc_ft = output_dir / "opdc_ft.csv"
    lines = []
    for i in range(60):
        t = 100.0 + i * 0.22 + (0.015 if i % 3 == 0 else 0.0)
        x = 120.0 + (220.0 if i % 2 == 1 else 0.0) + 2.5 * math.sin(i)
        y = 400.0 + 3.0 * math.cos(i)
        lines.append(f"{t:.6f},{x:.4f},{y:.4f}")
    lines.append("EOF")
    _write_lines(opdc_ft, lines)
    paths["opdc_ft"] = opdc_ft

    # 3. OPDC reaction time (seconds, x, y, buttonVisible, buttonPressed) + footer
    opdc_react = output_dir / "opdc_react.csv"
    lines = []
    for i in range(80):
        t = 50.0 + i * 0.1
        visible = 1 if (10 <= i < 20 or 40 <= i < 52) else 0
        pressed = 1 if (14 <= i < 18 or 45 <= i < 49) else 0
        lines.append(f"{t:.6f},150.0,300.0,{visible},{pressed}")
    lines.append("EOF")
    _write_lines(opdc_react, lines)
    paths["opdc_react"] = opdc_react

    # 4. Edge case: short bout (3.5 s at 100 Hz, CloudUPDRS ns timestamps)
    edge_short = output_dir / "edge_short_bout.csv"
    lines = []
    t0_ns = 1_000_000_000_000
    for i in range(350):
        ts = t0_ns + i * 10_000_000  # 10 ms = 100 Hz
        sec = i * 0.01
        x = 0.4 * math.sin(2.0 * math.pi * 2.0 * sec)
        y = 0.2 * math.cos(2.0 * math.pi * 2.0 * sec)
        z = 9.81 + 0.9 * math.sin(2.0 * math.pi * 4.0 * sec)
        lines.append(f"{ts},{x:.8f},{y:.8f},{z:.8f}")
    _write_lines(edge_short, lines)
    paths["edge_short_bout"] = edge_short

    # 5. Edge case: missing samples / NaN gaps (6.0 s at 100 Hz, CloudUPDRS ns)
    edge_missing = output_dir / "edge_missing_samples.csv"
    lines = []
    nan_indices = {120, 121, 122, 310, 450, 451}
    for i in range(600):
        ts = t0_ns + i * 10_000_000
        sec = i * 0.01
        if i in nan_indices:
            lines.append(f"{ts},nan,nan,nan")
        else:
            x = 0.3 * math.sin(2.0 * math.pi * 5.0 * sec)
            y = 0.2 * math.cos(2.0 * math.pi * 5.0 * sec)
            z = 9.81 + 0.5 * math.sin(2.0 * math.pi * 2.5 * sec)
            lines.append(f"{ts},{x:.8f},{y:.8f},{z:.8f}")
    _write_lines(edge_missing, lines)
    paths["edge_missing_samples"] = edge_missing

    # 6. Edge case: irregular intervals + duplicate timestamps (CloudUPDRS ns)
    edge_irreg = output_dir / "edge_irregular_dup_timestamps.csv"
    lines = []
    ts = t0_ns
    for i in range(420):
        if i > 0:
            # Introduce deliberate duplicate timestamps every 50th sample and jitter
            if i % 50 == 0:
                step_ns = 0
            elif i % 7 == 0:
                step_ns = 25_000_000  # 25 ms gap
            else:
                step_ns = 8_000_000 + (i % 5) * 1_000_000  # 8..12 ms
            ts += step_ns
        sec = (ts - t0_ns) / 1e9
        x = 0.35 * math.sin(2.0 * math.pi * 4.5 * sec)
        y = 0.15 * math.cos(2.0 * math.pi * 2.2 * sec)
        z = 9.81 + 0.4 * math.sin(2.0 * math.pi * 1.8 * sec)
        lines.append(f"{ts},{x:.8f},{y:.8f},{z:.8f}")
    _write_lines(edge_irreg, lines)
    paths["edge_irregular_dup_timestamps"] = edge_irreg

    # 7. Edge case: symmetric equal-amplitude peaks (tie-breaking probe)
    edge_ties = output_dir / "edge_equal_peaks.csv"
    lines = []
    for i in range(512):
        ts = t0_ns + i * 10_000_000
        # Exact repeating 64-sample triangle/harmonic pattern with tied peaks
        phase = i % 64
        peak = 1.0 - abs(phase - 32) / 32.0
        x = round(peak, 6)
        y = round(0.5 * peak, 6)
        z = round(9.81 + peak, 6)
        lines.append(f"{ts},{x:.6f},{y:.6f},{z:.6f}")
    _write_lines(edge_ties, lines)
    paths["edge_equal_peaks"] = edge_ties

    return paths


if __name__ == "__main__":
    created = generate_raw_fixtures()
    for name, path in sorted(created.items()):
        print(f"Generated {name}: {path}")
