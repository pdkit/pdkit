# ADR-0002: Clamp Boundary Slice Windows & Guard Empty Strikes in `GaitProcessor.heel_strikes()`

- **Date:** 2027-01-02
- **Status:** Accepted
- **Affected Baseline:** `v1.5.0+adr0001` -> `v1.5.0+adr0002`
- **Affected Components:** `pdkit.gait_processor.GaitProcessor.heel_strikes`, Track B gait checkpoints
- **Related PR / Issue:** Governed `v1.5.0` backlog item #2

## 1. Observed Non-Parity / Real-Corpus Failure

Running untouched `v1.5.0` `GaitProcessor.heel_strikes()` across all 19 real gait sessions in `data/` surfaced unhandled `ValueError` crashes on 2 real recordings:
- **`cloudUPDRS` (8 gait sessions):** 1/8 crashed (`ValueError: attempt to get argmax of an empty sequence`).
- **`OPDC` (10 gait sessions):** 1/10 crashed (`ValueError: attempt to get argmax of an empty sequence`).

## 2. Root-Cause Investigation (Hypothesis A vs. Hypothesis B)

- **Hypothesis A (Modernisation / Dependency Regression):** Ruled out. Identical crash occurs on untouched tag `1.5.0` (`072ad983`).
- **Hypothesis B (Latent `v1.5.0` Defects — Confirmed):** In `git show 1.5.0:pdkit/gait_processor.py` (lines 569–579):
  1. **Unclamped negative start index:** `data[ismooth - decel : ismooth + decel]` evaluates with `ismooth - decel < 0` whenever a smoothed peak occurs within `decel` samples of the recording start. Python interprets negative start indices relative to the end of `data`, yielding an empty slice `[]` and raising `ValueError` inside `np.argmax()`.
  2. **Empty slice when `decel == 0`:** If `interpeak < 2`, `ismooth - decel == ismooth + decel`, yielding an empty slice.
  3. **Empty strikes crash:** When zero peaks exceed `filter_threshold` (e.g., flat/stationary signal), `strikes -= strikes[0]` raises `IndexError`.

## 3. Analytical / Ground-Truth Verification

Verified permanently in `tests/test_gait_processing.py`:
- Synthetic gait signal with an early boundary peak (`ismooth < decel`) succeeds without `ValueError` and returns valid in-bounds indices `[0, len(data))`.
- Flat constant signal returns empty `(float64[], int64[])` arrays cleanly without `IndexError`.
- For every interior peak (`decel <= ismooth <= n - decel`), `[max(0, ismooth - decel) : min(n, max(start + 1, ismooth + decel))]` is algebraically identical to `[ismooth - decel : ismooth + decel]`, guaranteeing **zero drift** on all previously valid signals.

## 4. Per-Cohort Impact & Clinical Safety Assessment

Full anonymized before/after diff report archived in [`docs/adr/diffs/ADR-0002-bland-altman.md`](diffs/ADR-0002-bland-altman.md):
- **Track A public golden:** **0 / 581 keys changed** (100% bit-for-bit identical to `v1.5.0+adr0001`).
- **Track B real corpus:**
  - All 17 previously valid real gait sessions (`cloudUPDRS` 7, `OPDC` 9, `HopkinsPD` 1): **0.0000 bias, 0.0000 max abs error** (exact bit-for-bit preservation).
  - 2 previously crashing real sessions recovered (`cloudUPDRS`: `7/8 -> 8/8` valid; `OPDC`: `9/10 -> 10/10` valid).
- **Clinical safety:** Zero regression on any existing gait biomarker or MDS-UPDRS output; prevents pipeline crashes on valid clinical recordings that begin mid-stride.

## 5. Decision & Baseline Update

Approve clamping the `heel_strikes()` search window to `[0, len(data)]` and guarding empty strike lists, bumping baseline manifest lineage from `v1.5.0+adr0001` to `v1.5.0+adr0002`.
