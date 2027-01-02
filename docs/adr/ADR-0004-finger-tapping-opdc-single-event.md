# ADR-0004: Support Single-Event (`ft_opdc` / `HopkinsPD`) Streams in `FingerTappingProcessor`

- **Date:** 2027-01-02
- **Status:** Accepted
- **Affected Baseline:** `v1.5.0+adr0003` -> `v1.5.0+adr0004`
- **Affected Components:** `pdkit.finger_tapping_processor.FingerTappingProcessor.{mean_alnt_target_distance,incoordination_score,akinesia_times,extract_features}`
- **Related PR / Issue:** Governed `v1.5.0` backlog item #4

## 1. Observed Non-Parity / Real-Corpus Failure

Auditing `FingerTappingProcessor.extract_features()` across all 22 real `OPDC` (`N=20` files) and `HopkinsPD` (`N=2` files) finger-tapping recordings in `data/` revealed a **100% silent failure rate**:
- **`OPDC`:** `0/20` succeeded (`ERROR:root:Error on FingerTappingProcessor process, extract features: <class 'IndexError'>` + NumPy empty-slice `RuntimeWarning`s).
- **`HopkinsPD`:** `0/2` succeeded (same `IndexError`).

## 2. Root-Cause Investigation (Hypothesis A vs. Hypothesis B)

- **Hypothesis A (Modernisation Regression):** Ruled out; identical code existed in `git show 1.5.0:pdkit/finger_tapping_processor.py`.
- **Hypothesis B (Latent `v1.5.0` Defects — Confirmed):**
  - `load_finger_tapping_opdc_data()` sets `action_type = 1.0` for every row because `OPDC` / `HopkinsPD` CSVs log only tap positions `(timestamp, x, y)` without separate press/release events (`action_type == 0` is always empty).
  - `mean_alnt_target_distance()` filtered `df_down = data_frame[data_frame.action_type == 0]` and indexed `df_down.td.iloc[-1]`, unconditionally raising `IndexError` on every `ft_opdc` recording.
  - `incoordination_score()` and `akinesia_times()` sliced empty `down_timestamps`, emitting `RuntimeWarning: Degrees of freedom <= 0` and `Mean of empty slice` on every call.

## 3. Analytical / Ground-Truth Verification

Verified permanently in `tests/test_finger_tapping_processing.py`:
- Synthetic alternating `ft_opdc` taps (`(100, 400)` <-> `(300, 400)` every `0.25 s`) yield exact `mean_alnt_target_distance == 200.0 px`, `incoordination_score == 0.0`, `akinesia_times == nan` (dwell time is physically unobservable without paired press+release timestamps), and all 6 expected `extract_features()` keys with zero `RuntimeWarning`s.
- All dual-event (`action_type` 0 & 1) `cloudUPDRS` and `mPower` code paths remain **100% untouched** and bit-for-bit identical to `v1.5.0`.

## 4. Per-Cohort Impact & Clinical Safety Assessment

Archived anonymized diff report in [`docs/adr/diffs/ADR-0004-bland-altman.md`](diffs/ADR-0004-bland-altman.md):
- **Track A public golden (`cloudUPDRS` & `mPower`):** **0 / 581 keys changed** (100% bit-for-bit identical).
- **Track B real corpus:**
  - `cloudUPDRS` (`N=12`): **12/12 exact match (0.0000 bias)**.
  - `OPDC` (`N=20` files / `10` sessions): `0/20 -> 20/20` valid `extract_features()` with zero `RuntimeWarning`s.
  - `HopkinsPD` (`N=2` sessions): `0/2 -> 2/2` valid `extract_features()` with zero `RuntimeWarning`s.

## 5. Decision & Baseline Update

Approve adding single-event (`action_type == 1` only) fallbacks to `mean_alnt_target_distance()`, `incoordination_score()`, and `akinesia_times()` while preserving dual-event `cloudUPDRS`/`mPower` paths bit-for-bit, bumping baseline lineage from `v1.5.0+adr0003` to `v1.5.0+adr0004`.
