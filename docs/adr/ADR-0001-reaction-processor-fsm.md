# ADR-0001: Fix Latent State-Machine & Denominator Defects in `ReactionProcessor.reaction_times()`

- **Date:** 2027-01-01
- **Status:** Accepted
- **Affected Baseline:** `v1.5.0` -> `v1.5.0+adr0001`
- **Affected Components:** `pdkit.reaction_processor.ReactionProcessor.reaction_times`, `ReactionProcessor.extract_features`, checkpoints `reaction::*`
- **Related PR / Issue:** Governed `v1.5.0` backlog item #1

## 1. Observed Non-Parity

Auditing untouched `v1.5.0` `ReactionProcessor.reaction_times()` against the 12 real `OPDC` and 2 real `HopkinsPD` reaction traces in `data/` surfaced physically impossible outputs and crashes:
- **Negative reaction times on real `OPDC` data:** two recordings returned `mean_press_button_time = -2.27 s` (`total = -2.06 s`) and `-0.64 s` (`total = -0.38 s`).
- **Bit-identical press and release times:** clean `OPDC` recordings returned `mean_press_button_time == mean_release_button_time` to 16 decimal places (`0.25191666666666657 s` and `0.3614999999999999 s`).
- **Uncaught crash on real `HopkinsPD` data:** `HopkinsPD` session 2 (`pdspa054`) raised `UnboundLocalError`, causing `extract_features()` to return `None`.

## 2. Root-Cause Investigation (Hypothesis A vs. Hypothesis B)

- **Hypothesis A (Modernisation / Dependency Regression):** Ruled out. Identical outputs occur on untouched git tag `1.5.0` (`072ad983`); zero NumPy/Pandas/SciPy upgrade changes affect this pure-Python loop.
- **Hypothesis B (Latent `v1.5.0` Defects — Confirmed):** Inspection of `git show 1.5.0:pdkit/reaction_processor.py` revealed six compounding defects:
  1. **Line 92 copy-paste bug:** Release (`'up'`) appended `end_time_to_press - start_time_to_press` while `start_time_to_raise` / `end_time_to_raise` were never used.
  2. **Missed trials corrupt polarity:** On button appearance, `end_time_to_press` was reset to `0`; a missed trial followed by `bVis=False, bPres=False` appended `0 - start_time_to_press < 0` and shifted `i % 2` parity so `'up'` values landed in `press_t`.
  3. **Factor-of-2 denominator dilution (lines 114–116):** Both `press_t` and `raise_t` were divided by `len(tmp) = n_press + n_raise = 2 * N_trials`, halving reported reaction times.
  4. **Uninitialized variables (`UnboundLocalError`):** Recordings starting with `bVis=0, bPres=NaN` (e.g., `HopkinsPD` 2018 schema) entered line 90 before `start_time_to_press` / `end_time_to_press` existed.
  5. **Masking & unchecked state flags:** `elif visibleb and pressed and row['bPres']==True` (line 75) preceded `elif visibleb and row['bVis']==False` (line 79), masking stimulus-off transitions while held; `raised = True` (line 95) was never checked, allowing duplicate `'up'` events on idle rows.
  6. **Empty-input crash & deprecated logging:** `len(tmp) == 0` triggered `ZeroDivisionError`; lines 104/108 used deprecated `logging.warn`.

## 3. Analytical / Ground-Truth Verification

Verified permanently in `tests/test_reaction_processing.py` (`test_reaction_processor_matches_analytical_ground_truth`):
- On `tests/parity/fixtures/synthetic_reaction_clean.csv` (4 exact synthetic trials with press latency `0.40 s` and release latency `0.30 s`):
  - **Untouched `v1.5.0`:** returned `press = 0.20 s`, `raise = 0.20 s`, `total = 0.40 s` (wrong by 2× on press, wrong on release, wrong on total).
  - **Fixed (`ADR-0001`):** returns exact `press = 0.400000000 s`, `raise = 0.300000000 s`, `total = 0.700000000 s`.
- Additional unit tests prove missed trials never yield negative times, leading idle rows never raise `UnboundLocalError`, stimulus-off while finger held is captured cleanly, and empty inputs return `(nan, nan, nan)`.

## 4. Per-Cohort Impact & Clinical Safety Assessment

Full anonymized before/after Bland–Altman diff report archived in [`docs/adr/diffs/ADR-0001-bland-altman.md`](diffs/ADR-0001-bland-altman.md):
- **`cloudUPDRS`:** Unaffected (no reaction modality).
- **`OPDC` ($N=10$ sessions, 12 recordings):** Eliminates both negative-time recordings (`-2.27 s -> +0.481 s`, `-0.64 s -> +0.439 s`) and corrects the 2× press dilution and copied release times across all 12 recordings (all now fall in physiological `[0.36 s, 0.87 s]`).
- **`HopkinsPD` ($N=2$ sessions):** Eliminates `UnboundLocalError` on `hopkinspd_s02` (`None -> press=0.393 s, raise=0.391 s`) and fixes 2× dilution on `hopkinspd_s01` (`0.201 s -> 0.381 s`).
- **Clinical safety:** Strictly improves clinical validity; no MDS-UPDRS Part III regression (`TestResultSet` / `UPDRS` do not consume reaction times).

## 5. Decision & Baseline Update

Approve replacing the defective `v1.5.0` state machine with the explicit four-state transition machine and bumping only the `reaction` golden baseline keys from `v1.5.0` to `v1.5.0+adr0001`, preserving all unaffected keys bit-for-bit at `v1.5.0`.
