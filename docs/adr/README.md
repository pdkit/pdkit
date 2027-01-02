# Architecture Decision Records (ADRs) & Baseline Governance

This directory governs every intentional algorithmic divergence from the **`v1.5.0`** (`072ad983`) reference baseline.

## Core Policy: Root-Cause Neutrality (No Blind Bug-for-Bug Replication)

`v1.5.0` is PDkit's primary reference baseline, **not** an infallible mathematical oracle:
- Numerical parity tests (`-m parity_pr`, `-m parity_full`, `-m parity_statistical`) **fail by default** on any discrepancy so zero unintended drift goes unnoticed.
- Whenever non-parity occurs, investigate **both hypotheses** neutrally before changing code or baselines:
  1. **Hypothesis A (Modernisation / Dependency Regression):** NumPy 2.x NEP 50 dtype narrowing, Pandas 3.x `datetime64[us]` resolution shift (1,000× sampling-rate bugs), Copy-on-Write read-only views, SciPy defaults, or BLAS/Accelerate/MSVC platform variance.
  2. **Hypothesis B (Latent `v1.5.0` Defect):** Wrong variable subtraction, off-by-one/negative slice indexing, uninitialised state, `NaN` swallowing, filter edge artefacts, or unstable sort tie-breaking.

## 6-Step Non-Parity Triage Checklist

1. **Isolate the earliest failing checkpoint** from `parity_report.md` (`stage_1_ingestion` → `stage_2_preprocessing` → `stage_3_dsp` → `stage_4_features` → `stage_5_scoring`).
2. **Audit Hypothesis A** against recent PR changes, dependency upgrades, and OS/BLAS backends.
3. **Audit Hypothesis B** against untouched `v1.5.0` (`git show 1.5.0:<path>`).
4. **Adjudicate with independent ground truth:** Construct a deterministic analytical/synthetic test signal with a closed-form mathematical answer (or cite the primary peer-reviewed specification) and run **both** `v1.5.0` and the modernised implementation against it.
5. **Act cleanly:**
   - If Hypothesis A holds → fix the regression in `pdkit/`; **do not modify the golden baseline**.
   - If Hypothesis B is proven → keep the mathematically correct fix, add a permanent analytical ground-truth unit test in `tests/`, write `docs/adr/ADR-NNNN-<slug>.md` (from [ADR-TEMPLATE.md](ADR-TEMPLATE.md)), archive an anonymized before/after per-cohort Bland–Altman diff report in `docs/adr/diffs/`, and bump the affected baseline keys cleanly (`v1.5.0` → `v1.5.0+adrNNNN`).
6. **Verify Tier 1 + Tier 2 green** on the newly governed baseline.

## CLI Workflow for Governed Baseline Bumps

```bash
# 1. Regenerate only the affected golden section(s) with an explicit ADR reference
python -m tests.parity.generate_golden \
  --track public \
  --baseline-version v1.5.0+adr0001 \
  --bump-adr docs/adr/ADR-0001-<slug>.md \
  --only <section>

# 2. Generate the anonymized before/after Bland-Altman diff report
python -m tests.parity.reporting diff \
  --old-golden tests/parity/golden/v1.5.0 \
  --new-golden tests/parity/golden/v1.5.0+adr0001 \
  --out docs/adr/diffs/ADR-0001-bland-altman.md

# 3. Verify all Tier 1 & Tier 2 suites pass
pytest -m "unit or parity_pr or parity_statistical"
```

## Active `v1.5.0` Triage Backlog (Discovered During Real-Corpus Audit)

The parity harness currently preserves exact untouched `v1.5.0` behaviour for the latent defects below until each is addressed in a dedicated, ADR-governed fix PR:

| Candidate | Location in `v1.5.0` | Observed Real-Corpus Behaviour (`data/`) | Planned Fix |
| :--- | :--- | :--- | :--- |
| **`ReactionProcessor.reaction_times()`** | `pdkit/reaction_processor.py:64-116` | Line 92 appends `end_time_to_press - start_time_to_press` for `'up'` (release) events; missed trials produce negative reaction times (`-2.27 s`, `-0.64 s` on `OPDC`); denominator divides by `2 * N_trials`; `UnboundLocalError` when recording starts with `bVis=0, bPres=NaN` (`HopkinsPD/pdspa054`); `ZeroDivisionError` on empty trials. | **Resolved** ([ADR-0001](ADR-0001-reaction-processor-fsm.md), [diff](diffs/ADR-0001-bland-altman.md)) |
| **`GaitProcessor.heel_strikes()`** | `pdkit/gait_processor.py:571` | Raises `ValueError: attempt to get argmax of an empty sequence` when a smoothed peak occurs within `decel` samples of index 0 (`ismooth - decel < 0`) on real `cloudUPDRS` and `OPDC` gait sessions. | **Resolved** ([ADR-0002](ADR-0002-gait-heel-strikes-edge-clamping.md), [diff](diffs/ADR-0002-bland-altman.md)) |
| **`TestResultSetOPDC`** | `pdkit/test_result_set_opdc.py:55-80` | Calls `os.remove()` on duplicates and `.wav` files in place inside input directory; omits `gait_belt_*` / `balance_belt_*` prefixes (present in 1/10 real `OPDC` sessions). | **Resolved** ([ADR-0003](ADR-0003-test-result-set-opdc-nondestructive.md), [diff](diffs/ADR-0003-bland-altman.md)) |
| **`FingerTappingProcessor.extract_features()` on `ft_opdc`** | `pdkit/finger_tapping_processor.py` | Fails with `IndexError` on 100% of `ft_opdc` / `HopkinsPD` recordings (single-event `action_type==1` logs with empty `action_type==0` slice). | **Resolved** ([ADR-0004](ADR-0004-finger-tapping-opdc-single-event.md), [diff](diffs/ADR-0004-bland-altman.md)) |
