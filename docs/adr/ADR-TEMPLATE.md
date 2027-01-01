# ADR-NNNN: <Short Title of Intentional Baseline Divergence>

- **Date:** YYYY-MM-DD
- **Status:** Proposed | Accepted | Superseded
- **Affected Baseline:** `v1.5.0` -> `v1.5.0+adrNNNN`
- **Affected Components:** `<module.Class.method>`, checkpoints `<stage_X>`
- **Related PR / Issue:** `#NNN`

## 1. Observed Non-Parity

Exact failing checkpoint(s), affected cohort(s), max absolute/relative error, and excerpt from `parity_report.md`.

## 2. Root-Cause Investigation (Hypothesis A vs. Hypothesis B)

- **Hypothesis A (Modernisation / Dependency Regression):** Findings from auditing recent diffs, NumPy/Pandas/SciPy upgrades, and OS/BLAS backends.
- **Hypothesis B (Latent `v1.5.0` Defect):** Exact `v1.5.0` file/line (`git show 1.5.0:<path>`) and mechanism of the defect.

## 3. Analytical / Ground-Truth Verification

Closed-form synthetic signal test or primary peer-reviewed algorithmic specification proving the new behaviour is mathematically correct (link to permanent unit test added in `tests/`).

## 4. Per-Cohort Impact & Clinical Safety Assessment

Link to anonymized before/after diff report (`docs/adr/diffs/ADR-NNNN-bland-altman.md`) summarizing per-cohort `N`, Bland–Altman mean bias & 95% LoA, `ICC(A,1)` (where `N >= 15`), and MDS-UPDRS score / discrete ordinal bucket impact.

## 5. Decision & Baseline Update

Explicit approval to bump only the affected golden keys to `v1.5.0+adrNNNN` while preserving all unaffected keys at `v1.5.0`.
