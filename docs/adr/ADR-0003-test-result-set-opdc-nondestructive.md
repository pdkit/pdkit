# ADR-0003: Non-Destructive In-Memory Deduplication & Belt-Placement Support in `TestResultSetOPDC`

- **Date:** 2027-01-02
- **Status:** Accepted
- **Affected Baseline:** `v1.5.0+adr0002` -> `v1.5.0+adr0003`
- **Affected Components:** `pdkit.test_result_set_opdc.TestResultSetOPDC`
- **Related PR / Issue:** Governed `v1.5.0` backlog item #3

## 1. Observed Non-Parity / Data-Safety Hazard

Auditing `TestResultSetOPDC` against the 10 real `OPDC` sessions in `data/OPDC/` revealed two severe defects:
1. **Destructive in-place deletion (`os.remove()`):** `TestResultSetOPDC.__init__` deleted every `.wav` file and every earlier retry duplicate directly from the caller's clinical data directory on disk.
2. **Omitted belt-placement prefixes & path bug:** `prefices` hardcoded only `*_pocket_*` prefixes (omitting `gait_belt_*` and `balance_belt_*`, which appear in 1/10 real `OPDC` sessions), had a missing trailing underscore on `rest-tremor-left_accel`, used deprecated `logging.warn`, and broke on absolute paths (`pwd + folder_relative_path`).

## 2. Root-Cause Investigation (Hypothesis A vs. Hypothesis B)

- **Hypothesis A (Modernisation Regression):** Ruled out; identical code existed in `git show 1.5.0:pdkit/test_result_set_opdc.py` (lines 55–123).
- **Hypothesis B (Latent `v1.5.0` Defects — Confirmed):** Confirmed directly in `v1.5.0` source.

## 3. Analytical / Ground-Truth Verification

Verified permanently in `tests/test_result_set_opdc.py`:
- `test_deduplicate_session_files_retains_latest_and_supports_belt`: verifies deterministic in-memory retention of the latest recording across `gait_belt_*`, `balance_belt_*`, `reaction_react_*`, and `voice_audio_*` while ignoring `.wav`.
- `test_test_result_set_opdc_never_mutates_input_directory`: hashes the input tree via SHA-256 (`compute_tree_manifest`) before and after `TestResultSetOPDC(path).process()`, proving zero bytes deleted or modified on disk while extracting deduplicated belt-gait and reaction features.

## 4. Per-Cohort Impact & Clinical Safety Assessment

Archived diff report in [`docs/adr/diffs/ADR-0003-bland-altman.md`](diffs/ADR-0003-bland-altman.md):
- **Track A public golden:** **0 / 581 keys changed** (100% bit-for-bit identical).
- **Track B real corpus (`OPDC`):** Retains the exact same most-recent retry files in memory without destroying source recordings, and now properly deduplicates belt-placement files (`opdc_belt_placement`).
- **Clinical safety:** Eliminates irreversible loss of raw clinical participant data during batch feature extraction.

## 5. Decision & Baseline Update

Approve replacing in-place `os.remove()` with `TestResultSetOPDC.deduplicate_session_files()`, adding `*_belt_*` prefixes, fixing absolute path resolution, and bumping manifest lineage from `v1.5.0+adr0002` to `v1.5.0+adr0003`.
