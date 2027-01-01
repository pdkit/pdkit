# Governed Baseline Diff Report (Before vs. After)

- **Old baseline:** `tests/parity/golden/v1.5.0`
- **New baseline:** `tests/parity/golden/v1.5.0+adr0001`
- **Changed keys:** 4 / 581

| Checkpoint Key | Status | N | Mean Bias | 95% LoA | Max Abs Err | ICC(A,1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `reaction__hopkinspd_2014_react__stage4_features` | `changed` | 3 | 2.000e-01 | [4.000e-03, 3.960e-01] | 3.000e-01 | 0.5000 |
| `reaction__hopkinspd_2018_react__stage4_features` | `shape_changed` | - | - | - | - | - |
| `reaction__opdc_react__stage4_features` | `shape_changed` | - | - | - | - | - |
| `reaction__synthetic_reaction_clean__stage4_features` | `changed` | 3 | 2.000e-01 | [4.000e-03, 3.960e-01] | 3.000e-01 | 0.5000 |

## Anonymized Real-Corpus Before vs. After Summary (Track B — Zero PII)

| Cohort | Metric | N (valid before/after) | Mean Bias (after - before) | 95% LoA | Before Range | After Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `OPDC` | `press_t` | 10 / 10 | +0.378 s | [-0.132, 0.889] s | [-0.640, 0.661] s | [0.439, 0.866] s |
| `OPDC` | `raise_t` | 10 / 10 | +0.279 s | [-0.174, 0.732] s | [0.090, 0.381] s | [0.361, 0.868] s |
| `OPDC` | `total_t` | 10 / 10 | +0.657 s | [-0.142, 1.457] s | [-0.384, 0.800] s | [0.832, 1.729] s |
| `HopkinsPD` | `press_t` | 1 / 2 | +0.181 s | N/A (N<2) | [0.201, 0.201] s | [0.381, 0.393] s |
| `HopkinsPD` | `raise_t` | 1 / 2 | +0.152 s | N/A (N<2) | [0.179, 0.179] s | [0.331, 0.391] s |
| `HopkinsPD` | `total_t` | 1 / 2 | +0.332 s | N/A (N<2) | [0.379, 0.379] s | [0.712, 0.785] s |
