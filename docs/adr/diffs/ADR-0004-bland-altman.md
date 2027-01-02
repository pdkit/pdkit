# Governed Baseline Diff Report (Before vs. After)

- **Old baseline:** `tests/parity/golden/v1.5.0+adr0003`
- **New baseline:** `tests/parity/golden/v1.5.0+adr0004`
- **Changed keys:** 0 / 581

| Checkpoint Key | Status | N | Mean Bias | 95% LoA | Max Abs Err | ICC(A,1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |

## Anonymized Real-Corpus Before vs. After Summary (Track B — Zero PII)

| Cohort | Valid extract_features() (before -> after) | RuntimeWarnings |
| :--- | :---: | :---: |
| `cloudUPDRS` | 12/12 -> 12/12 (0.0000 bias) | 0 |
| `OPDC` | 0/20 -> 20/20 | 0 |
| `HopkinsPD` | 0/2 -> 2/2 | 0 |
