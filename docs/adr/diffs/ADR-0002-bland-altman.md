# Governed Baseline Diff Report (Before vs. After)

- **Old baseline:** `tests/parity/golden/v1.5.0+adr0001`
- **New baseline:** `tests/parity/golden/v1.5.0+adr0002`
- **Changed keys:** 0 / 581

| Checkpoint Key | Status | N | Mean Bias | 95% LoA | Max Abs Err | ICC(A,1) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |

## Anonymized Real-Corpus Before vs. After Summary (Track B — Zero PII)

| Cohort | Valid heel_strikes (before -> after) | Previously-Valid Sessions Exact Match | Newly Recovered Strike Counts |
| :--- | :---: | :---: | :--- |
| `cloudUPDRS` | 7 -> 8 | 7/7 (0.0000 bias) | cloudupdrs_s11: 22 strikes |
| `OPDC` | 9 -> 10 | 9/9 (0.0000 bias) | opdc_s06: 21 strikes |
| `HopkinsPD` | 1 -> 1 | 1/1 (0.0000 bias) | none (already 100% valid) |
