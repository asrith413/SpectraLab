# SpectraLab V7 progress

| Field | Status |
| --- | --- |
| Branch | `spectralab-v7-research`, based on V6 `7871f15bfb57d682eb40745531c48e1d7cd21a7d` from draft PR #5 |
| Last verified protocol commits | `1d19697` registered gates and splits. `5be242e` froze the diagnostic winner before both independent screens. The branch tip delivers the report. |
| Completed | Verified all 77 V6 evidence digests, replayed representative results, completed two CPU intervention families, two independent synthetic screens, the untouched RadioML screen, and local checks. The blocked confirmation freeze was verified without generating reserved evaluation examples. |
| Gate | The balanced fit failed selection, both independent stress screens, and RadioML near-family recall and AUROC. No contender proceeds to confirmation. |
| Next command | To audit the evidence, extract it and run `sha256sum -c SHA256SUMS` in the evidence directory. For reruns use the [report commands](v7-research-report.md#replay-resources-and-checks) and a fresh output directory. |
| Artifacts | `artifacts/v7/`, `SpectraLab_V7_Evidence.zip`, `configs/v7-selection-freeze.json`, and `docs/benchmarks/v7/operating-points.csv`. |
| Checks | Python 59/59, API contract, typecheck, and build passed locally. Browser workflows run in GitHub Actions on the draft branch. |
| Blockers | A recording-to-window, session and shared-source map or an authorized capture facility is required for OTA validation. V7 confirmation stays sealed because the candidate failed its gates. |

All checkpoints remain experimental. The application default is preserved.
