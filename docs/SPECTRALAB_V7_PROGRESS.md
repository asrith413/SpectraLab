# SpectraLab V7 progress

| Field | Status |
| --- | --- |
| Branch | `spectralab-v7-research` |
| Last verified commit | `7871f15bfb57d682eb40745531c48e1d7cd21a7d` from open draft PR #5 |
| Completed | Matched the V6 published tree to the prior local tree and verified all 77 evidence payload digests. Registered the V7 groups, methods and gates. |
| Next command | `python -m scripts.evaluate_v7_robustness audit configs/v7-robustness.json artifacts/v3-primary-cuda artifacts/v7` after implementing the audit |
| Artifacts | `artifacts/v6/`, `../SpectraLab_V6_Evidence.zip`, `artifacts/v7/` |
| Blockers | Recording-independent OTA evaluation requires a capture/session map or authorized facility access. CPU and RadioML archive are present. |

All checkpoints remain experimental. The application default is preserved.
