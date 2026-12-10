# SpectraLab V7 progress

| Field | Status |
| --- | --- |
| Branch | `spectralab-v7-research` |
| Last verified commit | `7871f15bfb57d682eb40745531c48e1d7cd21a7d` from open draft PR #5, with V7 implementation at `6e60271` |
| Completed | Matched the V6 published tree to the prior local tree and verified all 77 evidence payload digests. Registered the V7 groups, methods and gates in `1d19697`. Replayed two V6 confirmation prediction sets and traced matched development source seed 202612233. The audit selected the amplitude ablation. Completed two selection seeds and froze the first-seed balanced full-feature fit with its nominal global cutoff rule. It is a diagnostic winner and failed selection gates. |
| Next commands | `python -m scripts.evaluate_v7_robustness screen configs/v7-robustness.json artifacts/v3-primary-cuda artifacts/v6 artifacts/v7` and the locked RadioML run via `scripts.evaluate_v7_external` |
| Artifacts | `artifacts/v6/`, `../SpectraLab_V6_Evidence.zip`, `artifacts/v7/` |
| Blockers | Recording-independent OTA evaluation requires a capture/session map or authorized facility access. CPU and RadioML archive are present. |

All checkpoints remain experimental. The application default is preserved.
