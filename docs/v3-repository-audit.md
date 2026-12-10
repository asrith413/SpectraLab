# V3 repository audit

| Item | Verification |
| --- | --- |
| Merged V2 reference | Main at `b268dc020c2521cb517e8a0e960ddcf86ce9584f` |
| V2 baseline replay | 26 Python tests passed. The CPU smoke evaluation JSON matched the prior local baseline byte for byte. |
| V2 front end and build | Typecheck and production build passed. The merged GitHub Actions run `48583334116` also passed Chromium tests. |
| V3 recovery and model coverage | Nine additional cases cover epoch-boundary resume, mismatched recovery identity, inactive objectives, deterministic channels, and forward and backward passes at lengths 128, 256, 512 and 1,024. |
| Full V3 local Python suite | 37 passed, including matched weights and temporal-statistic gradient coverage. |
| Training hardware | Python 3.12 and PyTorch 2.7.1+cpu. The local runtime used CPU. Kaggle ran the primary matrix on one Tesla T4 with CUDA 12.6 and mixed precision. |
| Product integration | The offline trainer has V3 evaluation capabilities. The web workspace still presents the existing pilot and V2 results. |
| Live deployment | GitHub source and Actions verified. The connected Render workspace had no services and Docker was absent locally. Full live backend, worker and Docker Compose acceptance remain pending. |

V3 trial manifests retain the actual local Git revision. The first published V3 source commit `41c41d705052f7abe6815d1a4145cd23c89c6cab` has the same Git tree as local trial revision `5733cc5a84f61a307f43ab6e884ac6be65cc7dd6`. The next published milestone `7be7fdad0e0a0604c425fdcac9af8c6cde772c7c` has the same tree as local revision `393c2c0`, which carries the RadioML preparation and first replication protocol. Subsequent manifests include their frozen scientific file hashes, plan checksum and test data checksum.
