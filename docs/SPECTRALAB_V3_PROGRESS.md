# SpectraLab V3 progress

| Priority | Work | Status | Evidence and limits |
| --- | --- | --- | --- |
| P0 | V2 baseline and repository audit | Locally verified | 26 Python tests, front-end build and typecheck, and byte-identical smoke evaluation at the merged V2 reference. See [audit](v3-repository-audit.md). |
| P0 | Scientific freeze, loss gating, telemetry and interrupted training recovery | Locally verified | First published V3 source commit `41c41d705052f7abe6815d1a4145cd23c89c6cab`. Full local suite 37 passed after the six-model extensions. |
| P0 | Hybrid, contrastive, 64QAM and training volume ablations | Experimentally verified | Ten initial matched trials at that source revision. See [results](v3-research-report.md) and [scores](benchmarks/v3/metrics.csv). 64QAM did not meet the target. |
| P0 | Six primary architectures and metric-learning trials on CUDA | Experimentally verified | One active Tesla T4, CUDA 12.6, FP16 mixed precision, 27 hash-verified training trials. Exact code revision `3141fc2`. The same 27-trial comparison also ran on CPU. See [primary results](v3-primary-results.md). |
| P0 | Separate longer epoch-budget sweep | Pending | The six-model task took priority. The prepared 20/40/60/100-epoch plan and notebook remain available. |
| P0 | External benchmark and frozen transfer | Experimentally verified | Plan published in `7be7fdad0e0a0604c425fdcac9af8c6cde772c7c`. SHA-256 verified locally by prep script revision `b6e9a6e`. Two RadioML training trials and two transfers. Capture IDs unavailable. |
| P1 | Fresh independent test replication | Experimentally verified | Three datasets, five seeds for raw versus hybrid, documented late expansion with local plan revision `e0cbaac`, 30 raw/hybrid training trials across the crossed design. Six primary architectures were subsequently retrained on three fresh datasets on T4 at one shared training seed. Five-seed replication of all six remains pending. |
| P1 | Channel and temporal reconstruction ablations | Experimentally verified | Development channel diversity on A and reconstruction head on C. Both decoders reduced output SNR in the measured trial. |
| P1 | Multi-window, optimizer search, alternate open-set calibrations and web model registry integration | Pending | Current tests cover variable-length single windows. Deployment promotion awaits an acceptable operating point. |
| P2 | XAI and research handoff | Locally verified | Verified hybrid checkpoint reload, class-logit integrated gradients example, teammate and viva guide, draft paper and portable zip. Anomaly-score attribution and full XAI validation pending. |
| P2 | Product acceptance and deployment | Pending | GitHub Actions and the local suite passed. The connected Render workspace had no services, and Docker was absent locally. Hosted API, identity, storage, worker and Compose acceptance remain pending. |
| P3 | Transformer, complex-valued models, SDR capture and edge quantization | Pending | Outside the completed study. |

Each synthetic trial records the exact local frozen revision and source digests. The [repository audit](v3-repository-audit.md) maps published source trees to their initial local revisions. The [V3 branch history](https://github.com/asrith413/SpectraLab/commits/spectralab-v3-research/) records subsequent publication.
