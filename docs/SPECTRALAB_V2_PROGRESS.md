# SpectraLab V2 progress

| Task | Priority | Status | Files, checks and evidence | Remaining limits |
| --- | --- | --- | --- | --- |
| V2-01 Baseline audit | P0 | Verified locally | Audit and baseline docs. CPU smoke, 15 Python tests, type check and production build at `6a10317`. Baseline CI passed Playwright. | Hosted stack acceptance belongs to V2-06. |
| V2-02 Models, inference and score integration | P0 | Verified locally | `core.py`, `models.py`, `open_set.py`, worker and frontend experiment controls. Training/checkpoint parity, artifact checksums, API publication and original CPU evaluation regression tested. First GitHub milestone `32c05c2`. | Browser portable inference still uses historical models. |
| V2-03 Frozen open-set evaluation and bottleneck ablation | P0 | Verified experimentally | `confirmation-osr-v2.json`, `study.py`, research report and ablation CSV. Six frozen runs and eight exploratory architecture variants. Freeze `d198c94`. | One dataset seed per experiment. Target metrics remain unmet. |
| V2-04 SpectraNet and offline training | P1 | Verified locally | `spectranet.py`, `offline_research.py`. Multi-task CPU smoke, 128/256 shape and gradient tests, reference-free synthetic fixture, and Kaggle/Colab notebook syntax. | CUDA, hardware timings, actual external datasets, additional training controls, conditional ensembles, Deep SVDD, and broader training and channel ablations remain pending. |
| V2-05 Explanations and education | P2 | Verified locally | `explain.py`, `/research/`, measured dashboard data. Attribution completeness tested numerically and frontend build exercised. | More attribution methods and embedding views remain pending. |
| V2-06 Hosted acceptance | P2 | Blocked | Existing deployment notes in `production.md`. | Needs authorized live API/worker compute, identity, database, and durable storage. |
| V2-07 Additional RF architectures and data | P3 | Not started | No new result. | Comparative sequence models and over-the-air verification remain pending. |
