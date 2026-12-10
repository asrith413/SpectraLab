# SpectraLab V2 progress

| Task | Priority | Status | Evidence |
| --- | --- | --- | --- |
| V2-01 Baseline audit | P0 | Verified locally | CPU smoke, 15 Python tests, type check and build at `6a10317`. Baseline GitHub CI passed the browser suite. |
| V2-02 Model and scoring integration | P0 | In progress | Opt-in bottleneck, residual CNN, MLP and three open-set scoring methods. |
| V2-03 Fresh open-set study | P0 | In progress | Fixed CPU protocol in `configs/confirmation-osr-v2.json`. |
| V2-04 Extended evaluation and training | P1 | Not started | Ablations, external benchmark, contrastive learning, and GPU validation. |
| V2-05 Explanations and educational workflows | P2 | Not started | Model explanation, Model Comparison Lab and Neural Network Explorer. |
| V2-06 Hosted acceptance | P2 | Blocked | Live compute, identity and durable artifact access required. |
