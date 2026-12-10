# SpectraLab V3 primary GPU comparison

Retrain six models under one fourteen-epoch, batch-size-128 AdamW and cosine-schedule protocol. Use the same training seed, minibatch order, window normalization, development and test partitions, nominal 10% known FPR and validation-based checkpoint selection. Classification is the common training objective. The three metric-learning variants add the same supervised contrastive objective and phase rotation. That makes their computational budget higher per update even though the epoch count is fixed.

| Model | Definition |
| --- | --- |
| Original 1D CNN | The original two-convolution `Predictor` with its native classifier and 32-dimensional pooled features used for open-set scoring. |
| Parameter-matched CNN | The historical residual CNN topology with each skip addition removed. It has the same initialized parameters and layer weights as the residual model at a common seed. |
| Residual CNN | The existing `ResidualPredictor` with its two residual blocks and native 32-dimensional pooled features. |
| Existing SpectraNet | The V2 multiscale residual and attention encoder with 64-dimensional global pooling. |
| Hybrid RF network | Existing SpectraNet with training-standardized amplitude, phase, cumulant and spectral features fused into its embedding. |
| Proposed SpectraNet-V3 | The hybrid network with an additional gated representation of ordered first-half and second-half temporal statistics. |
| Metric-learning extensions | Add supervised contrastive loss separately to the residual CNN, hybrid RF comparison, and proposed V3. The V2 residual CNN and V3 exploratory hybrid supplied the reasons for these controls. |

Three fresh RF simulation seeds produce independent datasets with AWGN, Rayleigh and Rician fixtures. Each dataset uses 96 independent training sources per known class, plus separate validation, calibration and test groups. Include both unknown classes (64QAM and 4PAM) in each final test. All primary comparisons share test content within each dataset. The single shared initialization seed across datasets makes this a replication across simulator seeds. Evidence about variability across training seeds comes from the separate exploratory raw versus hybrid study.

Report Mahalanobis as the primary open-set method and all secondary score methods. Report known macro F1, observed FPR, AUROC, open-set recall, 64QAM recall and OSCR. Compare residual skips against the parameter-matched baseline, hybrid against SpectraNet, and proposed V3 against hybrid. Each contrastive variant has its own no-contrastive control. Require useful recall gains with comparable observed FPR and retained known performance before model promotion. Fresh over-the-air validation remains a separate requirement.

The [primary plan](../configs/v3-primary-matrix.json) fixes these comparisons before execution. Run `uv run --frozen python -m scripts.run_v3_research configs/v3-primary-matrix.json artifacts/v3-primary --device cpu` to verify the same protocol on a CPU-only machine. Use the pinned Kaggle notebook on CUDA. Keep output roots separate by device.
