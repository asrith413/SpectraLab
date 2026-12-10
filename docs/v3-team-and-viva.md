# V3 teammate and ANN/DL viva guide

## Reproduce the result

1. Clone the [V3 branch](https://github.com/asrith413/SpectraLab/tree/spectralab-v3-research), install Python 3.12 and run `uv sync --frozen`.
2. Run `uv run --frozen pytest -q`. Use the experiment commands in [the README](../README.md) for the CPU matrices and RadioML.
3. Start with the measured table in [the report](v3-research-report.md). Inspect one trial's `manifest.json`, `history.json`, `calibration.json` and `metrics.json` to connect provenance, training, threshold and result.
4. For GPU, open the [Kaggle notebook](../notebooks/SpectraLab_V3_Kaggle.ipynb) or [Colab notebook](../notebooks/SpectraLab_V3_Colab.ipynb). Select GPU and retain output after execution. Save the actual runtime JSON and epoch history alongside the checkpoint.
5. Present the external benchmark separately from the internal simulator, and disclose the corpus's surrogate partition groups.

## Divide the demonstration

| Teammate | Explains | Shows |
| --- | --- | --- |
| Data and reproducibility | Why SNR variants share the same source group, why development is known-only, and what RadioML group IDs represent | Protocol, dataset manifest and test checksum |
| ANN/DL | A residual 1-D CNN for raw I/Q, hybrid amplitude/phase/spectral descriptors, contrastive representation learning and optional temporal decoder | Model code, validation history, confusion matrix and attribution |
| Evaluation and software | Why calibration FPR and observed FPR differ, what a paired confidence interval measures, and which features run on the website | 64QAM results, FPR comparison and GitHub checks |

## Viva questions

**Why not split windows at random?** Noise variants from the same waveform contain related structure. Grouping by source reduces leakage across training and evaluation.

**What is the difference between AUROC and recall at the calibrated threshold?** AUROC measures ordering over all thresholds. Recall uses one threshold selected below the test stage. A model can gain AUROC and still miss most 64QAM at its operating point.

**Why is 64QAM hard here?** Both 16QAM and 64QAM use quadrature amplitude modulation. Pulse shaping, short windows, noise and a shifted channel can blur the constellation structure that distinguishes them.

**What can integrated gradients support?** It measures how local input samples contribute to a selected model logit relative to a silence baseline. Baseline choice and feature interactions matter. It cannot identify a physical cause of a model error on its own.

**Why can hybrid recall rise alongside known FPR?** A threshold calibrated on one known distribution can flag more of both classes after channel shift. Point estimates across different observed false-positive rates do not establish an operating-point win.

**Does RadioML show live RF performance?** RadioML supplies an independently generated synthetic corpus with archival limitations. Captured RF evaluation requires verified receiver, acquisition and recording metadata.
