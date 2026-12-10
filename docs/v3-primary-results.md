# SpectraLab V3 six-model comparison

All models were retrained from initialization on three common datasets. The CPU and CUDA results report the same frozen design and single training seed, with 14 epochs in each trial. The earlier V2 and V3 model checkpoints served as exploratory references. See the [primary protocol](V3_PRIMARY_GPU_PROTOCOL.md).

## Measured T4 results

Kaggle allocated two Tesla T4 devices of 15 GiB each. The notebook exposed one T4 to PyTorch 2.7.1+cu126 and CUDA 12.6. The FP16 forward, backward, optimizer update, checkpoint reload and 11 targeted tests passed. All 27 training trials finished 14 epochs. Summed epoch time was 87.4 seconds, peak measured training allocation was 86.7 MiB and the AMP scaler skipped no updates. Setup, dataset generation and artifact saving are excluded from training time.

| Model | Parameters | Known macro F1 | Observed FPR | Unknown AUROC | Unknown recall | 64QAM recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 1D CNN | 2,931 | 38.30% | 7.81% | 0.5282 | 9.64% | 3.82% |
| Parameter-matched CNN | 10,851 | 54.32% | 9.14% | 0.5276 | 11.46% | 5.90% |
| Residual CNN | 10,851 | 56.05% | 9.78% | 0.5503 | 12.76% | 6.25% |
| Existing SpectraNet | 101,765 | 56.46% | 11.98% | 0.5961 | 22.40% | 13.37% |
| Hybrid RF network | 107,525 | 55.04% | 7.99% | 0.6002 | 13.80% | 7.64% |
| Proposed SpectraNet-V3 | 132,357 | 56.01% | 9.43% | 0.6101 | 18.66% | 12.33% |
| Residual + contrastive | 10,851 | 55.51% | 9.38% | 0.5433 | 12.33% | 5.90% |
| Hybrid + contrastive | 107,525 | 60.30% | 8.16% | 0.6253 | 18.92% | 7.99% |
| SpectraNet-V3 + contrastive | 132,357 | 58.99% | 8.97% | 0.5920 | 14.67% | 8.51% |

Hybrid plus contrastive leads on known macro F1 and AUROC. Existing SpectraNet leads on 64QAM and combined unknown recall, with an observed FPR of 11.98%. Proposed V3 rejects 12.33% of 64QAM at 9.43% observed FPR. Its paired 64QAM recall change versus hybrid is +1.0, +2.1 and +10.9 points on A, B and C, respectively. The corresponding 95% source-bootstrap intervals are −6.2 to +8.3, −3.1 to +7.3 and +4.2 to +18.2 points. No model meets the open-set promotion targets.

The CPU and T4 runs both use 27 trials. The CUDA archive hash is `a1d46adbd7d11bc3a8998cd54b44893bb062ecf0dfe1a402880fc7cc7310667a`. Every checkpoint and result in the archive was verified. The recorded scientific source is `3141fc261a38cae2a4b8a5e561aaa255337305ee`.

[GPU run summary and hashes](benchmarks/v3-primary-cuda/run-summary.json) · [All GPU score rows](benchmarks/v3-primary-cuda/metrics.csv) · [GPU paired intervals](benchmarks/v3-primary-cuda/paired-comparisons.json)

## External transfer of T4-trained checkpoints

The external evaluation reused all trained weights and calibration unchanged. The three training datasets share one RadioML test set in this transfer analysis.

| Model | Known accuracy | Observed FPR | Unknown AUROC | 64QAM recall |
| --- | ---: | ---: | ---: | ---: |
| Original 1D CNN | 33.68% | 35.57% | 0.5674 | 26.62% |
| Parameter-matched CNN | 53.82% | 39.00% | 0.6163 | 51.16% |
| Residual CNN | 53.74% | 37.11% | 0.5841 | 37.27% |
| Existing SpectraNet | 59.49% | 35.15% | 0.6398 | 40.39% |
| Hybrid RF network | 57.99% | 21.49% | 0.6585 | 37.38% |
| Proposed SpectraNet-V3 | 53.20% | 28.67% | 0.7320 | 54.17% |
| Residual + contrastive | 54.40% | 36.92% | 0.5842 | 39.00% |
| Hybrid + contrastive | 63.35% | 40.20% | 0.6653 | 57.29% |
| SpectraNet-V3 + contrastive | 60.38% | 49.34% | 0.6235 | 70.72% |

Proposed V3 led external AUROC. The hybrid network had the lowest false-positive rate, and it still flagged 21.49% of known RadioML windows. The highest external 64QAM recall came with a 49.34% FPR. External capture-level independence and a transfer threshold suitable for the new domain remain unverified. [CUDA-fitted transfer aggregates](benchmarks/v3-primary-cuda/radioml-frozen-transfer.json)

## CPU replay

Macro F1, false-positive rate, unknown recall and 64QAM recall are percentages. AUROC uses a 0–1 scale. Each row is the arithmetic mean across three independently generated datasets. The parameter counts include inactive auxiliary SpectraNet heads.

| Model | Parameters | Known macro F1 | Observed FPR | Unknown AUROC | Unknown recall | 64QAM recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original 1D CNN | 2,931 | 38.25 | 7.93 | 0.5283 | 9.64 | 3.82 |
| Parameter-matched CNN | 10,851 | 54.74 | 10.07 | 0.5288 | 12.41 | 5.73 |
| Residual CNN | 10,851 | 55.76 | 8.62 | 0.5520 | 13.11 | 6.77 |
| Existing SpectraNet | 101,765 | 56.36 | 11.81 | 0.5889 | 21.44 | 13.19 |
| Hybrid RF network | 107,525 | 55.24 | 9.03 | 0.5977 | 14.58 | 8.51 |
| Proposed SpectraNet-V3 | 132,357 | 56.53 | 10.53 | 0.6047 | 18.84 | 10.76 |
| Residual + contrastive | 10,851 | 55.66 | 9.38 | 0.5462 | 12.15 | 5.90 |
| Hybrid + contrastive | 107,525 | 60.29 | 7.64 | 0.6218 | 19.44 | 6.60 |
| SpectraNet-V3 + contrastive | 132,357 | 56.96 | 9.32 | 0.5921 | 15.97 | 9.90 |

The skip connections improved the mean known macro F1 by 1.02 points and reduced observed FPR by 1.45 points relative to the same-weight, same-size control. The proposed V3 improved unknown AUROC by 0.007 versus the hybrid network, with an increase in false positives. Hybrid plus contrastive had the highest mean unknown AUROC and known macro F1 on CPU. Its 64QAM recall fell relative to the hybrid base, and the existing SpectraNet had the highest 64QAM recall.

[CPU per-trial results and score methods](benchmarks/v3-primary-cpu/metrics.csv) · [CPU paired source-group intervals](benchmarks/v3-primary-cpu/paired-comparisons.json)

## External transfer of CPU-trained checkpoints

Use the same RadioML archive test subset for all six. Load weights, centroids, covariance and cutoffs unchanged from the synthetic fit. The three training datasets transfer to one common external test set. These means describe repeated transfer to that test set. RadioML is externally generated simulation with surrogate grouping.

| Model | Known accuracy | Observed FPR | Unknown AUROC | 64QAM recall |
| --- | ---: | ---: | ---: | ---: |
| Original 1D CNN | 33.72% | 35.46% | 0.5674 | 26.74% |
| Parameter-matched CNN | 55.13% | 39.51% | 0.6198 | 51.27% |
| Residual CNN | 54.67% | 37.65% | 0.5850 | 36.57% |
| Existing SpectraNet | 60.22% | 33.26% | 0.6274 | 39.93% |
| Hybrid RF network | 58.80% | 21.76% | 0.6610 | 36.46% |
| Proposed SpectraNet-V3 | 60.73% | 18.98% | 0.6977 | 33.80% |

The external test shows threshold drift. Even the lowest mean observed FPR, 18.98% for proposed V3, exceeded the calibration target of 10%. [Transfer evidence](benchmarks/v3-primary-cpu/radioml-frozen-transfer.json)
