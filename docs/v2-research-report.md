# SpectraLab V2 first research results

## Independent synthetic score comparison

Dataset seed `202612102` and training seeds 107, 233, 389 were declared before training. BPSK, QPSK and 16QAM were known classes. 4PAM and 64QAM were held out in separate runs. Each run trained for eight epochs using 240 training, 60 validation and 144 known calibration source groups. It evaluated 768 windows from 128 test source groups. The freeze records the data provenance and the completed runs record their fitted thresholds. The known-only calibration target was 10% FPR.

| Score with global threshold | AUROC | Unknown recall | Known FPR | OSCR |
| --- | ---: | ---: | ---: | ---: |
| Undercomplete AE residual | 0.485 | 10.0% | 9.2% | 0.356 |
| Undercomplete DAE residual | 0.488 | 9.5% | 9.0% | 0.358 |
| Residual CNN softmax confidence | 0.526 | 9.0% | 8.1% | 0.403 |
| Residual CNN energy | 0.518 | 11.1% | 9.7% | 0.395 |
| Residual CNN Mahalanobis | 0.591 | 23.2% | 9.1% | 0.350 |
| Residual CNN Euclidean prototype | 0.576 | 18.2% | 11.3% | 0.362 |

Values are descriptive means across six runs. Known test windows are reused across seeds and holdouts. The residual CNN's mean known-class accuracy was 63.1%. Mahalanobis recall averaged 41.0% on 4PAM and 5.4% on 64QAM. Paired 95% source-group intervals for the 4PAM recall difference versus softmax excluded zero in each seed. One 64QAM seed had an interval entirely below zero. Estimated-SNR Mahalanobis averaged 24.9% recall at 9.1% observed FPR. OSCR credits correct known predictions and penalizes accepting unknown windows.

The proposed performance targets remain unmet. No detector is promoted. The evidence is synthetic and uses one dataset seed with two held-out classes. The 66.67% known-class classifier result came from a separate split. [Earlier classifier benchmark](classifier-benchmark.md)

Freeze SHA-256 `d198c9415f451fefc57b68caf2c3784db6a50594c511a63ab894b676a9a05828`. The recorded local source commit was `529f57b`. The GitHub source tree was verified byte for byte at milestone commit `32c05c274fa64c0625350fd7e4303ea3c75fb29c`.

## Matched bottleneck ablation

A separate exploratory comparison used dataset seed 202612103, training seed 107 and held-out 4PAM. The original full-size latent representation and four genuine bottlenecks trained on identical source groups with equal epoch budgets. Lower reference MSE and higher output SNR gain indicate better denoising.

| DAE configuration | Latent scalars | Reference MSE | Mean output SNR gain | Detection AUROC |
| --- | ---: | ---: | ---: | ---: |
| Historical | 512 | 0.0600 | +2.57 dB | 0.501 |
| Undercomplete 16 | 16 | 0.2431 | −2.57 dB | 0.536 |
| Undercomplete 32 | 32 | 0.2080 | −2.18 dB | 0.477 |
| Undercomplete 64 | 64 | 0.1587 | −1.20 dB | 0.484 |
| Undercomplete 128 | 128 | 0.1663 | −1.41 dB | 0.485 |
| Residual undercomplete 32 | 32 | 0.2322 | −2.41 dB | 0.461 |
| Residual undercomplete 32 with spectral weight 0.2 | 32 | 0.2399 | −2.61 dB | 0.441 |

Compression worked structurally. Under this training budget, the historical denoiser reconstructed better and none of the residual-based anomaly scores ranked this holdout well. The [ablation CSV](benchmarks/v2-bottleneck-ablation.csv) includes all eight variants and the MLP comparison.

## Parameter-matched classifier control

The two CNNs had 10,851 parameters and shared initialization, minibatch order, architecture and training budget. The control removed the skip additions. Across three seeds on the V2 known test windows, the plain CNN averaged 64.81% accuracy and 63.93% macro F1. The residual version averaged 64.18% accuracy and 63.41% macro F1. Residual skips helped two seeds and hurt the third. This diagnostic does not isolate capacity from every other difference in the earlier shallow-classifier comparison.

## SpectraNet-OSR CPU smoke

The 101,765-parameter prototype trained for two epochs on the 4PAM synthetic split and reached 60.1% known accuracy. Prototype AUROC was 0.682 with 34.4% unknown recall at 12.8% observed known FPR. Energy AUROC was 0.391 with 0% recall at its calibrated cutoff. This single smoke run uses a different model and training budget from the matched study. A reference-free synthetic fixture also exercised the external-input code path. Real-data validation and CUDA execution remain pending.

Integrated Gradients for a BPSK test window had absolute completeness error of 0.00020 logit units with 64 integration intervals. The explanation is for one known-class logit on one verified checkpoint. [Architecture and methods](v2-methods.md)

## Reproduction

```sh
uv sync --frozen
uv run --frozen python -m packages.rf_core.study freeze configs/confirmation-osr-v2.json artifacts/osr-v2-frozen
uv run --frozen python -m packages.rf_core.study run artifacts/osr-v2-frozen
uv run --frozen python -m packages.rf_core.study summarize artifacts/osr-v2-frozen artifacts/osr-v2-report
uv run --frozen python -m scripts.run_v2_ablation artifacts/v2-ablation
uv run --frozen python -m scripts.run_v2_skip_control artifacts/osr-v2-frozen artifacts/v2-skip-control
uv run --frozen python -m packages.rf_core.offline_research artifacts/osr-v2-frozen artifacts/spectranet-smoke --holdout 4PAM --config configs/spectranet-smoke.json
uv run --frozen python -m packages.rf_core.explain artifacts/spectranet-smoke artifacts/osr-v2-frozen artifacts/spectranet-attribution.json --phase test-4PAM --index 5
```
