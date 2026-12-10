# SpectraLab V4 research report

**Decision. Keep the finalists experimental.** Known-only RadioML calibration reduced false alarms in the frozen SpectraNet-V3 checkpoints, at a substantial recall cost. The proxy results did not justify promoting the longer window, longer training, amplitude, or two-prototype variants.

## Verified provenance

- Main was `b268dc020c2521cb517e8a0e960ddcf86ce9584f` and the V3 research handoff points to `13cbf5579f4896521c2efd06ce9a28410b948192`. The V3 artifacts identify the exact execution revision as `3141fc261a38cae2a4b8a5e561aaa255337305ee`. The V4 branch starts from the V3 research revision to preserve all nine configurations, artifacts and notebooks.
- Recomputed 98 SHA-256 entries in the V3 handoff and verified all file hashes across the 27 CUDA trials and 27 matched CPU trials. The handoff SHA-256 is `0ce781e658742b6efc45ac263ba8aea0648556141f37a32c4cdc7c086e9eab37`. The nested CUDA ZIP SHA-256 is `a1d46adbd7d11bc3a8998cd54b44893bb062ecf0dfe1a402880fc7cc7310667a`.
- Manifests report Tesla T4, CUDA 12.6, 14 completed epochs, seed 151, and three datasets. Verified predicted class order from saved logits, the strict score operator, hashes and reported metrics. Recomputed the nine finalist cutoff values on byte-identical calibration I/Q with the CPU-loaded checkpoints. Normalization uses the frozen reference preprocessing. CPU and T4 dataset metadata hashes differ because of serialized floating-point metadata. The I/Q hashes matched, and comparisons use the corresponding source and window IDs.
- Verified the original reported 37 Python passes by rerunning the original suite. The original [V3 GitHub Actions run](https://github.com/asrith413/SpectraLab/actions/runs/48599396508) succeeded. V4 added four targeted tests and passed 41 Python tests, frontend contract parity, typecheck and production build locally.

## Synthetic 64QAM performance

Three fixed datasets each have 576 known and 384 unseen windows in the test partition. There are 32 independent synthetic waveform sources per modulation, each represented at six SNRs. The known-only calibration contains 576 windows from 96 independent training-disjoint sources. Means weight each dataset equally. Source bootstrap intervals condition on each trained checkpoint. Seed variation is displayed explicitly.

| Model | GPU seed | Known FPR | Unknown recall | 64QAM recall | AUROC |
|---|---:|---:|---:|---:|---:|
| Hybrid RF + contrastive | 151 | 8.16% | 18.92% | 7.99% | 0.625 |
| Hybrid RF + contrastive | 173 | 7.81% | 13.89% | 10.24% | 0.576 |
| Hybrid RF + contrastive | 197 | 7.87% | 15.36% | 11.28% | 0.631 |
| Proposed SpectraNet-V3 | 151 | 9.43% | 18.66% | 12.33% | 0.610 |
| Proposed SpectraNet-V3 | 173 | 10.30% | 18.14% | 10.07% | 0.598 |
| Proposed SpectraNet-V3 | 197 | 8.80% | 10.50% | 9.38% | 0.587 |
| Existing SpectraNet | 151 | 11.98% | 22.40% | 13.37% | 0.596 |
| Existing SpectraNet | 173 | 9.61% | 14.76% | 13.37% | 0.570 |
| Existing SpectraNet | 197 | 8.91% | 16.23% | 11.63% | 0.599 |

At a common observed FPR cap of 10%, the original seed's three models had 64QAM recalls of 11.28%, 12.15% and 11.81% in the order above. The observed FPR was 9.90% for each after accounting for discrete windows. These points are **test-curve diagnostics**, and the table above uses independent known-only calibration. Increasing the test-curve FPR cap to 20% still yielded 64QAM recall below 25% for each finalist.

For seed 151 on dataset A, the paired 95% interval for proposed V3 minus existing SpectraNet was −8.85 to +5.73 percentage points in 64QAM recall. The same checkpoint's recalibrated RadioML FPR interval was 8.68% to 14.12%, conditional on the fitted cutoff and surrogate groups.

The data file records per-dataset, per-seed, per-modulation and per-SNR score quantiles and rates, including known 16QAM and unseen 64QAM. Comparing distributions within a dataset and model preserves the scale of the raw scores. [Synthetic evidence CSV](benchmarks/v4/synthetic.csv)

## RadioML 2016.10a transfer and calibration

The release is DeepSig RadioML 2016.10a, a synthetic GNU Radio dataset, from the [validated Zenodo repack](https://doi.org/10.5281/zenodo.18397070) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Verified the raw archive against SHA-256 `3ee821ca602ce84c48cd14a002fcbfdb38c69309aa5edac61425cdc08fe30d0f`. Mapping follows the original V3 adapter, with QAM16 → 16QAM, QAM64 → 64QAM and PAM4 → 4PAM. BPSK and QPSK retain their source labels. Inference uses the pinned 128-sample I/Q normalization, frozen synthetic weights, training-fitted class centroids and pooled covariance. The frozen replay uses no RadioML training, adaptation or calibration. The recalibrated experiment changes only the cutoff.

| Finalist | Frozen FPR | Frozen unknown recall | Global FPR | Global unknown recall | Global 64QAM recall | Raw AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid RF + contrastive | 40.20% | 62.96% | 11.27% | 33.97% | 15.97% | 0.665 |
| Proposed SpectraNet-V3 | 28.67% | 60.59% | 9.99% | 37.62% | 19.10% | 0.732 |
| Existing SpectraNet | 35.15% | 49.19% | 7.87% | 25.35% | 9.26% | 0.640 |

Recalibration used 576 known windows in 36 archive-index blocks, with 1,440 test windows across 90 blocks. The partitions have disjoint IDs and surrogate groups. No full-window duplicates or exact 64-sample overlaps at 32-sample strides were found across development and test. Physical recording independence and arbitrarily offset overlaps remain unestablished. All six oracle nominal-SNR bins had 96 windows but only six blocks each, below the minimum of 12 groups, so all reverted to the global cutoff. The finalized inference path has no trustworthy inference-time SNR. Raw AUROC and OSCR are unchanged by the global threshold. The reported group bootstrap intervals use archive index blocks as surrogates.

The final RadioML split above is the historical evaluation split used for this replay. A distinct RadioML confirmation split remains pending because no candidate advanced. [RadioML operating points and SNR breakdown](benchmarks/v4/radioml.csv)

## Screened proxy changes and confirmation

The model for the paired length and duration pilot was proposed SpectraNet-V3. Proxy unknowns were 8PSK and 16PSK. For the length comparison each 128-sample input was the prefix of the same paired 256-sample noisy waveform. The 28-epoch arm used an extended cosine schedule. Checkpoints were selected by known validation loss. Latency is batch-one CPU forward pass timing on the local runtime and excludes scoring, RF acquisition, and host overhead.

| Experiment | Proxy unknown recall | Known FPR | Known macro F1 | Selected epoch | CPU forward median |
|---|---:|---:|---:|---:|---:|
| 128 samples, 14 epochs | 6.94% | 9.38% | 56.38% | 4 | 1.99 ms |
| 256 samples, 14 epochs | 3.30% | 9.61% | 61.19% | 4 | 2.03 ms |
| 128 samples, 28 epochs | 7.64% | 9.03% | 55.33% | 4 | 2.63 ms |
| Two centers per class in the frozen whitened embedding | 7.64% | 9.84% | Same classifier | 4 | Score-only ablation |
| Append one training-standardized amplitude moment | 7.47% | 9.61% | Same classifier | 4 | Score-only ablation |

The two-center method retains a global class centroid when source support is sparse. The amplitude statistic is the normalized fourth moment of magnitude, added to the existing frozen embedding before a new regularized covariance fit. The cutoff in both studies is fitted on known-only calibration. Neither change met the proxy threshold of +3 percentage points in recall. The frozen confirmation gate requires +5 points unknown recall and +3 points 64QAM recall, observed FPR ≤12%, macro F1 loss ≤2 points and CPU latency ≤1.5× the parent. No method advanced to that gate. Fresh synthetic 64QAM and external confirmation remained closed. Capture aggregation, impairment ablations and runtime integration were deferred after the negative screening result.

## Compute, outputs and replay

- **18 additional Tesla T4 training trials** at 14 epochs, seeds 173 and 197. Each of the 18 checkpoint directories was checked against its manifest and replayed. The device ran PyTorch 2.7.1+cu126 with mixed precision. Kaggle provided two visible T4s and the notebook used one. The Kaggle log reported the original CUDA archive SHA-256 `49366c86ed6eb1609a23d6e363fcbb707e1c98867ed96c91625a2fb5915dc7a2`, verified locally. The device provisioning, training and notebook archive step finished in approximately 170 seconds. Histories provide epoch times, peak GPU memory and selected validation epochs per trial. [Kaggle output](https://www.kaggle.com/code/asrith789/spectralab-v4-finalist-replication/output?scriptVersionId=380905261)
- **18 matched CPU retraining trials** at 14 epochs on the same datasets, plus three CPU proxy training trials. The two scoring ablations reuse the proxy parent checkpoint. CPU checkpoint manifests remain under `artifacts/v4-replication-{173,197}/` and GPU checkpoints are in the Kaggle archive under `{173,197}/primary-{a,b,c}-<model>/spectranet.pt`. Matching recovery files are stored next to those directories.
- Validation passed for V3 artifact replay, RadioML frozen transfer replay, all additional training, two score ablations, contract parity, typecheck and build. The 256-sample, longer-duration, two-center and amplitude candidates failed the proxy promotion gate. RadioML oracle conditioning fell back to global; no physical-source IDs are available. The independent confirmation and production registration are intentionally gated.

From the repository root with the pinned Python environment and the handoff artifacts available:

```bash
python -m scripts.evaluate_v4_replay ../SpectraLab_V3_Handoff.zip artifacts/v3-primary-cuda artifacts/v3-primary-cpu artifacts/v3-radioml-data artifacts/v3-primary-cuda-aggregate/radioml-frozen-transfer.json artifacts/v4/replay.json
python -m scripts.run_v3_research configs/v4-replicate-173.json artifacts/v4-replication-173 --device cpu
python -m scripts.run_v3_research configs/v4-replicate-197.json artifacts/v4-replication-197 --device cpu
python -m scripts.run_v4_window_pilot configs/v4-window-pilot.json artifacts/v4-pilot
python -m scripts.evaluate_v4_prototypes artifacts/v4-pilot/proxy configs/v4-window-pilot.json artifacts/v4-scores
```

The original nine-model comparison remains in [the V3 report](v3-primary-results.md). The V4 GPU source revision is `6c9993c6469276e73d74889a93468cf9fea357ed`. The application still serves the historical behavior.
