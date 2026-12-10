# Known-class classifier benchmark

A small residual 1D CNN improved known-modulation accuracy from **38.95% to 66.67%** on a fresh SpectraLab synthetic split. Macro F1 rose from **35.65% to 66.90%**. The gain was concentrated at 0 dB and above. This experiment evaluates closed-set classification of BPSK, QPSK, and 16QAM.

## Where the published CNN struggled

The historical audit recomputed confusion counts from the archived v2 `cnn-global` records using `classifier_prediction`, the class picked before any rejection threshold. The archived scores matched their run-manifest hashes. For each seed, the known predictions were identical across the three holdout runs, so each seed contributes the common known test set once.

At +18 dB the CNN correctly classified 17 of 96 predictions for QPSK windows pooled across three seeds. It classified 37 as BPSK and 42 as 16QAM. Overall accuracy at this SNR was 42.01%. The counts reflect three models predicting on the same 32 waveform sources per class. [Archived CNN confusion counts](benchmarks/published-cnn-confusion.csv)

## Matched comparison on fresh sources

The frozen split uses dataset seed `202612101`, with 1,440 training windows, 360 validation windows and 576 known test windows. Each test SNR has 96 independent waveform sources. The same sources recur across SNR levels and training seeds. Both architectures used the same normalized I/Q inputs, eight epochs, AdamW, batch schedule, cross-entropy and checkpoint selection by validation loss. The baseline has 2,931 parameters and the residual CNN has 10,851.

| Nominal SNR | CNN accuracy | Residual CNN accuracy | CNN macro F1 | Residual CNN macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| −12 dB | 31.25% | 38.54% | 26.17% | 37.52% |
| −6 dB | 31.25% | 33.33% | 27.30% | 30.05% |
| 0 dB | 41.67% | 61.46% | 38.39% | 60.37% |
| +6 dB | 44.79% | 85.07% | 41.20% | 85.04% |
| +12 dB | 42.36% | 90.62% | 38.05% | 90.56% |
| +18 dB | 42.36% | 90.97% | 38.57% | 90.88% |
| All SNRs | 38.95% | 66.67% | 35.65% | 66.90% |

The table averages three paired training seeds. Pooled accuracy improved for seeds 107 (39.58% to 68.92%), 233 (39.93% to 68.92%), and 389 (37.33% to 62.15%). At −6 dB residual accuracy equaled the balanced three-class chance rate of 33.33%. The results describe one shared synthetic test split. The larger model and its training behavior differ together, and the experiment leaves open-set rejection and real-capture performance unmeasured. [Matched per-seed confusion counts](benchmarks/matched-cnn-confusion.csv)

## Reproduce the CPU comparison

From the repository root, use fresh output directories.

```sh
uv sync --frozen
uv run --frozen python -m packages.rf_core.study freeze configs/classifier-benchmark-cpu.json artifacts/classifier-frozen
uv run --frozen python -m packages.rf_core.classifier_benchmark artifacts/classifier-frozen artifacts/classifier-benchmark
```

The runner checks the frozen protocol, source and dependency hashes. It loads test windows after both architectures finish fitting all three seeds. `metrics.json` contains accuracy, macro F1, per-class recall and matrices with actual classes as rows and predictions as columns. `confusion.csv` exports all counts in long format. The historical CSV uses the v2 confirmation archive and the same class order. [Original confirmation study](confirmation-study.md)
