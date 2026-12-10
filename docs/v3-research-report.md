# SpectraLab V3 research results

The initial V3 research stage completed **47 CPU training trials**: 45 on the in-house simulator and two on RadioML 2016.10A. It also evaluated two frozen synthetic classifiers on the same RadioML test set. The original V2 smoke output reproduced exactly. The V2 historical accuracy and rejection scores use a different split and holdout, so the comparisons below use matched V3 controls.

## Synthetic comparisons

Mahalanobis rejection used a known-only calibration threshold targeting 10% FPR. The table reports observed test FPR. AUROC uses a 0–1 scale and the other cells are percentages.

| Trial | Known macro F1 | Observed FPR | AUROC | Both unknowns recall | 64QAM recall | 4PAM recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, raw control | 61.1 | 9.0 | 0.565 | 10.2 | 12.0 | 8.3 |
| A, contrastive only | 63.2 | 10.2 | 0.557 | 9.6 | 8.9 | 10.4 |
| A, hybrid only | 58.9 | 12.3 | 0.556 | 13.8 | 13.0 | 14.6 |
| A, hybrid + contrastive | 58.0 | 15.3 | 0.635 | 32.8 | 15.6 | 50.0 |
| A, twice as many training sources | 62.9 | 10.1 | 0.588 | 14.1 | 6.2 | 21.9 |
| A, three development channels | 62.5 | 9.2 | 0.572 | 9.9 | 7.8 | 12.0 |
| B, raw control | 63.0 | 7.8 | 0.534 | 6.8 | 7.3 | 6.2 |
| B, hybrid + contrastive | 61.5 | 10.9 | 0.628 | 21.1 | 14.1 | 28.1 |
| C–E, raw, five-seed mean | 59.2 | 10.5 | 0.544 | 12.6 | 8.9 | 16.2 |
| C–E, hybrid, five-seed mean | 59.8 | 14.1 | 0.557 | 16.7 | 11.8 | 21.6 |

Hybrid plus contrastive learning increased combined recall by 22.7 points on A and 14.3 on B. The paired intervals for the 64QAM gain alone were −3.1 to +10.9 points on A and −0.5 to +14.6 on B. The gains were larger for 4PAM. Doubling training data improved combined recall on A while 64QAM recall dropped 5.7 points (paired interval −10.9 to −0.5).

Across the three fresh datasets and five seeds, hybrid increased 64QAM recall by **2.92 points** (descriptive crossed interval 0.94 to 5.24) and raised observed known FPR by **3.55 points** (1.40 to 5.87). The AUROC change was +0.012 (−0.023 to +0.041). The experiment does not establish an improvement at comparable FPR. The five-seed replication has 15 paired cells and three distinct test sets.

On C, the temporal decoder moved reference MSE from 0.2924 to 0.2709 and waveform correlation from −0.002 to 0.331 compared with the dense decoder. Both decreased mean output SNR relative to the noisy input (−3.07 and −2.76 dB). Their combined-unknown recall differed by 1.6 points (paired interval −0.3 to +3.4). These checkpoints are unsuitable for claiming signal recovery.

## External RadioML benchmark

The test comprised 1,440 windows, including 864 known and 576 held-out unknowns. RadioML is externally generated simulation data. The corpus lacks capture-level grouping and the index groups are a surrogate. The SHA-256, split bounds and source attribution accompany the results. See the [protocol](V3_EXPERIMENT_PROTOCOL.md) and [provenance](benchmarks/v3/radioml-provenance.json).

| Training and model | Known accuracy | Observed FPR | Unknown AUROC | Both unknowns recall | 64QAM recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| RadioML → RadioML, raw | 80.8% | 11.7% | 0.530 | 7.6% | 10.8% |
| RadioML → RadioML, hybrid | 78.9% | 10.9% | 0.516 | 6.4% | 9.4% |
| Synthetic A → RadioML, raw | 59.4% | 9.8% | 0.476 | 4.0% | 3.1% |
| Synthetic A → RadioML, hybrid | 58.7% | 21.4% | 0.603 | 28.6% | 30.9% |

The raw RadioML classifier reached 98.6% known accuracy at both +12 and +18 dB. Across all six SNR bins its known accuracy was 80.8%. Both RadioML-trained models ranked unknowns near chance. Frozen hybrid transfer increased both detections and false positives under the unchanged synthetic threshold. No candidate met the open-set promotion criteria.

## Evidence and outstanding acceptance

[All primary and secondary score rows](benchmarks/v3/metrics.csv), [paired intervals](benchmarks/v3/paired-comparisons.json), [five-seed summary](benchmarks/v3/replication-summary.json) and [transfer figures](benchmarks/v3/radioml-transfer.json) are published with the source. The handoff includes PDF and PNG operating-point figures, synthetic model checkpoints with calibration and hash manifests, the stratified score tables and a class-logit attribution for a +12 dB 64QAM window that the hybrid classifier predicted as 16QAM. The integrated-gradients completeness error for this sample was −0.054 logit units at 64 steps.

The follow-up [six-model study](v3-primary-results.md) completed 27 real T4 mixed-precision runs and 27 CPU checks under a common design. Both general-purpose notebooks also executed their CPU paths. Separate long-budget GPU studies, independent over-the-air recordings, leave-one-class-out external studies, a wider baseline sweep, a fresh model registry deployment, production backend acceptance and multi-window aggregation remain open. The existing web model remains the frozen pilot.
