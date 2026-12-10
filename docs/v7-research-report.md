# SpectraLab V7 robustness and research handoff

The V7 research milestone closes with a negative gate decision. Balanced exposure to known channel conditions reduced the V6 clean false-alarm failure. Held-out channels and RadioML still showed weak near-family separation. Every checkpoint retains experimental status. The application uses its existing default.

## Lineage, replay and diagnosis

V7 starts at [V6 commit `7871f15`](https://github.com/asrith413/SpectraLab/commit/7871f15bfb57d682eb40745531c48e1d7cd21a7d) from open [draft PR #5](https://github.com/asrith413/SpectraLab/pull/5). The V6 evidence ZIP hashed to `e0bebb7c7624061ec44dfaf4cf6133036287ec79f35ae2a9446f6fcb6ede956e`. All 77 indexed payloads verified. The audit replayed exact saved metrics from one synthetic confirmation seed and the historical RadioML confirmation, recreated the selected V6 cutoff, and matched scores and predictions across nine conditions on development seed 202612233. Historical confirmation outcomes did not participate in the V7 selection rule.

The frozen pipeline expects channel-first float32 I/Q with 128 complex samples and per-window unit RMS. Features are five ascending amplitude quantiles followed by the real and imaginary means of the unit differential phasor and its square. Scaling is fitted on known training data. The known logits and distance centroids have separate class-order bookkeeping. The unknown score is the minimum squared Mahalanobis distance to the known centroids, with training-only pooled within-class covariance and 10% shrinkage. The calibration score uses the higher known-only 90th percentile and rejection is strict greater-than.

| V6 development seed 202612233 | Known FPR | Unknown recall | Raw AUROC | Accepted 256QAM assigned 16QAM |
| --- | ---: | ---: | ---: | ---: |
| Nominal combined | 10.33% | 10.68% | .493 | 203/344 |
| Clean | 98.44% | 96.88% | .299 | 18/36 |
| Isolated multipath | 26.04% | 19.79% | .438 | 240/282 |
| Held-out B | 62.59% | 57.38% | .455 | 58/162 |

The true-class distance on paired clean inputs increased by 22.41 from amplitude and 20.45 from differential phase on average. Covariance cross-terms were split between features, so the signed components sum to the distance. V7 dropped amplitude in the feature ablation because its mean contribution was larger. BPSK was classified as 16QAM for 312/384 clean windows. For known 16QAM, 246/384 clean windows were assigned to QPSK. Static phase alone reproduced the clean outcome, consistent with the phase invariance of both feature families. The corresponding score shifts and weak within-condition rankings implicate both calibration transfer and poor separation. SNR tags in noiseless conditions index repeated variants of the same source and receive one source-group weight in uncertainty estimation.

V6 nominal confirmation gains remain valid within that protocol. Its clean-known FPR reached 95.83–98.44%, external 64QAM recall was 4.43% versus SpectraNet-V3's 20.05%, and raw AUROC was .599 versus .752. The earlier multipath-calibration diagnostic drove nominal unknown recall to zero.

## Frozen V7 comparison

The [registered protocol](../configs/v7-robustness.json) preserves the V6 nominal gates and adds a 15% FPR cap with at least 5% unknown recall in clean and held-out channels A and B, each with at least 120 known source groups. The nominal floors are 8% for overall and near-family recall. The external gate permits up to five points of overall and 64QAM recall loss, two points of known macro-F1 loss and .03 AUROC loss, at no more than 12% known FPR. Threshold fits always target 10% known FPR. No inference-time condition label, SNR input, quality signal, or abstention was used. Coverage is 100% under the tested binary rule.

The two CPU experiment families compared all features against differential phase only and nominal-only training against balanced training. Each training arm used the same 192 known sources and the same number of windows. Balanced training assigned one profile per source across clean, noise-only, multipath-only and combined conditions. The one alternative calibration policy assigned the same four profiles to an equal set of 180 known calibration sources. Both held-out profiles were excluded from fitting and cutoff calibration. The same scored waveform appears with matching IDs across all conditions, and each selection or screening seed uses its own disjoint groups. The selection ranking uses gate failures first, then worst-seed nominal recall. It froze the first selection-seed **balanced full-feature fit with nominal global calibration** for diagnostics. It failed six selection checks and was ineligible for confirmation before the independent screen began. The [fitted lock](../configs/v7-selection-freeze.json) was committed before opening either independent screen. Its SHA-256 is `80972341324e0de51e93a691f6ac51d05a3a31c9cb669fb7c1207ffae91aa2b4`.

In two selection seeds, balancing the fit reduced clean FPR from 100.00% / 97.92% to 16.15% / 15.10% with a nominal cutoff and all features. Dropping amplitude as well reduced clean FPR to 1.04% / 0.52%, but clean unknown recall stayed below the 5% floor and nominal raw AUROC fell from .503 / .478 to .464 / .443. Changing calibration alone with the single-profile fit caused zero combined unknown recall on both seeds. The balance in channel coverage helped, but a cutoff change could not recover ranking. No third intervention, new neural training, or GPU run was justified by the selection rule.

## Independent synthetic screen

Each seed used 180 known-only calibration groups and 384 scored groups, evenly divided between known and proxy-unknown classes. The operating points use their independent nominal cutoff. The V6 columns give the same matched sources with the frozen V6 score and cutoff. The SpectraNet parent was calibrated separately with the same known-only nominal groups.

| Seed and condition | V6 FPR | V7 false alarms | V7 unknown recall | V7 256QAM recall | V7 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 281 combined | 9.20% | 112/1,152 (9.72%) | 9.38% | 9.64% | .453 |
| 283 combined | 9.55% | 122/1,152 (10.59%) | 10.59% | 14.32% | .470 |
| 281 clean | 98.96% | 156/1,152 (13.54%) | 3.13% | 6.25% | .364 |
| 283 clean | 95.31% | 162/1,152 (14.06%) | 4.17% | 6.25% | .342 |
| 281 held-out A | 31.08% | 101/1,152 (8.77%) | 8.33% | 10.42% | .474 |
| 283 held-out A | 30.12% | 106/1,152 (9.20%) | 9.29% | 14.06% | .488 |
| 281 held-out B | 60.59% | 430/1,152 (37.33%) | 29.77% | 38.54% | .440 |
| 283 held-out B | 59.90% | 449/1,152 (38.98%) | 32.73% | 43.75% | .464 |

Both nominal seeds passed. Compared with the checkpoint parent, overall recall gains were +6.08 and +5.64 points, with paired source-group 95% intervals of [3.65, 8.33] and [3.12, 8.34] points. The corresponding 256QAM gains were +5.73 [1.56, 10.42] and +9.64 [4.69, 14.84] points. Nominal V7 macro F1 was 55.97% and 54.98%, AUPRC .471 and .492, and OSCR .277 and .286. The clean recall floor and held-out B FPR cap failed on both seeds. V7 median end-to-end CPU inference was 0.233–0.257 ms per window versus 1.072–1.212 ms for existing SpectraNet. The timing includes input normalization through score and class prediction. It excludes acquisition and API transport.

For seed 281, 40 stratified known-only refits using 36 calibration groups produced an empirical FPR range of 7.89–16.46% (2.5th–97.5th percentiles) on the fixed nominal screen. With 144 groups it narrowed to 8.77–11.56%. The full 180-group cutoff yielded 9.72%. Source-group intervals conditional on each actual fitted cutoff are separate from the refit results. Full impairment and per-SNR counts, paired intervals, nominal ranking metrics and per-modulation results are in the evidence package. The compact [operating-point table](benchmarks/v7/operating-points.csv) contains aggregate rows and the external SNR breakdown.

## RadioML external simulation screen

The pinned [RadioML 2016.10a archive](https://doi.org/10.5281/zenodo.18397070) is simulation evidence, distributed under CC BY-NC-SA 4.0. SHA-256 is `3ee821ca602ce84c48cd14a002fcbfdb38c69309aa5edac61425cdc08fe30d0f`. The mapping is QAM16 → 16QAM, QAM64 → 64QAM, PAM4 → 4PAM, with BPSK and QPSK unchanged. Known-only calibration used indices [480,512), 576 windows and 36 surrogate groups. Evaluation used [288,352), 1,920 windows and 120 surrogate groups. Those ranges do not overlap the recorded V3–V6 protocols. The exact/stride overlap audit found zero matches between the V7 partitions, and the exact audit found zero matches against the V3 historical test. Archive-index groups cannot establish recording independence. Each model had its own 10% known-only cutoff, which was persisted before evaluation windows were selected. All points below are independent-calibration operating points.

| Model on the same archive blocks | Known FPR | Overall unknown recall | 64QAM recall | Known macro F1 | AUROC | AUPRC | OSCR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SpectraNet-V3 | 123/1,152 (10.68%) | 283/768 (36.85%) | 68/384 (17.71%) | 45.68% | .752 | .672 | .384 |
| V6 signal features | 130/1,152 (11.28%) | 200/768 (26.04%) | 17/384 (4.43%) | 40.35% | .604 | .537 | .245 |
| V7 balanced fit | 96/1,152 (8.33%) | 283/768 (36.85%) | 47/384 (12.24%) | 57.46% | .685 | .655 | .393 |

V7 and SpectraNet-V3 tied on overall recall. The paired surrogate-group interval for V7 minus SpectraNet-V3 was [−4.30, +3.91] points. The 64QAM gap was −5.47 points [−11.98, +0.52], and the AUROC gap was −.067. Both missed the predeclared point-estimate tolerances. At +18 dB, V7 gave 6.25% known FPR, 56.25% unknown recall and 20.31% 64QAM recall, versus 7.81%, 46.09% and 17.19% for SpectraNet-V3. At −12 dB, V7 gave 18.75% known FPR, 11.72% unknown recall and 6.25% 64QAM recall. Each SNR cell contains 12 known and eight unknown surrogate groups. Reducing the calibration to one group per class/SNR cell gave a V7 refit FPR range of 7.38–10.42% on the fixed evaluation. Archive-level intervals are conditional on the surrogate grouping.

## Recording-independent validation

[OTA-ModSet](https://github.com/penguin8867/OTA-ModSet) documents real OTA data but exposes window I/Q, class, and SNR without a recording key. [MultiChannel-16-ModSet](https://github.com/penguin8867/MultiChannel-16-ModSet) adds physical/emulated channel IDs. Its OTA channel ID identifies an environment and does not identify individual sessions or source waveforms. [DeepRFSoC](https://doi.org/10.15129/95f907fb-4cb2-4365-93ac-c36165053999) contains the needed modulations, with a [documented cabled RFSoC loopback](https://strathprints.strath.ac.uk/91541/7/MacLellan-etal-IEEE-OJCS-2024-RFSoC-modulation-classification-with-streaming-CNN.pdf). It is hardware evidence for that setup. [The capture protocol and validator](v6-ota-capture-protocol.md) can be used once there is a map from released windows to immutable capture IDs, independent session IDs, and shared source waveform IDs, or an authorized facility supplies a new collection with those fields. The available evidence did not establish independent recordings across partitions. No OTA scoring or acquisition occurred.

## Replay, resources and checks

CPU work included two historical confirmation prediction replays, nine paired V6 development conditions, eight V7 training/calibration combinations on each of two selection seeds, two independent screen seeds and one external archive comparison of three scorers. Preparation reused the V6 evidence and two verified checkpoints. Selection took approximately 52 seconds, screening 26 seconds and transfer 22 seconds of wall clock. No new GPU trials or paid resources.

Extract the V6 bundle into `artifacts/v6` and restore the pinned checkpoints in `artifacts/v3-primary-cuda/{primary-a-spectranet,primary-a-spectranet-v3}`. Model weight and calibration digests are in the evidence receipts. Use the local [RadioML archive preparation](../README.md#reproduce-the-v3-offline-research) if the historical test NPZ is absent. Run from the repository root with an unused output directory.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=artifacts/v7-replay
mkdir -p "$out"
python -m scripts.audit_v7_v6 configs/v7-robustness.json artifacts/v6 "$out/audit.json"
python -m scripts.evaluate_v7_robustness select configs/v7-robustness.json artifacts/v3-primary-cuda artifacts/v6 "$out"
python -m scripts.evaluate_v7_robustness screen configs/v7-robustness.json artifacts/v3-primary-cuda artifacts/v6 "$out"
python -m scripts.evaluate_v7_external configs/v7-robustness.json artifacts/v3-primary-cuda artifacts/v6 artifacts/v3-radioml-source/RML2016.10a.tar.bz2 artifacts/v3-radioml-data/test.npz "$out"
```

The replay lock includes its measured selection receipt, so latency timings can differ. Use the supplied lock and stored predictions for the exact historical gate decision. The confirmation command correctly refused to freeze after the negative gate result, before generating reserved waveforms. Reuse these independent results for audit only. A new candidate requires a fresh screen.

Local verification passed all 59 Python tests, the API contract check, frontend typecheck, and production build. Local Chromium lacked its executable and the browser download was blocked in this environment during V6. The hosted CI workflow covers the browser tests. The draft PR tracks CI for the exact handoff revision.
