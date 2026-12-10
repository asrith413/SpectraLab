# SpectraLab V5 near-family QAM and generalization study

**Decision. Keep all models experimental and preserve the application default.** The signal-only candidate improved both recall measures on two replication seeds, but exceeded the frozen false-positive cap on one seed. None advanced to the reserved confirmation partition.

## Historical replay and sealed boundaries

The V5 branch starts at V4 PR #3 head `1eea48bdef3c06b786fb872b6bd5abb0e74c8058`. At intake, main was `b268dc020c2521cb517e8a0e960ddcf86ce9584f`, V3 was `13cbf5579f4896521c2efd06ce9a28410b948192`, and V4 was still a separate branch. The tracked tree at the local V4 checkout matched the GitHub revision. The V4 evidence ZIP has SHA-256 `ac2d4fe0af8a778398e9dcc01c690fed67384fe205b00deb3bcc6d45ad84bb33` and all six listed member hashes verified.

Reran the V4 replay and reproduced the frozen and calibrated metrics for all nine historical RadioML trials, including 9.99% calibrated FPR, 37.62% unknown recall, 19.10% 64QAM recall and 0.732 AUROC for V3. Replayed the original 27 T4 and 27 CPU prediction manifests. The synthetic common-FPR test-curve comparison remains 11.28%–12.15% 64QAM recall at a 10% cap. The V5 development decisions use cutoffs fitted to separate known-only calibration captures, with the same higher-quantile cutoff and strict greater-than decision rule.

Inspected the V4 reserved protocol metadata and found no materialized V4 confirmation output. The V5 manifest reserves a new synthetic seed and namespace and excludes all development proxy classes. No confirmation data were generated or opened. The retrospective RadioML V5 study uses explicit, previously unused archive ranges as a separate benchmark, with no selection based on its evaluation samples.

## Near-family development diagnosis

Used the frozen, 14-epoch existing SpectraNet `primary-a-spectranet` as parent, with hybrid RF + contrastive as the secondary overall baseline. V5 generated 192 fit captures, 120 independent known calibration captures and 384 development captures. Each source was reused across six nominal SNRs and all impairment conditions. Three non-overlapping windows were cut from each continuous 384-sample waveform. UI and application code are unchanged.

The new 256QAM proxy uses a centered square 16×16 constellation with unit average energy, verified by tests. 8PSK and 16PSK are retained for the development generalization check. The impairment arms share transmitted symbols and nuisance draws. The isolated phase arm adds one random constant phase, the frequency arm adds a ±0.009 cycles/sample ramp, timing shifts the sample grid by 0.5–3.5 samples at four samples/symbol, and multipath convolves with fixed taps `[1,0,0.42j,0,0,-0.28]`. Combined applies all impairments and AWGN. SNR in the noiseless arms denotes the matched cohort only, with repeated scores at each nominal SNR.

| Parent impairment arm | Known FPR | Overall proxy recall | 256QAM recall | 256QAM accepted as 16QAM |
|---|---:|---:|---:|---:|
| Clean | 8.85% | 4.17% | 4.69% | 336 / 384 |
| Noise | 7.73% | 4.51% | 6.77% | 239 / 384 |
| Constant phase | 6.77% | 3.65% | 4.69% | 330 / 384 |
| Frequency offset | 6.77% | 4.17% | 3.13% | 336 / 384 |
| Timing error | 1.56% | 3.65% | 6.25% | 222 / 384 |
| Multipath | 39.58% | 5.21% | 12.50% | 324 / 384 |
| Combined | 10.76% | 3.99% | 5.99% | 189 / 384 |

Clean near-family overlap was already severe. The isolated multipath arm caused the largest false-positive spike, while timing also shifted some accepted proxy cases toward QPSK. The first pass used two intervention families, feature representations and capture aggregation. A single timing, phase or frequency correction lacked a clear diagnostic rationale in this pass. The two feature scores use only I/Q, with scaling and covariance fitted on known training groups. The simple signal baseline uses amplitude quantiles and differential-phase statistics with a known-only logistic classifier. Polyphase amplitude quantiles add one representation to the frozen embedding and refit the known-only Mahalanobis scorer. No proxy unknowns were used for fitting.

## Scored interventions and replication

All rows were independently calibrated from known captures at a 10% target FPR. The synthetic first-screen rows use the same combined-impaired captures.

| Method | Known FPR | Overall proxy recall | 256QAM recall | Known macro F1 | CPU median |
|---|---:|---:|---:|---:|---:|
| Parent single window | 10.76% | 3.99% | 5.99% | 44.59% | 1.11 ms |
| Parent mean of three windows | 8.51% | 1.39% | 2.08% | 44.59% | 2.31 ms |
| Parent median of three windows | 9.20% | 2.26% | 2.60% | 44.59% | 2.42 ms |
| Parent plus polyphase features | 9.38% | 6.51% | 9.38% | 44.59% | 1.47 ms |
| Simple signal baseline | 11.63% | 11.55% | 13.80% | 58.32% | Measured during replication |
| Hybrid RF + contrastive secondary | 10.68% | 7.12% | 7.55% | 51.76% | Reference only |

Single-window decisions acquire 128 samples, or 128 µs at the simulator's nominal 1 MHz. Both aggregate decisions acquire 384 samples, or 384 µs, and use separate capture-level calibration cutoffs. The classifier label stays tied to the first window so this compares decisions with the same class predictions. CPU timing includes normalization, inference and scoring under two PyTorch CPU threads; acquisition is separate. Mean and median aggregation missed the recall and 1.5× compute gates. Polyphase scoring gained 3.39 points in 256QAM recall but only 2.52 points in overall recall, below the required 5 points.

The simple baseline was exploratory on the first seed, then a separate two-seed replication was preregistered with the original thresholds. Each seed refits only the lightweight known-only classifier and scorer. No new neural model was trained.

| Replication seed | Parent → candidate overall recall | Parent → candidate 256QAM recall | Candidate FPR | Gate |
|---|---:|---:|---:|---|
| 202612193 | 4.77% → 10.94% | 7.03% → 13.80% | 8.07% | Passed |
| 202612197 | 3.30% → 12.24% | 5.73% → 14.06% | 12.07% | Failed FPR cap |

At seed 202612197, 139 of 1,152 known windows were flagged. The 12% gate permits 138. Paired source-bootstrap intervals for the 256QAM recall gains were +0.78 to +11.72 points and +3.91 to +12.51 points, respectively. Both seeds improved PSK proxy recall and known macro F1. Candidate compute was 0.42–0.43 ms versus the parent's 1.11–1.14 ms. No second-pass calibration was fitted after the failure.

## RadioML calibration on unused archive blocks

Used primary SpectraNet-V3 and secondary hybrid RF + contrastive from the three historical T4 checkpoints. The archive was verified by SHA-256 before reading. Known-only calibration uses each modulation/SNR's indices 544–703 and evaluation uses 832–991, outside all V4 train, validation, calibration and test ranges. Calibration has 2,880 windows and 180 surrogate groups; evaluation has 4,800 windows and 300 surrogate groups. Full-window cross-partition duplicates, full-window overlap with historical evaluation and exact 64-sample overlap at stride 32 all counted zero. This is simulated evidence from the same [RadioML archive](https://doi.org/10.5281/zenodo.18397070). Indices and groups do not establish physical independence.

| Finalist | Frozen known FPR | Global known FPR | Frozen → global overall unknown recall | Frozen → global 64QAM recall | Raw AUROC |
|---|---:|---:|---:|---:|---:|
| SpectraNet-V3 | 28.51% | 9.90% | 59.50% → 38.52% | 51.84% → 20.73% | 0.734 |
| Hybrid RF + contrastive | 38.91% | 9.13% | 63.61% → 33.16% | 58.44% → 15.97% | 0.685 |

For SpectraNet-V3, the worst FPR by supported SNR was 13.40% at +18 dB and the lowest 64QAM recall was 10.00% at −6 dB. For hybrid they were 16.46% at +18 dB and 0.83% at −12 dB. Each evaluation SNR had 30 known surrogate blocks and 20 unknown blocks per checkpoint. Channel metadata are unavailable. Raw AUROC, AUPRC and OSCR are unchanged by moving the cutoff and are included per checkpoint in the CSV.

Stratified subsampling used 18, 36, 90 and 180 known surrogate groups, with 40 draws per partial budget and one deterministic full-budget fit. For V3 checkpoint A, the 18-group cutoff varied from 79.71 to 92.83 (empirical 2.5th–97.5th percentiles), with FPR 6.77%–13.62% and 64QAM recall 13.33%–26.38%. At 90 groups those ranges narrowed to 83.57–87.74, 8.78%–11.20% and 17.50%–21.91%. The full-budget cutoff was 85.51. These are calibration-subsample sensitivity ranges, with separate paired source-block bootstrap intervals in the evidence bundle. There is no verified inference-time quality signal. Nominal SNR was used to report strata and balance group budgets only.

[OTA-ModSet](https://github.com/penguin8867/OTA-ModSet/blob/main/README.md) documents real indoor RF and includes the required known labels and 64QAM. Its open schema provides window I/Q, modulation and SNR with sample-stratified splits but does not publish a sample-to-capture or session map. That mapping, or an authorized recording collection with whole-capture splits, is the remaining dependency for defensible over-the-air validation. No over-the-air experiments were run.

## Runs and replay

One synthetic screen, two independent lightweight classifier/scorer replications and six external checkpoint evaluations ran on CPU. V5 started zero GPU training jobs and reused the published 14-epoch T4 checkpoints. Checkpoint, calibration, manifest, split and I/Q hashes are in the detailed JSON evidence. Full metric rows are in the [operating-point CSV](benchmarks/v5/operating-points.csv) and [calibration-support CSV](benchmarks/v5/calibration-support.csv). The confirmation manifest is [reserved](../configs/v5-confirmation-sealed.json).

From the repository root, restore the V3/V4 evidence to the same paths used by the [V4 report](v4-research-report.md), then run:

```sh
python -m scripts.evaluate_v5_qam configs/v5-development.json configs/v5-confirmation-sealed.json artifacts/v3-primary-cuda artifacts/v5/qam.json
python -m scripts.evaluate_v5_signal_replication configs/v5-development.json configs/v5-signal-replication.json configs/v5-confirmation-sealed.json artifacts/v3-primary-cuda artifacts/v5/signal-replication.json
python -m scripts.evaluate_v5_external configs/v5-development.json artifacts/v3-radioml-source/RML2016.10a.tar.bz2 artifacts/v3-radioml-data/test.npz artifacts/v3-primary-cuda artifacts/v5/external.json
```

Known limitations remain capture-level external data and unresolved calibration stability at the 12% cap. The single-window and aggregate classifiers are experimental. Neither a confirmation opening nor a production registration occurred.
