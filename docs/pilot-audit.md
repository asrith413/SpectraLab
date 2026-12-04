# Historical pilot audit

The matched AE and DAE experiment at revision `311f4bc862a90f51a57a585104151282eda4cfcf` produced raw-score AUROC of **0.491831** and **0.493148** respectively. Residuals overlapped substantially within nominal SNR strata. This is a weak ranking result for the pilot’s 8PSK holdout.

## Provenance and reproduction

The released `pilot-42` directory in the original pilot archive contains the dataset, sample metadata, partition lists, four checkpoints, calibration policies, and per-sample scores. The dataset fingerprint is `d09f7dbfff6f392a35269db6d46c8d418708be306087e9367e1915e1d069090c`. The original runtime recorded Python 3.12.14, PyTorch 2.7.1+cpu, NumPy 2.3.5, and SciPy 1.17.0.

Run from the source root after installing the locked dependencies. Point the command at the extracted historical `pilot-42` directory.

```sh
uv run python -m scripts.audit_pilot ./artifacts/pilot-v2/pilot-42 --output ./artifacts/pilot-audit
```

The audit compared all 11 SHA-256 entries with the file manifest and recomputed the dataset fingerprint. It verified the four checkpoint layouts, the class map (BPSK, QPSK, 16QAM), the `input-rms-v1` scale, and the `normalized-input-reconstruction-mse-v1` raw score. It replayed the saved weights on the archived normalized inputs. The largest absolute difference between saved and replayed residuals was `5.96e-8` MSE. Frozen SNR estimates matched exactly on this CPU execution. It independently recomputed the pooled, per-SNR, and per-modulation operating and ranking metrics, all stored source-group confidence intervals, and the thresholds and origins. All comparisons passed. The [machine-readable audit](audit/audit-metrics.json) contains the reproduced metrics and selected examples.

The test treats held-out 8PSK as positive and flags larger raw residuals using the strict condition `score > threshold`. The calibrated cut is the known-only empirical 90th percentile using NumPy's `higher` convention. The six conditions share two raw score vectors. The classifier’s known-class accuracy is **42.41%** across 540 known test windows, with a separate accepted-known metric for each threshold policy.

| Split | Windows | Source groups | Classes |
| --- | ---: | ---: | --- |
| Training | 1,440 | 240 | BPSK, QPSK, 16QAM |
| Model validation | 360 | 60 | BPSK, QPSK, 16QAM |
| Calibration | 540 | 90 | BPSK, QPSK, 16QAM |
| Final test | 720 | 120 | BPSK, QPSK, 16QAM, 8PSK |

Each source contributes one window per nominal SNR level. Every group and its identical aligned reference stay in one split, and archived source references are byte-distinct across group IDs. Held-out 8PSK appears only in the test split. Inspection of the pinned training code shows checkpoints selected by known validation loss, and the classifier and SNR estimate trained on known-only data. The archive confirms split membership, checkpoint identity, and evaluation replay. The fitted weights alone cannot independently establish every training input ever supplied to a process.

## Reproduced operating points

Pooled results weight each window once. Each SNR contributes 90 known and 30 unknown test windows. The 720 test windows comprise 90 independent known and 30 independent unknown source groups. The 95% percentile intervals replay the historical 200 resamples within each label stratum by source group. They reflect within-pilot sampling variation.

| Detector and calibration | Unknown recall (95% interval) | Observed known FPR (95% interval) | Raw-score AUROC | Average precision |
| --- | ---: | ---: | ---: | ---: |
| AE, global | 10.00% (7.22–12.78%) | 10.19% (8.52–11.85%) | 0.491831 | 0.252212 |
| AE, nominal-SNR oracle | 8.89% (2.78–16.11%) | 7.04% (4.07–11.12%) | 0.491831 | 0.252212 |
| AE, frozen estimated SNR | 15.56% (9.99–21.11%) | 13.33% (10.55–16.85%) | 0.491831 | 0.252212 |
| DAE, global | 9.44% (6.11–12.22%) | 10.74% (9.26–12.41%) | 0.493148 | 0.253223 |
| DAE, nominal-SNR oracle | 7.78% (2.78–13.89%) | 5.93% (2.77–9.63%) | 0.493148 | 0.253223 |
| DAE, frozen estimated SNR | 13.33% (8.33–18.89%) | 12.41% (9.07–16.12%) | 0.493148 | 0.253223 |

Unknown prevalence was 25%. Per-class AUROC and average precision are unavailable because each class contains one detection label. The per-class and per-SNR operating points remain available in the audit JSON.

The conditional bin boundaries were −9, −3, 3, 9, and 15 dB with exact edge values assigned to the upper bin. Each nominal-SNR calibration bin contained 90 windows from 90 independent groups. After excluding 20 out-of-range calibration estimates, the estimated-SNR bins contained 80, 82, 88, 76, 156, and 38 windows from 62, 65, 88, 76, 90, and 38 distinct groups, respectively. In the estimated variant, 29 of 720 test windows used the global threshold because the estimated SNR fell outside [−12, 18] dB. No test window triggered a sparse-bin or missing-estimate fallback. The thresholds were calibrated at a 10% nominal FPR target. Each observed FPR comes from the archived test decisions.

### Earlier revision

A separate earlier archive at `a6fafea05335b6d544c566e67fc8c24048f49357` has the same dataset fingerprint and raw-score rankings. Its estimated-SNR policy fit the −12 dB bin using 20 estimates outside its operating range. Its estimated-SNR recall/FPR was 13.89%/10.56% for AE and 11.67%/10.56% for DAE. Revision `311f4bc` aligned calibration membership with the inference range. Its global and nominal-SNR oracle metrics were identical to the earlier revision. The audit also replayed the earlier archive with `--legacy-unbounded-calibration`; all stored metrics, individual thresholds, and artifact checks passed.

## Score distributions and failure examples

![Residual-score boxplots for four modulations across six nominal SNR levels, showing strong SNR trends and substantial overlap within each level](audit/pilot-score-distributions.png)

Across the balanced test set, rank correlations between nominal SNR and residual were −0.963 for AE and −0.962 for DAE. Within individual SNR strata, AUROC ranged from 0.440 to 0.503 for AE and from 0.434 to 0.506 for DAE. At −12 dB, global-threshold AE recall and FPR were both 60.0%, while DAE recall was 56.7% and FPR 63.3%. All unknown detections made by global thresholds came from the −12 dB stratum. Under estimated-SNR calibration, recall rose alongside FPR. This pattern points to residual magnitude being strongly associated with noise conditions in this task. Within-bin separation remained weak even with oracle thresholds.

![Observed and reconstructed I traces in four archived misclassifications, shown alongside their aligned noiseless references](audit/pilot-reconstruction-errors.png)

The examples use the median absolute score-to-threshold margin within historical false positives at −12 dB and false negatives at +18 dB for each global condition. Both-channel MSEs underlie the scores and the panels depict I to keep the traces legible.

| Example | Case | Realized SNR | Input residual | Cut | Reference MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| `QPSK-0061:-12` | AE false positive | −12.39 dB | 0.37868 | 0.36465 | 0.12917 |
| `8PSK-0142:18` | AE false negative | 17.73 dB | 0.05337 | 0.36465 | 0.04356 |
| `16QAM-0050:-12` | DAE false positive | −12.28 dB | 0.41716 | 0.40407 | 0.04117 |
| `8PSK-0102:18` | DAE false negative | 17.32 dB | 0.06165 | 0.40407 | 0.05770 |

The DAE lowered pooled normalized reference reconstruction MSE from **0.08512 to 0.06601**, a **22.5%** reduction. Raw-score AUROC increased by only 0.00132. The noisy known 16QAM example illustrates the distinction. The reconstruction follows much of the aligned pre-noise waveform, while removing the noise increases the difference from the received input. The high-SNR 8PSK misses illustrate that recognizable pulse-shaped structure can yield small input residuals despite a held-out class.

The audit supports testing a known-label confidence score on fresh groups. The combination of shared pulse shaping and reconstruction objectives may let both networks approximate waveforms without preserving distinctions between close modulation families. A single pilot cannot establish how much the normalization, representation, or choice of 8PSK contributed independently. These pilot outcomes have informed method selection, so later uses of these same waveforms should be identified as development exploration.

## Later generator finding

A follow-up symbol-map invariant test detected that the historical QPSK expression added its `pi/4` offset to the real part of the exponent. The resulting symbol power was `exp(pi/2)` rather than unity. The paired simulation scales AWGN with reference power, and the received-RMS normalization analytically cancels constant gain in noiseless arithmetic. This limits the expected effect on normalized scores, while the physical QPSK map still violates the stated unit-energy assumption. The original windows, manifests, and replay values are preserved. The final independent study uses a corrected complex phase and a fresh dataset seed. Its archived engineering rehearsal records the earlier mapping and remains traceable to its separate freeze.
