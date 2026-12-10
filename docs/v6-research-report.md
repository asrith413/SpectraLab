# SpectraLab V6 research report

The V5 signal-feature model passed V6 confirmation on all three nominal combined synthetic seeds after calibration to a 10% known false-positive rate (FPR). On separate RadioML confirmation blocks it recalled 4.43% of 64QAM windows versus 20.05% for recalibrated SpectraNet-V3. Clean and shifted channels also produced excessive synthetic false alarms. Keep the model experimental and retain the application default.

## Lineage and replay

[Draft PR #4](https://github.com/asrith413/SpectraLab/pull/4) was open, with head `afec1f56f7230fedb410333e0f9b61770c937b85`. V6 branches from that commit. V5 evidence archive SHA-256 is `1038e62e13e7552db86bcf12c327474a6fb7ab75c0820d6f5ca3970afe7ff553`. Six indexed payloads verified. CPU replay reproduced the saved rates, cutoffs, intervals, per-SNR results and gate decisions. Timing was remeasured.

| V5 seed | Overall recall gain | 256QAM recall gain | Signal-feature false alarms | Gate |
| --- | ---: | ---: | ---: | --- |
| 193 | +6.16 pp | +6.77 pp | 93/1,152 | Pass |
| 197 | +8.94 pp | +8.33 pp | 139/1,152 | Fail |

The 12% cap allows at most 138 false alarms among 1,152 known windows. The logistic classifier uses the V5 amplitude quantiles and differential-phase statistics. The training-only scaler, known classifier and distance model operate on the same features as V5. Higher raw scores indicate stronger unknown evidence. The cutoff is the known-only higher quantile and the decision uses strict greater-than. Synthetic comparisons use existing SpectraNet. RadioML comparisons use SpectraNet-V3. The evidence records checkpoints, manifests, I/Q and group fingerprints, raw scores and fitted cutoffs.

## Selection and independent screen

The [calibration protocol](../configs/v6-calibration.json) was committed before scoring candidates. Each seed has 192 fit, 180 known-only calibration and 384 scored waveform sources. Numeric source IDs include partition domains. All six SNR windows and every impairment variant of a waveform stay together. Gate limits apply per seed to combined conditions. The required overall and near-family gains are 5 and 3 points. Observed known FPR must be at most 12%, known macro F1 and PSK recall may fall by at most 2 points, and CPU inference latency must be at most 1.5× the parent.

Selection seeds 202612223 and 202612227 gave 87/106 false alarms at 10%, 80/100 at 9%, and 61/94 at 8% (each count out of 1,152). Overall proxy recall gains were +6.68/+5.73, +5.47/+5.30, and +3.56/+4.60 points, respectively. The 10% and 9% policies passed on both seeds. The frozen selection rule favored the higher mean overall proxy recall, so 10% was locked before screening.

| Independent screen seed | False alarms | Overall proxy recall | 256QAM recall | Paired gains, overall / 256QAM |
| --- | ---: | ---: | ---: | ---: |
| 202612233 | 119/1,152 (10.33%) | 10.68% | 10.42% | +7.73 / +7.29 pp |
| 202612239 | 112/1,152 (9.72%) | 11.46% | 12.50% | +8.33 / +9.11 pp |
| 202612241 | 138/1,152 (11.98%) | 14.32% | 16.15% | +11.55 / +11.20 pp |

For seed 233, the grouped bootstrap FPR interval was 8.25–12.41% conditional on the fitted cutoff. The empirical 2.5–97.5% ranges from calibration refits on 30 and 120 known groups were 6.34–13.55% and 9.29–12.15%, on the fixed screen. The full 180-group cutoff gave 10.33%. The evidence includes 60-group refits, cutoff variation and the other seeds. Raw AUROC ranks scores independently of the operating cutoff.

## Channel sensitivity

At the locked operating point, mean signal-feature FPR on matched screen sources was 97.74% for clean, 48.00% for noise, 99.31% for timing error, 97.74% for phase, 97.40% for frequency offset, 24.13% for isolated multipath, and 10.68% for the nominal combined condition. Held-out combined channels A and B gave 34.09% and 62.12%. The evidence includes the parent, per-class FPR, per-SNR rates and the known class assigned to each accepted proxy. These results reflect calibration under a combined condition and show poor transfer even to clean inputs.

Isolated multipath exceeded the cap. The original mixing trigger required multipath to exceed clean FPR by five points, so V6 registered a separate equal-budget diagnostic on fresh seeds 202612243 and 202612245. Replacing half of 180 known calibration groups with independent multipath groups reduced multipath FPR from 16.15% and 20.31% to zero, and combined FPR from 9.03% and 10.85% to zero. Combined unknown recall also fell from 10.16% and 10.59% to zero. Clean FPR remained 51.04% and 57.81%. The mixed policy stayed outside candidate selection. The held-out profile and paired results are in the evidence. No feature change or GPU training was run.

## RadioML transfer before confirmation

RadioML 2016.10a is simulated. Archive blocks are surrogate groups with 16 adjacent indices per modulation and SNR. Calibration used 1,440 known windows from 90 groups. Evaluation used 3,840 windows from 240 groups. Both index ranges were unused by the prior V3–V5 evaluations. The overlap audit found zero exact duplicate or checked stride-overlap matches. The known mapping was BPSK, QPSK and 16QAM. Evaluation unknowns were 64QAM and 4PAM. Both models used the recorded unit-RMS normalization and exact class mapping. Neither received external weight updates. No inference-time quality signal was validated, so all cutoffs were global.

| Model and cutoff | Known FPR | Unknown recall | 64QAM recall | Known macro F1 | AUROC | FPR at +18 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SpectraNet-V3, synthetic frozen | 12.85% | 42.77% | 24.48% | 49.14% | .755 | 10.94% |
| SpectraNet-V3, external known-only | 11.55% | 39.97% | 20.70% | 49.14% | .755 | 10.16% |
| Signal features, synthetic frozen | 65.36% | 76.24% | 80.34% | 41.83% | .610 | 98.96% |
| Signal features, external known-only | 9.85% | 25.85% | 4.95% | 41.83% | .610 | 23.44% |

## Frozen confirmation

The [freeze record](../configs/v6-confirmation-freeze.json) was committed before the reserved waveform seeds were generated or scored. It fixes the seed-223 training fit, score direction, parent checkpoint hashes, group fingerprints and 10% calibration rule. A one-use marker was created before scoring. Known-only calibration was independent in each confirmation seed. The original reserved seed 202612211 and two additional seeds used unseen 64QAM, 4PAM and 16APSK. Confirmation data were excluded from method selection. The external confirmation used additional disjoint archive blocks with 576 calibration windows from 36 surrogate groups and 1,920 evaluation windows from 120. No exact or checked stride overlaps were found.

| Confirmation | Signal false alarms | Overall recall, parent → signal | 64QAM, parent → signal | 64QAM gain and grouped 95% CI | Macro F1, parent → signal |
| --- | ---: | ---: | ---: | ---: | ---: |
| 202612211 | 137/1,152 (11.89%) | 11.28% → 20.23% | 3.91% → 11.46% | +7.55 pp [3.39, 11.98] | 39.14% → 54.98% |
| 202612251 | 111/1,152 (9.64%) | 9.81% → 19.53% | 4.69% → 14.84% | +10.16 pp [4.69, 16.15] | 42.51% → 58.39% |
| 202612257 | 120/1,152 (10.42%) | 13.98% → 23.44% | 5.47% → 17.71% | +12.24 pp [6.51, 18.23] | 42.83% → 63.17% |
| RadioML, external cutoffs | 105/1,152 (9.11%) | 36.07% → 23.57% | 20.05% → 4.43% | −15.63 pp | 48.30% → 44.05% |

Synthetic candidate AUROC was .563/.582/.582, AUPRC .587/.609/.619 and OSCR .310/.341/.365. Parent values were .497/.504/.505, .498/.502/.526 and .233/.260/.247. On RadioML confirmation, signal and parent AUROC were .599 and .752, AUPRC .531 and .671, and OSCR .271 and .394. RadioML confirmation parent FPR was 93/1,152 (8.07%). Signal FPR at +18 dB was 18.23%. The evidence contains paired intervals and exact counts by seed, modulation, SNR and channel. Confirmation clean FPR was 95.83–98.44%, and shifted profiles reached 60.94%. Synthetic median CPU compute latency was 0.183–0.189 ms per window versus 1.032–1.131 ms for the parent, including normalization, features and scoring. Acquisition time is separate.

## Reproduction and verification

CPU work covered two V5 replays, six policy-by-seed selection comparisons, three independent screen seeds, two equal-budget diagnostic seeds, three synthetic confirmation seeds and two separate RadioML partition pairs. Approximate CPU wall times were 14 s for selection, 40 s for screening, 22 s for RadioML transfer and 44 s for confirmation. No new GPU trials. The evidence ZIP holds JSON reports, cutoffs, fit and partition fingerprints, bootstrap summaries and compact NPZ predictions. Rates and ranking metrics used all test scores after lock. The [capture protocol](v6-ota-capture-protocol.md) and validator are ready for a documented window-to-session mapping or an authorized receiver and capture facility. Physical recording independence remains unverified.

With the pinned local checkpoints and RadioML archive available, run from the repository root. Select a fresh output directory for a replay. For the completed confirmation, use the shipped prediction and freeze evidence to audit the results without reopening the reserved set.

```bash
source .venv/bin/activate
checkpoints=artifacts/v3-primary-cuda
archive=artifacts/v3-radioml-source/RML2016.10a.tar.bz2
out=artifacts/v6-replay
python -m scripts.evaluate_v5_signal_replication configs/v5-development.json configs/v5-signal-replication.json configs/v5-confirmation-sealed.json "$checkpoints" artifacts/v5/signal-replay.json
python -m scripts.evaluate_v6_calibration select configs/v6-calibration.json "$checkpoints" "$out"
python -m scripts.evaluate_v6_calibration screen configs/v6-calibration.json "$checkpoints" "$out"
python -m scripts.evaluate_v6_multipath configs/v6-calibration.json configs/v6-multipath-diagnostic.json "$checkpoints" "$out"
python -m scripts.evaluate_v6_external configs/v6-calibration.json "$checkpoints" "$archive" artifacts/v3-radioml-data/test.npz "$out"
python -m scripts.evaluate_v6_confirmation freeze configs/v6-calibration.json configs/v6-confirmation.json "$checkpoints" "$archive" "$out"
```

The one-use confirmation evaluator requires the frozen record and prior screen and transfer receipts in the same directory. The completed run used the corresponding `evaluate` stage once. Python tests, API contract check, frontend typecheck and production build passed locally.
