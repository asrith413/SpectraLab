# SpectraLab V8: more training data and a two-model unknown detector

V8 passed its predeclared confirmation on three new synthetic seeds. Flagging a signal when either of two models finds it unusual caught 40.5% of unknown windows, against 37.7% for the stronger single model, at about the same false-alarm rate. The gain is small. Most 64QAM is still missed, detection is weak under Rayleigh fading, and nothing here was tested on RadioML or recorded signals.

## Confirmation result

The [plan](../configs/v8-pair-confirmation.json) fixed the setup, seeds and pass rules before the data was generated. Each seed used a new dataset and new model initialisation, with 96 test sources per signal type. The known types are BPSK, QPSK and 16QAM. The unknown types are 64QAM and 4PAM.

| Three seeds, 8,640 test windows | Current model | Symbol model | Pair | Pair minus current (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| All unknowns caught | 37.7% | 29.6% | 40.5% | +2.9 points [+1.7, +4.0] |
| 64QAM caught | 12.2% | 23.5% | 15.8% | +3.6 points [+1.6, +5.5] |
| 4PAM caught | 63.1% | 35.6% | 65.3% | +2.1 points [+0.9, +3.4] |
| Known signals wrongly flagged | 10.9% | 10.4% | 10.7% | −0.2 points [−0.9, +0.6] |
| Raw-score AUROC | .720 | .680 | .761 | |
| Known-class accuracy | 79.1% | 81.3% | 80.3% | |

| Pass rule | Required | Observed |
| --- | --- | --- |
| Gain in unknowns caught | lower bound above 0 | +1.7 points |
| Gain in 64QAM caught | lower bound above 0 | +1.6 points |
| Change in 4PAM caught | at least −5 points | +2.1 points |
| Pair false-alarm rate | at most 12% | 10.7% |

The intervals resample whole test sources within each seed and signal type. They do not cover variation from retraining. The pair caught more unknowns than the current model on each of the three seeds.

Results at 6 dB and above depend strongly on the channel:

| Pair, 6 dB and above | 4PAM caught | 64QAM caught | Known wrongly flagged | Known-class accuracy |
| --- | ---: | ---: | ---: | ---: |
| AWGN | 98.6% | 24.7% | 4.2% | 99.5% |
| Rician | 94.4% | 20.1% | 5.8% | 98.8% |
| Rayleigh | 94.4% | 21.2% | 23.4% | 90.0% |

Under Rayleigh fading, known signals are flagged about as often as 64QAM. The 10% false-alarm target holds on average over channels, not within each one.

## What changed from V7

1. **Fresh training signals.** `online_sources` draws new sources every epoch. Validation, calibration and test signals stay fixed.
2. **Outlier exposure.** Training also includes 8PAM and 32QAM, with a loss that pushes their class probabilities toward uniform. The code refuses to use a known or evaluated type for this.
3. **Cutoffs per noise level.** Each cutoff is fitted on known calibration windows in one estimated-SNR range. SNR is estimated from out-of-band power, with no label or trained model.
4. **Longer windows.** 512 samples instead of 128.
5. **Symbol-strength input.** One of the two models also receives 19 amplitude measurements, taken after matched filtering and blind symbol timing.
6. **Pairing.** Each model's softmax score becomes a rank among known calibration windows at the same noise level. The larger rank is the pair score, and its cutoffs are then refitted to the 10% target.

Items 3 and 5 rely on the simulator's bandwidth, pulse shape and symbol rate. The code rejects them for datasets that the V3 generator did not make. Every new option is off by default.

## Development pilots

These runs used two seeds and guided the design, so they are not independent evidence. Values are two-seed averages with the softmax score.

| Step | Known accuracy | Unknowns caught | 4PAM | 64QAM | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh data, 128 samples, single cutoff | 75% | 10% | 10% | 10% | 10% |
| Add outlier exposure (8PAM, 32QAM) | 73% | 19% | 29% | 10% | 10% |
| Add cutoffs per noise level | 73% | 38% | 60% | 15% | 11% |
| Use 512 samples | 79% | 36% | 64% | 8% | 10% |
| Pair with the symbol model | 80% | 40% | 64% | 15% | 10% |

The pilot pair gained about 7 points on 64QAM. The confirmation gained 3.6, so the confirmation figures are the ones to quote.

Several attempts did not help:

- **Better known-class accuracy did not improve unknown detection by itself.** Fresh data raised accuracy from 50% to 75% at equal training steps, while softmax AUROC fell from .61 to .49.
- **Exposure to unrelated types did not help.** With 8PSK and 16PSK instead, AUROC stayed at .48. The benefit came from types related to the test unknowns.
- **Longer windows alone did not reveal 64QAM.** At 512 samples both pilot models assigned every clean 64QAM window to 16QAM.
- **Matched filtering alone did not help.** A model trained directly on 16QAM against 64QAM at 512 samples reached AUROC .79 on raw input and .74 on filtered input. The same check reached about .6 under Rayleigh fading. It used 64QAM labels for diagnosis only, and no detector was trained on them.
- **The older hybrid descriptors did not add to the symbol input.** Their 64QAM gain was smaller and unclear on one of two seeds.

## Limits

- The pair detects types related to its exposure types. It was tested on two unknown types, and general unknown detection has not been shown.
- All evidence is synthetic. The generator, bandwidth and symbol rate match between training and test.
- The three-seed confirmation compares the pair with the 512-sample model. It does not confirm the size of the gain over V7 or over the 128-sample pilots, which used different protocols.
- The pair needs two models, so it costs about twice the computation. Latency was not measured.
- The confirmation ran from a folder without Git history. The [lock](benchmarks/v8/confirmation-lock.json) records checksums of the plan and code instead of a commit.
- The larger matrix in [v8-scaled-matrix.json](../configs/v8-scaled-matrix.json) has not been run. It covers fresh training data only and does not include the confirmed pair.

The clearest next step is echo correction for multipath channels. RadioML or recorded signals would need a noise estimate and symbol timing that do not assume the simulator's settings.

## Reproduce

Run from the repository root with an unused output directory. The six CPU trainings took about 40 minutes with four workers on a 12-thread computer.

```sh
uv sync --frozen
uv run python -m scripts.run_v8_pair configs/v8-pair-confirmation.json artifacts/v8-pair-replay
```

The runner locks the plan and code, trains both models on every seed, and writes `results.json` only when all of them finish. Changing the plan or the locked code requires a new output directory. The recorded results are in [confirmation-results.json](benchmarks/v8/confirmation-results.json). The trained models and their per-window predictions are in `evidence/SpectraLab_V8_Models.zip`.
