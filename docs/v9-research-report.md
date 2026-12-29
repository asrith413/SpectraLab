# SpectraLab V9: detecting unknown types by symbol-pattern fit

V9 failed its predeclared confirmation. It passed five of six rules and missed one: under Rayleigh fading it wrongly flagged 16.2% of clean known signals, against a limit of 15%. It caught far more unknown signals than the V8 pair at about the same overall false-alarm rate, including two types that were never used in training. All of the evidence is synthetic.

## Method

The V8 pair looks for unusual classifier output. V9 instead checks whether a signal fits the type it was given.

1. **Name the type.** The two V8 classifiers are averaged and the most likely known type is assigned.
2. **Recover the symbols.** A matched filter and blind timing give one set of symbols. A second set comes from blind echo correction, which removes carrier drift and then finds the short filter whose output looks least like noise. It is not told the channel or the signal type.
3. **Measure the misfit.** Each set is compared with the ideal symbol pattern of the assigned type. The smaller remaining error is the misfit.
4. **Compare like with like.** The misfit becomes a rank among known calibration windows with the same estimated noise level, echo strength and assigned type.
5. **Decide.** A window is flagged when its rank is above the cutoff for its noise level, set for a 10% false-alarm target.

The misfit uses only the known patterns, and no unknown type is used to fit a cutoff. The two classifiers were still trained with 8PAM and 32QAM as extra types, as in V8. The code is in [pattern_fit.py](../packages/rf_core/pattern_fit.py).

## Confirmation result

The [plan](../configs/v9-pattern-confirmation.json) and code were committed before any of the test signals were generated. The six trained V8 confirmation models were reused, so no training was needed. They had no part in the V9 design.

| Three new seeds, 24,192 test windows | V8 pair | V9 pattern misfit | Change (95% interval) |
| --- | ---: | ---: | ---: |
| 64QAM caught | 13.1% | 39.4% | +26.3 points [+24.2, +28.4] |
| 4PAM caught | 63.3% | 59.4% | −3.9 points [−5.8, −2.0] |
| 8PSK and 16PSK caught (never used in training) | 9.6% | 46.7% | +37.2 points [+35.5, +38.9] |
| Known signals wrongly flagged | 9.6% | 10.0% | +0.4 points [−0.5, +1.4] |
| Raw-score AUROC, known against 64QAM and 4PAM | .762 | .752 | |
| Known-class accuracy (same classifiers) | 80.5% | 80.5% | |

| Pass rule | Required | Observed | Passed |
| --- | --- | --- | --- |
| Gain in 64QAM and 4PAM together | lower bound above 0 | +9.8 points | yes |
| Gain in 64QAM | lower bound above 10 points | +24.2 points | yes |
| Gain in 8PSK and 16PSK | lower bound above 10 points | +35.5 points | yes |
| Change in 4PAM | at least −5 points | −3.9 points | yes |
| False alarms overall | at most 12% | 10.0% | yes |
| False alarms in every channel at 6 dB and above | at most 15% | **16.2%, Rayleigh** | **no** |

The intervals resample whole test sources within each seed and signal type. They do not cover variation from retraining.

Results at 6 dB and above, shown as V8 pair → V9:

| Channel | 64QAM caught | 4PAM caught | 8PSK and 16PSK caught | Known wrongly flagged |
| --- | ---: | ---: | ---: | ---: |
| AWGN | 23.8% → 85.2% | 96.2% → 99.8% | 0.0% → 99.4% | 2.7% → 1.3% |
| Rician | 13.5% → 65.6% | 94.3% → 92.7% | 2.2% → 87.0% | 5.5% → 12.2% |
| Rayleigh | 15.5% → 46.4% | 92.5% → 68.9% | 28.0% → 59.3% | 19.4% → 16.2% |

Rayleigh false alarms were lower than V8's, but they still missed the limit that was set in advance. The limit has not been changed.

## Development ablation

These runs used two earlier seeds and guided the design, so they are not independent evidence.

| Two-seed average | 64QAM | 4PAM | 8PSK and 16PSK | False alarms |
| --- | ---: | ---: | ---: | ---: |
| V8 pair | 14.6% | 62.8% | 7.9% | 10.3% |
| V8 pair with echo-strength groups | 25.9% | 61.5% | 6.3% | 10.3% |
| Pattern misfit without echo-strength groups | 21.0% | 62.9% | 53.8% | 9.9% |
| **Pattern misfit with echo-strength groups** | 40.0% | 60.4% | 47.8% | 8.8% |
| Pattern misfit combined with the V8 pair | 30.4% | 64.4% | 38.7% | 9.5% |

## Limits

- **It is worse than V8 on 4PAM.** Under Rayleigh fading at 6 dB and above, 36.5% of 4PAM windows are named 16QAM. The dense 16QAM pattern fits almost anything, so only 14.8% of those are flagged.
- **False alarms rose under Rician fading,** from 5.5% to 12.2% at 6 dB and above.
- **Noise still defeats it.** At 0 dB and below it catches 13.1% of 64QAM, close to the false-alarm rate. AUROC over all noise levels did not improve.
- **It relies on the simulator's settings:** pulse shape, 4 samples per symbol, bandwidth and a small carrier offset. It cannot run on RadioML or recorded signals as written.
- **Four unknown types were tested.** That is not evidence that it detects any unknown signal.
- **It needs 512-sample windows and two classifiers.** Latency was not measured.

The clearest open problem is false alarms under strong echoes. Tests on recorded signals would come after removing the dependence on simulator settings.

## Reproduce

Run from a Git checkout with a clean copy of the plan and code. The trained models are in `evidence/SpectraLab_V8_Models.zip`.

```sh
uv sync --frozen
mkdir -p artifacts
unzip evidence/SpectraLab_V8_Models.zip -d artifacts
uv run python -m scripts.run_v9_confirmation configs/v9-pattern-confirmation.json artifacts/v8-pair-confirmation artifacts/v9-replay
```

On Windows, use `Expand-Archive evidence\SpectraLab_V8_Models.zip artifacts` in place of the `unzip` line. The recorded run is in [confirmation-results.json](benchmarks/v9/confirmation-results.json) and its checksums are in [confirmation-lock.json](benchmarks/v9/confirmation-lock.json). The per-window decisions are in `benchmarks/v9/flagged-windows.npz`.
