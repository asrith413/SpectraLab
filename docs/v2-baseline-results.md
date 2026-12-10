# SpectraLab V2 baseline results

The baseline at `6a10317` passed 15 Python tests and the locked frontend type check and production build. The GitHub Actions run triggered by the baseline on `main` also passed the Playwright suite. [Baseline CI](https://github.com/asrith413/SpectraLab/actions/runs/48559932966)

The existing CPU smoke configuration trained AE, DAE, the SNR estimator and the classifier for two epochs each. It evaluated 360 test windows after fitting thresholds on 270 known calibration windows. Its dataset fingerprint was `b6d8dc780dab60f2c4765929f29d6f2833fdbb9e5dd58b0ef5d78760f209e77c`.

The [frozen confirmation report](confirmation-study.md) provides the historical open-set reference. The [classifier benchmark](classifier-benchmark.md) documents 38.95% original CNN accuracy and 66.67% residual CNN accuracy on a different synthetic split and evaluates known classes only. Compare V2 score methods on the matched new split.
