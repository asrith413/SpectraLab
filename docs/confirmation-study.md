# Independent CPU evaluation

The earlier 8PSK pilot motivated this study. Its frozen results and artifacts remain available. See [historical pilot audit](pilot-audit.md).

## Frozen protocol

`configs/confirmation-cpu-v2.json` defines nine CPU runs. Each run trains for eight epochs with the same budgets for both reconstruction objectives. It fits one known-class classifier and one SNR estimator. All nine scoring and threshold combinations share inputs, partitions, and the 10% nominal known false-positive target.

- Known modulations are BPSK, QPSK, and 16QAM. Test holdouts are 4PAM, 16PSK, and 64QAM. The three holdouts were absent from the 8PSK pilot.
- The same 1440 training windows, 360 validation windows, and 864 known calibration windows are used for each run. Each known class contributes 80, 20, and 48 independent source groups respectively.
- Each run evaluates 768 windows from 128 test groups. Ninety-six groups are known and 32 belong to the held-out class. There is one window for each source at each of six nominal SNR levels (−12, −6, 0, 6, 12, and 18 dB). Unknown prevalence is 25%.
- Known test groups are shared across holdouts and windows are reused across training seeds. Reported run averages and ranges are descriptive. Paired source bootstrap comparisons use the same test groups within each run, with 1,000 replicates against AE + global.
- The freeze records development and separately sealed test arrays, split metadata, exact score definitions, Git revision, and SHA-256 digests before training. The run process fits models on development data, fits thresholds on independent known calibration, and then verifies and opens the held-out test array.

Known-class CNN confidence is supervised. It uses `1 − max softmax(known-class logits)` as its anomaly score. The score reports low confidence among trained classes. AE and DAE use received-to-reconstruction MSE. Reference reconstruction MSE describes the quality of an aligned denoised waveform.

| Candidate and policy | Mean unknown recall | Mean observed known FPR | Mean raw-score AUROC |
| --- | ---: | ---: | ---: |
| AE, global | 11.0% | 10.8% | 0.499 |
| AE, nominal SNR | 10.6% | 10.2% | 0.499 |
| AE, estimated SNR | 10.6% | 12.8% | 0.499 |
| DAE, global | 10.5% | 10.3% | 0.497 |
| DAE, nominal SNR | 9.8% | 10.0% | 0.497 |
| DAE, estimated SNR | 10.0% | 12.4% | 0.497 |
| CNN confidence, global | 9.9% | 8.0% | 0.517 |
| CNN confidence, nominal SNR | 10.8% | 8.9% | 0.517 |
| CNN confidence, estimated SNR | 10.4% | 8.4% | 0.517 |

Both residual rankings remain near chance. The CNN's raw-score AUROC ranges from 0.384 to 0.651 across runs. Its means by holdout are 0.438 for 4PAM, 0.553 for 16PSK, and 0.559 for 64QAM. Mean known-class accuracy is 39.2% across the fixed three-class test distribution, which limits what can be concluded from this confidence baseline. AE and DAE estimated-SNR thresholds raised observed FPR to 12.8% and 12.4% at the 10% target. Their recall remained around 10%. The nominal-SNR conditions use simulator-provided labels.

DAE reduces mean reference MSE from 0.08830 to 0.07086, approximately 19.8%. Its mean raw-score AUROC is 0.497 versus 0.499 for AE. The preregistered matrix retains all findings and does not promote a detector. Real-capture generalization and a RadioML evaluation remain separate experiments.

## Engineering rehearsal

The earlier v1 matrix completed using the inherited QPSK expression. The later symbol-energy test detected a real-valued gain at the intended phase offset. Its v1 freeze, metrics, exports, and raw scores are retained under `engineering_rehearsal/` in the study archive. The final v2 matrix corrects the mapping, uses a fresh dataset seed (202611261), and fixes the experimental settings before the new data is opened for evaluation.

## Export and replay

`public/study/summary.json` is the website data, with all per-class and per-SNR values, condition definitions, independent group counts, null reasons, and paired intervals. `public/study/metrics.csv` exports long-form values. `public/study/report.pdf` summarizes the frozen JSON. The complete study archive retains development/test data, individual run directories, calibration, weights, scores, manifests, and training logs. Extract its tar archive with `tar -xzf SpectraLab_Confirmation_Artifacts.tar.gz` to preserve hard links for byte-identical files shared across run directories.

Study revision `d3254d137ff7550d6f78f593a107e5b5b6c518c6`. Protocol SHA-256 `b850c7239b52752df62514a9e23ace2272266c3ac72fcdbf1498eb27379876f3`. Freeze SHA-256 `1ebfa72518daa03cfe7de5cb91e2189f9d5feab3d6aa853df53420699c1f6b43`.
