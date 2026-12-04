# Verification results

The evaluated seed-42 CPU pilot used 3,060 windows. Training used 1,440 windows, validation used 360, known-only calibration used 540, and final testing used 720. The final set contains 180 held-out 8PSK windows and 540 known windows, with the same nominal SNR mixture.

| Condition | Unknown recall | Observed known FPR | Raw-score AUROC |
| --- | ---: | ---: | ---: |
| AE, global | 10.0% | 10.2% | 0.492 |
| AE, nominal SNR | 8.9% | 7.0% | 0.492 |
| AE, estimated SNR | 15.6% | 13.3% | 0.492 |
| DAE, global | 9.4% | 10.7% | 0.493 |
| DAE, nominal SNR | 7.8% | 5.9% | 0.493 |
| DAE, estimated SNR | 13.3% | 12.4% | 0.493 |

The calibration target is 10% nominal known FPR. These raw-score results show little separation on this synthetic fold. The increase in recall for estimated-SNR calibration accompanies more false flags. The application reports observed FPR alongside recall.

## Checks performed

- Eight scientific/API tests passed from the locked Python environment. They covered grouped splits, the paired normalization rule, noise scaling, calibration, import validation, authorization, launch idempotency, attempt fencing, event replay, immutable evaluation, and export parity.
- Two Chromium Playwright workflows passed. The first inspected a real waveform, changed noise, explored a threshold, and checked keyboard navigation and horizontal overflow at desktop, 840 px, and 375 px widths. The second imported a numeric dataset for inspection, generated a new grouped training dataset, trained two-epoch detectors, refreshed job state, saved a real analysis, and downloaded a report.
- TypeScript and the Next.js production export passed. A fresh OpenAPI export matched the committed snapshot.
- The portable model and PyTorch produced identical decisions and classifier outputs for 72 example/bundle combinations. The largest absolute difference was 0.000000028 in reconstruction score and 0.0000012 dB in SNR estimate.
- The portable forward-pass diagnostic across those 72 cases on the build host measured about 14 ms median and 30 ms p95 after reading the weights. These timings describe the local Node runtime and exclude plot rendering, page loads, and HTTP.
- The frozen PDF was verified as a seven-page readable report. The CSV, JSON, and PDF derive from the archived evaluation.

The executable workspace verification used SQLite, an in-process CPU dispatcher, and local filesystem artifacts. Production Supabase, PostgreSQL, Redis/Celery, and private S3 integrations require deployment environment testing. GPU training, batch inference, and browsing unwindowed long recordings are outside the implemented CPU workflow. Imported RadioML can be inspected, and the pilot evaluates controlled synthetic data.

## Completion release

See [the historical audit](pilot-audit.md) for replay of the frozen 8PSK scores and checkpoints. See [the independent CPU study](confirmation-study.md) for the corrected phase map, new three-seed by three-holdout matrix, negative findings and paired source-bootstrap comparisons.

In completion checks, 14 Python tests passed and the OpenAPI snapshot matched a clean export. The extracted research archive matched 90 frozen file checksums. Every metric value checked across its 891 long-form CSV rows matched the frozen JSON. The 14-page PDF rendered from the same results.

A separate bounded CPU job ran through PostgreSQL 17.12, Redis 7.4.7, FastAPI, a separate Celery prefork worker and outbox dispatcher, Nginx 1.26.3, and a shared filesystem. A disposable HTTPS JWKS service issued two ES256 test identities under production-mode verification. The test exercised distinct workspace boundaries, expiry, SSE replay through the proxy, worker loss and retry, broker downtime and recovery, persisted cancellation, report and batch exports, and reopening data after API and worker restart. A repeat through the final backend sources measured an 8.2 ms first SSE line and a 15.4 ms inference on that local stack. The earlier observed times were 6.9 ms and 21.9 ms, respectively. Those measurements do not describe an Internet deployment.

The local release checks used Linux CPU only. Hosted backend infrastructure and live Supabase or S3 provider acceptance require the environment described in [production deployment](production.md).

Four Chromium Playwright scenarios passed in the final static build. They covered the real browser detector, responsive widths of 1440, 768 and 390 px, keyboard focus and Escape, reduced motion and dark-theme contrast, dataset upload and run refresh, saved-analysis reopening, bounded batch and CSV/JSON/PDF exports, independent-study controls and paired rates, and backend disconnection with a working retry. Managed preview also rendered the actual waveform, reconstruction overlays, decision inspector and v2 study results. Primary light-theme text and controls were checked at contrast ratios from 4.75:1 to 16.03:1.
