# Implementation status

The starting checkout was `f1ed08cefb574d8ae9aa075708bb90c81c5a4ee6`. It matched the existing private Site source and its static export. The initial Python suite passed eight tests. The frozen pilot replay reproduced all six published operating points before the new comparison was developed.

| Requirement | Status | Evidence | Remaining action and completion criterion |
| --- | --- | --- | --- |
| Historical pilot traceability | Verified | `docs/pilot-audit.md`, diagnostic plots, replay script, 11 matching artifact digests, recomputed pooled and stratified values | Historical artifacts remain available. |
| Matched AE/DAE and CNN confidence | Verified | Shared `packages/rf_core/core.py` harness, nine declared conditions, confidence inference parity, unchanged raw-score rankings across threshold policies | All declared methods and policies appear in frozen results. |
| Fresh independent confirmation | Verified | Corrected v2 symbol map, new data seed, separately frozen sources, 9 completed training runs, 81 model/policy evaluations, grouped and paired uncertainty | `docs/confirmation-study.md` and the study archive identify the protocol, source and artifact digests. |
| Controlled corpus and supplementary benchmarks | Partial | Sample rate, unit-energy mapper, pulse, noise and immutable partitions are tested. The original 8PSK pilot and engineering rehearsal remain recorded. | A distinct RadioML or real-capture evaluation requires a legally available dataset with its actual metadata. |
| Workspace CRUD and bounded inference | Verified locally | API tests with separate signed users, immutable saved input snapshots, batch jobs and authorized result downloads | Verify again with the deployed identity provider and real memberships. |
| PostgreSQL, dispatch, retries and privacy | Verified locally | `tests/stack_smoke.py` exercises PostgreSQL, Redis, Celery, Nginx, FastAPI, and two signed identities. Durable publication, broker loss, worker loss, replay, cancellation, and reopening after restart ran successfully. | Confirm the same activity from the deployed Site against authorized live dependencies. |
| S3 artifact implementation | Implemented but provider unverified | `services/api/storage.py` verifies checksums and uses conditional object creation. Local stack used the shared persistent filesystem. | Validate the chosen S3-compatible provider's conditional writes and permissions through a real hosted run. |
| Reports and metrics parity | Verified locally | CSV/JSON/PDF checks, 891 exported study rows compared to frozen JSON, 90 archived file digests checked after extraction | Hosted download authorization is part of the hosted acceptance run. |
| Detection Lab, analysis reopening and study UI | Verified locally | Managed browser review and Playwright desktop, tablet and mobile tests. Pages show score direction, separate SNR values, calibration support, scope and provenance. | Site access remains private. A hosted analysis requires the deployed API. |
| Hosted API, auth and CPU worker | Externally blocked | The existing private frontend uses static hosting. No authorized persistent Python compute or Supabase project were connected for this deployment. | Connect an existing authorized compute and identity environment with the settings in `docs/production.md`. Gate is an authenticated experiment that survives refresh and produces a downloadable frozen report. |
| GPU | Unexecuted | CPU is the implemented and verified compute profile. | A real completed GPU run would be required to establish support. |
| Effective unknown detection | Study complete, efficacy unestablished | Both reconstruction models rank near chance; CNN ranking varies by holdout. The full matrix remains visible. | Any efficacy claim needs a predeclared fresh study and a deployment-relevant corpus. |

The frontend retains Next.js App Router, strict TypeScript, its custom accessible React UI and design tokens, Tailwind CSS, Lucide, and lazy Plotly. The existing React form and fetch patterns remain in place. The backend retains FastAPI, shared PyTorch science, PostgreSQL, Celery, Redis, and optional S3. There is no framework migration.

## Execution record

1. The historical metrics were replayed and audited from frozen inputs.
2. The matched harness and supervised confidence baseline were added. The symbol-energy test caught an inherited QPSK mapping error. The v1 engineering rehearsal was kept, and the final v2 study was frozen with the corrected mapper and fresh source seed.
3. The v2 matrix was executed. The study view and reports read the same evaluated records.
4. The local production-mode stack, browser workflows, API contracts, and artifact exports were checked. The private frontend release uses the existing Site identity.
