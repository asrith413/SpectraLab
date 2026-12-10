# Production deployment and recovery

The existing SpectraLab Site serves a static Next.js export. Its owner-private access gate and Supabase application sign-in are independent. The application API validates the authenticated subject from a Supabase JWT and uses a PostgreSQL membership record for each workspace request. Hosted experiments require an HTTPS FastAPI origin and persistent compute and storage.

## Configure the runtime

Use one persistent Linux service or container for the API, one for the dispatcher, and one or more CPU workers with one CPU job per worker process. Start with 3 CPU cores and 4 GiB for the CPU worker. PostgreSQL, Redis, and artifact storage should remain on a private network. Use the image in `infra/api.Dockerfile` for each backend process. The local Compose example uses a registered migration service, shared artifact volume, Nginx, and local PostgreSQL and Redis.

Inject the following into the API, dispatcher, migration process, and workers using the compute provider's environment and secret stores. `.env.production.example` documents the names and placeholders.

| Variable | Value |
| --- | --- |
| `SPECTRA_ENV` | `production` |
| `SPECTRA_EXECUTOR` | `celery` |
| `SPECTRA_DEV_IDENTITY` | `0` |
| `SPECTRA_DATABASE` | PostgreSQL SQLAlchemy URL using `postgresql+psycopg://`. URL-encode the password and use the provider's required TLS options. |
| `SPECTRA_REDIS` | A private Redis `redis://` or `rediss://` URL, including any required credentials and database index. Use TLS, `ssl_cert_reqs=required`, and the provider's CA for production `rediss://`. |
| `SPECTRA_SUPABASE_URL` | The HTTPS Supabase project origin, for example `https://PROJECT_REF.supabase.co`. Configure an ES256 or RS256 JWT signing key in that project. |
| `SPECTRA_AUTH_AUDIENCE` | `authenticated` for standard Supabase user access tokens. |
| `SPECTRA_ORIGINS` | Your exact web origin, without a path or trailing slash. For example, `https://spectralab.example`. |
| `SPECTRA_ARTIFACTS` | A writable staging directory, also the persistent artifact root if the S3 adapter is disabled. A filesystem deployment must mount the same persistent path on the API and every worker. |
| `SPECTRA_S3_BUCKET` | Optional name of an existing private bucket. Enable S3 only after validating provider support for conditional `PutObject`. |
| `SPECTRA_S3_ENDPOINT` | Optional HTTPS endpoint for S3-compatible providers. Omit for AWS S3. |
| `AWS_DEFAULT_REGION` | The bucket region if required by the object store. Prefer the workload identity or standard AWS SDK credentials supplied through secrets. |

Allow the artifact identity to check the bucket, read objects, and perform create-only conditional object writes. If the provider uses standard S3 IAM, `HeadBucket` needs `s3:ListBucket` and object access needs `s3:GetObject` and `s3:PutObject` on the project prefixes. The application has no object-delete path. The database commits a pointer to a checksummed publication only after all required files and the final `publication.json` have been written.

Use an existing Supabase user and application membership for initial access. The frontend uses password sign-in and access-token refresh. Create a test owner and a second test user with a separate workspace for the hosted verification. Sign in with each account independently. Add the Site origin and any domain used by the deployment to the Supabase project's allowed URLs before enabling auth callbacks. The current password form receives its session directly.

## Build and start

Run from the repository root on Linux with Docker or with the locked `uv` environment. The first two Python commands run once as a release job with the production environment already injected. `SUBJECT_UUID` is the identifier from the authorized Supabase user's record.

```sh
docker build -t spectralab-backend -f infra/api.Dockerfile .
uv sync --frozen --no-dev
uv run alembic upgrade head
uv run python -m services.api.bootstrap --subject "$SUBJECT_UUID" --workspace rf-research --name "RF research lab"
```

Run each of these as a supervised long-lived process with the same production environment. The process manager should restart the dispatcher and worker after crashes. Configure graceful shutdown with an allowance appropriate to a job's duration. The worker task hard limit is 1,200 seconds. Redis delivery remains at least once and duplicate executions are safe to reject at the database claim.

```sh
uv run uvicorn services.api.app:app --host 0.0.0.0 --port 8000 --no-access-log
uv run python -m services.worker.jobs
uv run celery -A services.worker.jobs:celery worker --pool=prefork --concurrency=1 --queues=cpu --hostname='spectralab@%h' --loglevel=INFO
```

Put the API behind a TLS reverse proxy. Apply a 36 MiB body limit, request rate limits, and a 50-second read timeout as in `infra/nginx.conf`. Disable buffering for `/api/v1/` so SSE messages arrive as the API sends them. Preserve the `Authorization`, `Accept`, and `Last-Event-ID` headers and use HTTP/1.1 or an equivalent streaming upstream. The API caps training to 3 active workspace jobs and batch inference to 24 sample IDs per job. It sends SSE keep-alives and reconnects within 22 seconds or when the verified access token expires. A persisted job can be enqueued during a broker outage and resumes after broker recovery.

For the existing Site, set `apiOrigin`, `supabaseUrl`, and `supabasePublishableKey` in `public/spectralab-config.json`, build with `pnpm build`, and publish a new version of the same private Site. Use only the Supabase publishable key or legacy anon key. The JSON is delivered to browsers and contains no privileged credentials. The alternate self-hosted web image accepts `NEXT_PUBLIC_SPECTRA_API`, `NEXT_PUBLIC_SUPABASE_URL`, and `NEXT_PUBLIC_SUPABASE_KEY` as build arguments. Use `same-origin` for the API origin with the included Nginx proxy.

## Verify a release

1. Check `GET /api/v1/health` for API/database liveness and `GET /api/v1/ready` for the migrated schema, artifact adapter, and broker. Check CPU worker control-plane readiness with the following command and the worker's configured hostname.

   ```sh
   uv run celery -A services.worker.jobs:celery inspect ping --destination "spectralab@$(hostname)" --timeout 3
   ```

2. Sign in as the test owner at the deployed Site. Launch the CPU smoke profile, observe increasing event IDs, refresh mid-run, inspect the persisted result, save and reopen inference, request a batch and a report, and download their artifacts. Check the PDF, CSV, and JSON against the underlying evaluation. Use a distinct test workspace to make direct report, job-event, saved-analysis, and inference requests and expect 404. Report hosted verification only after this check against the authorized live services.
3. Where authorized, run a control-plane outage/recovery drill with a test workspace. Watch database-backed `queued` events during a temporary broker outage and long enough for delivery after recovery. A lost worker lease is requeued once with a new attempt. The previous attempt's late result is refused. If the last attempt fails, use `POST /api/v1/workspaces/{workspace}/runs/{run}/retry` with a fresh idempotency key to produce a separate logical run. Workspace editors can submit and cancel their jobs.

For the isolated host-process test used in development, run the following with test tool paths. It creates a disposable loopback PostgreSQL cluster, Redis instance, local HTTPS JWKS test issuer, worker, dispatcher, API, Nginx reverse proxy, and artifact directory. Docker is optional for this check.

```sh
uv run python -m tests.stack_smoke \
  --postgres-bin /usr/lib/postgresql/17/bin \
  --redis-server /usr/bin/redis-server \
  --nginx /usr/sbin/nginx
```

The development run passed with PostgreSQL 17.12, Redis 7.4.7, a prefork Celery CPU worker, and Nginx 1.26.3. Its 360-window CPU evaluation used a local HTTPS fixture for ES256 signing keys and two independently authorized test subjects. The first worker was killed and its lease was expired by the fixture. The second attempt completed. A separate run stayed queued with Redis stopped and completed after the broker restarted. The test also checked cancellation, CORS, event replay through Nginx, two-sample batch output, saved-analysis reopening, and CSV, JSON, and PDF downloads after service restart. The first SSE line arrived in 6.9 ms and one inference took 21.9 ms in this loopback test. An actual hosted API, live Supabase tenant, and production S3 bucket still need separate verification.

## Back up, restore, and roll back

For a release requiring recoverability, capture a consistent PostgreSQL dump and copy or retain the corresponding immutable artifact prefixes. Store encrypted, access-controlled backups separately from the API process. A scheduled database restore can retain additional unreferenced artifacts safely. Missing referenced artifacts leave an evaluation inaccessible. Retain both until their backup overlap and referential checks are confirmed.

```sh
pg_dump --format=custom --file=spectralab.dump "$DATABASE_ADMIN_URL"
pg_restore --exit-on-error --no-owner --dbname="$RESTORE_DATABASE_URL" spectralab.dump
```

Use a fresh restore target. Restore the bucket objects or shared filesystem before starting workers. Set restored `SPECTRA_DATABASE` and storage configuration, verify `GET /api/v1/ready`, inspect several historical evaluation manifests and downloads, and confirm workspace isolation with both test users. Queue messages are recoverable from PostgreSQL's outbox. Do not overwrite an existing artifact prefix when restoring it into a live bucket.

To roll back, select the last successful private Site version and previously verified backend image. Before swapping the backend, verify the deployed schema and artifact schemas are supported by that image. If incompatible, restore the explicitly selected compatible backup into a new database and artifact store, then change the backend connection. Keep model selection independent from deployment rollback by selecting an earlier evaluated bundle in Detector Models.

## Offline V2 training and hosted readiness

V2 model bundles train and reload in the local CPU backend. The repo includes notebook entry points for [Kaggle](../notebooks/SpectraLab_V2_Kaggle.ipynb) and [Colab](../notebooks/SpectraLab_V2_Colab.ipynb). They pin the verified research source, detect device availability, run integration checks and verify exported checkpoint hashes. Notebook structure and Python syntax were validated locally. Managed notebook runtime and CUDA results remain pending.

The free web tier can be evaluated for a limited HTTP demo. The production architecture also needs a durable worker, persistent artifacts and authenticated services. Keep resource-intensive experiments offline until those dependencies and their costs are confirmed. For hosted acceptance use the exact end-to-end checks above. [Render free tier limits](https://render.com/docs/free/)
