# Architecture and deployment

| Module | Owns |
| --- | --- |
| Next.js App Router, `app/` and `components/` | App shell, public demo, workspace workflows, Plotly charts, Supabase browser session |
| FastAPI, `services/api` | Workspace authorization, dataset validation, inference, report access, registries |
| SQLAlchemy and Alembic, `infra/migrations` | Durable schema for jobs, attempts, progress, datasets, members, analyses, and detector selection |
| Celery and Redis, `services/worker` | ID-based queue messages, dispatch and execution |
| PyTorch and NumPy, `packages/rf_core` | Generation, validation, training, scoring, calibration, evaluation, and CLI |
| `packages/api_client` | OpenAPI snapshot and generated TypeScript contract |
| Filesystem or private S3 | Immutable attempt-scoped weights, manifests, metrics, scores, exports, and data arrays |

The deployment uses a Next.js static export. The browser sends its Supabase bearer token to FastAPI or to a same-origin reverse proxy. FastAPI verifies asymmetric signatures and issuer, audience, expiry, and subject, then resolves membership for each workspace operation. Supabase deployments must use ES256 or RS256 signing keys. Use the Supabase publishable key on the frontend and keep object-store credentials server-side. Public demo routes use the bundled allowed examples and detector weights. No private workspace records are included in static output.

Job launch writes a run, queued event, and outbox record in a single database transaction. The dispatcher can resend queued job IDs. The worker claims the run atomically, writes an attempt ID and lease, and checks ownership at training safe points. Workers write to separate artifact prefixes and the database commits the verified manifest and success together. An expired worker lease allows one automatic retry with a new attempt. Attempt history records worker loss, failure, cancellation, and completion. Reports and bounded batch inference use the same queue. The authenticated event stream supports a durable cursor, token expiration, and polling fallback.

See [production deployment and recovery](production.md) for environment variables, launch commands, reverse-proxy configuration, verification, backup, restore, and rollback.

For narrow inspections, the API returns up to 60 sample windows per page and keeps full windows for inference and exports. API timing measures actual request-side inference, and browser timing measures the portable forward pass. Browser and service measurements describe their own runtimes.

## Documentation references

- [Next.js static exports](https://nextjs.org/docs/app/guides/static-exports)
- [Supabase JWT verification and JWKS](https://supabase.com/docs/guides/auth/jwts)
- [PyTorch weights loading](https://docs.pytorch.org/docs/stable/generated/torch.load.html)
