# SpectraLab

SpectraLab is a web platform for noise-aware, open-set RF modulation detection. The evaluated synthetic pilot compares an autoencoder and a denoising autoencoder using global, nominal-SNR, and estimated-SNR calibration. The holdout is 8PSK by default.

## Run the research workspace locally

Use Node 24, pnpm 11, Python 3.12, and uv. The quickest development path uses SQLite and a local dispatcher. Run from the extracted source root.

```sh
uv sync --frozen
pnpm install --frozen-lockfile
mkdir -p artifacts
set -a
. ./.env.example
set +a
uv run alembic upgrade head
uv run python -m services.api.bootstrap
uv run uvicorn services.api.app:app --host 127.0.0.1 --port 8000
```

In another terminal run `pnpm dev` and visit [the workspace](http://127.0.0.1:3000/app/). The local API uses a seeded researcher identity when development mode is explicitly enabled. Start under **Experiments** to generate a dataset and train the pilot. For a quick run choose 80 sources and two epochs. Inspect the completed run, then open **Detection Lab** to reproduce a prediction and save an analysis. Use **Reports** to request an export.

Docker Compose starts PostgreSQL, Redis, an outbox dispatcher, a Celery CPU worker, the API, and the static web client. Run `docker compose up --build` from the root and visit the same workspace. Compose initializes the development workspace and binds published ports to loopback.

## Audit the historical pilot or train a new model

The historical browser pilot is bundled in `public/pilot/`. To replay its recorded predictions and metrics, extract the original pilot artifacts and point the audit at the archived `pilot-42` directory.

```sh
uv run python -m scripts.audit_pilot /path/to/pilot-42 --output artifacts/pilot-audit
```

To generate a fresh pilot using the current simulator and training code, run:

```sh
uv run python -m packages.rf_core train --config configs/pilot.json --output artifacts/new-pilot
uv run python -c 'from services.api.reports import reports; reports("artifacts/new-pilot","artifacts/new-pilot-report")'
```

Choose a fresh output path for each run. For CLI inference, use `uv run python -m packages.rf_core infer artifacts/new-pilot dae-estimated BPSK-0000:-12` with an example ID listed in the new run's `samples.json`.

## Verification

```sh
uv run python -m services.api.openapi > packages/api_client/openapi.json
pnpm contract
uv run pytest
pnpm typecheck
pnpm build
pnpm exec playwright install chromium
pnpm exec playwright test
```

Playwright creates an isolated temporary workspace and starts its own API on port 8000. Stop other API instances first. Use `SPECTRALAB_CHROMIUM` to set a supported installed browser path when needed.

## Handoff

- [Teammate guide](docs/SpectraLab_Teammate_Guide.txt)
- [Architecture and deployment](docs/architecture.md)
- [Data and methodology](docs/methodology.md)
- [Known-class classifier benchmark and confusion matrices](docs/classifier-benchmark.md)
- [V2 experiments and reproducibility](docs/v2-research-report.md)
- [V2 implementation progress](docs/SPECTRALAB_V2_PROGRESS.md)
- [Verification results and limits](docs/verification.md)
- [OpenAPI contract](packages/api_client/openapi.json) and interactive docs at [localhost:8000/docs](http://127.0.0.1:8000/docs)

The hosted app runs the frozen pilot in your browser. The research workspace connects to a separately deployed FastAPI origin for uploads, training, private analyses, and report jobs.

## Reproduce the independent confirmation study

The historical 8PSK browser pilot remains available in Detection Lab. The independent CPU matrix compares AE, DAE, and supervised known-class CNN confidence under global, nominal-SNR, and estimated-SNR calibration. The website's **Confirmation study** view reads the frozen export under `public/study/`.

Use this public repository’s source snapshot, or a revision with the same scientific source and lock digests. The original study revision and digests are recorded in [the study documentation](docs/confirmation-study.md). Run from a Git checkout so the freeze records an actual revision. Keep the protocol, dependency lock, and study implementation committed before freezing. With an extracted source archive, initialize a local Git repository and commit the extracted files first. Your replay records the local revision and the same scientific source checksums.

```sh
uv sync --frozen
uv run python -m packages.rf_core.study freeze configs/confirmation-cpu-v2.json artifacts/new-confirmation
uv run python -m packages.rf_core.study run artifacts/new-confirmation
uv run python -m packages.rf_core.study summarize artifacts/new-confirmation artifacts/new-confirmation-report
```

The run command verifies checksums before reusing completed cells. The held-out test data loads after the models and thresholds freeze. The separate `configs/cpu-smoke.json` runs the same scoring harness with two training epochs and the historic class roster through the CLI's `train --config` option.

See [historical pilot audit](docs/pilot-audit.md), [confirmatory study](docs/confirmation-study.md), [implementation status](docs/implementation-status.md), and [production deployment](docs/production.md).