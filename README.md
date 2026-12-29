# SpectraLab

SpectraLab is a web platform for noise-aware, open-set RF modulation detection. The evaluated synthetic pilot compares an autoencoder and a denoising autoencoder using global, nominal-SNR, and estimated-SNR calibration. The holdout is 8PSK by default.

## Run the research workspace locally

Clone the `spectralab-v9-pattern-fit` branch (do not omit `-b`, as `main` is an older revision):

```sh
git clone -b spectralab-v9-pattern-fit https://github.com/asrith413/SpectraLab.git
cd SpectraLab
```

Use Node 24+, pnpm 11, Python 3.12, and uv. The quickest development path uses SQLite and a local dispatcher. Run from the repository root.

### macOS / Linux (`sh`)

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

In another terminal run `pnpm dev` and visit [the workspace](http://127.0.0.1:3000/app/).

### Windows (PowerShell)

```powershell
uv sync --frozen
npx --yes pnpm@11.25.0 install --frozen-lockfile
New-Item -ItemType Directory -Force artifacts | Out-Null
Get-Content .env.example | ForEach-Object { if ($_ -match '^([A-Za-z0-9_]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process') } }
uv run alembic upgrade head
uv run python -m services.api.bootstrap
.venv\Scripts\python.exe -m uvicorn services.api.app:app --host 127.0.0.1 --port 8000
```

In another PowerShell terminal, start the frontend and visit [the workspace](http://127.0.0.1:3000/app/):

```powershell
node scripts/dev.mjs
```

The local API uses a seeded researcher identity when development mode is explicitly enabled. Start under **Experiments** to generate a dataset and train the pilot. For a quick run choose 80 sources and two epochs. Inspect the completed run, then open **Detection Lab** to reproduce a prediction and save an analysis. Use **Reports** to request an export.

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

- **[Complete project guide (PDF)](docs/SpectraLab_Project_Guide.pdf)**: how the project works, every website feature, the results and a definition of every term. Its sources are in [docs/guide/](docs/guide)
- [Teammate guide](docs/SpectraLab_Teammate_Guide.txt)
- Plain-text notes that cover the project up to V7: [what it does](docs/what_the_project_does.txt), [how the website works](docs/how_the_website_works.txt) and [viva questions](docs/viva_questions.txt)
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
## Reproduce the V3 offline research

V3 compares raw I/Q, hybrid RF descriptors, contrastive learning and reconstruction variants on source-separated synthetic data. It also evaluates RadioML 2016.10A with a documented archive split. The [protocol](docs/V3_EXPERIMENT_PROTOCOL.md), [results](docs/v3-research-report.md), [progress tracker](docs/SPECTRALAB_V3_PROGRESS.md) and [teammate guide](docs/v3-team-and-viva.md) describe the results and their limits.

From a Git checkout after `uv sync --frozen`:

```sh
uv run --frozen python -m scripts.run_v3_research configs/v3-small-matrix.json artifacts/v3-matrix
uv run --frozen python -m scripts.run_v3_research configs/v3-replication-matrix.json artifacts/v3-replication
for seed in 113 127 131 137; do
  uv run --frozen python -m scripts.run_v3_research "configs/v3-seed-${seed}.json" "artifacts/v3-seed-${seed}"
done
uv run --frozen python -m scripts.summarize_v3_research \
  artifacts/v3-matrix artifacts/v3-replication artifacts/v3-seed-* --output artifacts/v3-aggregates
```

Download the licensed [RadioML archive](https://doi.org/10.5281/zenodo.18397070) next to the checkout or under the ignored artifacts directory. Use its original filename. The converter checks the pinned SHA-256 before reading it.

```sh
uv run --frozen python -m scripts.prepare_v3_radioml artifacts/RML2016.10a.tar.bz2 artifacts/v3-radioml-data
for variant in raw hybrid; do
  uv run --frozen python -m packages.rf_core.offline_research artifacts/v3-radioml-data \
    "artifacts/v3-radioml/radioml-${variant}" --holdout 64QAM+4PAM --config "configs/v3-radioml-${variant}.json"
done
uv run --frozen python -m scripts.evaluate_v3_transfer artifacts/v3-radioml-data artifacts/v3-radioml/transfer.json \
  artifacts/v3-matrix/independent-a-raw artifacts/v3-matrix/independent-a-hybrid
uv run --frozen python -m scripts.summarize_v3_research \
  artifacts/v3-matrix artifacts/v3-replication artifacts/v3-seed-* artifacts/v3-radioml --output artifacts/v3-aggregates
```

Use the [Kaggle](notebooks/SpectraLab_V3_Kaggle.ipynb) or [Colab](notebooks/SpectraLab_V3_Colab.ipynb) notebook for the pinned first GPU experiment. Set the accelerator explicitly. The notebooks package the run provenance and checkpoint files.

### Six-model GPU comparison

The [primary comparison](docs/v3-primary-results.md) retrains the original CNN, its parameter-matched control, the residual CNN, original SpectraNet, the hybrid RF network and proposed SpectraNet-V3 on fresh shared datasets. The parameter-matched control matches the residual CNN. Three metric-learning variants use their corresponding no-contrastive models as controls. Use the [pinned primary Kaggle notebook](notebooks/SpectraLab_V3_Kaggle_Primary.ipynb) and the [primary protocol](docs/V3_PRIMARY_GPU_PROTOCOL.md).

## V7 robustness research handoff

The [V7 report](docs/v7-research-report.md) documents the verified V6 replay, clean and held-out channel diagnosis, independent screening, and RadioML simulation results. Balanced training reduced clean false alarms, while weak near-family separation and held-out channel performance failed the research gates. The V7 confirmation set is sealed. All research checkpoints remain experimental and the application keeps its existing default.

| Matched comparison | V6 signal features | V7 balanced signal features |
| --- | ---: | ---: |
| Clean synthetic FPR, screen seeds 281 / 283 | 98.96% / 95.31% | 13.54% / 14.06% |
| Held-out channel B FPR, same seeds | 60.59% / 59.90% | 37.33% / 38.98% |
| RadioML 64QAM recall, same archive blocks | 4.43% | 12.24% |
| RadioML raw AUROC, same archive blocks | .604 | .685 |

On those RadioML blocks, separately calibrated SpectraNet-V3 achieved 17.71% 64QAM recall and .752 AUROC. Physical recording independence has yet to be established. Reproduction commands, calibration support, score provenance and the [OTA capture dependency](docs/v6-ota-capture-protocol.md) are in the report. The [progress record](docs/SPECTRALAB_V7_PROGRESS.md) identifies the frozen candidate and evidence locations.

## V8 two-model unknown detection

The [V8 report](docs/v8-research-report.md) covers fresh training data every epoch, outlier exposure, noise-level cutoffs and a two-model pair. On three new synthetic seeds the pair passed its predeclared rules. It caught 40.5% of unknown windows, against 37.7% for the stronger single model, with 10.7% false alarms. Most 64QAM is still missed, and V8 has not been tested on RadioML or recorded signals. The application keeps its existing default.

## V9 unknown detection by symbol-pattern fit

The [V9 report](docs/v9-research-report.md) covers a detector that checks how well the received symbols fit the pattern of the type they were given, before and after blind echo correction. On three new synthetic seeds it caught 39.4% of 64QAM windows against 13.1% for the V8 pair, and 46.7% of 8PSK and 16PSK windows against 9.6%, at 10.0% false alarms. **It failed its predeclared confirmation**, because false alarms on clean signals under Rayleigh fading were 16.2% and the limit was 15%. It is also slightly worse than V8 on 4PAM. The application keeps its existing default.

## Evidence and paper draft

- `evidence/` holds the V6 and V7 prediction and metric archives, and the six trained V8 confirmation models that the V9 run reuses.
- [paper/](paper/README.md) holds an unsubmitted draft in the IEEE Access format, with placeholders for the authors.
