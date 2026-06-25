# UrbanPulse AI

[2027 roadmap](ROADMAP.md)

UrbanPulse uses sensor histories to estimate when equipment may fail and to flag readings that look ordinary in isolation but unusual together. A FastAPI service runs the fitted models on CPU. In the React dashboard, select an engine to inspect its sensor history, estimated failure risk and SHAP explanation.

[Held-out results](#measured-results) · [Model selection and calibration](docs/SUPERVISED_MODELS.md) · [Run locally](#run-the-application)

## Demo preview

![Fleet overview with held-out engine estimates and interactive turbofan schematic](docs/overview.png)

FD001 fleet overview with engine health estimates, sensor history and the maintenance queue. [Desktop and mobile gallery](docs/screenshots.md).

## Measured results

| Held-out evaluation | Result |
| --- | --- |
| FD001 failure within 20 cycles, 100 engine endpoints | Random forest detected 14 of 16 positives with 3 false positives. Precision 0.824, recall 0.875, F1 0.848, PR-AUC 0.934. |
| FD001 remaining useful life | GRU achieved 21.14 cycles MAE and 29.33 cycles RMSE. |
| FD001 forecasts | Validation selected GRU. Channel- and horizon-specific MAE, RMSE and R² are available in the model artifact. |
| Joint sensor experiment, 4 held-out replay units | The collective detector found 3 of 3 injected events. The single-channel detector found 0. They flagged 12 and 0 of 591 normal readings respectively. |

FD001 simulates one operating condition and one fault mode. The pipeline uses separate engines for training, model selection, calibration and final testing. Failure and remaining-life scores use the last observed cycle of each test engine. The synthetic replay has no failure or remaining-life labels. Its mean warning lead of 58 cycles measures the time between detection and a synthetic inspection marker. [FD001 evaluation and confusion matrix](reports/fd001-evaluation.md) · [Replay results](reports/demo_comparison.json) · [Data provenance](docs/DATA.md)

## Run the application

**Docker Compose** builds the dashboard and serves it alongside the API. Run this command from the repository root, then open the [dashboard](http://127.0.0.1:8000). The named volume preserves uploads, training jobs, model versions and acknowledged alerts.

```sh
docker compose up --build --wait
```

**From a source checkout**, use Python 3.13, Node.js 22 and a Bash-compatible environment. Build the dashboard before starting the API so FastAPI can serve it at the same address. On macOS the launcher locates PyTorch’s bundled OpenMP runtime.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
./scripts/serve.sh
```

Use `URBANPULSE_PORT` to select a different port and `URBANPULSE_STATE` to choose a native data directory. Compose reads its port setting from the environment or a local `.env` file based on `.env.example`.

For frontend development, keep the API running on port 8000 and run `npm --prefix frontend run dev` in a second terminal. Open the address printed by Vite. Its dev server proxies API requests to FastAPI.

## Explore the two datasets

1. Open **Fleet overview** on **NASA C-MAPSS FD001**. Select an engine to inspect its recorded sensor history, direct forecasts and recent alerts. The health score is 100 times one minus estimated near-term failure probability. Each engine’s final recorded cycle can differ.
2. Open **Predictive maintenance** to review the risk-ranked fleet, remaining-life estimates and degradation trace. The diagnostic threshold for predicting a failure is selected on validation data. The four descriptive risk bands have their own fixed cutoffs.
3. Open **Collective anomaly intelligence** and select the **synthetic demo**. Compare the joint score with the individual-channel score, then inspect a sensor pair’s reference and recent correlations. The experiment includes a fourth unit with no intervention.
4. Open **Explainable AI** on FD001 to inspect SHAP attributions or change one sensor for a what-if estimate. The input change applies to that request only. The displayed associations describe model behavior.
5. Open **Model performance** to compare candidates and inspect ROC, precision–recall and confusion-matrix results. In **Data management**, upload CSV or JSON, inspect the cleaning report, and train a new version in the background.

## Bring sensor data

Upload a UTF-8 CSV or JSON array with `unit_id`, `cycle` or `timestamp`, and at least two numeric sensor channels. Timestamps are parsed in UTC. Timestamp-only observations receive a per-unit sequence index. Provide `rul` in the same cycle units, or explicit observed binary `failure_event` / `failure` values, when supervised targets are available. The example below illustrates the schema. Training needs enough independent observations for fitting and evaluation.

```csv
unit_id,timestamp,temperature_c,vibration_mm_s,power_kw
pump-a,2026-01-01T08:00:00Z,59.2,1.84,35.8
pump-a,2026-01-01T08:05:00Z,59.4,1.89,36.1
```

The API retains each upload separately from the bundled benchmarks. Prefer independent equipment IDs for separate operating lives. For irregular sampling, forecasts use observation-step horizons. Sensor cleaning and target construction are documented in the data and model guides.

## Export an inspection queue

Save the `GET /equipment` response as `fleet.json`, then use the standard-library script to rank the scored engines into a limited number of inspection slots.

```sh
python3 scripts/inspection_queue.py fleet.json inspection.csv --capacity 10
```

The CSV includes the model version and excludes engines without a failure probability. Equal scores are ordered by engine ID.

## Reproduce the analysis

Install the development requirements for tests, plots and notebooks. For macOS CLI training or testing with the bundled OpenMP runtime, export its library directory first.

```sh
python -m pip install -r requirements-dev.txt
# macOS only
export DYLD_FALLBACK_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/torch/lib")')"
```

```sh
python scripts/prepare_data.py
python scripts/train_models.py --dataset fd001
python scripts/train_models.py --dataset demo
python scripts/train_anomalies.py
python scripts/build_snapshots.py
python scripts/evaluate_registry.py --dataset fd001
python scripts/evaluate_registry.py --dataset demo
python -m pytest -q
```

These commands regenerate the bundled models. To retain the shipped supervised version while experimenting, pass a new `--artifact-dir` or start a versioned training job from the dashboard. CLI regeneration is an offline operation. Restart a running instance after replacing bundled artifacts. The acquisition script verifies the raw source files. The EDA notebook includes executed tables, sensor traces and correlation plots.

## Project guide

| Area | Where to look |
| --- | --- |
| Architecture, repository map and eight-phase implementation plan | [Architecture](docs/architecture.md) |
| Dataset origins, checksums, license notes, sensor units and cleaning | [Data guide](docs/DATA.md) · [Sensor catalog](data/sensor_catalog.json) |
| Causal features, targets, validation, calibration and uncertainty | [Supervised models](docs/SUPERVISED_MODELS.md) |
| Collective anomaly methods, drift diagnostics and experiment design | [Anomaly intelligence](docs/ANOMALIES.md) |
| Independent model comparisons and SHAP plots | [FD001 report](reports/fd001-evaluation.md) · [Synthetic replay report](reports/demo-evaluation.md) |
| Event detection, false alarms and lead time | [Replay comparison](reports/demo_comparison.json) |
| Executed exploratory analysis | [EDA notebook](notebooks/01_fd001_exploration.ipynb) |
| REST operations, example requests and error semantics | [API guide](docs/API.md) · [Interactive docs](http://127.0.0.1:8000/docs) |
| Data import, training, inference and persistence | [Python package](urbanpulse/) · [Scripts](scripts/) |
| Interactive monitoring interface | [Frontend](frontend/) |
| Deployment and verification | [Dockerfile](Dockerfile) · [Compose](compose.yaml) · [CI](.github/workflows/checks.yml) · [Tests](tests/) |

## Release verification

All 24 Python tests passed on macOS, including training a new model through the API, model activation after success, recovery after failure and held-out label handling. Desktop and mobile browser checks covered all seven views, dataset switching, report downloads, CSV and JSON uploads, alert acknowledgements and background training.

The non-root Linux/amd64 CPU image passed checks for the served dashboard, health, the 100-engine fleet, failure and RUL inference, joint anomaly detection and SHAP explanations. The runtime selects portable recurrent kernels on baseline x86 CPUs. The Compose configuration also passed validation.

## Operating scope

The supplied deployment serves one trusted local workspace. SQLite stores the catalog, alert acknowledgements and job state. Model directories are immutable for API-trained versions. The application publishes a version after fitting and scoring succeed. Run one service worker. Keep its runtime volume when recreating the container. A shared network deployment needs authentication, authorization and an operational job queue sized for its users. Maintenance priorities use estimated failure probability and remaining life. Site-specific repair costs and work-order automation are outside the bundled deployment. Maintenance priorities support human review.
