# Architecture and implementation plan

UrbanPulse is a single-node monitoring and offline training application. The dashboard opens on the terminal observations of the independent FD001 benchmark fleet. Every displayed model output identifies the dataset and active version. Observation cycles are the time unit for this benchmark.

```mermaid
flowchart LR
  A[NASA archive or CSV / JSON] --> B[Schema validation and causal cleaning]
  B --> C[Unit-disjoint or chronological splits]
  C --> D[Feature engineering and model comparison]
  D --> E[Validation-based selection and calibration]
  E --> F[Versioned trusted local artifacts]
  F --> G[Inference and SHAP explanations]
  B --> G
  G --> H[FastAPI]
  I[(SQLite catalog, jobs and alert history)] <--> H
  H --> J[React operations dashboard]
```

| Repository area | Responsibility |
| --- | --- |
| data/, scripts/, notebooks/ | Benchmark acquisition, provenance, reproducible synthetic experiment and exploratory analysis |
| urbanpulse/data.py | CSV and JSON parsing, duplicate handling, timestamp ordering and sensor selection |
| urbanpulse/models.py and model support modules | Causal features, supervised and forecasting model training, evaluation, persistence and inference |
| urbanpulse/anomaly.py | Healthy reference learning, statistical and learned detectors, joint sensor behavior |
| urbanpulse/service.py, storage.py, api.py | Dataset and artifact lookup, background training, alerts, persistence and REST interfaces |
| frontend/ | Seven monitoring and model analysis views |
| artifacts/, reports/ | Fitted estimators, model comparisons and experiment evidence |
| tests/, .github/workflows/ | Unit and integration checks, repeatable build checks |

## Implementation order and acceptance checks

1. Acquire NASA FD001, verify file identities and explore train and official test trajectories. Generate the separately identified synthetic coordination experiment.
2. Validate timestamps, unit boundaries and input quality. Fit preprocessing on training data and establish persistence and statistical baselines.
3. Compare tree and recurrent forecasts, remaining life estimators and failure classifiers using reserved validation and evaluation observations.
4. Learn healthy multivariate structure, evaluate alert thresholds and measure event detection and warning lead on the synthetic replay.
5. Associate models with their measured metrics and explain supported predictions with SHAP.
6. Connect inference, training jobs, immutable artifact versions and alerts to the API. Publish new versions only after training and inference checks succeed.
7. Connect the dashboard to that API and check interactions against bundled data.
8. Run tests, verify browser behavior and build the deployment package.

## Dataset strategy

FD001 supplies run-to-failure training trajectories and official terminal remaining-life labels for separate test engines. The near-failure target is derived from known remaining cycles and the configured horizon. The demonstration dataset supplies seeded, labelled changes in joint sensor behavior, with separate reference, calibration and replay units. Uploaded datasets retain their own identity and model versions. Unlabelled uploads support forecasting and anomaly analysis. The application never infers that a file ending represents equipment failure.
