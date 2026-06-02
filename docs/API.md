# REST API

The dashboard and API share one origin. The interactive specification is available at `/docs`, the OpenAPI document at `/openapi.json`, and the alternate reference at `/redoc`. The UI calls the same operations under `/api`. Run with a single application worker to coordinate model training and the local SQLite catalog.

| Method and path | Input or query | Result |
| --- | --- | --- |
| GET /health | — | Service status and trained dataset count |
| GET /datasets | — | Data source, sensor list, preview, quality and active artifact version |
| POST /datasets/upload | Multipart field `file`, CSV or JSON, up to 20 MiB | Cleaned dataset registered under a content-derived ID |
| POST /models/train | `dataset_id`, optional `failure_window` in cycles (1–1,000) | HTTP 202 and a job ID |
| GET /jobs/{job_id} | Job ID returned by training | Queued, running, succeeded or failed status and failure reason |
| GET /models/versions | Dataset query | Known training jobs and active artifact version |
| GET /models/performance | Dataset query | Candidate metrics, evaluation cohort, calibration and training durations |
| GET /equipment | Dataset query | Latest modelled state for each replay unit, horizon and selected decision threshold |
| GET /equipment/{unit_id} | Dataset query | Unit’s latest cycle, risk, health score and remaining life |
| GET /equipment/{unit_id}/health | Dataset query | Same summary with health score definition |
| GET /equipment/{unit_id}/sensors | Optional `limit`, `end_cycle`, `sensor` and dataset | Historical observations, channel catalog and aligned one-step predictions for the named sensor |
| GET /equipment/{unit_id}/degradation | Optional `end_cycle` and dataset | Estimated RUL trace, uncertainty bands, benchmark target when available, and adjacent-window error comparison |
| POST /predict/failure | Selection object | Estimated probability, risk class, failure horizon |
| POST /predict/rul | Selection object | Remaining cycles, residual-based interval and estimated failure-cycle interval |
| POST /predict/forecast | Selection object | Forecasts and marginal intervals by sensor and horizon |
| POST /detect/anomalies | Selection object, optional `threshold_multiplier` | Per-detector histories, reference cutoffs and recent mean shifts |
| POST /detect/collective-anomalies | Same as above | Joint and individual flags, contributing sensor pairs, correlations and default demonstration evaluation |
| POST /explain/prediction | Selection object | Local and global SHAP evidence for the fitted failure estimator, with calibrated probability separately |
| GET /alerts | Dataset query, optional `limit` and `include_history` | Recorded detector transitions and failure-risk alerts |
| PATCH /alerts/{alert_id} | Dataset query, body `{"acknowledged":true}` | Persisted acknowledgement; sending false reopens |
| GET /report/{unit_id} | Dataset query | Downloadable JSON with versioned estimates, explanation and anomaly evidence |

For GET operations, use `?dataset_id=fd001` or `?dataset_id=demo`, or pass the ID returned by an upload. The default is FD001. A selection object requires a unit ID. The optional end cycle limits the entire inference history. Optional sensor overrides affect only the most recent reading for that request.

```json
{
  "dataset_id": "fd001",
  "unit_id": "FD-081",
  "end_cycle": 180,
  "overrides": {"sensor_11": 47.6}
}
```

## Example session

```sh
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/predict/failure \
  -H 'Content-Type: application/json' \
  -d '{"dataset_id":"fd001","unit_id":"FD-081"}'
curl -s 'http://127.0.0.1:8000/report/FD-081?dataset_id=fd001' -o engine-report.json
```

On uploads with source gaps, a reading may include `imputed_sensors`, a comma-separated list of channel IDs. A listed channel with a numeric value was carried forward during cleaning. A listed channel with a null value has no preceding observation. Forecast-history actuals are null for these channels. Fitted forecasts and uncertainty bounds are returned separately from the stored readings.

## Training and persistence

A successful job writes and checks both supervised and anomaly artifacts, then activates its version in a transaction. A failed job leaves the previously active version available. Each dataset permits one queued or running job at a time. A process restart marks interrupted jobs as failed. Training can be resubmitted from the dashboard. The application loads its own trusted local model files.

Training a failure or RUL model requires corresponding observed targets. Unlabelled uploads may produce forecasts and anomalies while the associated risk/RUL output fields are null. An unavailable failure explanation returns HTTP 409. Unknown IDs return 404. Invalid input returns 422 with a structured error. Uploads of the same file reuse the same dataset ID.
