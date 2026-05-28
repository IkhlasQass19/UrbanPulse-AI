# Seeded synthetic collective-anomaly replay

Supervised model version `up-0b22411d-20c-301752`.

## Evaluation protocol

External engine endpoints for failure and RUL when available; forecast uses observable future readings. All selections use validation only.
Training seed 42. Failure window 20 cycles. The CPU training profile uses up to 5,500 eligible positions per task.

| Partition | Units | Readings |
| --- | ---: | ---: |
| Train | 5 | 960 |
| Validation | 1 | 192 |
| Calibration | 2 | 384 |
| Test | 4 | 768 |

The final test set is independent of model and threshold selection. Calibration uses a separate partition.

## Forecast

Validation selected **Random Forest**. The table shows final test measurements.

| Model | MAE | RMSE | R2 | INTERVAL_COVERAGE | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 1.132 | 2.017 | 0.122 | 0.911 | 0.00 |
| Random Forest | 0.430 | 0.794 | 0.740 | 0.733 | 0.26 |
| XGBoost | 0.434 | 0.771 | 0.731 | 0.771 | 0.34 |
| LSTM | 0.821 | 1.402 | 0.504 | 0.848 | 1.59 |
| GRU | 0.671 | 1.150 | 0.627 | 0.806 | 0.09 |

Aggregate errors combine sensor units. The model comparison artifact includes errors per sensor and horizon. Selection uses standardized errors.

## Rul

Insufficient observed labels or independent examples for this task.

## Failure

Insufficient observed labels or independent examples for this task.

[Full model and preprocessing guide](../docs/SUPERVISED_MODELS.md)

[Full model metrics](../artifacts/demo/bundled/metrics.json)
