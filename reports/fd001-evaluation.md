# NASA C-MAPSS FD001 turbofan simulation benchmark

Supervised model version `up-33061d3e-20c-fc570d`.

## Evaluation protocol

External engine endpoints for failure and RUL when available; forecast uses observable future readings. All selections use validation only.
Training seed 42. Failure window 20 cycles. The CPU training profile uses up to 5,500 eligible positions per task.

| Partition | Units | Readings |
| --- | ---: | ---: |
| Train | 70 | 14,407 |
| Validation | 15 | 3,160 |
| Calibration | 15 | 3,064 |
| Test | 100 | 13,096 |

The final test set is independent of model and threshold selection. Calibration uses a separate partition.

## Forecast

Validation selected **GRU**. The table shows final test measurements.

| Model | MAE | RMSE | R2 | INTERVAL_COVERAGE | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistence | 1.342 | 2.895 | 0.168 | 0.912 | 0.00 |
| Random Forest | 1.042 | 2.266 | 0.530 | 0.897 | 9.10 |
| XGBoost | 1.027 | 2.229 | 0.567 | 0.904 | 6.15 |
| LSTM | 0.991 | 2.137 | 0.570 | 0.900 | 1.38 |
| GRU | 0.983 | 2.118 | 0.573 | 0.901 | 0.36 |

Aggregate errors combine sensor units. The model comparison artifact includes errors per sensor and horizon. Selection uses standardized errors.

## Rul

Validation selected **GRU**. The table shows final test measurements.

| Model | MAE | RMSE | R2 | INTERVAL_COVERAGE | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| XGBoost | 26.251 | 34.614 | 0.306 | 0.960 | 0.37 |
| LSTM | 22.182 | 31.225 | 0.435 | 0.960 | 0.37 |
| GRU | 21.143 | 29.328 | 0.502 | 0.960 | 0.48 |

## Failure

Validation selected **Random Forest**. The table shows final test measurements.

| Model | PRECISION | RECALL | F1 | ROC_AUC | PR_AUC | BRIER_SCORE | Fit seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.824 | 0.875 | 0.848 | 0.978 | 0.900 | 0.043 | 0.02 |
| Random Forest | 0.824 | 0.875 | 0.848 | 0.987 | 0.934 | 0.037 | 0.40 |
| XGBoost | 0.875 | 0.875 | 0.875 | 0.986 | 0.940 | 0.035 | 0.38 |
| PyTorch MLP | 0.824 | 0.875 | 0.848 | 0.972 | 0.923 | 0.037 | 0.06 |

At the validation-selected threshold 0.232, the confusion matrix is `[[81, 3], [2, 14]]` with rows for actual negative/positive and columns for predicted negative/positive. The endpoint evaluation contains 16 positives in 100 engines.

## Risk explanations

The local example uses FD-081 at cycle 213, the test engine with the highest estimated failure probability (99.9%). The waterfall illustrates the fitted model's pre-calibration raw probability.

![Local risk attribution](fd001-shap-waterfall.png)

The global view covers a deterministic sample of validation readings. Each point is one observation.

![Validation SHAP summary](fd001-shap-summary.png)

The benchmark simulates one operating condition and one fault mode. Its errors and probabilities apply to that benchmark.

[Full model and preprocessing guide](../docs/SUPERVISED_MODELS.md)

[Full model metrics](../artifacts/fd001/bundled/metrics.json)
