# Supervised model guide

Run the following commands from the repository root after installing the Python requirements.

```sh
python scripts/train_models.py --dataset fd001 --artifact-dir artifacts/fd001/reproduction
python scripts/train_models.py --dataset demo --artifact-dir artifacts/demo/reproduction
pytest tests/test_models.py
```

## Targets and unit of time

The FD001 target for a training trajectory is the number of operating cycles until the observed end of that simulated engine's run. For the official test trajectories, the supplied RUL offset extends from the final observed cycle to failure. No future cycle number, terminal cycle, equipment ID or RUL value enters the feature matrix.

The failure classifier estimates the probability of reaching end of life within the next configured number of operating cycles. The default is 20 cycles. It excludes the failed state itself. For uploaded data, an explicit binary `failure_event` or `failure` column can supply observed event targets when RUL is unavailable. An observed event inside the window gives a positive target. An explicit zero at every integer cycle in the window gives a negative target. A missing cycle or missing event flag leaves an event-free target unknown. An incomplete event-free tail has an unknown target. Fit separate versions for different failure windows. An asset with recurrent repairs should use independent run identifiers per operating life.

The synthetic replay has no RUL or failure labels. Its supervised evaluation covers forecasting only. For all datasets, forecasting uses 1, 3, 6 and 12 future observation steps where the training, validation and calibration partitions contain sufficient complete targets. The final test set never determines which horizons are trained. With no observable test targets, the model still serves predictions and reports a test count of zero. The future cycle shown to the operator extrapolates the unit's median sampling interval.

## Independence and preprocessing

Training, model selection, residual calibration and final evaluation each use different units when enough units are available. With sparse fleets, the pipeline uses ordered non-overlapping trajectory blocks. It makes targets and windows separately inside each partition, so future labels and sequence windows cannot cross boundaries. The official FD001 test trajectories remain a separate dataset. RUL and failure metrics on that external test use one final observation per unit. Forecast metrics require observable future readings, so they use historical positions with all required horizons present.

The pipeline determines variable sensors, imputation medians, robust scaling statistics and high-correlation feature pairs from the training partition. Dynamic sensor readings, one-step lags, eight-sample rolling means and standard deviations, per-cycle rates of change and twelve-sample pairwise correlations feed tabular models. Sequences contain up to twelve readings from one unit, left-padded with its earliest reading. Models clip standardized input values at ±12. This reduces the influence of isolated spikes. Sensor monitoring still displays the source values. Missing observations can affect both early warning and forecast quality.

The default CPU profile uses a reproducible uniform sample of up to 5,500 eligible training positions for each task. Per-partition sample limits and random seed are recorded in the metrics artifact. Model training time includes hyperparameter search for XGBoost. The recorded duration depends on the machine.

## Comparison and selection

| Task | Candidates | Selection on validation data |
| --- | --- | --- |
| Multivariate forecasting | Persistence, random forest, XGBoost, LSTM, GRU | Mean absolute error normalized by each training target's standard deviation |
| Remaining life | XGBoost, LSTM, GRU | Mean absolute error |
| Failure risk | Logistic regression, random forest, XGBoost, PyTorch MLP | Average precision |

Optuna searches XGBoost depth, learning rate and tree count. Random forest and neural candidates use fixed parameters. Probability models use class weighting and sigmoid calibration fitted on the calibration split where it includes both failure outcomes. Average precision is undefined with just one validation class, in which case selection uses Brier error and a decision threshold of 0.5. The classification decision threshold maximizes validation F2 to favor recall while accounting for precision. The operational risk bands are separately defined probability bands of low below 20%, moderate below 50%, high below 75% and critical at or above 75%. Calibration quality is visible through a reliability curve, Brier score and expected calibration error.

Forecasts use joint multi-target regression. Persistence repeats the latest reading. Prediction bands use the 90th percentile of absolute calibration errors, with a finite-sample rank correction. Each sensor and horizon has its own quantile. Empirical coverage is in the held-out metrics. Time dependence and dataset shift limit the interpretation of these intervals. RUL estimates and the lower RUL bound have a floor of zero.

The aggregate forecast MAE and RMSE combine readings on different scales. For equipment decisions, inspect each sensor and horizon under `metrics.by_target`. Cross-sensor model selection uses normalized validation error. A model can outperform persistence on an aggregate while underperforming on an individual channel.

## Prediction explanations

SHAP explains the selected failure classifier before the separately fitted probability calibration. TreeSHAP supports trees, LinearSHAP supports logistic regression, and permutation SHAP uses a reference background for the PyTorch classifier. Local contributions add to the model's output on the displayed scale. Positive and negative values move the model score above or below its reference. Feature correlation, preprocessing, dataset bias and drift can all influence attribution. These associations support human investigation.

Global rankings summarize absolute SHAP values on up to 32 validation positions. Signed points in the summary include the corresponding model input, expressed in sensor or engineered-feature units after clipping. Tree-based classifiers also report pairwise TreeSHAP interactions on up to four validation positions. A model without pairwise support has an empty interaction list.

## Artifacts and deployment

Only selected estimators are persisted in the supervised bundle. The metrics file includes results for every fitted candidate, the version, split membership, selection criteria, hyperparameters, training duration and the training-data digest. The registry can reload a selected version without retraining. Joblib deserialization runs trusted Python objects. The service accepts sensor uploads and loads model files created by its own training process.

Risk, health and maintenance priority are decision-support outputs. FD001 represents one simulated turbofan operating condition and fault mode. The benchmark establishes no urban fleet accuracy, operational cost benefit or safety certification.
