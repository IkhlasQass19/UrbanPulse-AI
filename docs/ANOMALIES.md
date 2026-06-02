# Collective anomaly evaluation

For FD001, the first 40 observations of each training engine provide an early-operation reference. Eighty engines fit the detector and 20 other engines calibrate score cutoffs. The early window is a nominal proxy because the benchmark gives no fault-onset annotation. The official test set stays outside these steps. The synthetic replay has explicit disjoint reference, calibration and evaluation units.

The collective score measures distance from the fitted multivariate reference using a Ledoit–Wolf covariance estimate. Covariance accounts for dependencies that can make an otherwise ordinary combination of channel values unusual. Five consecutive squared distances are averaged causally and square-rooted. Scoring divides this distance by the 99th percentile on the calibration cohort. Single-sensor monitoring tests the largest absolute standardized reading against three reference standard deviations. Both timelines mark scores at or above one.

The system also fits an Isolation Forest, novelty-mode Local Outlier Factor, one-class SVM, PCA reconstruction detector, feedforward autoencoder and LSTM sequence autoencoder. Each uses its own scale and calibrated cutoff. The contextual baseline scores abrupt one-step changes. The drift panel reports changes in recent channel means and the slope of joint scores. It flags sustained rises above the learned limit. Changing load regimes, sensor replacement or sparse sampling can all produce these signals.

For the most recent 24 observations, the interaction panel compares current and reference correlations. It ranks pairs by the average magnitude of bidirectional linear residuals relative to their reference dispersion. This is an association diagnostic. A high rank suggests a pair to inspect. The autoencoder and contextual timelines provide additional views for the same observations.

## Interpreting the replay comparison

The evaluated replay contains 768 observations from four units. The three injected intervals cover 177 observations. Every injected reading remained within the three-standard-deviation limits of every individual channel.

| Measure on held-out synthetic replay | Collective model | Single-sensor limits |
| --- | ---: | ---: |
| Detected intervals | 3 of 3 | 0 of 3 |
| Alerted observations within injected intervals | 177 of 177 | 0 of 177 |
| Alerts during normal observations | 12 of 591 | 0 of 591 |
| False-alarm rate on normal observations | 2.03% | 0.00% |
| Mean delay after injection starts | 0 cycles | Unavailable |
| Mean lead to end-of-injection marker, detected intervals | 58 cycles | Unavailable |

An interval counts as detected if an alarm occurs during that interval. Recall and false-alarm rate use individual observations. Lead time is the reference cycle minus the first alarm within the interval. Intervals without any alarm have undefined lead time. These highly correlated simulated channels make the injected change easy to detect. The intervention is an offline demonstration with three events and one controlled fault type.

The FD001 report uses an alternative evaluation target, the observed 20-cycle pre-failure window on official test trajectories. Its “false alarms” count alerts outside that window, where unlabeled degradation may already be present. The pre-failure proxy provides a benchmark, not a field estimate of precision or operational lead time. Reports include counts and denominators for every detector and a distinction between cycle-level and event-level recall.

See `reports/demo_comparison.json`, `reports/demo_anomalies.json` and `reports/fd001_anomalies.json`. Rerun with `python scripts/train_anomalies.py` after preparing the data. Metadata records the split, cutoff, reference size and CPU training duration.
