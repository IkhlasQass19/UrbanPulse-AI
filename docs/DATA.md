# Data and measurement guide

## NASA C-MAPSS FD001

FD001 contains simulated turbofan engine trajectories under one sea-level operating condition and one high-pressure compressor degradation mode. The 100 training engines run to failure. The 100 separate test engines stop at different times before failure. The archive includes a remaining-life value for the last observed cycle of each test engine. The benchmark supports controlled model comparison. Deployment on urban assets would require representative field data and validation. [NASA dataset catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. The public catalog lists the license as unspecified. The original data retain their attribution and applicable source terms. NASA's repository links the distribution archive. [NASA PCoE repository, dataset 6](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

From the project root, run `python scripts/prepare_data.py` to recreate both benchmark CSVs and the replay. The acquisition script tries the NASA-linked ZIP, then a public file mirror, and validates each raw file before converting it. For offline builds, supply a directory containing the three original files with `--source-dir PATH`. The conversion preserves raw sensor precision. The upstream channel names and order stay visible through IDs and the sensor catalog. [Raw-file mirror](https://github.com/edwardzjl/CMAPSSData)

All three files used here matched the raw bytes in the NASA-linked archive. Its outer ZIP SHA-256 was `c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2`. The nested `CMAPSSData.zip` SHA-256 was `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`.

| Original filename | SHA-256 |
| --- | --- |
| train_FD001.txt | 963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8 |
| test_FD001.txt | 3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851 |
| RUL_FD001.txt | a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca |

`fd001_train.csv` has 20,631 observations and `fd001_test.csv` has 13,096. Prefixes TR and FD keep the cohorts disjoint even though the upstream engine numbers restart at 1. For each training row, RUL equals terminal cycle minus current cycle. For each test row, RUL equals last observed cycle minus current cycle plus the official remaining-life target for that engine. The test endpoint target is used for evaluation. Every model excludes RUL and event metadata from its predictors.

### Fields and units

`unit_id` identifies one equipment trajectory and `cycle` is its operating-cycle counter. The three `setting_*` fields are preserved as source metadata. The following channels use the simulator's original order. °R denotes degrees Rankine, psia denotes pounds per square inch absolute, rpm denotes revolutions per minute, and lbm/s denotes pounds mass per second. Machine-readable labels and units are in `data/sensor_catalog.json`. [Saxena et al., simulator output parameters](https://ntrs.nasa.gov/api/citations/20090029214/downloads/20090029214.pdf)

| Channel | Symbol | Measurement | Unit |
| --- | --- | --- | --- |
| 1 | T2 | Fan inlet temperature | °R |
| 2 | T24 | Low-pressure compressor outlet temperature | °R |
| 3 | T30 | High-pressure compressor outlet temperature | °R |
| 4 | T50 | Low-pressure turbine outlet temperature | °R |
| 5 | P2 | Fan inlet pressure | psia |
| 6 | P15 | Bypass duct pressure | psia |
| 7 | P30 | High-pressure compressor outlet pressure | psia |
| 8 | Nf | Fan shaft speed | rpm |
| 9 | Nc | Core shaft speed | rpm |
| 10 | epr | Engine pressure ratio | ratio |
| 11 | Ps30 | High-pressure compressor outlet static pressure | psia |
| 12 | phi | Fuel flow divided by Ps30 | pps/psi |
| 13 | NRf | Corrected fan speed | rpm |
| 14 | NRc | Corrected core speed | rpm |
| 15 | BPR | Bypass ratio | ratio |
| 16 | farB | Burner fuel-air ratio | ratio |
| 17 | htBleed | Bleed enthalpy | Unspecified |
| 18 | Nf_dmd | Demanded fan speed | rpm |
| 19 | PCNfR_dmd | Demanded corrected fan speed | rpm |
| 20 | W31 | High-pressure turbine coolant bleed | lbm/s |
| 21 | W32 | Low-pressure turbine coolant bleed | lbm/s |

## Synthetic joint-sensor replay

`demo.csv` uses controlled seed 7068 and includes 8 healthy reference units, 3 independent healthy calibration units and 4 unseen replay units. Each unit has 192 observations. Temperature (°C), vibration (mm/s), power (kW) and pressure (bar) fluctuate with a shared load signal and sensor noise. During three injected intervals the vibration channel reverses its dependency on load. Event flags record the injected change. The fourth replay engine supplies an unaffected comparison. `reference_cycle` marks the final cycle of the injection. Equipment failure and RUL labels are unavailable for these trajectories.

Run `python scripts/prepare_data.py --demo-only` to regenerate it without network access. Run `python scripts/train_anomalies.py` to refit both anomaly systems and reproduce their comparisons in `reports/`.

## Uploaded observations

CSV files need a header. JSON files use an array of objects with one object per observation. Include `unit_id` (or `equipment_id`), a nonnegative integer `cycle` or an ISO-8601 `timestamp`, and at least two numeric sensor channels. Use consistent engineering units throughout a dataset and include the unit in a channel name when possible. Optional observed targets include numeric `rul` and binary `failure_event` or `failure`. Provide unknown RUL as a blank value. Omit predictions, diagnostic scores and outcomes from sensor columns. Prefix additional label fields with `label_` or `target_` to exclude them.

Timestamps normalize to UTC. A timestamp-only input gets a per-unit observation index after sorting and duplicate removal. In that case a step denotes one observation, and irregularly timed samples should first be resampled if wall-clock forecast intervals are needed. For explicit cycles the cycle determines sample order. The last occurrence of a duplicate equipment/time key wins. Invalid equipment or time keys are counted and removed. The quality report counts input gaps, forward-filled cells, remaining leading gaps and constant channels.

Prior values fill internal gaps within each unit. When the source has gaps, canonical rows include an optional reserved `imputed_sensors` column. This comma-separated string lists normalized channel names that had no original measurement at that row, for example `pressure,temperature`. An empty string denotes a fully observed row. The marker survives saved CSV round trips and repeated cleaning. It includes both carried-forward cells and unfilled leading gaps. Forecast targets, metrics and historical actuals use only original measurements. A joint multi-horizon training example requires observed targets for every selected channel and horizon. Filled sensor values remain available to models as inputs. Leading gaps remain missing until the model applies its training-only imputation values. Rolling statistics and fitted scaling constrain noise in supervised features. Anomaly models retain deviations at the sensor scale and aggregate joint distance over five observations. This keeps abrupt departures available for inspection.
