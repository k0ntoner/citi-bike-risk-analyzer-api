# TRAIN

## Overview

`TRAIN` fits two regressors for hourly Citi Bike station flows. One forecasts
`departures` and the other forecasts `arrivals`. Each prediction is an expected
number of bikes for one station during `[timestamp, timestamp + 1 hour)`.
Downstream forecasting can use the current number of bikes plus predicted
arrivals minus predicted departures to estimate availability.

The service takes a prepared station-hour table from `PROCESS`. The caller
supplies the table and receives artifacts fitted on the complete dataset,
along with metrics from the earlier chronological evaluation. [PROCESS](process.md) · [Training service](../bikeflow/steps/train.py) · [Train contracts](../bikeflow/contracts/train.py)

## Input

The entry point `TrainService.train()` receives a `TrainInput` object.

| Field | Description |
|---|---|
| `dataset` | Read-only pandas DataFrame with one row per `(station_id, timestamp)`. |
| `feature_columns` | Ordered model feature names from `ProcessResult`. |
| `target_columns` | Ordered tuple `("departures", "arrivals")`. |
| `test_fraction` | Fraction of the latest distinct UTC hours reserved for validation. Defaults to `0.20` and must be strictly between `0` and `1`. |
| `validation_start` | Optional UTC hour boundary that takes precedence over `test_fraction`. |

The default `PROCESS` feature manifest is shown in model input order.

| Group | Columns |
|---|---|
| Station | `station_id` |
| Calendar | `hour`, `weekday`, `month`, `is_weekend`, `is_holiday` |
| Weather | `temperature_c`, `precipitation_mm`, `wind_speed_ms` |

Calendar features follow the local time in `America/New_York`. The UTC
`timestamp` identifies the observed hour and controls the split. Target columns
contain non-negative integer counts. The contract requires unique column names,
unique station-hour keys and complete values in the required columns.
`station_id`, `weekday` and `hour` are required for the calendar baseline.

## Training and evaluation

### Chronological split

The service sorts the distinct UTC hours and keeps all stations for the same
hour together. With a fractional split, it rounds the number of validation hours
up and caps it to leave at least one training hour. With an explicit cutoff,
validation starts at the first available hour at or after that cutoff. The split
requires at least one hour in each partition.

### Flow models

Each target has its own `HistGradientBoostingRegressor` with Poisson loss. The
current `BoostingParams` defaults were selected on the July, August and
September 2026 JC validation windows. October served as the final holdout for
that comparison.

| Parameter | Default |
|---|---:|
| `learning_rate` | `0.05` |
| `max_iter` | `200` |
| `max_leaf_nodes` | `63` |
| `min_samples_leaf` | `50` |
| `l2_regularization` | `1.0` |

Training uses `random_state=0` and `early_stopping=False`. Pass a
`BoostingParams` instance to `TrainService` to override the defaults for both
targets.

Each pipeline stores the feature order and station categories from the rows
used to fit it. Stations first encountered at prediction time use the
estimator's missing-category handling. A target whose fit rows all have zero
counts uses a `DummyRegressor` that predicts zero.

### Calendar baseline

The baseline averages each target over the training rows. For each prediction,
it uses the first available profile in this order.

1. Station, local weekday and local hour.
2. Station and local hour.
3. Local hour across all stations.
4. Overall training mean.

The evaluation models and the baseline are fitted on the earlier partition
and scored on the same validation rows.

### Full-data refit

After calculating the metrics, the service fits both target models again on
every row of the input dataset, including the validation period. The returned
Joblib artifacts contain these two full-data fits. The evaluation split,
calendar baseline and reported metrics come from the stage before refitting.

## Output

`TrainService.train()` returns a `TrainResult` with the following fields.

| Field | Description |
|---|---|
| `model` | Joblib bytes keyed by `departures` and `arrivals`. Each artifact contains a separately loadable pipeline fitted on the full dataset. |
| `model_type` | Configured model family, `HistGradientBoostingRegressor`. |
| `params` | Per-target estimator classes and hyperparameters for the returned pipelines, the scikit-learn version and the validation fraction used for evaluation. |
| `feature_columns`, `target_columns` | Input feature order and target order. |
| `split` | Inclusive UTC bounds and row counts for the training and validation partitions used for evaluation. |
| `metrics` | Per-target errors for the model and baseline. |
| `baseline` | Fitted `CalendarBaseline` with a `predict()` method for both targets. |
| `net_flow_mae` | Validation MAE of `arrivals - departures`, keyed by `model` and `baseline`. |

All reported errors describe the evaluation before the full-data refit.
For each target, `model_mae`, `model_rmse`, `baseline_mae` and
`baseline_rmse` describe the validation period. `train_mae` describes the
evaluation model's error on its earlier training rows. MAE and RMSE are
measured in bikes per station-hour. RMSE gives greater weight to large errors.

Net flow MAE compares the predicted and observed difference between arrivals and
departures for each station-hour. It measures the error in the forecast change
in bike count.

## Service execution

Pass the table and manifests from an existing `ProcessResult` named `processed`.
The following example reloads both full-data pipelines and predicts both
targets for one example feature row.

```python
from io import BytesIO

from joblib import load

from bikeflow.contracts.train import TrainInput
from bikeflow.steps.train import TrainService

result = TrainService().train(
    TrainInput(
        dataset=processed.dataset,
        feature_columns=processed.feature_columns,
        target_columns=processed.target_columns,
    )
)

features = processed.dataset[list(result.feature_columns)].head(1)

departures = load(BytesIO(result.model["departures"])).predict(features)
arrivals = load(BytesIO(result.model["arrivals"])).predict(features)
net_flow = arrivals - departures
```

The caller can write each value in `result.model` directly to a separate
`.joblib` file and load it with `joblib.load(path)`. Use a compatible BikeFlow
environment with the scikit-learn version recorded in `result.params`. For
forward forecasts, supply the same feature columns with calendar and weather
values for the forecast hour.

## Testing

The automated tests cover chronological splitting, metric calculation before
refitting, full-data Joblib artifacts, parameter overrides, zero targets and
unseen stations. [Train tests](../tests/test_train.py)

Run the automated tests from the repository root.

```bash
uv run --locked --group dev python -m pytest -q tests/test_train.py
```
