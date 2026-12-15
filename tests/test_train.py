"""Verify TRAIN's chronological evaluation and independent Joblib artifacts."""

from io import BytesIO
from json import dumps
from math import sqrt

import pandas as pd
import pytest
from joblib import load

from bikeflow.contracts.train import BoostingParams, TrainInput
from bikeflow.steps.train import TrainService

FEATURES = ("station_id", "hour", "weekday")
TARGETS = ("departures", "arrivals")


@pytest.fixture
def station_hours():
    """Two predictable calendar profiles followed by a busier test hour."""
    hours = pd.date_range("2026-08-03 12:00", periods=5, freq="7D", tz="UTC")
    frame = pd.DataFrame(
        {
            "timestamp": hours.repeat(2),
            "station_id": ["JC001", "HB001"] * 5,
            "hour": 8,
            "weekday": 0,
            "departures": pd.Series([2, 5, 4, 5, 0, 5, 2, 5, 12, 9], dtype="uint16"),
            "arrivals": pd.Series([1, 4] * 4 + [3, 5], dtype="uint16"),
        },
    )
    return frame.sample(frac=1, random_state=0)


def test_train_evaluates_latest_complete_hour_and_preserves_input(station_hours, tmp_path):
    """Keep earlier-fit metrics and return two artifacts fitted on every row."""
    original = station_hours.copy(deep=True)
    # Force constant trees so predictions equal the mean of the rows used to fit.
    params = BoostingParams(min_samples_leaf=len(station_hours))
    result = TrainService(params).train(TrainInput(station_hours, FEATURES, TARGETS))

    hours = station_hours["timestamp"].sort_values().unique()
    assert result.split.train_start == hours[0]
    assert result.split.train_end == hours[-2]
    assert result.split.train_rows == 8
    assert result.split.validation_start == result.split.validation_end == hours[-1]
    assert result.split.validation_rows == 2
    assert tuple(result.model) == result.target_columns == TARGETS
    assert result.feature_columns == FEATURES
    assert result.model_type == "HistGradientBoostingRegressor"
    assert result.params["estimators"]["departures"]["loss"] == "poisson"
    dumps(result.params)
    assert result.metrics["departures"]["baseline_mae"] == pytest.approx(7)
    assert result.metrics["departures"]["baseline_rmse"] == pytest.approx(sqrt(58))
    assert result.metrics["arrivals"]["baseline_mae"] == pytest.approx(1.5)
    assert result.metrics["arrivals"]["baseline_rmse"] == pytest.approx(sqrt(2.5))
    assert result.net_flow_mae["baseline"] == pytest.approx(5.5)
    pd.testing.assert_frame_equal(station_hours, original)

    held_out = station_hours.loc[station_hours["timestamp"].eq(result.split.validation_start)]
    earlier = station_hours.loc[station_hours["timestamp"].lt(result.split.validation_start)]
    validation_features = held_out[list(result.feature_columns)]
    expected_baseline = {"HB001": (5, 4), "JC001": (2, 1)}
    baseline = result.baseline.predict(validation_features)
    assert baseline.index.equals(held_out.index)
    assert list(baseline.itertuples(index=False, name=None)) == [
        expected_baseline[station] for station in validation_features["station_id"]
    ]
    evaluation_net = earlier["arrivals"].mean() - earlier["departures"].mean()
    actual_net = held_out["arrivals"].astype(float) - held_out["departures"].astype(float)
    assert result.net_flow_mae["model"] == pytest.approx((actual_net - evaluation_net).abs().mean())

    for target in TARGETS:
        evaluation_mean = earlier[target].mean()
        errors = held_out[target] - evaluation_mean
        assert result.metrics[target]["model_mae"] == pytest.approx(errors.abs().mean())
        assert result.metrics[target]["model_rmse"] == pytest.approx(sqrt(errors.pow(2).mean()))
        assert result.metrics[target]["train_mae"] == pytest.approx(
            (earlier[target] - evaluation_mean).abs().mean(),
        )

        path = tmp_path / f"{target}.joblib"
        path.write_bytes(result.model[target])
        forecast = load(path).predict(validation_features)
        assert forecast.tolist() == pytest.approx([station_hours[target].mean()] * len(held_out))


@pytest.mark.parametrize("validation_has_arrivals", [False, True])
def test_train_refits_for_new_stations_and_late_demand(station_hours, validation_has_arrivals):
    """Learn a station and its arrivals from the validation rows during the refit."""
    is_validation = station_hours["timestamp"].eq(station_hours["timestamp"].max())
    station_hours.loc[is_validation & station_hours["station_id"].eq("JC001"), "station_id"] = "JC999"
    station_hours.loc[~is_validation, "arrivals"] = 0
    if not validation_has_arrivals:
        station_hours["arrivals"] = 0

    result = TrainService().train(TrainInput(station_hours, FEATURES, TARGETS))
    features = station_hours.loc[is_validation, list(result.feature_columns)]
    for target in TARGETS:
        artifact = load(BytesIO(result.model[target]))
        prepared = artifact.named_steps["features"].transform(features)
        assert "JC999" in prepared["station_id"].cat.categories
        assert prepared["station_id"].notna().all()
        forecasts = artifact.predict(features.assign(station_id="unknown"))
        assert (forecasts >= 0).all()

    estimator = result.params["estimators"]["arrivals"]
    arrivals = load(BytesIO(result.model["arrivals"])).predict(features)
    if validation_has_arrivals:
        assert estimator["class"] == "HistGradientBoostingRegressor"
        assert (arrivals > 0).all()
    else:
        assert estimator["class"] == "DummyRegressor"
        assert (arrivals == 0).all()

    assert result.metrics["departures"]["baseline_mae"] == pytest.approx(6.25)
    evaluation_mae = 4 if validation_has_arrivals else 0
    assert result.metrics["arrivals"]["model_mae"] == pytest.approx(evaluation_mae)
    assert result.metrics["arrivals"]["train_mae"] == 0


def test_train_uses_the_explicit_cutoff_and_supplied_boosting_parameters(station_hours):
    """Keep whole hours on either side of the supplied cutoff."""
    hours = pd.DatetimeIndex(station_hours["timestamp"].unique()).sort_values()
    options = BoostingParams(learning_rate=0.05, max_iter=5, min_samples_leaf=2)
    result = TrainService(options).train(
        TrainInput(station_hours, FEATURES, TARGETS, validation_start=hours[2]),
    )

    assert result.split.train_end == hours[1]
    assert result.split.validation_start == hours[2]
    assert result.split.train_rows == 4
    assert result.split.validation_rows == 6
    for estimator in result.params["estimators"].values():
        assert estimator["learning_rate"] == options.learning_rate
        assert estimator["max_iter"] == options.max_iter
        assert estimator["min_samples_leaf"] == options.min_samples_leaf


def test_train_rejects_unusable_input(station_hours):
    """Require a nonempty frame, valid features and a usable time split."""
    with pytest.raises(ValueError, match="non-empty"):
        TrainInput(station_hours.iloc[:0], FEATURES, TARGETS)
    with pytest.raises(ValueError, match="feature_columns"):
        TrainInput(station_hours, (*FEATURES, "timestamp"), TARGETS)
    with pytest.raises(ValueError, match="test_fraction"):
        TrainInput(station_hours, FEATURES, TARGETS, test_fraction=1)
    with pytest.raises(ValueError, match="UTC hour"):
        TrainInput(station_hours, FEATURES, TARGETS, validation_start=pd.Timestamp("2026-08-03"))
    with pytest.raises(ValueError, match="both training and validation"):
        cutoff = station_hours["timestamp"].min()
        TrainService().train(TrainInput(station_hours, FEATURES, TARGETS, validation_start=cutoff))

    one_hour = station_hours.loc[station_hours["timestamp"].eq(station_hours["timestamp"].min())]
    with pytest.raises(ValueError, match="two unique UTC hours"):
        TrainService().train(TrainInput(one_hour, FEATURES, TARGETS))
