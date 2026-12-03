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
            "departures": pd.Series([2, 5, 4, 5, 0, 5, 2, 5, 12, 1], dtype="uint16"),
            "arrivals": pd.Series([1, 4] * 4 + [3, 5], dtype="uint16"),
        },
    )
    return frame.sample(frac=1, random_state=0)


def test_train_evaluates_latest_complete_hour_and_preserves_input(station_hours, tmp_path):
    """Evaluate both forecasts on held-out hours and load both Joblib files."""
    original = station_hours.copy(deep=True)
    result = TrainService().train(TrainInput(station_hours, FEATURES, TARGETS))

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
    assert result.net_flow_mae["baseline"] == pytest.approx(6.5)
    pd.testing.assert_frame_equal(station_hours, original)

    held_out = station_hours.loc[station_hours["timestamp"].eq(result.split.validation_start)]
    earlier = station_hours.loc[station_hours["timestamp"].lt(result.split.validation_start)]
    validation_features = held_out[list(result.feature_columns)]
    train_features = earlier[list(result.feature_columns)]
    expected_baseline = {"HB001": (5, 4), "JC001": (2, 1)}
    baseline = result.baseline.predict(validation_features)
    assert baseline.index.equals(held_out.index)
    assert list(baseline.itertuples(index=False, name=None)) == [
        expected_baseline[station] for station in validation_features["station_id"]
    ]
    for target in TARGETS:
        path = tmp_path / f"{target}.joblib"
        path.write_bytes(result.model[target])
        artifact = load(path)
        forecast = artifact.predict(validation_features)
        assert (forecast >= 0).all()
        errors = forecast - held_out[target]
        assert errors.abs().mean() == pytest.approx(result.metrics[target]["model_mae"])
        assert sqrt(errors.pow(2).mean()) == pytest.approx(result.metrics[target]["model_rmse"])
        train_errors = artifact.predict(train_features) - earlier[target]
        assert train_errors.abs().mean() == pytest.approx(result.metrics[target]["train_mae"])


def test_train_handles_zero_targets_and_an_unseen_station(station_hours):
    """Use a zero model for a zero target and a calendar fallback for new stations."""
    is_validation = station_hours["timestamp"].eq(station_hours["timestamp"].max())
    station_hours.loc[is_validation & station_hours["station_id"].eq("JC001"), "station_id"] = "JC999"
    station_hours.loc[~is_validation, "arrivals"] = 0

    result = TrainService().train(TrainInput(station_hours, FEATURES, TARGETS))
    features = station_hours.loc[is_validation, list(result.feature_columns)]
    departures = load(BytesIO(result.model["departures"])).predict(features)
    arrivals = load(BytesIO(result.model["arrivals"])).predict(features)
    assert (departures >= 0).all()
    assert (arrivals == 0).all()
    assert result.params["estimators"]["arrivals"]["class"] == "DummyRegressor"
    assert result.metrics["departures"]["baseline_mae"] == pytest.approx(6.25)
    assert result.metrics["arrivals"]["model_mae"] == pytest.approx(4)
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
