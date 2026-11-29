
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

from bikeflow.contracts.analyze_features import AnalyzeFeaturesInput
from bikeflow.steps.analyze_features import AnalyzeFeaturesService


@pytest.fixture
def training_dataset():
    """Create a small train-ready dataset for analysis tests."""

    return pd.DataFrame({
        "station_id": ["JC001", "JC001", "HB001", "HB001"],
        "timestamp": pd.date_range(
            "2026-01-01",
            periods=4,
            freq="h",
            tz="UTC",
        ),
        "hour": [8, 9, 8, 9],
        "weekday": [3, 3, 3, 3],
        "month": [1, 1, 1, 1],
        "is_weekend": [False, False, False, False],
        "is_holiday": [False, False, False, False],
        "temperature_c": [5.0, 6.0, 7.0, 8.0],
        "precipitation_mm": [0.0, 0.0, 1.0, 2.0],
        "wind_speed_ms": [3.0, 4.0, 5.0, 6.0],
        "departures": [1, 2, 3, 4],
        "arrivals": [4, 3, 2, 1],
    })


@pytest.fixture
def feature_columns():
    return (
        "station_id",
        "hour",
        "weekday",
        "month",
        "is_weekend",
        "is_holiday",
        "temperature_c",
        "precipitation_mm",
        "wind_speed_ms",
    )


@pytest.fixture
def target_columns():
    return ("departures", "arrivals")


def test_analyze_features_returns_all_distributions(
    training_dataset,
    feature_columns,
    target_columns,
):
    """The result contains distributions for all features and targets."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    assert result.dataset_rows == 4

    assert len(result.feature_distributions) == len(feature_columns)
    assert len(result.target_distributions) == len(target_columns)

    assert {
        item.column for item in result.feature_distributions
    } == set(feature_columns)

    assert {
        item.column for item in result.target_distributions
    } == set(target_columns)


def test_categorical_distribution(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Station IDs are analyzed as categories, not numeric values."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    station_distribution = next(
        item for item in result.feature_distributions
        if item.column == "station_id"
    )

    assert station_distribution.kind == "categorical"
    assert station_distribution.unique_values == 2

    counts = {
        item.value: item.count
        for item in station_distribution.categories
    }

    assert counts == {
        "JC001": 2,
        "HB001": 2,
    }


def test_target_distribution(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Target distributions contain numeric summaries."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    departures = next(
        item for item in result.target_distributions
        if item.column == "departures"
    )

    assert departures.kind == "numeric"
    assert departures.summary is not None
    assert departures.summary.mean == 2.5
    assert departures.summary.minimum == 1.0
    assert departures.summary.maximum == 4.0


def test_correlations_are_calculated(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Numeric and binary columns are included in correlation analysis."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    correlation = next(
        item for item in result.correlations
        if item.left_column == "departures"
        and item.right_column == "arrivals"
    )

    assert correlation.coefficient == pytest.approx(-1.0)
    assert correlation.sample_count == 4


def test_input_dataframe_is_not_modified(
    training_dataset,
    feature_columns,
    target_columns,
):
    """ANALYZE_FEATURES must not modify the shared training dataset."""

    original = training_dataset.copy(deep=True)

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    AnalyzeFeaturesService().analyze_features(step_input)

    assert_frame_equal(training_dataset, original)

def test_constant_columns_have_no_correlation(
    training_dataset,
    feature_columns,
    target_columns,
):
    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    weekend_holiday = next(
        item for item in result.correlations
        if item.left_column == "is_weekend"
        and item.right_column == "is_holiday"
    )

    assert weekend_holiday.coefficient is None
