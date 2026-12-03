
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


def test_categorical_distribution_includes_target_means(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Categorical features include mean values of all target columns."""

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

    means = {
        item.value: item
        for item in station_distribution.category_target_means
    }

    jc001 = means["JC001"]
    hb001 = means["HB001"]

    assert jc001.sample_count == 2
    assert dict(jc001.target_means) == {
        "departures": 1.5,
        "arrivals": 3.5,
    }

    assert hb001.sample_count == 2
    assert dict(hb001.target_means) == {
        "departures": 3.5,
        "arrivals": 1.5,
    }


def test_categorical_distribution_calculates_means_for_time_categories(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Time categories also contain average target values."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    hour_distribution = next(
        item for item in result.feature_distributions
        if item.column == "hour"
    )

    means = {
        item.value: item
        for item in hour_distribution.category_target_means
    }

    hour_8 = means["8"]
    hour_9 = means["9"]

    assert hour_8.sample_count == 2
    assert dict(hour_8.target_means) == {
        "departures": 2.0,
        "arrivals": 3.0,
    }

    assert hour_9.sample_count == 2
    assert dict(hour_9.target_means) == {
        "departures": 3.0,
        "arrivals": 2.0,
    }


def test_boolean_categories_include_target_means(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Boolean categorical features also include target means."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    weekend_distribution = next(
        item for item in result.feature_distributions
        if item.column == "is_weekend"
    )

    assert len(weekend_distribution.category_target_means) == 1

    category = weekend_distribution.category_target_means[0]

    assert category.value == "False"
    assert category.sample_count == 4
    assert dict(category.target_means) == {
        "departures": 2.5,
        "arrivals": 2.5,
    }


def test_target_histogram_uses_discrete_count_buckets(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Integer targets use exact buckets from 0 to 9 and one 10+ bucket."""

    training_dataset["departures"] = [0, 9, 10, 15]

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

    bins = {
        item.label: item
        for item in departures.bins
    }

    assert len(bins) == 11

    assert bins["0"].count == 1
    assert bins["9"].count == 1
    assert bins["10+"].count == 2

    assert bins["1"].count == 0
    assert bins["5"].count == 0

    assert bins["10+"].upper_bound is None

    assert sum(item.count for item in departures.bins) == 4


def test_target_histogram_preserves_zero_values(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Zero-demand observations are represented by their own bucket."""

    training_dataset["departures"] = [0, 0, 0, 1]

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

    bins = {
        item.label: item.count
        for item in departures.bins
    }

    assert bins["0"] == 3
    assert bins["1"] == 1
    assert sum(bins.values()) == len(training_dataset)


def test_numeric_feature_histogram_has_labels(
    training_dataset,
    feature_columns,
    target_columns,
):
    """Regular numeric histograms provide labels for every interval."""

    step_input = AnalyzeFeaturesInput(
        dataset=training_dataset,
        feature_columns=feature_columns,
        target_columns=target_columns,
    )

    result = AnalyzeFeaturesService().analyze_features(step_input)

    temperature = next(
        item for item in result.feature_distributions
        if item.column == "temperature_c"
    )

    assert temperature.kind == "numeric"
    assert temperature.bins
    assert all(item.label for item in temperature.bins)
    assert sum(item.count for item in temperature.bins) == 4
