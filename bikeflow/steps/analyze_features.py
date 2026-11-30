"""ANALYZE_FEATURES step: statistics of the train-ready dataset for the UI."""

import math

import pandas as pd

from bikeflow.contracts.analyze_features import (
    AnalyzeFeaturesInput,
    AnalyzeFeaturesResult,
    CategoryCount,
    ColumnDistribution,
    Correlation,
    DistributionBin,
    NumericSummary,
)


# These columns are categorical or cyclic, even though some are numeric.
# Pearson correlation would be misleading for them.
_CATEGORICAL_FEATURES = {
    "station_id",
    "hour",
    "weekday",
    "month",
}

_DEFAULT_HISTOGRAM_BINS = 20


class AnalyzeFeaturesService:
    """Describes the train-ready dataset without modifying it."""

    def analyze_features(
        self,
        step_input: AnalyzeFeaturesInput,
    ) -> AnalyzeFeaturesResult:
        """Calculate feature/target distributions and correlations."""

        dataset = step_input.dataset

        feature_distributions = tuple(
            _build_distribution(dataset, column)
            for column in step_input.feature_columns
        )

        target_distributions = tuple(
            _build_distribution(dataset, column)
            for column in step_input.target_columns
        )

        correlations = tuple(
            _calculate_correlations(
                dataset,
                step_input.feature_columns,
                step_input.target_columns,
            )
        )

        return AnalyzeFeaturesResult(
            dataset_rows=len(dataset),
            feature_columns=step_input.feature_columns,
            target_columns=step_input.target_columns,
            feature_distributions=feature_distributions,
            target_distributions=target_distributions,
            correlations=correlations,
        )


def _build_distribution(
    dataset: pd.DataFrame,
    column: str,
    bins: int = _DEFAULT_HISTOGRAM_BINS,
) -> ColumnDistribution:
    """Build a categorical or numerical distribution for one column."""

    values = dataset[column]

    is_categorical = (
        column in _CATEGORICAL_FEATURES
        or pd.api.types.is_bool_dtype(values.dtype)
        or not pd.api.types.is_numeric_dtype(values.dtype)
    )

    if is_categorical:
        return _build_categorical_distribution(column, values)

    return _build_numeric_distribution(column, values, bins)


def _build_categorical_distribution(
    column: str,
    values: pd.Series,
) -> ColumnDistribution:
    """Count occurrences of each categorical value."""

    counts = values.astype("string").value_counts(dropna=False)

    categories = tuple(
        CategoryCount(
            value=str(value),
            count=int(count),
        )
        for value, count in sorted(
            counts.items(),
            key=lambda item: (-int(item[1]), str(item[0])),
        )
    )

    return ColumnDistribution(
        column=column,
        kind="categorical",
        count=len(values),
        unique_values=int(values.nunique(dropna=False)),
        categories=categories,
    )


def _build_numeric_distribution(
    column: str,
    values: pd.Series,
    bins: int,
) -> ColumnDistribution:
    """Build a histogram and descriptive statistics for numeric values."""

    numeric = pd.to_numeric(values, errors="raise").astype("float64")
    known = numeric.dropna()

    if known.empty:
        return ColumnDistribution(
            column=column,
            kind="numeric",
            count=0,
            unique_values=0,
        )

    # Histogram intervals. pd.cut also handles a constant-valued column.
    intervals = pd.cut(
        known,
        bins=bins,
        include_lowest=True,
    )

    interval_counts = intervals.value_counts(sort=False)

    histogram = tuple(
        DistributionBin(
            lower_bound=float(interval.left),
            upper_bound=float(interval.right),
            count=int(count),
        )
        for interval, count in interval_counts.items()
    )

    std_value = known.std()

    summary = NumericSummary(
        count=len(known),
        mean=float(known.mean()),
        std=float(std_value) if pd.notna(std_value) else None,
        minimum=float(known.min()),
        q25=float(known.quantile(0.25)),
        median=float(known.median()),
        q75=float(known.quantile(0.75)),
        maximum=float(known.max()),
        zero_count=int(known.eq(0).sum()),
        zero_fraction=float(known.eq(0).mean()),
    )

    return ColumnDistribution(
        column=column,
        kind="numeric",
        count=len(known),
        unique_values=int(known.nunique()),
        bins=histogram,
        summary=summary,
    )


def _calculate_correlations(
    dataset: pd.DataFrame,
    feature_columns: tuple[str, ...],
    target_columns: tuple[str, ...],
) -> list[Correlation]:
    """Calculate pairwise Pearson correlations for eligible columns.

    Categorical identifiers and cyclic time columns are excluded.
    Boolean features are converted to 0/1.
    """

    numeric_columns = []

    for column in feature_columns:
        if column in _CATEGORICAL_FEATURES:
            continue

        values = dataset[column]

        if (
            pd.api.types.is_numeric_dtype(values.dtype)
            or pd.api.types.is_bool_dtype(values.dtype)
        ):
            numeric_columns.append(column)

    numeric_columns.extend(target_columns)

    # Remove duplicates while preserving the original order.
    numeric_columns = list(dict.fromkeys(numeric_columns))

    result = []

    for index, left_column in enumerate(numeric_columns):
        for right_column in numeric_columns[index + 1:]:
            left = dataset[left_column]
            right = dataset[right_column]

            if pd.api.types.is_bool_dtype(left.dtype):
                left = left.astype("int8")

            if pd.api.types.is_bool_dtype(right.dtype):
                right = right.astype("int8")

            pair = pd.concat(
                [
                    pd.to_numeric(left, errors="coerce").rename("left"),
                    pd.to_numeric(right, errors="coerce").rename("right"),
                ],
                axis=1,
            ).dropna()

            coefficient = None

            if len(pair) >= 2:
                left_std = pair["left"].std()
                right_std = pair["right"].std()

                # Correlation is undefined if either column is constant.
                if left_std > 0 and right_std > 0:
                    value = pair["left"].corr(pair["right"], method="pearson")

                    if pd.notna(value) and math.isfinite(float(value)):
                        coefficient = float(value)

            result.append(
                Correlation(
                    left_column=left_column,
                    right_column=right_column,
                    coefficient=coefficient,
                    sample_count=len(pair),
                )
            )

    return result

def _build_count_histogram(
    values: pd.Series,
    tail_from: int = 10,
) -> tuple[DistributionBin, ...]:

    counts = values.value_counts()

    result = []

    for value in range(tail_from):
        result.append(
            DistributionBin(
                lower_bound=float(value),
                upper_bound=float(value + 1),
                count=int(counts.get(value, 0)),
            )
        )

    result.append(
        DistributionBin(
            lower_bound=float(tail_from),
            upper_bound=float("inf"),
            count=int(counts[counts.index >= tail_from].sum()),
        )
    )

    return tuple(result)