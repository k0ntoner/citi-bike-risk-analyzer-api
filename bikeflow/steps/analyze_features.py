"""ANALYZE_FEATURES step: statistics of the train-ready dataset for the UI."""

import math

import pandas as pd

from bikeflow.contracts.analyze_features import (
    AnalyzeFeaturesInput,
    AnalyzeFeaturesResult,
    CategoryCount,
    CategoryTargetMean,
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
_COUNT_HISTOGRAM_TAIL_FROM = 10


class AnalyzeFeaturesService:
    """Describes the train-ready dataset without modifying it."""

    def analyze_features(
        self,
        step_input: AnalyzeFeaturesInput,
    ) -> AnalyzeFeaturesResult:
        """Calculate feature/target distributions and correlations."""

        dataset = step_input.dataset

        feature_distributions = tuple(
            _build_distribution(
                dataset=dataset,
                column=column,
                target_columns=step_input.target_columns,
            )
            for column in step_input.feature_columns
        )

        target_distributions = tuple(
            _build_distribution(
                dataset=dataset,
                column=column,
                is_target=True,
            )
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
    target_columns: tuple[str, ...] = (),
    is_target: bool = False,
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
        return _build_categorical_distribution(
            dataset=dataset,
            column=column,
            target_columns=target_columns,
        )

    return _build_numeric_distribution(
        column=column,
        values=values,
        bins=bins,
        discrete_count=is_target,
    )


def _build_categorical_distribution(
    dataset: pd.DataFrame,
    column: str,
    target_columns: tuple[str, ...],
) -> ColumnDistribution:
    """Count categories and calculate mean target values for each category."""

    category_values = dataset[column].astype("string")

    counts = category_values.value_counts(dropna=False)

    # Group the original dataset by the string representation of the category.
    # This does not modify the input DataFrame.
    grouped = dataset.groupby(
        category_values,
        sort=False,
        dropna=False,
    )

    target_means_by_category = (
        grouped[list(target_columns)].mean()
        if target_columns
        else pd.DataFrame()
    )

    ordered_values = sorted(
        counts.index,
        key=lambda value: (-int(counts[value]), str(value)),
    )

    categories = tuple(
        CategoryCount(
            value=str(value),
            count=int(counts[value]),
        )
        for value in ordered_values
    )

    category_target_means = tuple(
        CategoryTargetMean(
            value=str(value),
            sample_count=int(counts[value]),
            target_means=tuple(
                (
                    target_column,
                    float(target_means_by_category.loc[value, target_column]),
                )
                for target_column in target_columns
            ),
        )
        for value in ordered_values
    )

    return ColumnDistribution(
        column=column,
        kind="categorical",
        count=len(category_values),
        unique_values=int(category_values.nunique(dropna=False)),
        categories=categories,
        category_target_means=category_target_means,
    )


def _build_numeric_distribution(
    column: str,
    values: pd.Series,
    bins: int,
    discrete_count: bool = False,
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

    if discrete_count:
        histogram = _build_count_histogram(
            known,
            tail_from=_COUNT_HISTOGRAM_TAIL_FROM,
        )
    else:
        intervals = pd.cut(
            known,
            bins=bins,
            include_lowest=True,
        )

        interval_counts = intervals.value_counts(sort=False)

        histogram = tuple(
            DistributionBin(
                label=str(interval),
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


def _build_count_histogram(
    values: pd.Series,
    tail_from: int = _COUNT_HISTOGRAM_TAIL_FROM,
) -> tuple[DistributionBin, ...]:
    """Build exact integer buckets and one aggregated upper-tail bucket."""

    counts = values.value_counts()

    result = [
        DistributionBin(
            label=str(value),
            lower_bound=float(value),
            upper_bound=float(value + 1),
            count=int(counts.get(value, 0)),
        )
        for value in range(tail_from)
    ]

    result.append(
        DistributionBin(
            label=f"{tail_from}+",
            lower_bound=float(tail_from),
            upper_bound=None,
            count=int(values.ge(tail_from).sum()),
        )
    )

    return tuple(result)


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
                    value = pair["left"].corr(
                        pair["right"],
                        method="pearson",
                    )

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
