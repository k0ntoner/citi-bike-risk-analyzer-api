
"""Contracts of the ANALYZE_FEATURES step."""

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class AnalyzeFeaturesInput:
    """Input of the ANALYZE_FEATURES step.

    dataset is the train-ready station-hour table produced by PROCESS.
    feature_columns and target_columns are taken from ProcessResult.
    The input DataFrame must not be modified.
    """

    dataset: pd.DataFrame
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.dataset, pd.DataFrame):
            raise ValueError("dataset: expected a DataFrame")

        if not isinstance(self.feature_columns, tuple) or not self.feature_columns:
            raise ValueError("feature_columns must be a non-empty tuple")

        if not isinstance(self.target_columns, tuple) or not self.target_columns:
            raise ValueError("target_columns must be a non-empty tuple")

        all_columns = (*self.feature_columns, *self.target_columns)

        if any(not isinstance(column, str) or not column for column in all_columns):
            raise ValueError("column names must be non-empty strings")

        if len(set(all_columns)) != len(all_columns):
            raise ValueError("feature and target columns must be unique")

        if "timestamp" in self.feature_columns or "timestamp" in self.target_columns:
            raise ValueError("timestamp is a row key, not a feature or target")

        required = {
            "station_id",
            "timestamp",
            *self.feature_columns,
            *self.target_columns,
        }

        if not self.dataset.columns.is_unique:
            raise ValueError("dataset: duplicate column names")

        missing = required - set(self.dataset.columns)
        if missing:
            raise ValueError(f"dataset: missing columns {sorted(missing)}")

        if self.dataset[list(required)].isna().any().any():
            raise ValueError("dataset: missing values in required columns")

        keys = ["station_id", "timestamp"]

        if self.dataset.duplicated(keys).any():
            raise ValueError("dataset: duplicate station-hour keys")

        times = self.dataset["timestamp"]

        if (
            not isinstance(times.dtype, pd.DatetimeTZDtype)
            or str(times.dt.tz) != "UTC"
            or not times.eq(times.dt.floor("h")).all()
        ):
            raise ValueError("dataset: timestamps must be UTC hour starts")

        for column in self.target_columns:
            values = self.dataset[column]

            if not pd.api.types.is_integer_dtype(values.dtype):
                raise ValueError(
                    f"dataset.{column}: integer target values required"
                )

            if values.lt(0).any():
                raise ValueError(
                    f"dataset.{column}: target values must be non-negative"
                )


@dataclass(frozen=True)
class CategoryCount:
    """Count of observations for one categorical value."""

    value: str
    count: int


@dataclass(frozen=True)
class DistributionBin:
    """One interval of a numerical distribution histogram."""

    label: str
    lower_bound: float
    upper_bound: float | None
    count: int


@dataclass(frozen=True)
class NumericSummary:
    """Descriptive statistics of a numerical column."""

    count: int
    mean: float
    std: float | None
    minimum: float
    q25: float
    median: float
    q75: float
    maximum: float
    zero_count: int
    zero_fraction: float

@dataclass(frozen=True)
class CategoryTargetMean:
    """Mean target values for one categorical value."""

    value: str
    sample_count: int
    target_means: tuple[tuple[str, float], ...]

@dataclass(frozen=True)
class ColumnDistribution:
    """Distribution of one feature or target column."""

    column: str
    kind: Literal["categorical", "numeric"]
    count: int
    unique_values: int
    categories: tuple[CategoryCount, ...] = ()
    category_target_means: tuple[CategoryTargetMean, ...] = ()
    bins: tuple[DistributionBin, ...] = ()
    summary: NumericSummary | None = None


@dataclass(frozen=True)
class Correlation:
    """Pearson correlation between two numerical or binary columns."""

    left_column: str
    right_column: str
    coefficient: float | None
    sample_count: int
    method: Literal["pearson"] = "pearson"


@dataclass(frozen=True)
class AnalyzeFeaturesResult:
    """Complete descriptive analysis of the train-ready dataset."""

    dataset_rows: int
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    feature_distributions: tuple[ColumnDistribution, ...]
    target_distributions: tuple[ColumnDistribution, ...]
    correlations: tuple[Correlation, ...]
