"""Contracts of the TRAIN step."""

from dataclasses import dataclass
from datetime import datetime
from typing import TypedDict

import pandas as pd

from bikeflow.contracts.process import WEATHER_FEATURE_COLUMNS

_TARGET_COLUMNS = ("departures", "arrivals")
_CALENDAR_KEYS = {"station_id", "weekday", "hour"}
_MODEL_FEATURES = _CALENDAR_KEYS | {
    "month", "is_weekend", "is_holiday", *WEATHER_FEATURE_COLUMNS,
}


@dataclass(frozen=True)
class BoostingParams:
    """Tree and learning parameters shared by both flow regressors."""

    learning_rate: float = 0.05
    max_iter: int = 200
    max_leaf_nodes: int = 63
    min_samples_leaf: int = 50
    l2_regularization: float = 1.0


@dataclass(frozen=True)
class TrainInput:
    """Processed station-hour table and manifest, with a chronological holdout.

    The dataset is read-only. Its UTC timestamp is the split key, separate
    from the features used to fit and predict. The final test_fraction of
    unique hours forms the validation set unless validation_start gives an
    explicit UTC hour.
    """

    dataset: pd.DataFrame
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    test_fraction: float = 0.20
    validation_start: datetime | None = None

    def __post_init__(self) -> None:
        if type(self.test_fraction) not in (int, float) or not 0 < self.test_fraction < 1:
            raise ValueError("test_fraction must be between 0 and 1 (exclusive)")
        if self.validation_start is not None:
            if not isinstance(self.validation_start, datetime):
                raise ValueError("validation_start must be a timezone-aware UTC hour start")
            start = pd.Timestamp(self.validation_start)
            if pd.isna(start) or str(start.tz) != "UTC" or start != start.floor("h"):
                raise ValueError("validation_start must be a timezone-aware UTC hour start")
        if not isinstance(self.target_columns, tuple) or self.target_columns != _TARGET_COLUMNS:
            raise ValueError("target_columns must be ('departures', 'arrivals')")

        features = self.feature_columns
        if not isinstance(features, tuple) or any(not isinstance(name, str) for name in features):
            raise ValueError("feature_columns must be a tuple of column names")
        feature_set = set(features)
        if len(feature_set) != len(features) or not _CALENDAR_KEYS <= feature_set <= _MODEL_FEATURES:
            raise ValueError(
                "feature_columns must contain station_id, weekday and hour, with only "
                "unique station, calendar and weather features"
            )

        frame = self.dataset
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("dataset must be a non-empty DataFrame")
        if not frame.columns.is_unique:
            raise ValueError("dataset: duplicate column names")
        required = {"timestamp", *features, *self.target_columns}
        if missing := required - set(frame.columns):
            raise ValueError(f"dataset: missing columns {sorted(missing)}")
        if frame[list(required)].isna().any().any():
            raise ValueError("dataset: missing values in required columns")
        if frame.duplicated(["station_id", "timestamp"]).any():
            raise ValueError("dataset: duplicate station-hour keys")

        times = frame["timestamp"]
        if not isinstance(times.dtype, pd.DatetimeTZDtype) or str(times.dt.tz) != "UTC":
            raise ValueError("dataset: timestamps must be timezone-aware UTC")
        if not times.eq(times.dt.floor("h")).all():
            raise ValueError("dataset: timestamps must be hour starts")

        for column in self.target_columns:
            if not pd.api.types.is_integer_dtype(frame[column]) or frame[column].lt(0).any():
                raise ValueError("dataset: targets must be non-negative integers")


@dataclass(frozen=True)
class TrainSplit:
    """Inclusive UTC hour bounds and row counts for training and validation."""

    train_start: datetime
    train_end: datetime
    train_rows: int
    validation_start: datetime
    validation_end: datetime
    validation_rows: int


class TargetMetrics(TypedDict):
    """Validation errors and training MAE calculated before the full-data refit."""

    model_mae: float
    model_rmse: float
    baseline_mae: float
    baseline_rmse: float
    train_mae: float


@dataclass(frozen=True)
class CalendarBaseline:
    """Train-only mean counts by calendar profile, from specific to general."""

    target_columns: tuple[str, ...]
    hourly_rates: tuple[pd.DataFrame, ...]
    overall_rates: pd.Series

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return one count per target and row using station, weekday and hour."""
        predictions = pd.DataFrame(
            index=pd.RangeIndex(len(frame)), columns=list(self.target_columns), dtype=float,
        )
        for profile in self.hourly_rates:
            keys = list(profile.index.names)
            estimates = frame[keys].join(profile, on=keys).reset_index(drop=True)
            predictions = predictions.fillna(estimates[list(self.target_columns)])
        return predictions.fillna(self.overall_rates).set_axis(frame.index)


@dataclass(frozen=True)
class TrainResult:
    """Two independent full-data Joblib pipelines and their evaluation metadata.

    Each value in model can be written to a .joblib file or loaded from bytes.
    Its predict method accepts a DataFrame with feature_columns and returns
    hourly counts in the input row order. params records the returned estimators.
    split, baseline, metrics and net_flow_mae describe the evaluation before
    those estimators are refitted on the complete dataset.
    """

    model: dict[str, bytes]
    model_type: str
    params: dict[str, object]
    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    split: TrainSplit
    metrics: dict[str, TargetMetrics]
    baseline: CalendarBaseline
    net_flow_mae: dict[str, float]
