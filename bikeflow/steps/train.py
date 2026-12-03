"""TRAIN step: model training and evaluation."""

import pickle
from dataclasses import asdict, dataclass
from io import BytesIO
from math import ceil, sqrt

import pandas as pd
from joblib import dump
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from bikeflow.contracts.train import (
    BoostingParams,
    CalendarBaseline,
    TargetMetrics,
    TrainInput,
    TrainResult,
    TrainSplit,
)

_CALENDAR_PROFILES = (
    ("station_id", "weekday", "hour"),
    ("station_id", "hour"),
    ("hour",),
)


def _model_features(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    stations: pd.Index,
) -> pd.DataFrame:
    features = frame.loc[:, list(feature_columns)].copy()
    station_ids = features["station_id"]
    # Unseen stations use the estimator's missing-category path.
    known_ids = station_ids.where(station_ids.isin(stations))
    features["station_id"] = pd.Categorical(known_ids, categories=stations)
    return features


@dataclass(frozen=True)
class TrainModel:
    """Reader for earlier artifacts containing both regressors in one pickle."""

    feature_columns: tuple[str, ...]
    stations: pd.Index
    estimators: dict[str, HistGradientBoostingRegressor | DummyRegressor]

    @classmethod
    def from_bytes(cls, model_bytes: bytes) -> "TrainModel":
        """Load a trusted artifact produced by TrainService in a compatible environment."""
        model = pickle.loads(model_bytes)
        if not isinstance(model, cls):
            raise ValueError("Expected a TrainModel artifact")
        return model

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return expected departures and arrivals in the input row order."""
        features = _model_features(frame, self.feature_columns, self.stations)
        return pd.DataFrame(
            {target: estimator.predict(features) for target, estimator in self.estimators.items()},
            index=frame.index,
        )


def _joblib_bytes(pipeline: Pipeline) -> bytes:
    buffer = BytesIO()
    dump(pipeline, buffer, compress=3)
    return buffer.getvalue()


def _net_flow_mae(actual: pd.DataFrame, predicted: pd.DataFrame) -> float:
    # Use signed real values for the difference, including with unsigned targets.
    actual_flow = actual["arrivals"].astype(float) - actual["departures"].astype(float)
    predicted_flow = predicted["arrivals"] - predicted["departures"]
    return float(mean_absolute_error(actual_flow, predicted_flow))


class TrainService:
    """Train hourly station flow models and evaluate them on future hours."""

    def __init__(self, boosting_params: BoostingParams = BoostingParams()) -> None:
        """Use one boosting configuration for both targets."""
        self._boosting_params = boosting_params

    def _fit_target_model(
        self,
        features: pd.DataFrame,
        counts: pd.Series,
        stations: pd.Index,
    ) -> Pipeline:
        if counts.eq(0).all():
            estimator = DummyRegressor(strategy="constant", constant=0.0)
        else:
            estimator = HistGradientBoostingRegressor(
                loss="poisson",
                early_stopping=False,
                random_state=0,
                **asdict(self._boosting_params),
            )
        prep = FunctionTransformer(
            _model_features,
            kw_args={"feature_columns": tuple(features.columns), "stations": stations},
        )
        return Pipeline([("features", prep), ("regressor", estimator)]).fit(features, counts)

    def train(self, step_input: TrainInput) -> TrainResult:
        """Evaluate on a chronological holdout, then refit both models on every row."""
        frame = step_input.dataset
        times = frame["timestamp"]
        hours = pd.DatetimeIndex(times.unique()).sort_values()
        if len(hours) < 2:
            raise ValueError("TRAIN requires at least two unique UTC hours")

        if step_input.validation_start is None:
            validation_hours = min(ceil(len(hours) * step_input.test_fraction), len(hours) - 1)
            cutoff_index = len(hours) - validation_hours
            validation_fraction = step_input.test_fraction
        else:
            cutoff_index = hours.searchsorted(step_input.validation_start)
            if not 0 < cutoff_index < len(hours):
                raise ValueError("validation_start must leave hours for both training and validation")
            validation_fraction = (len(hours) - cutoff_index) / len(hours)
        cutoff = hours[cutoff_index]
        train = frame.loc[times.lt(cutoff)]
        validation = frame.loc[times.ge(cutoff)]
        feature_columns = step_input.feature_columns
        features = list(feature_columns)
        targets = list(step_input.target_columns)
        train_features = train[features]
        validation_features = validation[features]
        actual = validation[targets]

        train_stations = pd.Index(train["station_id"].unique()).sort_values()
        baseline = CalendarBaseline(
            target_columns=step_input.target_columns,
            hourly_rates=tuple(
                train.groupby(list(keys), observed=True, sort=False)[targets].mean()
                for keys in _CALENDAR_PROFILES
            ),
            overall_rates=train[targets].mean(),
        )
        baseline_predictions = baseline.predict(validation_features)
        model_predictions = pd.DataFrame(index=validation.index)
        metrics: dict[str, TargetMetrics] = {}
        for target in targets:
            counts = train[target]
            evaluation_model = self._fit_target_model(train_features, counts, train_stations)
            expected = actual[target]
            forecast = evaluation_model.predict(validation_features)
            calendar_forecast = baseline_predictions[target]
            metrics[target] = {
                "model_mae": float(mean_absolute_error(expected, forecast)),
                "model_rmse": sqrt(mean_squared_error(expected, forecast)),
                "baseline_mae": float(mean_absolute_error(expected, calendar_forecast)),
                "baseline_rmse": sqrt(mean_squared_error(expected, calendar_forecast)),
                "train_mae": float(mean_absolute_error(counts, evaluation_model.predict(train_features))),
            }
            model_predictions[target] = forecast

        net_flow_mae = {
            "model": _net_flow_mae(actual, model_predictions),
            "baseline": _net_flow_mae(actual, baseline_predictions),
        }

        full_features = frame[features]
        full_stations = pd.Index(frame["station_id"].unique()).sort_values()
        models: dict[str, bytes] = {}
        estimator_params: dict[str, object] = {}
        for target in targets:
            final_model = self._fit_target_model(full_features, frame[target], full_stations)
            models[target] = _joblib_bytes(final_model)
            estimator = final_model.named_steps["regressor"]
            estimator_params[target] = {"class": type(estimator).__name__, **estimator.get_params()}

        params: dict[str, object] = {
            "validation_fraction": validation_fraction,
            "scikit_learn_version": sklearn_version,
            "estimators": estimator_params,
        }
        return TrainResult(
            model=models,
            model_type=HistGradientBoostingRegressor.__name__,
            params=params,
            feature_columns=feature_columns,
            target_columns=step_input.target_columns,
            split=TrainSplit(
                train_start=hours[0].to_pydatetime(),
                train_end=hours[cutoff_index - 1].to_pydatetime(),
                train_rows=len(train),
                validation_start=cutoff.to_pydatetime(),
                validation_end=hours[-1].to_pydatetime(),
                validation_rows=len(validation),
            ),
            metrics=metrics,
            baseline=baseline,
            net_flow_mae=net_flow_mae,
        )
