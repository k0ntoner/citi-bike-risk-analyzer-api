"""Risk forecast: which stations may be empty or full in the next minutes.

The TRAIN models predict hourly departures and arrivals of a station. The
forecast starts from the live GBFS state of every station, adds the expected
flows over the horizon and turns them into the probability of being empty or
full at its end. See ``docs/risk.md`` for the method and its assumptions.
"""

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson, skellam

from bikeflow.contracts.features import add_calendar_features
from bikeflow.contracts.process import WEATHER_FEATURE_COLUMNS, validate_weather
from bikeflow.service.dto import (
    HourWeatherDto,
    PipelineRunDto,
    RiskDirection,
    RiskDto,
    RiskLevel,
    StationRiskDto,
    StationStateDto,
    TrainStepDto,
)
from bikeflow.service.gbfs_source import GbfsSource
from bikeflow.service.pipeline_run_service import PipelineRunService
from bikeflow.service.weather_source import OpenMeteoForecastSource
from bikeflow.storage.dataset_store import LocalDatasetStore
from bikeflow.storage.models import StepStatus

log = logging.getLogger(__name__)

# Risk level from the larger of P(empty) and P(full):
# low below MEDIUM_RISK_THRESHOLD, high from HIGH_RISK_THRESHOLD, medium in between.
MEDIUM_RISK_THRESHOLD = 0.2
HIGH_RISK_THRESHOLD = 0.5

# Allowed horizon of one forecast, in minutes.
MIN_HORIZON_MINUTES = 1
MAX_HORIZON_MINUTES = 180

# Allowed what-if weather values, (min, max) per weather feature; wide enough for
# any weather of the region, narrow enough to stay near what the models were trained on.
WHAT_IF_RANGES = {
    "temperature_c": (-30.0, 45.0),
    "precipitation_mm": (0.0, 50.0),
    "wind_speed_ms": (0.0, 40.0),
}

_HOUR = pd.Timedelta(hours=1)
_TARGETS = ("departures", "arrivals")


class NoModelsError(LookupError):
    """Raised when no completed run with trained models exists."""


class LiveDataError(RuntimeError):
    """Raised when the live station state or the weather forecast cannot be loaded."""


def split_horizon(start: pd.Timestamp, minutes: int) -> list[tuple[pd.Timestamp, float]]:
    """Split [start, start + minutes) over the UTC hours it overlaps.

    Returns (hour start, overlapped fraction of that hour) pairs in time order;
    the fractions sum to minutes / 60. E.g. 14:40 with 30 minutes gives
    (14:00, 1/3) and (15:00, 1/6).
    """
    if not isinstance(start, pd.Timestamp) or start.tz is None:
        raise ValueError("start: a timezone-aware Timestamp is required")
    if type(minutes) is not int or minutes <= 0:
        raise ValueError("minutes: a positive integer is required")
    start = start.tz_convert("UTC")
    end = start + pd.Timedelta(minutes=minutes)
    buckets = []
    hour = start.floor("h")
    while hour < end:
        overlap = min(end, hour + _HOUR) - max(start, hour)
        buckets.append((hour, overlap / _HOUR))
        hour += _HOUR
    return buckets


def empty_full_probabilities(
    bikes: np.ndarray,
    docks: np.ndarray,
    arrivals: np.ndarray,
    departures: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Probability of no bikes and of no free docks at the end of the horizon.

    Arrivals A and departures D are independent Poisson counts with the given
    means, so A − D is Skellam-distributed. The station is empty when
    A − D ≤ −bikes and full when A − D ≥ docks. When a mean is 0 the
    difference is a (negated) Poisson count, or 0 when both are; scipy's Skellam
    returns nan there, so those cases use the exact formulas.
    """
    bikes, docks, arrivals, departures = np.broadcast_arrays(
        *(np.asarray(v, dtype=float) for v in (bikes, docks, arrivals, departures))
    )
    if (bikes < 0).any() or (docks < 0).any() or (arrivals < 0).any() or (departures < 0).any():
        raise ValueError("bikes, docks and expected flows must be non-negative")
    has_arrivals = arrivals > 0
    has_departures = departures > 0
    # Any positive mean keeps scipy away from nan in the branches not selected.
    safe_arrivals = np.where(has_arrivals, arrivals, 1.0)
    safe_departures = np.where(has_departures, departures, 1.0)

    conditions = [
        has_arrivals & has_departures,
        has_departures,  # no arrivals: A − D = −D
        has_arrivals,  # no departures: A − D = A
    ]
    p_empty = np.select(conditions, [
        skellam.cdf(-bikes, safe_arrivals, safe_departures),
        poisson.sf(bikes - 1, safe_departures),
        poisson.cdf(-bikes, safe_arrivals),
    ], default=(bikes == 0).astype(float))
    p_full = np.select(conditions, [
        skellam.sf(docks - 1, safe_arrivals, safe_departures),
        poisson.cdf(-docks, safe_departures),
        poisson.sf(docks - 1, safe_arrivals),
    ], default=(docks == 0).astype(float))
    return np.clip(p_empty, 0.0, 1.0), np.clip(p_full, 0.0, 1.0)


def risk_level(p_empty: float, p_full: float) -> tuple[RiskLevel, RiskDirection]:
    """Risk level from the larger probability, and which one it is (empty on a tie)."""
    direction: RiskDirection = "empty" if p_empty >= p_full else "full"
    risk = max(p_empty, p_full)
    if risk >= HIGH_RISK_THRESHOLD:
        return "high", direction
    if risk >= MEDIUM_RISK_THRESHOLD:
        return "medium", direction
    return "low", direction


class RiskService:
    """Forecasts the empty/full risk of every station of our network.

    Uses the models of the latest completed pipeline run, loaded once and
    kept in memory until a newer run completes. ``predict`` fetches the live
    station state and weather forecast; ``predict_with_weather`` uses the live
    station state with constant weather given by the user (what-if);
    ``forecast`` does the calculation on data passed in.

    Args:
        run_service: Finds the latest completed run.
        gbfs_source: Live state of our stations.
        weather_source: Hourly weather forecast for the regional point of training.
        data_root: Folder the model keys of TRAIN are relative to.
        default_minutes: Horizon used when ``predict`` gets none.
        clock: Current time, timezone-aware; replaced in tests.
    """

    def __init__(
        self,
        run_service: PipelineRunService,
        gbfs_source: GbfsSource,
        weather_source: OpenMeteoForecastSource,
        data_root: str | Path,
        default_minutes: int,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        _validate_minutes(default_minutes)
        self._run_service = run_service
        self._gbfs_source = gbfs_source
        self._weather_source = weather_source
        self._data_root = Path(data_root)
        self._default_minutes = default_minutes
        self._clock = clock
        # Run id, its TRAIN step and loaded models; replaced when a newer run completes.
        self._models: tuple[int, TrainStepDto, dict[str, object]] | None = None
        self._lock = threading.Lock()

    def predict(self, minutes: int | None = None) -> RiskDto:
        """Forecast every station from now for ``minutes`` (default: the configured horizon).

        Raises:
            ValueError: ``minutes`` is out of range.
            NoModelsError: No completed run with trained models exists.
            LiveDataError: GBFS or the weather forecast could not be loaded.
        """
        start, minutes, stations = self._live_start(minutes)
        buckets = split_horizon(start, minutes)
        try:
            weather = self._weather_source.fetch(buckets[0][0], buckets[-1][0] + _HOUR)
        except (requests.RequestException, ValueError) as error:
            raise LiveDataError(f"Weather forecast is unavailable: {error}") from error
        return self.forecast(stations, weather, start, minutes)

    def predict_with_weather(
        self,
        minutes: int | None,
        temperature_c: float,
        precipitation_mm: float,
        wind_speed_ms: float,
    ) -> RiskDto:
        """What-if forecast: like ``predict``, but with the given weather instead of the forecast.

        The same values are used for every hour of the horizon; the station state
        is still the live one. The weather forecast is not called. The result is
        marked ``what_if``.

        Raises:
            ValueError: ``minutes`` or a weather value is out of range (``WHAT_IF_RANGES``).
            NoModelsError: No completed run with trained models exists.
            LiveDataError: GBFS could not be loaded.
        """
        values = {
            "temperature_c": temperature_c,
            "precipitation_mm": precipitation_mm,
            "wind_speed_ms": wind_speed_ms,
        }
        for name, value in values.items():
            low, high = WHAT_IF_RANGES[name]
            if not low <= float(value) <= high:  # also rejects nan
                raise ValueError(f"{name} must be from {low:g} to {high:g}")
        start, minutes, stations = self._live_start(minutes)
        hours = [hour for hour, _ in split_horizon(start, minutes)]
        weather = pd.DataFrame({
            "timestamp": pd.DatetimeIndex(hours),
            **{name: float(value) for name, value in values.items()},
        })
        return self.forecast(stations, weather, start, minutes).model_copy(update={"what_if": True})

    def _live_start(self, minutes: int | None) -> tuple[pd.Timestamp, int, tuple[StationStateDto, ...]]:
        """Start of the horizon (now), the validated horizon and the live station state.

        Models are loaded first, so a missing run fails with ``NoModelsError``
        before the live sources are called.
        """
        minutes = self._default_minutes if minutes is None else minutes
        _validate_minutes(minutes)
        start = pd.Timestamp(self._clock()).tz_convert("UTC")
        self._load_models()
        try:
            stations = self._gbfs_source.fetch()
        except (requests.RequestException, ValueError) as error:
            raise LiveDataError(f"Live station state (GBFS) is unavailable: {error}") from error
        return start, minutes, stations

    def forecast(
        self,
        stations: tuple[StationStateDto, ...],
        weather: pd.DataFrame,
        start: pd.Timestamp,
        minutes: int,
    ) -> RiskDto:
        """Forecast the given stations from ``start`` for ``minutes`` with the given weather.

        ``weather`` has the columns of the weather sources (UTC ``timestamp`` hour
        starts and the weather features) and must cover every hour the horizon
        overlaps. Inactive stations are returned without a prediction.

        Raises:
            ValueError: ``minutes`` is out of range or ``weather`` is malformed.
            NoModelsError: No completed run with trained models exists.
            LiveDataError: The weather misses a value for an hour of the horizon.
        """
        _validate_minutes(minutes)
        validate_weather(weather)
        run_id, train, models = self._load_models()
        start = start.tz_convert("UTC")
        buckets = pd.DataFrame(split_horizon(start, minutes), columns=["timestamp", "fraction"])

        hour_weather = buckets.merge(
            weather[["timestamp", *WEATHER_FEATURE_COLUMNS]], on="timestamp", how="left",
        )
        missing = hour_weather[list(WEATHER_FEATURE_COLUMNS)].isna().any(axis=1)
        if missing.any():
            hours = ", ".join(t.isoformat() for t in hour_weather.loc[missing, "timestamp"])
            raise LiveDataError(f"Weather forecast has no values for {hours}")

        active = [s for s in stations if s.is_installed and s.is_renting and s.is_returning]
        flows = self._expected_flows(active, hour_weather, train, models)
        known = _model_stations(models["departures"])

        results = []
        for station in stations:
            common = dict(
                station_id=station.station_id,
                name=station.name,
                lat=station.lat,
                lon=station.lon,
                capacity=station.capacity,
                bikes_available=station.bikes_available,
                docks_available=station.docks_available,
                last_reported=station.last_reported,
                known_to_model=known is None or station.station_id in known,
            )
            if station.station_id not in flows.index:
                results.append(StationRiskDto(status="inactive", **common))
                continue
            departures, arrivals = flows.loc[station.station_id, list(_TARGETS)]
            bikes, docks = station.bikes_available, station.docks_available
            p_empty, p_full = (
                float(p) for p in empty_full_probabilities(bikes, docks, arrivals, departures)
            )
            level, direction = risk_level(p_empty, p_full)
            results.append(StationRiskDto(
                status="active",
                expected_departures=float(departures),
                expected_arrivals=float(arrivals),
                expected_bikes=float(np.clip(bikes + arrivals - departures, 0, bikes + docks)),
                p_empty=p_empty,
                p_full=p_full,
                risk_level=level,
                risk_direction=direction,
                **common,
            ))

        return RiskDto(
            generated_at=start.to_pydatetime(),
            horizon_minutes=minutes,
            run_id=run_id,
            weather_latitude=self._weather_source.latitude,
            weather_longitude=self._weather_source.longitude,
            weather=tuple(
                HourWeatherDto(
                    hour_start=row.timestamp.to_pydatetime(),
                    minutes=row.fraction * 60,
                    temperature_c=row.temperature_c,
                    precipitation_mm=row.precipitation_mm,
                    wind_speed_ms=row.wind_speed_ms,
                )
                for row in hour_weather.itertuples(index=False)
            ),
            stations=tuple(results),
        )

    @staticmethod
    def _expected_flows(
        stations: list[StationStateDto],
        hour_weather: pd.DataFrame,
        train: TrainStepDto,
        models: dict[str, object],
    ) -> pd.DataFrame:
        """Expected departures and arrivals of each station over the horizon.

        One row per station × hour bucket, predicted in one batch per model;
        each hourly rate is weighted by the fraction of the hour in the horizon.
        Indexed by station id.
        """
        if not stations:
            return pd.DataFrame(columns=list(_TARGETS), index=pd.Index([], name="station_id"))
        rows = pd.DataFrame({"station_id": [s.station_id for s in stations]}).merge(
            hour_weather, how="cross",
        )
        rows = add_calendar_features(rows)
        features = rows[list(train.feature_columns)]
        for target in _TARGETS:
            rows[target] = models[target].predict(features) * rows["fraction"]
        return rows.groupby("station_id", sort=False)[list(_TARGETS)].sum()

    def _load_models(self) -> tuple[int, TrainStepDto, dict[str, object]]:
        """Models of the latest completed run, loaded on first use of that run.

        Raises:
            NoModelsError: No completed run, its TRAIN step has no models, or
                a model file is missing or cannot be read.
        """
        run = self._run_service.find_latest_completed()
        if run is None:
            raise NoModelsError("No completed pipeline run with trained models: run the pipeline first")
        with self._lock:
            if self._models is None or self._models[0] != run.id:
                train = _train_step(run)
                store = LocalDatasetStore(self._data_root)
                models = {}
                for target in _TARGETS:
                    try:
                        with store.open_read(train.model_keys[target]) as f:
                            models[target] = joblib.load(f)
                    except Exception as error:
                        raise NoModelsError(
                            f"Models of pipeline run {run.id} cannot be loaded: {error}"
                        ) from error
                self._models = (run.id, train, models)
                log.info("Risk forecast uses the models of run %s", run.id)
            return self._models


def _train_step(run: PipelineRunDto) -> TrainStepDto:
    """The completed TRAIN step of a run, with a model for every target."""
    train = next((s for s in run.steps if isinstance(s, TrainStepDto)), None)
    if (
        train is None
        or train.status != StepStatus.COMPLETED
        or not train.model_keys
        or not set(_TARGETS) <= set(train.model_keys)
        or not train.feature_columns
    ):
        raise NoModelsError(f"Pipeline run {run.id} has no trained models")
    return train


def _model_stations(model: object) -> set[str] | None:
    """Station ids a TRAIN pipeline was fitted on, or None if it does not record them.

    TRAIN stores them in the keyword arguments of its feature transformer.
    """
    try:
        return set(model.named_steps["features"].kw_args["stations"])
    except (AttributeError, KeyError, TypeError):
        return None


def _validate_minutes(minutes: int) -> None:
    """Require a whole number of minutes within the allowed horizon."""
    if type(minutes) is not int or not MIN_HORIZON_MINUTES <= minutes <= MAX_HORIZON_MINUTES:
        raise ValueError(
            f"minutes must be an integer from {MIN_HORIZON_MINUTES} to {MAX_HORIZON_MINUTES}"
        )
