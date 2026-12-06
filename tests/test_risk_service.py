"""Risk forecast: horizon split, Skellam risk and RiskService with tiny real models."""

from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import pytest
import requests
from scipy.stats import poisson, skellam

from bikeflow.contracts.features import CALENDAR_FEATURE_COLUMNS, add_calendar_features
from bikeflow.contracts.process import WEATHER_FEATURE_COLUMNS
from bikeflow.contracts.train import BoostingParams, TrainInput
from bikeflow.service.dto import PipelineRunDto, StationStateDto, TrainStepDto
from bikeflow.service.mapper import _STEP_DTO_BY_TYPE
from bikeflow.service.risk_service import (
    LiveDataError,
    NoModelsError,
    RiskService,
    empty_full_probabilities,
    risk_level,
    split_horizon,
)
from bikeflow.steps.train import TrainService
from bikeflow.storage.models import RunStatus, StepStatus, StepType, Trigger

FEATURES = ("station_id", *CALENDAR_FEATURE_COLUMNS, *WEATHER_FEATURE_COLUMNS)
NOW = datetime(2026, 12, 7, 14, 40, tzinfo=timezone.utc)  # Monday 09:40 in New York


# ---- horizon split -------------------------------------------------------------

def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def test_split_horizon_over_two_hours():
    assert split_horizon(utc("2026-12-07 14:40"), 30) == [
        (utc("2026-12-07 14:00"), pytest.approx(1 / 3)),
        (utc("2026-12-07 15:00"), pytest.approx(1 / 6)),
    ]


def test_split_horizon_within_one_hour_and_on_boundaries():
    assert split_horizon(utc("2026-12-07 14:00"), 60) == [(utc("2026-12-07 14:00"), 1.0)]
    assert split_horizon(utc("2026-12-07 14:10"), 20) == [(utc("2026-12-07 14:00"), pytest.approx(1 / 3))]
    # Any timezone is accepted; the buckets are UTC hours.
    local = pd.Timestamp("2026-12-07 09:40", tz="America/New_York")
    assert split_horizon(local, 30)[0][0] == utc("2026-12-07 14:00")
    parts = split_horizon(utc("2026-12-07 23:30:30"), 180)
    assert [hour for hour, _ in parts] == [utc(f"2026-12-0{d} {h}:00") for d, h in ((7, 23), (8, 0), (8, 1), (8, 2))]
    assert sum(fraction for _, fraction in parts) == pytest.approx(3)


@pytest.mark.parametrize("start, minutes", [
    (pd.Timestamp("2026-12-07 14:40"), 30),
    (utc("2026-12-07 14:40"), 0),
])
def test_split_horizon_rejects_bad_input(start, minutes):
    with pytest.raises(ValueError):
        split_horizon(start, minutes)


# ---- Skellam risk --------------------------------------------------------------

def test_station_risk_matches_skellam():
    p_empty, p_full = empty_full_probabilities(
        np.array([2.0]), np.array([3.0]), np.array([1.5]), np.array([2.5]),
    )

    assert p_empty[0] == pytest.approx(skellam.cdf(-2, 1.5, 2.5))
    assert p_full[0] == pytest.approx(skellam.sf(2, 1.5, 2.5))


def test_station_risk_with_zero_rates():
    bikes = np.array([0.0, 3.0, 3.0, 3.0, 0.0])
    docks = np.array([4.0, 2.0, 2.0, 0.0, 0.0])
    arrivals = np.array([0.0, 0.0, 1.2, 0.0, 0.7])
    departures = np.array([0.0, 2.0, 0.0, 0.0, 0.3])

    p_empty, p_full = empty_full_probabilities(bikes, docks, arrivals, departures)

    assert not np.isnan(p_empty).any() and not np.isnan(p_full).any()
    # No flows: the station stays as it is.
    assert (p_empty[0], p_full[0]) == (1.0, 0.0)
    assert (p_empty[3], p_full[3]) == (0.0, 1.0)
    # Only departures: empty if at least 3 leave; never full.
    assert p_empty[1] == pytest.approx(poisson.sf(2, 2.0))
    assert p_full[1] == 0.0
    # Only arrivals: full if at least 2 arrive; never empty.
    assert p_empty[2] == 0.0
    assert p_full[2] == pytest.approx(poisson.sf(1, 1.2))
    # No bikes and no docks: empty unless more arrive than leave, full unless fewer.
    assert p_empty[4] == pytest.approx(skellam.cdf(0, 0.7, 0.3))
    assert p_full[4] == pytest.approx(skellam.sf(-1, 0.7, 0.3))


def test_empty_station_is_likely_still_empty():
    p_empty, _ = empty_full_probabilities(np.array([0.0]), np.array([10.0]), np.array([0.2]), np.array([0.5]))

    assert p_empty[0] == pytest.approx(skellam.cdf(0, 0.2, 0.5))
    assert p_empty[0] > 0.8


def test_station_risk_rejects_negative_values():
    with pytest.raises(ValueError):
        empty_full_probabilities(np.array([1.0]), np.array([1.0]), np.array([-0.1]), np.array([0.0]))


@pytest.mark.parametrize("p_empty, p_full, expected", [
    (0.1, 0.05, ("low", "empty")),
    (0.05, 0.199, ("low", "full")),
    (0.2, 0.0, ("medium", "empty")),
    (0.0, 0.49, ("medium", "full")),
    (0.5, 0.1, ("high", "empty")),
    (0.3, 0.9, ("high", "full")),
    (1.0, 1.0, ("high", "empty")),
])
def test_risk_level(p_empty, p_full, expected):
    assert risk_level(p_empty, p_full) == expected


# ---- RiskService ---------------------------------------------------------------

@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    """Tiny real TRAIN models: JC001 is busy, HB001 is quiet."""
    hours = pd.date_range("2026-11-02 05:00", periods=96, freq="h", tz="UTC")
    rows = pd.DataFrame(
        [(station, hour) for station in ("JC001", "HB001") for hour in hours],
        columns=["station_id", "timestamp"],
    )
    rng = np.random.default_rng(0)
    busy = rows["station_id"].eq("JC001")
    rows["departures"] = rng.poisson(np.where(busy, 6.0, 0.5))
    rows["arrivals"] = rng.poisson(np.where(busy, 2.0, 0.5))
    rows["temperature_c"] = 5.0
    rows["precipitation_mm"] = 0.0
    rows["wind_speed_ms"] = 3.0
    dataset = add_calendar_features(rows)
    result = TrainService(BoostingParams(max_iter=5, min_samples_leaf=5)).train(TrainInput(
        dataset=dataset, feature_columns=FEATURES, target_columns=("departures", "arrivals"),
    ))
    folder = tmp_path_factory.mktemp("data")
    (folder / "runs").mkdir()
    for target, model in result.model.items():
        (folder / "runs" / f"{target}.joblib").write_bytes(model)
    return folder


def completed_run(run_id: int, with_models: bool = True) -> PipelineRunDto:
    steps = [_STEP_DTO_BY_TYPE[t]() for t in StepType]
    if with_models:
        steps[-1] = TrainStepDto(
            status=StepStatus.COMPLETED,
            model_keys={t: f"runs/{t}.joblib" for t in ("departures", "arrivals")},
            feature_columns=FEATURES,
        )
    return PipelineRunDto(id=run_id, status=RunStatus.COMPLETED, trigger=Trigger.MANUAL, window_months=12, steps=steps)


class FakeRuns:
    def __init__(self, run):
        self.run = run

    def find_latest_completed(self):
        return self.run


def station(station_id, bikes, docks, active=True):
    return StationStateDto(
        station_id=station_id, name=f"Station {station_id}", lat=40.7, lon=-74.0,
        capacity=bikes + docks, bikes_available=bikes, docks_available=docks,
        is_installed=active, is_renting=active, is_returning=active,
        last_reported=datetime(2026, 12, 7, 14, 39, tzinfo=timezone.utc),
    )


class FakeStations:
    def __init__(self, stations=None, error=None):
        self.stations = stations if stations is not None else (
            station("HB001", 5, 5), station("JC001", 2, 10), station("JC141", 0, 0, active=False),
            station("JC777", 4, 4),
        )
        self.error = error

    def fetch(self):
        if self.error:
            raise self.error
        return self.stations


class FakeWeather:
    latitude = 40.73
    longitude = -74.04

    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def fetch(self, start, end):
        self.calls.append((start, end))
        if self.error:
            raise self.error
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        return pd.DataFrame({
            "timestamp": hours,
            "temperature_c": 4.0 + np.arange(len(hours)),
            "precipitation_mm": 0.0,
            "wind_speed_ms": 2.0,
        })


def make_service(models_dir, run=None, stations=None, weather=None):
    return RiskService(
        FakeRuns(completed_run(1) if run is None else run),
        stations or FakeStations(),
        weather or FakeWeather(),
        data_root=models_dir,
        default_minutes=30,
        clock=lambda: NOW,
    )


def test_predict_returns_every_station_with_its_risk(models_dir):
    weather = FakeWeather()
    service = make_service(models_dir, weather=weather)

    risk = service.predict()

    assert (risk.generated_at, risk.horizon_minutes, risk.run_id) == (NOW, 30, 1)
    assert weather.calls == [(utc("2026-12-07 14:00"), utc("2026-12-07 16:00"))]
    assert [(w.hour_start.hour, w.minutes, w.temperature_c) for w in risk.weather] == [
        (14, pytest.approx(20), 4.0), (15, pytest.approx(10), 5.0),
    ]
    by_id = {s.station_id: s for s in risk.stations}
    assert list(by_id) == ["HB001", "JC001", "JC141", "JC777"]

    inactive = by_id["JC141"]
    assert inactive.status == "inactive" and inactive.p_empty is None and inactive.risk_level is None

    busy, quiet = by_id["JC001"], by_id["HB001"]
    assert busy.status == quiet.status == "active"
    assert busy.known_to_model and quiet.known_to_model and not by_id["JC777"].known_to_model
    # Half an hour of ~6 departures/h and ~2 arrivals/h.
    assert 1.5 < busy.expected_departures < 4.5 and 0.3 < busy.expected_arrivals < 1.8
    assert quiet.expected_departures < busy.expected_departures
    assert busy.p_empty == pytest.approx(skellam.cdf(-2, busy.expected_arrivals, busy.expected_departures))
    assert busy.expected_bikes == pytest.approx(2 + busy.expected_arrivals - busy.expected_departures)
    assert busy.p_empty > quiet.p_empty
    assert busy.risk_direction == "empty"
    assert by_id["JC777"].expected_departures is not None  # predicted despite being unknown


def test_minutes_change_the_horizon(models_dir):
    service = make_service(models_dir)

    short, long = service.predict(10), service.predict(120)

    assert [w.minutes for w in long.weather] == [pytest.approx(20), 60, pytest.approx(40)]
    assert short.stations[1].expected_departures < long.stations[1].expected_departures


def test_models_are_cached_by_run_and_reloaded_for_a_newer_run(models_dir, monkeypatch):
    service = make_service(models_dir)
    runs = service._run_service
    loads = []
    original = joblib.load
    monkeypatch.setattr("bikeflow.service.risk_service.joblib.load", lambda f: loads.append(1) or original(f))

    service.predict()
    service.predict()
    runs.run = completed_run(2)
    assert service.predict().run_id == 2
    assert len(loads) == 4  # two models per run


def test_expected_bikes_is_clipped_to_the_station(models_dir):
    stations = (station("JC001", 0, 12), station("HB001", 10, 0))

    risk = make_service(models_dir, stations=FakeStations(stations)).predict(180)

    by_id = {s.station_id: s for s in risk.stations}
    assert by_id["JC001"].expected_bikes == 0.0  # more departures than bikes
    full = by_id["HB001"]
    assert full.expected_bikes == pytest.approx(
        min(10, max(0, 10 + full.expected_arrivals - full.expected_departures))
    )
    # No free docks now: full at the end unless more bikes leave than arrive.
    assert full.p_full == pytest.approx(skellam.sf(-1, full.expected_arrivals, full.expected_departures))


def test_forecast_takes_weather_as_data(models_dir):
    service = make_service(models_dir)
    hours = pd.date_range("2026-12-07 14:00", periods=2, freq="h", tz="UTC")
    dry = pd.DataFrame({"timestamp": hours, "temperature_c": 10.0, "precipitation_mm": 0.0, "wind_speed_ms": 1.0})

    risk = service.forecast(FakeStations().stations, dry, pd.Timestamp(NOW), 30)

    assert [w.temperature_c for w in risk.weather] == [10.0, 10.0]
    with pytest.raises(LiveDataError, match="no values"):
        service.forecast(FakeStations().stations, dry.iloc[:1], pd.Timestamp(NOW), 30)


def test_no_completed_run_or_no_models(models_dir, tmp_path):
    with pytest.raises(NoModelsError, match="No completed pipeline run"):
        RiskService(FakeRuns(None), FakeStations(), FakeWeather(), models_dir, 30).predict()
    with pytest.raises(NoModelsError, match="no trained models"):
        make_service(models_dir, run=completed_run(3, with_models=False)).predict()
    with pytest.raises(NoModelsError, match="cannot be loaded"):
        make_service(tmp_path).predict()


@pytest.mark.parametrize("minutes", [0, 181])
def test_minutes_out_of_range(models_dir, minutes):
    with pytest.raises(ValueError, match="minutes"):
        make_service(models_dir).predict(minutes)


@pytest.mark.parametrize("source", ["stations", "weather"])
def test_live_data_failures(models_dir, source):
    error = requests.ConnectionError("down")
    service = make_service(
        models_dir,
        stations=FakeStations(error=error) if source == "stations" else None,
        weather=FakeWeather(error=error) if source == "weather" else None,
    )

    with pytest.raises(LiveDataError, match="GBFS" if source == "stations" else "Weather"):
        service.predict()


def test_only_inactive_stations(models_dir):
    service = make_service(models_dir, stations=FakeStations((station("JC141", 0, 0, active=False),)))

    risk = service.predict()

    assert [s.status for s in risk.stations] == ["inactive"]


# ---- what-if weather -----------------------------------------------------------

@pytest.fixture(scope="module")
def weather_models_dir(tmp_path_factory):
    """Tiny real TRAIN models where rain cuts the departures of JC001 from ~8/h to ~1/h."""
    hours = pd.date_range("2026-11-02 05:00", periods=240, freq="h", tz="UTC")
    rows = pd.DataFrame({"station_id": "JC001", "timestamp": hours})
    rng = np.random.default_rng(1)
    rainy = np.arange(len(rows)) % 2 == 0
    rows["temperature_c"] = np.where(rainy, 3.0, 20.0)
    rows["precipitation_mm"] = np.where(rainy, 6.0, 0.0)
    rows["wind_speed_ms"] = np.where(rainy, 9.0, 2.0)
    rows["departures"] = rng.poisson(np.where(rainy, 1.0, 8.0))
    rows["arrivals"] = rng.poisson(np.where(rainy, 1.0, 4.0))
    result = TrainService(BoostingParams(max_iter=30, min_samples_leaf=5)).train(TrainInput(
        dataset=add_calendar_features(rows), feature_columns=FEATURES, target_columns=("departures", "arrivals"),
    ))
    folder = tmp_path_factory.mktemp("weather-data")
    (folder / "runs").mkdir()
    for target, model in result.model.items():
        (folder / "runs" / f"{target}.joblib").write_bytes(model)
    return folder


def test_what_if_weather_reaches_the_models(weather_models_dir):
    forecast = FakeWeather()
    service = make_service(weather_models_dir, stations=FakeStations((station("JC001", 5, 10),)), weather=forecast)

    rain = service.predict_with_weather(60, temperature_c=2, precipitation_mm=8, wind_speed_ms=10)
    dry = service.predict_with_weather(60, temperature_c=25, precipitation_mm=0, wind_speed_ms=2)

    assert forecast.calls == []  # the weather forecast is not used
    assert rain.what_if and dry.what_if
    # 14:40 + 60 min overlaps two hours; both carry the given values.
    assert [(w.hour_start.hour, w.temperature_c, w.precipitation_mm, w.wind_speed_ms) for w in rain.weather] == [
        (14, 2.0, 8.0, 10.0), (15, 2.0, 8.0, 10.0),
    ]
    assert rain.stations[0].expected_departures < 3 < 5 < dry.stations[0].expected_departures
    assert rain.stations[0].p_empty < dry.stations[0].p_empty


def test_predict_is_not_what_if(models_dir):
    assert make_service(models_dir).predict().what_if is False


@pytest.mark.parametrize("values", [
    (-31, 0, 0), (46, 0, 0), (10, -1, 0), (10, 51, 0), (10, 0, -0.5), (10, 0, 41), (float("nan"), 0, 0),
])
def test_what_if_weather_out_of_range(models_dir, values):
    stations = FakeStations()
    service = make_service(models_dir, stations=stations)

    with pytest.raises(ValueError, match="must be from"):
        service.predict_with_weather(30, *values)


def test_what_if_still_needs_live_stations(models_dir):
    service = make_service(models_dir, stations=FakeStations(error=requests.ConnectionError("down")))

    with pytest.raises(LiveDataError, match="GBFS"):
        service.predict_with_weather(30, 10, 0, 2)
