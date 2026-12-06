"""Risk endpoint with the risk service replaced by a fake (like @MockBean in Spring)."""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from bikeflow.api.app import create_app
from bikeflow.api.risk import get_risk_service
from bikeflow.service.dto import HourWeatherDto, RiskDto, StationRiskDto
from bikeflow.service.risk_service import LiveDataError, NoModelsError

NOW = datetime(2026, 12, 7, 14, 40, tzinfo=timezone.utc)


def make_risk(minutes: int) -> RiskDto:
    common = dict(
        lat=40.71, lon=-74.03, capacity=20, last_reported=NOW,
    )
    return RiskDto(
        generated_at=NOW, horizon_minutes=minutes, run_id=4,
        weather_latitude=40.73, weather_longitude=-74.04,
        weather=(HourWeatherDto(
            hour_start=datetime(2026, 12, 7, 14, tzinfo=timezone.utc), minutes=20,
            temperature_c=3.5, precipitation_mm=0.0, wind_speed_ms=4.1,
        ),),
        stations=(
            StationRiskDto(
                station_id="JC072", name="Liberty", bikes_available=1, docks_available=19,
                status="active", known_to_model=True, expected_departures=1.2, expected_arrivals=0.4,
                expected_bikes=0.2, p_empty=0.55, p_full=0.0, risk_level="high", risk_direction="empty",
                **common,
            ),
            StationRiskDto(
                station_id="JC141", name="Port Liberte", bikes_available=0, docks_available=0,
                status="inactive", known_to_model=False, **common,
            ),
        ),
    )


class FakeRiskService:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def predict(self, minutes=None):
        self.calls.append(minutes)
        if self.error:
            raise self.error
        return make_risk(30 if minutes is None else minutes)

    def predict_with_weather(self, minutes, temperature_c, precipitation_mm, wind_speed_ms):
        self.calls.append(("what-if", minutes, temperature_c, precipitation_mm, wind_speed_ms))
        risk = make_risk(30 if minutes is None else minutes)
        weather = tuple(
            w.model_copy(update=dict(
                temperature_c=temperature_c, precipitation_mm=precipitation_mm, wind_speed_ms=wind_speed_ms,
            ))
            for w in risk.weather
        )
        return risk.model_copy(update={"weather": weather, "what_if": True})


@pytest.fixture
def risk_service():
    return FakeRiskService()


def make_client(risk_service, what_if_enabled):
    app = create_app(migrate=False, scheduler_enabled=False, what_if_enabled=what_if_enabled)
    app.dependency_overrides[get_risk_service] = lambda: risk_service
    return TestClient(app)


@pytest.fixture
def client(risk_service):
    with make_client(risk_service, what_if_enabled=False) as client:
        yield client


@pytest.fixture
def what_if_client(risk_service):
    with make_client(risk_service, what_if_enabled=True) as client:
        yield client


RAIN = {"temperature_c": 2, "precipitation_mm": 8, "wind_speed_ms": 10}


def test_get_risk_returns_every_station(client, risk_service):
    response = client.get("/risk")

    assert response.status_code == 200
    body = response.json()
    assert (body["horizon_minutes"], body["run_id"]) == (30, 4)
    assert body["weather"][0]["temperature_c"] == 3.5
    active, inactive = body["stations"]
    assert (active["station_id"], active["risk_level"], active["risk_direction"]) == ("JC072", "high", "empty")
    assert inactive["status"] == "inactive" and inactive["p_empty"] is None
    assert body["what_if"] is False
    assert risk_service.calls == [None]  # the service applies the configured default


def test_get_risk_with_minutes(client, risk_service):
    response = client.get("/risk", params={"minutes": 90})

    assert response.status_code == 200
    assert response.json()["horizon_minutes"] == 90
    assert risk_service.calls == [90]


@pytest.mark.parametrize("minutes", ["0", "181", "abc"])
def test_get_risk_rejects_bad_minutes(client, risk_service, minutes):
    assert client.get("/risk", params={"minutes": minutes}).status_code == 422
    assert risk_service.calls == []


@pytest.mark.parametrize("error, code", [
    (NoModelsError("No completed pipeline run with trained models: run the pipeline first"), 503),
    (LiveDataError("Live station state (GBFS) is unavailable: timeout"), 502),
])
def test_get_risk_errors(client, risk_service, error, code):
    risk_service.error = error

    response = client.get("/risk")

    assert response.status_code == code
    assert response.json() == {"detail": str(error)}


# ---- what-if weather -----------------------------------------------------------

@pytest.mark.parametrize("params", [RAIN, {"temperature_c": 2}, {"wind_speed_ms": 3, "minutes": 30}])
def test_what_if_is_rejected_when_disabled(client, risk_service, params):
    response = client.get("/risk", params=params)

    assert response.status_code == 403
    assert response.json() == {"detail": "what-if mode is disabled"}
    assert risk_service.calls == []


def test_what_if_uses_the_given_weather(what_if_client, risk_service):
    response = what_if_client.get("/risk", params={**RAIN, "minutes": 45})

    assert response.status_code == 200
    body = response.json()
    assert body["what_if"] is True and body["horizon_minutes"] == 45
    assert [(w["temperature_c"], w["precipitation_mm"], w["wind_speed_ms"]) for w in body["weather"]] == [(2, 8, 10)]
    # Only the what-if path ran: the forecast-weather predict was not called.
    assert risk_service.calls == [("what-if", 45, 2.0, 8.0, 10.0)]


@pytest.mark.parametrize("params", [
    {"temperature_c": 2},
    {"temperature_c": 2, "precipitation_mm": 8},
    {"precipitation_mm": 0, "wind_speed_ms": 1},
])
def test_what_if_needs_all_three_values(what_if_client, risk_service, params):
    response = what_if_client.get("/risk", params=params)

    assert response.status_code == 422
    assert "together" in response.json()["detail"]
    assert risk_service.calls == []


@pytest.mark.parametrize("name, value", [
    ("temperature_c", -31), ("temperature_c", 46), ("precipitation_mm", -0.1),
    ("precipitation_mm", 51), ("wind_speed_ms", -1), ("wind_speed_ms", 41), ("temperature_c", "warm"),
])
def test_what_if_values_out_of_range(what_if_client, risk_service, name, value):
    assert what_if_client.get("/risk", params={**RAIN, name: value}).status_code == 422
    assert risk_service.calls == []


def test_without_what_if_values_the_forecast_is_used_when_enabled(what_if_client, risk_service):
    response = what_if_client.get("/risk", params={"minutes": 60})

    assert response.status_code == 200
    assert response.json()["what_if"] is False
    assert risk_service.calls == [60]
