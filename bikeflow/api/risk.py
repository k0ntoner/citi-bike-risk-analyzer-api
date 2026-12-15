"""Risk forecast endpoint: empty/full risk of every station for the next minutes."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from bikeflow.service.dto import RiskDto
from bikeflow.service.risk_service import (
    MAX_HORIZON_MINUTES,
    MIN_HORIZON_MINUTES,
    WHAT_IF_RANGES,
    LiveDataError,
    NoModelsError,
    RiskService,
)

router = APIRouter(tags=["risk"])

WHAT_IF_DISABLED_MESSAGE = "what-if mode is disabled"
"""Detail of the 403 returned for what-if weather while the mode is turned off."""


def get_risk_service(request: Request) -> RiskService:
    """The risk service built in ``create_app``; overridden in tests."""
    return request.app.state.risk_service


def get_what_if_enabled(request: Request) -> bool:
    """Whether the weather what-if mode is turned on (``create_app(what_if_enabled=...)``)."""
    return request.app.state.what_if_enabled


def _what_if_query(name: str, unit: str, description: str):
    """Optional what-if weather query parameter limited to ``WHAT_IF_RANGES[name]``."""
    low, high = WHAT_IF_RANGES[name]
    return Query(
        ge=low,
        le=high,
        description=f"What-if {description}, {unit} ({low:g} to {high:g}). Give all three "
        "what-if values or none; only when the what-if mode is enabled.",
    )


@router.get("/risk", response_model=RiskDto)
def get_risk(
    risk_service: Annotated[RiskService, Depends(get_risk_service)],
    what_if_enabled: Annotated[bool, Depends(get_what_if_enabled)],
    minutes: Annotated[
        int | None,
        Query(
            ge=MIN_HORIZON_MINUTES,
            le=MAX_HORIZON_MINUTES,
            description="Horizon in minutes; the configured default if omitted.",
        ),
    ] = None,
    temperature_c: Annotated[
        float | None, _what_if_query("temperature_c", "°C", "temperature at 2 m")
    ] = None,
    precipitation_mm: Annotated[
        float | None, _what_if_query("precipitation_mm", "mm per hour", "precipitation")
    ] = None,
    wind_speed_ms: Annotated[
        float | None, _what_if_query("wind_speed_ms", "m/s", "wind speed at 10 m")
    ] = None,
) -> RiskDto:
    """Predicted state and empty/full risk of every Jersey City / Hoboken station.

    Starts from the live GBFS state, adds the departures and arrivals the models
    of the latest completed run expect over the horizon (with the weather
    forecast) and returns the probability of each station being empty or full
    at its end. Inactive stations are listed without a prediction.

    What-if: with ``temperature_c``, ``precipitation_mm`` and ``wind_speed_ms``
    the forecast weather is replaced by these values for every hour of the
    horizon (station state stays live) and the response has ``what_if: true``.

    Raises:
        HTTPException: 403 if what-if values are given while the mode is
            disabled; 422 if only some of them are given; 503 if no completed
            run has trained models; 502 if the live station state or the
            weather forecast cannot be loaded.
    """
    what_if = {
        "temperature_c": temperature_c,
        "precipitation_mm": precipitation_mm,
        "wind_speed_ms": wind_speed_ms,
    }
    given = [name for name, value in what_if.items() if value is not None]
    if given and not what_if_enabled:
        raise HTTPException(status.HTTP_403_FORBIDDEN, WHAT_IF_DISABLED_MESSAGE)
    if given and len(given) != len(what_if):
        missing = ", ".join(name for name in what_if if name not in given)
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"What-if weather needs temperature_c, precipitation_mm and wind_speed_ms "
            f"together; missing: {missing}",
        )
    try:
        if given:
            return risk_service.predict_with_weather(minutes, **what_if)
        return risk_service.predict(minutes)
    except NoModelsError as error:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
    except LiveDataError as error:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(error)) from error
