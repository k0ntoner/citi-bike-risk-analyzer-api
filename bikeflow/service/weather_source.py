"""Hourly regional weather from Open-Meteo, in the format of the PROCESS input contract.

The archive (historical) source feeds PROCESS; the forecast source feeds the risk
forecast. Both request the same variables in the same units and prepare them in
the same way, so the models see the same features in training and prediction.
"""

import time
from collections.abc import Callable
from math import isfinite

import pandas as pd
import requests

from bikeflow.contracts.process import validate_weather

# Shared reference point for JC/HB weather.
# Use the same requested coordinates for training and prediction.
REGIONAL_WEATHER_LATITUDE = 40.73
REGIONAL_WEATHER_LONGITUDE = -74.04

_COLUMNS = {
    "temperature_2m": "temperature_c",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_speed_ms",
}
_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
_UNITS = {
    "time": "unixtime",
    "temperature_2m": "°C",
    "precipitation": "mm",
    "wind_speed_10m": "m/s",
}


class OpenMeteoArchiveSource:
    """Load a shared regional weather series for a requested UTC interval.

    Coordinates are supplied by the caller. A session can be injected in tests.
    HTTP errors propagate; missing weather values remain missing.
    """

    def __init__(
        self,
        latitude: float,
        longitude: float,
        session: requests.Session | None = None,
        timeout: float = 60,
    ) -> None:
        _validate_settings(latitude, longitude, timeout)
        self._latitude = latitude
        self._longitude = longitude
        self._get = requests.get if session is None else session.get
        self._timeout = timeout

    @property
    def latitude(self) -> float:
        """Requested regional latitude, recorded with the processed dataset."""
        return self._latitude

    @property
    def longitude(self) -> float:
        """Requested regional longitude, recorded with the processed dataset."""
        return self._longitude

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return weather for [start, end), with UTC hour-aligned bounds.

        Include the API sample at end: its precipitation belongs to the
        last requested hour. Temperature and wind keep their original times.
        """
        _validate_interval(start, end)
        with self._get(
            _ARCHIVE_URL,
            params=_request_params(self._latitude, self._longitude, start, end),
            timeout=self._timeout,
        ) as response:
            response.raise_for_status()
            weather = _prepare_weather(response.json())
        return _clip(weather, start, end)


class OpenMeteoForecastSource:
    """Load the weather forecast for the same regional point as the archive source.

    Requests the same variables, units and time format as ``OpenMeteoArchiveSource``
    from the forecast API and prepares them with the same code, so the result has
    the same columns and meaning (UTC hour starts, precipitation over the hour).
    The forecast API also serves the past hours of the requested days.

    A response is cached for ``cache_seconds`` by its requested days: Open-Meteo
    updates the forecast about once an hour, and the risk forecast asks for the
    same days on every call. A session and a clock can be injected in tests.
    HTTP errors propagate; missing weather values remain missing.
    """

    def __init__(
        self,
        latitude: float,
        longitude: float,
        session: requests.Session | None = None,
        timeout: float = 30,
        cache_seconds: float = 15 * 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        _validate_settings(latitude, longitude, timeout)
        if type(cache_seconds) not in (int, float) or not isfinite(cache_seconds) or cache_seconds < 0:
            raise ValueError("cache_seconds: non-negative finite seconds required")
        self._latitude = latitude
        self._longitude = longitude
        self._get = requests.get if session is None else session.get
        self._timeout = timeout
        self._cache_seconds = cache_seconds
        self._clock = clock
        # Prepared weather by requested (start_date, end_date), with the time it was fetched.
        self._cache: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}

    @property
    def latitude(self) -> float:
        """Requested regional latitude, the same as in training."""
        return self._latitude

    @property
    def longitude(self) -> float:
        """Requested regional longitude, the same as in training."""
        return self._longitude

    def fetch(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Return forecast weather for [start, end), with UTC hour-aligned bounds.

        Same contract as ``OpenMeteoArchiveSource.fetch``. Hours outside the
        forecast range are absent from the result.
        """
        _validate_interval(start, end)
        params = _request_params(self._latitude, self._longitude, start, end)
        key = (params["start_date"], params["end_date"])
        cached = self._cache.get(key)
        now = self._clock()
        if cached is None or now - cached[0] >= self._cache_seconds:
            with self._get(_FORECAST_URL, params=params, timeout=self._timeout) as response:
                response.raise_for_status()
                cached = (now, _prepare_weather(response.json()))
            # Keep only fresh entries: the requested days move forward with time.
            self._cache = {k: v for k, v in self._cache.items() if now - v[0] < self._cache_seconds}
            self._cache[key] = cached
        return _clip(cached[1], start, end)


def _validate_settings(latitude: float, longitude: float, timeout: float) -> None:
    """Require finite coordinates within range and a positive finite timeout."""
    for name, value, limit in (
        ("latitude", latitude, 90),
        ("longitude", longitude, 180),
    ):
        if type(value) not in (int, float) or not isfinite(value) or abs(value) > limit:
            raise ValueError(f"{name}: finite coordinate within ±{limit} required")
    if type(timeout) not in (int, float) or not isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout: positive finite seconds required")


def _validate_interval(start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Require UTC hour-start bounds with start before end."""
    for name, value in (("start", start), ("end", end)):
        if (
            not isinstance(value, pd.Timestamp)
            or pd.isna(value)
            or str(value.tz) != "UTC"
            or value != value.floor("h")
        ):
            raise ValueError(f"{name}: a UTC hour-start Timestamp is required")
    if start >= end:
        raise ValueError("start must be before end")


def _request_params(
    latitude: float, longitude: float, start: pd.Timestamp, end: pd.Timestamp,
) -> dict[str, object]:
    """Open-Meteo query for the whole UTC days of [start, end], end sample included.

    The sample at end is needed: its precipitation belongs to the last requested hour.
    """
    return {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
        "hourly": ",".join(_COLUMNS),
        "timezone": "GMT",
        "timeformat": "unixtime",
        "temperature_unit": "celsius",
        "precipitation_unit": "mm",
        "wind_speed_unit": "ms",
    }


def _clip(weather: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows of prepared weather in [start, end), sorted by time, as a new frame."""
    return weather.loc[
        weather["timestamp"].ge(start) & weather["timestamp"].lt(end)
    ].sort_values("timestamp").reset_index(drop=True)


def _prepare_weather(payload: dict) -> pd.DataFrame:
    """Validate an API response and align precipitation by exact timestamps."""
    if not isinstance(payload, dict) or payload.get("error"):
        raise ValueError("weather response: expected a successful JSON object")
    hourly = payload.get("hourly")
    units = payload.get("hourly_units")
    if not isinstance(hourly, dict) or not isinstance(units, dict):
        raise ValueError("weather response: hourly and hourly_units are required")
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("weather response: UTC data required")
    if any(units.get(name) != unit for name, unit in _UNITS.items()):
        raise ValueError("weather response: unexpected units")

    names = ["time", *_COLUMNS]
    if any(not isinstance(hourly.get(name), list) for name in names):
        raise ValueError("weather response: hourly arrays are required")
    if len({len(hourly[name]) for name in names}) != 1:
        raise ValueError("weather response: hourly arrays must have equal lengths")
    if any(type(value) is not int for value in hourly["time"]):
        raise ValueError("weather response: integer Unix seconds required")

    data = {"timestamp": pd.to_datetime(hourly["time"], unit="s", utc=True)}
    for source, target in _COLUMNS.items():
        values = hourly[source]
        if any(value is not None and type(value) not in (int, float) for value in values):
            raise ValueError(f"weather response: {source} must contain numbers or null")
        data[target] = pd.Series(values, dtype="float64")
    weather = validate_weather(pd.DataFrame(data))

    # The value labelled t + 1 h describes precipitation during [t, t + 1 h).
    # Reindex by time, not by row position: gaps must stay missing.
    precipitation = weather.set_index("timestamp")["precipitation_mm"]
    next_hour = weather["timestamp"] + pd.Timedelta(hours=1)
    weather["precipitation_mm"] = precipitation.reindex(next_hour).to_numpy()
    return weather