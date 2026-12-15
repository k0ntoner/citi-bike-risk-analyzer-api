"""Live state of our Citi Bike stations from the public GBFS feeds."""

import time
from collections.abc import Callable
from datetime import datetime, timezone

import requests

from bikeflow.service.dto import StationStateDto

# Generic client name: the feeds are public and need no contact details.
_USER_AGENT = "bikeflow-risk-forecast"


class GbfsSource:
    """Read station information and status of our network from GBFS.

    The feeds cover all of New York City. A station of ours is one whose
    ``short_name`` starts with a network prefix (``JC``, ``HB``): the trip data
    uses that short name as the station id, while the GBFS ``station_id`` is a
    long number used only to join the two feeds.

    The result is cached for ``cache_seconds`` (the feeds have ``ttl`` 60 s).
    A session and a clock can be injected in tests. HTTP errors and malformed
    feeds raise exceptions; the caller decides how to report them.
    """

    def __init__(
        self,
        information_url: str,
        status_url: str,
        prefixes: tuple[str, ...],
        session: requests.Session | None = None,
        timeout: float = 15,
        cache_seconds: float = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not prefixes or any(not isinstance(p, str) or not p for p in prefixes):
            raise ValueError("prefixes: a non-empty tuple of station id prefixes required")
        self._information_url = information_url
        self._status_url = status_url
        self._prefixes = tuple(prefixes)
        self._get = requests.get if session is None else session.get
        self._timeout = timeout
        self._cache_seconds = cache_seconds
        self._clock = clock
        self._cached: tuple[float, tuple[StationStateDto, ...]] | None = None

    def fetch(self) -> tuple[StationStateDto, ...]:
        """Current state of every station of our network, sorted by station id.

        A station listed in station_information but missing from station_status
        is skipped: without its state nothing can be predicted.
        """
        now = self._clock()
        if self._cached is None or now - self._cached[0] >= self._cache_seconds:
            information = self._load(self._information_url)
            status = self._load(self._status_url)
            self._cached = (now, parse_stations(information, status, self._prefixes))
        return self._cached[1]

    def _load(self, url: str) -> dict:
        """Download one feed and return its JSON object."""
        with self._get(url, timeout=self._timeout, headers={"User-Agent": _USER_AGENT}) as response:
            response.raise_for_status()
            return response.json()


def parse_stations(
    information: dict, status: dict, prefixes: tuple[str, ...],
) -> tuple[StationStateDto, ...]:
    """Join station_information and station_status feeds into our stations.

    Keeps stations whose ``short_name`` starts with one of ``prefixes``, sorted
    by it. Raises ValueError if a feed does not have the GBFS structure.
    """
    stations_by_gbfs_id = {}
    for station in _stations(information, "station_information"):
        short_name = station.get("short_name")
        if isinstance(short_name, str) and short_name.startswith(prefixes):
            stations_by_gbfs_id[station.get("station_id")] = station

    result = []
    for state in _stations(status, "station_status"):
        info = stations_by_gbfs_id.get(state.get("station_id"))
        if info is None:
            continue
        try:
            result.append(StationStateDto(
                station_id=info["short_name"],
                name=info["name"],
                lat=info["lat"],
                lon=info["lon"],
                capacity=info.get("capacity", 0),
                bikes_available=state["num_bikes_available"],
                docks_available=state["num_docks_available"],
                is_installed=bool(state["is_installed"]),
                is_renting=bool(state["is_renting"]),
                is_returning=bool(state["is_returning"]),
                last_reported=datetime.fromtimestamp(state["last_reported"], timezone.utc),
            ))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"GBFS: malformed station {info.get('short_name')!r}: {error}") from error
    return tuple(sorted(result, key=lambda station: station.station_id))


def _stations(feed: dict, name: str) -> list[dict]:
    """The ``data.stations`` list of a GBFS feed."""
    data = feed.get("data") if isinstance(feed, dict) else None
    stations = data.get("stations") if isinstance(data, dict) else None
    if not isinstance(stations, list) or not all(isinstance(s, dict) for s in stations):
        raise ValueError(f"GBFS {name}: data.stations list required")
    return stations
