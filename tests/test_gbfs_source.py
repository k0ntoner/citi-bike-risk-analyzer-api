"""GBFS station feeds: join, filter by short_name prefix, cache; no live HTTP calls."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, Mock

import pytest
import requests

from bikeflow.service.gbfs_source import GbfsSource, parse_stations

INFORMATION = {"data": {"stations": [
    {"station_id": "111", "short_name": "JC072", "name": "Liberty", "lat": 40.71, "lon": -74.03, "capacity": 20},
    {"station_id": "222", "short_name": "HB201", "name": "Hoboken", "lat": 40.74, "lon": -74.02, "capacity": 15},
    {"station_id": "333", "short_name": "5114.08", "name": "Manhattan", "lat": 40.72, "lon": -73.99, "capacity": 30},
    {"station_id": "444", "short_name": "JC141", "name": "New", "lat": 40.68, "lon": -74.07, "capacity": 0},
    {"station_id": "555", "short_name": "JC999", "name": "No status", "lat": 40.7, "lon": -74.0, "capacity": 9},
]}}
STATUS = {"data": {"stations": [
    {"station_id": "222", "num_bikes_available": 3, "num_docks_available": 11, "is_installed": 1,
     "is_renting": 1, "is_returning": 1, "last_reported": 1796552400},
    {"station_id": "111", "num_bikes_available": 0, "num_docks_available": 19, "is_installed": True,
     "is_renting": True, "is_returning": False, "last_reported": 1796552460},
    {"station_id": "333", "num_bikes_available": 5, "num_docks_available": 25, "is_installed": 1,
     "is_renting": 1, "is_returning": 1, "last_reported": 1796552400},
    {"station_id": "444", "num_bikes_available": 0, "num_docks_available": 0, "is_installed": 0,
     "is_renting": 0, "is_returning": 0, "last_reported": 86400},
]}}


def test_parse_keeps_our_stations_by_short_name_sorted():
    stations = parse_stations(INFORMATION, STATUS, ("JC", "HB"))

    # The New York station is dropped; JC999 has no status and is skipped.
    assert [s.station_id for s in stations] == ["HB201", "JC072", "JC141"]
    hb = stations[0]
    assert (hb.name, hb.lat, hb.lon, hb.capacity) == ("Hoboken", 40.74, -74.02, 15)
    assert (hb.bikes_available, hb.docks_available) == (3, 11)
    assert (hb.is_installed, hb.is_renting, hb.is_returning) == (True, True, True)
    assert hb.last_reported == datetime.fromtimestamp(1796552400, timezone.utc)
    assert stations[1].is_returning is False
    assert stations[2].is_installed is False and stations[2].capacity == 0


@pytest.mark.parametrize("information, status, message", [
    ({"data": {}}, STATUS, "station_information"),
    (INFORMATION, {"data": []}, "station_status"),
    (INFORMATION, {"data": {"stations": [{"station_id": "111"}]}}, "malformed station 'JC072'"),
    (INFORMATION, {"data": {"stations": [{**STATUS["data"]["stations"][0], "num_bikes_available": -1}]}},
     "malformed station 'HB201'"),
])
def test_parse_rejects_malformed_feeds(information, status, message):
    with pytest.raises(ValueError, match=message):
        parse_stations(information, status, ("JC", "HB"))


def make_session():
    def get(url, **kwargs):
        response = MagicMock(spec=requests.Response)
        response.__enter__.return_value = response
        response.json.return_value = INFORMATION if url.endswith("information") else STATUS
        return response

    session = Mock(spec=requests.Session)
    session.get.side_effect = get
    return session


def test_fetch_caches_for_the_ttl():
    session = make_session()
    now = [0.0]
    source = GbfsSource("https://x/information", "https://x/status", ("JC", "HB"),
                        session=session, clock=lambda: now[0])

    first = source.fetch()
    now[0] = 59
    assert source.fetch() is first
    assert session.get.call_count == 2  # both feeds once
    now[0] = 60
    source.fetch()
    assert session.get.call_count == 4

    _, kwargs = session.get.call_args
    assert kwargs["timeout"] == 15
    assert kwargs["headers"] == {"User-Agent": "bikeflow-risk-forecast"}


def test_fetch_propagates_http_errors():
    session = make_session()
    session.get.side_effect = requests.ConnectionError("down")
    source = GbfsSource("https://x/information", "https://x/status", ("JC",), session=session)

    with pytest.raises(requests.ConnectionError):
        source.fetch()
