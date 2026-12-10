"""Tests for the theoretical P arrival and the estimate-p-wave entry point."""

from pathlib import Path

import pytest
from obspy import UTCDateTime
from obspy.core.event import Event, Origin
from obspy.core.inventory import Channel, Inventory, Network, Station
from obspy.core.trace import Stats

from nzgmdb.phase_arrival import estimate, theoretical

ORIGIN = Origin(
    time=UTCDateTime("2016-11-13T11:02:56"),
    latitude=-42.69,
    longitude=173.02,
    depth=15000,
)
STATION_LAT, STATION_LON = -42.2, 173.5


@pytest.fixture
def inventory() -> Inventory:
    """One NZ.TEST.20.HNZ channel at the station location."""
    channel = Channel("HNZ", "20", STATION_LAT, STATION_LON, 0.0, 0.0)
    station = Station("TEST", STATION_LAT, STATION_LON, 0.0, channels=[channel])
    return Inventory(networks=[Network("NZ", stations=[station])])


@pytest.fixture
def stats() -> Stats:
    """Header of the record's vertical trace."""
    return Stats(
        {
            "network": "NZ",
            "station": "TEST",
            "location": "20",
            "channel": "HNZ",
            "starttime": ORIGIN.time,
        }
    )


def test_theoretical_p_arrival():
    """A local event gives a first P a few seconds after the origin."""
    arrival, phase = theoretical.theoretical_p_arrival(
        ORIGIN.time, ORIGIN.latitude, ORIGIN.longitude, 15, STATION_LAT, STATION_LON
    )
    assert phase in ("P", "p")
    assert 5 < arrival - ORIGIN.time < 15


def test_estimate_ptime_from_origin(inventory: Inventory, stats: Stats):
    """A given origin is used with the station location from the inventory."""
    ptime_est, phase, source = estimate.estimate_ptime(
        Path("2016p858000_TEST_HN_20.mseed"), stats, inventory, ORIGIN
    )
    expected, _ = theoretical.theoretical_p_arrival(
        ORIGIN.time, ORIGIN.latitude, ORIGIN.longitude, 15, STATION_LAT, STATION_LON
    )
    assert source == estimate.PtimeSource.ORIGIN
    assert phase in ("P", "p")
    assert ptime_est == expected


def test_estimate_ptime_from_station_extraction(stats: Stats):
    """The station extraction table is used when no origin is given."""
    ptime_est, _, source = estimate.estimate_ptime(
        Path("2016p858000_TEST_HN_20.mseed"),
        stats,
        None,
        ptime_ests={("2016p858000", "TEST"): "2016-11-13T11:03:05"},
    )
    assert source == estimate.PtimeSource.STATION_EXTRACTION
    assert ptime_est == UTCDateTime("2016-11-13T11:03:05")


def test_fetch_event_origin_tries_providers_in_order(monkeypatch: pytest.MonkeyPatch):
    """The first provider that has the event wins, failing providers are skipped."""
    calls = []

    class FakeClient:
        def __init__(self, provider: str):  # noqa: D107  # numpydoc ignore=GL08
            self.provider = provider

        def get_events(self, eventid: str):  # numpydoc ignore=GL08
            calls.append(self.provider)
            if self.provider == "GEONET":
                raise Exception("No data")  # noqa: TRY002
            return [Event(origins=[ORIGIN], preferred_origin_id=ORIGIN.resource_id)]

    monkeypatch.setattr(estimate, "FDSN_Client", FakeClient)
    estimate.fetch_event_origin.cache_clear()
    origin, provider = estimate.fetch_event_origin("us7000test")
    assert calls == ["GEONET", "USGS"]
    assert provider == "USGS"
    assert origin.time == ORIGIN.time


def test_estimate_ptime_without_any_source(
    monkeypatch: pytest.MonkeyPatch, inventory: Inventory, stats: Stats
):
    """No origin from anywhere gives no estimate, so the pick falls back to the first peak."""
    monkeypatch.setattr(estimate, "fetch_event_origin", lambda event_id: None)
    assert estimate.estimate_ptime(
        Path("2016p858000_TEST_HN_20.mseed"), stats, inventory
    ) == (None, None, estimate.PtimeSource.NONE)
