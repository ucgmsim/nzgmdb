"""
Tests for the real-time helpers: config URLs, Slack, SeismicNow and step timing.
"""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import requests

from nzgmdb.management import config as cfg
from nzgmdb.management import timing
from nzgmdb.real_time import seismic_now, slack

EVENT_INFO = {
    "mag": 4.2,
    "lat": -41.2,
    "lon": 174.5,
    "depth": 12.3,
    "quality": "preliminary",
    "locality": "5 km south of Wellington",
    "origin_time": None,
}


class FakeThread(slack.EventThread):
    """
    EventThread that records its replies and statuses instead of posting them.
    """

    def __init__(self):  # noqa: D107  # numpydoc ignore=GL08
        super().__init__("123.456", "summary")
        self.replies = []
        self.statuses = []

    def reply(self, message: str) -> None:  # numpydoc ignore=GL08
        self.replies.append(message)

    def set_status(  # numpydoc ignore=GL08
        self, status: str, summary: str | None = None
    ) -> None:
        self.statuses.append(status)


class FakeResponse:
    """
    Minimal stand-in for requests.Response.
    """

    def __init__(self, status_code: int, text: str = ""):  # noqa: D107  # numpydoc ignore=GL08
        self.status_code = status_code
        self.text = text
        self.ok = status_code < 400


def test_get_url_env_override(monkeypatch: pytest.MonkeyPatch):
    """An env var of the key in upper case overrides the config URL."""
    monkeypatch.delenv("SEISMIC_NOW_API_URL", raising=False)
    default = cfg.Config().get_url("seismic_now_api_url")
    assert default.startswith("https://") and not default.endswith("/")

    monkeypatch.setenv("SEISMIC_NOW_API_URL", "http://localhost:8000/api/")
    assert cfg.Config().get_url("seismic_now_api_url") == "http://localhost:8000/api"


def test_event_summary_links_use_env(monkeypatch: pytest.MonkeyPatch):
    """The SeismicNow link in the event summary follows its env var."""
    monkeypatch.setenv("SEISMIC_NOW_MAP_URL", "http://test/map")
    summary = slack.format_event_summary("2026p000001", **EVENT_INFO)
    assert "<http://test/map?event=2026p000001|SeismicNow>" in summary
    assert "M4.20 | Depth 12.30 km" in summary


def test_slack_post_needs_credentials(monkeypatch: pytest.MonkeyPatch):
    """Posting without the Slack env vars raises a clear error."""
    monkeypatch.delenv(slack.SLACK_BOT_TOKEN_ENV, raising=False)
    monkeypatch.setenv(slack.SLACK_CHANNEL_ENV, "C123")
    with pytest.raises(ValueError, match=slack.SLACK_BOT_TOKEN_ENV):
        slack.send_message_to_slack("hello")


def test_event_thread_never_raises(monkeypatch: pytest.MonkeyPatch):
    """Slack failures are logged, so they can't stop the pipeline."""
    monkeypatch.setenv(slack.SLACK_BOT_TOKEN_ENV, "token")
    monkeypatch.setenv(slack.SLACK_CHANNEL_ENV, "C123")

    def fail(*args, **kwargs):  # numpydoc ignore=GL08
        raise requests.ConnectionError("Slack is down")

    monkeypatch.setattr(slack.requests, "post", fail)
    thread = slack.EventThread()
    thread.start(slack.STATUS_PROCESSING, "summary")
    assert thread.ts is None

    thread = slack.EventThread("123.456")
    thread.reply("hello")
    thread.set_status(slack.STATUS_FINAL)


@pytest.mark.parametrize(
    "quality, mag, expected",
    [("best", 3.4, True), ("best", 3.5, False), ("preliminary", 2.0, False)],
)
def test_is_below_threshold(quality: str, mag: float, expected: bool):
    """Only events at 'best' quality below the threshold are dropped."""
    event_info = {**EVENT_INFO, "quality": quality, "mag": mag}
    assert seismic_now.is_below_threshold(event_info) is expected


@pytest.mark.parametrize(
    "function, method, endpoint, ok_status",
    [
        (seismic_now.add_event, "POST", "earthquakes/add", slack.STATUS_BASIC),
        (seismic_now.update_event, "POST", "earthquakes/update", slack.STATUS_FINAL),
        (
            seismic_now.remove_event,
            "DELETE",
            "earthquakes/delete",
            slack.STATUS_REMOVED,
        ),
    ],
)
@pytest.mark.parametrize("status_code", [200, 500])
def test_seismic_now_requests(
    monkeypatch: pytest.MonkeyPatch,
    function: Callable,
    method: str,
    endpoint: str,
    ok_status: str,
    status_code: int,
):
    """Each SeismicNow request sets the thread status, and posts a failure on error."""
    monkeypatch.setenv("SEISMIC_NOW_API_URL", "http://test/api")
    calls = []

    def fake_request(method: str, url: str, **kwargs):  # numpydoc ignore=GL08
        calls.append((method, url, kwargs))
        return FakeResponse(status_code, "server error")

    monkeypatch.setattr(seismic_now.requests, "request", fake_request)
    thread = FakeThread()
    result = function("2026p000001", EVENT_INFO, thread)

    assert calls[0][:2] == (method, f"http://test/api/{endpoint}")
    assert calls[0][2]["timeout"] == seismic_now.SEISMIC_NOW_TIMEOUT_S
    assert result is (status_code == 200)
    if status_code == 200:
        assert thread.statuses == [ok_status]
    else:
        assert thread.statuses == [slack.STATUS_FAILED]
        assert thread.replies[0].startswith("❌ Failed to")
        assert "status 500" in thread.replies[0]


def test_seismic_now_connection_error(monkeypatch: pytest.MonkeyPatch):
    """A connection error is reported in the thread rather than raised."""

    def fail(*args, **kwargs):  # numpydoc ignore=GL08
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(seismic_now.requests, "request", fail)
    thread = FakeThread()
    assert not seismic_now.update_event_cmt("2026p000001", thread)
    assert "ConnectionError: no route" in thread.replies[0]


def test_add_event_passes_thread_ts(monkeypatch: pytest.MonkeyPatch):
    """SeismicNow gets the Slack thread so it can reply into it."""
    calls = []
    monkeypatch.setattr(
        seismic_now.requests,
        "request",
        lambda method, url, **kwargs: calls.append(kwargs) or FakeResponse(200),
    )
    seismic_now.add_event("2026p000001", EVENT_INFO, FakeThread())
    assert calls[0]["params"] == {
        "earthquake_id": "2026p000001",
        "slack_thread_ts": "123.456",
    }


@pytest.mark.parametrize(
    "seconds, expected", [(5.4, "5s"), (250, "4m10s"), (3720, "1h02m")]
)
def test_format_duration(seconds: float, expected: str):
    """Durations are shortened to the largest units."""
    assert timing.format_duration(seconds) == expected


def test_step_timer():
    """Each lap is recorded against its step, plus a total."""
    timer = timing.StepTimer()
    timer.lap("a")
    timer.lap("b")
    timings_df = timer.to_dataframe()
    assert timings_df["step"].tolist() == ["a", "b", "total"]
    assert timings_df["seconds"].iloc[-1] >= timings_df["seconds"].iloc[:-1].sum()


def test_safe_write_timings_missing_dir(tmp_path: Path):
    """Writing into a removed event directory is skipped, not raised."""
    timing.safe_write_timings(
        pd.DataFrame({"step": ["a"]}), tmp_path / "removed" / "timings.csv"
    )
    assert not (tmp_path / "removed").exists()


@pytest.mark.parametrize(
    ("age_days", "expected"), [(1, True), (6.9, True), (7.1, False), (400, False)]
)
def test_use_near_real_time_by_event_age(
    monkeypatch: pytest.MonkeyPatch, age_days: float, expected: bool
):
    """Events past real_time_archive_after_days use the archive FDSN."""
    from nzgmdb.real_time import pipeline

    origin = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=age_days)
    monkeypatch.setattr(
        pipeline.geonet,
        "fetch_quake",
        lambda event_id: {"origin_time": origin.floor("s").to_pydatetime()},
    )
    assert pipeline.use_near_real_time("2025p000001") is expected


def test_use_near_real_time_defaults_to_nrt(monkeypatch: pytest.MonkeyPatch):
    """Without an origin time the event stays on service-nrt."""
    from nzgmdb.real_time import pipeline

    def fail(event_id: str) -> dict:
        raise requests.ConnectionError("GeoNet down")

    monkeypatch.setattr(pipeline.geonet, "fetch_quake", fail)
    assert pipeline.use_near_real_time("2025p000001") is True
