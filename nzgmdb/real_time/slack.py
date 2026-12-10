"""
Slack messages for real-time events: the Slack API calls and the text of every message.
"""

import datetime
import logging
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nzgmdb.management import config as cfg
from nzgmdb.management.timing import format_duration

logger = logging.getLogger(__name__)

# Env vars holding the Slack credentials, read when a message is sent
SLACK_BOT_TOKEN_ENV = "SLACK_BOT_TOKEN"
SLACK_CHANNEL_ENV = "SLACK_CHANNEL"
SLACK_API_URL = "https://slack.com/api"
SLACK_TIMEOUT_S = 10

NZ_TZ = ZoneInfo("Pacific/Auckland")

# Longest error text put in a Slack message
MAX_ERROR_CHARS = 500

# Custom workspace emoji (beachball image) marking CMT messages
CMT_EMOJI = ":cmt_beachball:"

# Number of slowest BayesISOLA stages reported for a CMT pipeline
TIMING_TOP_STAGES = 3

# Parent message status prefixes, kept in sync with SeismicNow's backend/api/slack.py
STATUS_PROCESSING = "⏳ Processing"
STATUS_BASIC = "🟡 Basic processing on SeismicNow"
STATUS_FINAL = "✅ Final processing on SeismicNow"
STATUS_CMT_RUNNING = f"{CMT_EMOJI} CMT running"
STATUS_CMT_DONE = "✅ CMT done"
STATUS_CMT_FAILED = "⚠️ CMT failed"
STATUS_FAILED = "❌ Processing failed"
STATUS_REMOVED = "🗑️ Removed from SeismicNow"


def _post(method: str, data: dict) -> dict:
    """
    Call a Slack Web API method on the configured channel.

    Parameters
    ----------
    method : str
        Slack API method, e.g. "chat.postMessage".
    data : dict
        Request body, the channel is added.

    Returns
    -------
    dict
        The response from the Slack API.

    Raises
    ------
    ValueError
        If SLACK_CHANNEL or SLACK_BOT_TOKEN is not set in the environment.
        Or if the response from Slack is not successful.
    """
    channel = os.environ.get(SLACK_CHANNEL_ENV)
    token = os.environ.get(SLACK_BOT_TOKEN_ENV)
    if not channel:
        raise ValueError(f"No Slack channel set in the env var {SLACK_CHANNEL_ENV}")
    if not token:
        raise ValueError(f"No Slack bot token set in the env var {SLACK_BOT_TOKEN_ENV}")
    response = requests.post(
        f"{SLACK_API_URL}/{method}",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        json={"channel": channel, **data},
        timeout=SLACK_TIMEOUT_S,
    )
    response_data = response.json()
    if not response_data.get("ok"):
        raise ValueError(f"Error calling {method}: {response_data}")

    return response_data


def send_message_to_slack(message: str) -> dict:
    """
    Send a message to a Slack channel.

    Parameters
    ----------
    message : str
        The message to send.

    Returns
    -------
    dict
        The response from the Slack API, containing the message timestamp.
    """
    return _post("chat.postMessage", {"text": message})


def reply_to_message_on_slack(thread_ts: str, reply_message: str) -> dict:
    """
    Reply to a message in Slack (threaded reply), prefixed with the current NZ time.

    Parameters
    ----------
    thread_ts : str
        The timestamp of the parent message to reply to.
    reply_message : str
        The reply text.

    Returns
    -------
    dict
        The response JSON containing the message timestamp (ts).
    """
    return _post(
        "chat.postMessage",
        {"text": f"`{format_nz_time()}` {reply_message}", "thread_ts": thread_ts},
    )


def update_message_on_slack(ts: str, message: str) -> dict:
    """
    Replace the text of a message already posted to Slack.

    Parameters
    ----------
    ts : str
        The timestamp of the message to update.
    message : str
        The new message text.

    Returns
    -------
    dict
        The response from the Slack API.
    """
    return _post("chat.update", {"ts": ts, "text": message})


class EventThread:
    """
    Slack thread for one event, a parent message showing the event status and
    summary with timestamped replies under it.

    Slack failures are logged and never raised, so they can't stop the
    pipeline. Before ``start`` (or without a ts), every call does nothing.

    Parameters
    ----------
    ts : str, optional
        Timestamp of an existing parent message.
    summary : str, optional
        Event summary shown in the existing parent message.
    """

    def __init__(  # noqa: D107  # numpydoc ignore=GL08
        self, ts: str | None = None, summary: str = ""
    ):
        self.ts = ts
        self.summary = summary

    def start(self, status: str, summary: str) -> None:
        """
        Post the parent message for the event.

        Parameters
        ----------
        status : str
            Status prefix, one of the STATUS_* constants.
        summary : str
            Event summary from format_event_summary.
        """
        self.summary = summary
        try:
            self.ts = send_message_to_slack(f"{status} {summary}")["ts"]
        except (ValueError, requests.RequestException) as exc:
            logger.warning("Failed to post the event message: %s", exc)

    def reply(self, message: str) -> None:
        """
        Reply in the event's thread.

        Parameters
        ----------
        message : str
            The reply text.
        """
        if self.ts is None:
            return
        try:
            reply_to_message_on_slack(self.ts, message)
        except (ValueError, requests.RequestException) as exc:
            logger.warning("Failed to reply in thread %s: %s", self.ts, exc)

    def set_status(self, status: str, summary: str | None = None) -> None:
        """
        Update the parent message with a new status, and optionally a new summary.

        Parameters
        ----------
        status : str
            Status prefix, one of the STATUS_* constants.
        summary : str, optional
            New event summary, by default the current one is kept.
        """
        if self.ts is None:
            return
        if summary is not None:
            self.summary = summary
        try:
            update_message_on_slack(self.ts, f"{status} {self.summary}")
        except (ValueError, requests.RequestException) as exc:
            logger.warning("Failed to update message %s: %s", self.ts, exc)


def format_nz_time(time: datetime.datetime | None = None) -> str:
    """
    Format a time in NZ local time.

    Parameters
    ----------
    time : datetime.datetime, optional
        Time to format, naive times are taken as UTC, by default now.

    Returns
    -------
    str
        Formatted time, e.g. "2026-11-02 14:03:12 NZDT".
    """
    if time is None:
        time = datetime.datetime.now(datetime.UTC)
    elif time.tzinfo is None:
        time = time.replace(tzinfo=datetime.UTC)
    return time.astimezone(NZ_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")


def format_event_line(
    mag: float,
    lat: float,
    lon: float,
    depth: float,
    quality: str | None = None,
    **_: Any,
) -> str:
    """
    Format the magnitude, depth, location and quality of an event on one line.

    Parameters
    ----------
    mag : float
        Magnitude.
    lat : float
        Latitude.
    lon : float
        Longitude.
    depth : float
        Depth in km.
    quality : str, optional
        GeoNet quality.
    **_ : Any
        Other event values (e.g. from geonet.fetch_quake), ignored.

    Returns
    -------
    str
        Event line, e.g. "M4.12 | Depth 12.30 km | Lat -41.2000, Lon 174.5000 | Quality preliminary".
    """
    line = f"M{mag:.2f} | Depth {depth:.2f} km | Lat {lat:.4f}, Lon {lon:.4f}"
    if quality:
        line += f" | Quality {quality}"
    return line


def format_event_summary(
    event_id: str,
    mag: float,
    lat: float,
    lon: float,
    depth: float,
    quality: str | None = None,
    locality: str | None = None,
    origin_time: datetime.datetime | None = None,
) -> str:
    """
    Format the summary of an event shown in its parent Slack message.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    mag : float
        Magnitude.
    lat : float
        Latitude.
    lon : float
        Longitude.
    depth : float
        Depth in km.
    quality : str, optional
        GeoNet quality.
    locality : str, optional
        GeoNet locality text, e.g. "5 km south of Napier".
    origin_time : datetime.datetime, optional
        Origin time, naive times are taken as UTC.

    Returns
    -------
    str
        Event ID, origin time, locality, event line and GeoNet / SeismicNow links.
    """
    config = cfg.Config()
    header = f"*Event {event_id}*"
    if origin_time is not None:
        header += f" | Origin {format_nz_time(origin_time)}"
    if locality:
        header += f" | {locality}"
    links = (
        f"<{config.get_url('geonet_event_url')}/{event_id}|GeoNet> · "
        f"<{config.get_url('seismic_now_map_url')}?event={event_id}|SeismicNow>"
    )
    return f"{header}\n{format_event_line(mag, lat, lon, depth, quality)}\n{links}"


def format_error(exc: BaseException) -> str:
    """
    Format an exception for a Slack message, truncated to MAX_ERROR_CHARS.

    Parameters
    ----------
    exc : BaseException
        The exception.

    Returns
    -------
    str
        Exception type and message, e.g. "ValueError: bad value".
    """
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]


def format_response_error(response: requests.Response) -> str:
    """
    Format a failed HTTP response for a Slack message.

    Parameters
    ----------
    response : requests.Response
        The failed response.

    Returns
    -------
    str
        Status code and the start of the response text.
    """
    return f"status {response.status_code}: `{response.text[:MAX_ERROR_CHARS]}`"


def format_crash(last_step: str, exc: BaseException) -> str:
    """
    Format the reply for a crashed NZGMDB run.

    Parameters
    ----------
    last_step : str
        Last step finished before the crash.
    exc : BaseException
        The exception.

    Returns
    -------
    str
        Reply text.
    """
    return (
        f"❌ Processing crashed after step `{last_step}`: "
        f"`{format_error(exc)}`. SW team investigate"
    )


def format_request_failure(action: str, error: str) -> str:
    """
    Format the reply for a failed SeismicNow request.

    Parameters
    ----------
    action : str
        What failed, e.g. "add to SeismicNow".
    error : str
        Error from format_error or format_response_error.

    Returns
    -------
    str
        Reply text.
    """
    return f"❌ Failed to {action} ({error}), SW team investigate"


def format_below_threshold(mag: float, min_mag: float) -> str:
    """
    Format why an event is not kept on SeismicNow.

    Parameters
    ----------
    mag : float
        Event magnitude.
    min_mag : float
        SeismicNow magnitude threshold at 'best' quality.

    Returns
    -------
    str
        Reason text.
    """
    return f"below the magnitude threshold (M{mag:.2f} < {min_mag} at 'best' quality)"


def format_relocation(relocation: pd.Series, seconds: float) -> str:
    """
    Format the reply for a finished NonLinLoc relocation.

    Parameters
    ----------
    relocation : pd.Series
        Row of relocated_event.csv.
    seconds : float
        Time the relocation took.

    Returns
    -------
    str
        Relocated hypocentre and its uncertainty, or why it failed.
    """
    duration = format_duration(seconds)
    if relocation["status"] != "located":
        return (
            f"📍 Relocation failed after {duration}, CMT starts from the catalogue "
            f"location: `{relocation['message']}`"
        )
    return (
        f"📍 Relocated in {duration}: depth {relocation['depth']:.1f} "
        f"± {relocation['depth95_km']:.1f} km (catalogue {relocation['catalogue_depth']:.1f} km), "
        f"lat {relocation['lat']:.3f}, lon {relocation['lon']:.3f}, "
        f"{int(relocation['n_stations'])} stations, RMS {relocation['rms_s']:.2f} s"
    )


def format_cmt_launched(pid: int, log_path: Path) -> str:
    """
    Format the reply for a launched CMT pipeline.

    Parameters
    ----------
    pid : int
        Process ID of the CMT pipeline.
    log_path : Path
        Log of the CMT pipeline.

    Returns
    -------
    str
        Reply text.
    """
    return f"{CMT_EMOJI} CMT pipeline launched (pid {pid}), log: {log_path}"


def format_cmt_run_started(run_name: str, index: int, n_runs: int, detail: str) -> str:
    """
    Format the reply for a CMT run starting.

    Parameters
    ----------
    run_name : str
        Name of the run.
    index : int
        Position of the run, from 1.
    n_runs : int
        Number of runs.
    detail : str
        What is different about the run, e.g. "azimuthal thinning".

    Returns
    -------
    str
        Reply text.
    """
    return f"{CMT_EMOJI} CMT run `{run_name}` started ({index}/{n_runs}, {detail})"


def format_cmt_run_record(record: dict[str, Any]) -> str:
    """
    Format a CMT run's solution for a Slack reply.

    Parameters
    ----------
    record : dict
        Run record after real_time.cmt.pipeline.run_until_solution.

    Returns
    -------
    str
        Run name, time to its solution and its key results, or its error if
        it failed.
    """
    duration = format_duration(record["solution_s"])
    if record["status"] != "ok":
        return f"❌ CMT run `{record['run']}` failed after {duration}: `{record['message']}`"
    message = (
        f"✅ CMT run `{record['run']}` solution in {duration}: "
        f"VR {record['variance_reduction']:.2f}, Mw {record['Mw']:.2f}, "
        f"depth {record['centroid_depth_km']:.1f} km, {record['n_stations']} stations"
    )
    if record["on_grid_edge"]:
        message += " ⚠️ centroid on grid edge"
    return message


def format_cmt_all_solutions(
    solutions_s: float, selected_run: str, variance_reduction: float
) -> str:
    """
    Format the reply once every CMT run has its solution.

    Parameters
    ----------
    solutions_s : float
        Seconds until all solutions existed.
    selected_run : str
        Name of the selected run.
    variance_reduction : float
        Variance reduction of the selected run.

    Returns
    -------
    str
        Reply text.
    """
    return (
        f"📌 All CMT solutions in {format_duration(solutions_s)}, "
        f"selected `{selected_run}` (VR {variance_reduction:.2f}). "
        "Finishing figures and reports"
    )


def format_cmt_run_statuses(selection_df: pd.DataFrame) -> str:
    """
    List each CMT run's status.

    Parameters
    ----------
    selection_df : pd.DataFrame
        The cmt_selection.csv table.

    Returns
    -------
    str
        One line per run.
    """
    return "\n".join(
        f"• {row.run}: ✅ VR {row.variance_reduction:.2f}"
        if row.status == "ok"
        else f"• {row.run}: ❌ `{row.message}` (log: {row.folder}/cmt_run.log)"
        for row in selection_df.itertuples()
    )


def format_cmt_result(selection_df: pd.DataFrame, solution: pd.Series) -> str:
    """
    Summarise a completed CMT pipeline.

    Parameters
    ----------
    selection_df : pd.DataFrame
        The cmt_selection.csv table.
    solution : pd.Series
        Row of the selected cmt_solution.csv.

    Returns
    -------
    str
        Selected run, the other runs' variance reduction, the dropped stations
        and the solution's moment magnitude, centroid depth and location.
    """
    selected = selection_df[selection_df["selected"]].iloc[0]
    others = ", ".join(
        f"{row.run} {row.variance_reduction:.2f}"
        if row.status == "ok"
        else f"{row.run} failed: `{row.message}`"
        for row in selection_df[~selection_df["selected"]].itertuples()
    )
    dropped = selection_df["dropped_stations"].dropna().astype(str)
    dropped = ", ".join(s for s in dropped if s) or "none"
    return (
        f"selected: {selected['run']} (VR {selected['variance_reduction']:.2f}; "
        f"{others}; dropped: {dropped}). "
        f"Mag: {solution['Mw']:.2f}; Depth: {solution['CD']:.2f} km; "
        f"Lat: {solution['Latitude']:.4f}; Lon: {solution['Longitude']:.4f}"
    )


def format_cmt_timing(timings_df: pd.DataFrame) -> str:
    """
    Summarise the timings of a CMT pipeline.

    Parameters
    ----------
    timings_df : pd.DataFrame
        The CMT timings.csv table.

    Returns
    -------
    str
        Time until all solutions and in total, each run's time to its
        solution and the slowest stages across all runs (share of the summed
        run time, figures included).
    """
    is_total = timings_df["stage"] == "total"
    pipeline_df = timings_df[timings_df["run"] == "pipeline"]
    pipeline_total = pipeline_df.loc[pipeline_df["stage"] == "total", "seconds"]
    run_totals = timings_df[is_total & (timings_df["run"] != "pipeline")]

    # Runs are sequential, each pipeline "run_<name>" step is its time to solution
    run_steps = pipeline_df[pipeline_df["stage"].str.startswith("run_")]
    runs = ", ".join(
        f"{row.stage.removeprefix('run_')} {format_duration(row.seconds)}"
        for row in run_steps.itertuples()
    )
    # All solutions exist once the best run is selected
    steps = pipeline_df["stage"].tolist()
    solutions = (
        format_duration(
            pipeline_df["seconds"].iloc[: steps.index("selection") + 1].sum()
        )
        if "selection" in steps
        else "?"
    )

    # Slowest stages summed over the runs
    stages_df = timings_df[
        (timings_df["run"] != "pipeline")
        & ~timings_df["stage"].isin(["total", "cleanup"])
    ]
    stage_seconds = (
        stages_df.groupby("stage")["seconds"].sum().nlargest(TIMING_TOP_STAGES)
    )
    run_seconds = max(run_totals["seconds"].sum(), 1e-9)
    stages = ", ".join(
        f"{stage} {100 * seconds / run_seconds:.0f}%"
        for stage, seconds in stage_seconds.items()
    )

    total = format_duration(pipeline_total.iloc[0]) if len(pipeline_total) else "?"
    return (
        f"Timing: all solutions {solutions}, total with figures {total} "
        f"(to solution: {runs}); slowest stages: {stages}"
    )


def format_cmt_completed(
    event_id: str, output_dir: Path, result: str, timing: str
) -> str:
    """
    Format the reply for a completed CMT pipeline.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    output_dir : Path
        Directory the CMT pipeline wrote its results to.
    result : str
        Summary from format_cmt_result, empty if unavailable.
    timing : str
        Summary from format_cmt_timing, empty if unavailable.

    Returns
    -------
    str
        Reply text.
    """
    return (
        f"✅ CMT inversion completed for Event ID: {event_id} "
        f"({result}). Results: {output_dir}\n{timing}"
    )


def format_cmt_failure(
    event_id: str,
    returncode: int,
    log_path: Path,
    failed_after: str | None,
    run_statuses: str,
    traceback_text: str | None,
    log_tail: str,
    n_tail_lines: int,
) -> str:
    """
    Format the reply for a failed CMT pipeline.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    returncode : int
        Exit code of the CMT subprocess.
    log_path : Path
        Path to the subprocess's combined stdout/stderr log.
    failed_after : str, optional
        Last step finished before the failure.
    run_statuses : str
        Runs from format_cmt_run_statuses, empty if unavailable.
    traceback_text : str, optional
        Trimmed traceback of the failure.
    log_tail : str
        Last lines of the log, shown when there is no traceback.
    n_tail_lines : int
        Number of lines in log_tail.

    Returns
    -------
    str
        Failed step, each run's status and the error.
    """
    message = (
        f"❌ CMT inversion FAILED for Event ID: {event_id}, exit code {returncode}"
    )
    if failed_after:
        message += f", after step `{failed_after}`"
    if run_statuses:
        message += f"\nRuns:\n{run_statuses}"
    if traceback_text:
        message += f"\nError:\n```{traceback_text}```"
    else:
        message += f"\nLast {n_tail_lines} log lines:\n```{log_tail}```"
    return f"{message}\nLog: {log_path}"
