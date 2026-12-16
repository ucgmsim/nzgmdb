"""
Launch the relocation + BayesISOLA CMT pipeline as a detached background
subprocess, and
notify Slack when it finishes.
"""

import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd

from nzgmdb.management import file_structure
from nzgmdb.real_time import busy, slack

logger = logging.getLogger(__name__)

CMT_MODULE = "nzgmdb.scripts.run_auto_cmt"
CMT_COMMAND = "run-cmt-pipeline"
LOG_TAIL_LINES = 20
# Most traceback frame lines kept in the Slack failure message
TRACEBACK_FRAME_LINES = 6

# Printed by real_time.cmt.pipeline when the pipeline fails, followed by the
# last finished step. Kept here so importing this module doesn't import BayesISOLA
CMT_FAILED_STEP_MARKER = "[run_auto_cmt] FAILED after step: "


def _tail(path: Path, n_lines: int = LOG_TAIL_LINES) -> str:
    """
    Return the last n_lines of a text file.

    Parameters
    ----------
    path : Path
        File to read.
    n_lines : int, optional
        Number of trailing lines to return.

    Returns
    -------
    str
        The trailing lines joined with newlines, or a placeholder message
        if the file can't be read.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return "(log file unavailable)"
    return "\n".join(lines[-n_lines:])


def _extract_error(log_path: Path) -> tuple[str | None, str | None]:
    """
    Find the failed pipeline step and the last traceback in a CMT log.

    Parameters
    ----------
    log_path : Path
        The CMT subprocess's combined stdout/stderr log.

    Returns
    -------
    failed_after : str or None
        Last step finished before the failure, None if not found.
    traceback_text : str or None
        Last traceback, trimmed to its final frames and the exception line,
        None if not found.
    """
    try:
        lines = log_path.read_text().splitlines()
    except OSError:
        return None, None

    failed_after = next(
        (
            line.removeprefix(CMT_FAILED_STEP_MARKER).strip()
            for line in reversed(lines)
            if line.startswith(CMT_FAILED_STEP_MARKER)
        ),
        None,
    )

    starts = [ix for ix, line in enumerate(lines) if line.startswith("Traceback")]
    if not starts:
        return failed_after, None
    # Frames are indented, the first unindented line is the exception
    frames = []
    exception_line = ""
    for line in lines[starts[-1] + 1 :]:
        if line.startswith(" "):
            frames.append(line)
        else:
            exception_line = line
            break
    traceback_text = "\n".join(
        [lines[starts[-1]], *frames[-TRACEBACK_FRAME_LINES:], exception_line]
    )
    return failed_after, traceback_text


def _read_csv(ffp: Path) -> pd.DataFrame | None:
    """
    Read a CMT result table, logging rather than raising on failure.

    Parameters
    ----------
    ffp : Path
        CSV file to read.

    Returns
    -------
    pd.DataFrame or None
        The table, None if it is missing or can't be parsed.
    """
    try:
        return pd.read_csv(ffp)
    except (OSError, ValueError) as exc:
        logger.warning("Could not read %s: %s", ffp, exc)
        return None


def _completed_message(event_id: str, output_dir: Path) -> str:
    """
    Build the Slack reply for a completed CMT pipeline.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    output_dir : Path
        Directory the CMT pipeline wrote its results to.

    Returns
    -------
    str
        Reply with the selected solution and timings, each left out if its
        files can't be read.
    """
    selection_df = _read_csv(output_dir / file_structure.CMTFileNames.CMT_SELECTION)
    solution_df = _read_csv(output_dir / file_structure.CMTFileNames.CMT_SOLUTION)
    timings_df = _read_csv(output_dir / file_structure.CMTFileNames.TIMINGS)
    result = timing = ""
    if selection_df is not None and solution_df is not None:
        try:
            result = slack.format_cmt_result(selection_df, solution_df.iloc[0])
        except (KeyError, IndexError, ValueError) as exc:
            logger.warning("Could not summarise the CMT results: %s", exc)
    if timings_df is not None:
        try:
            timing = slack.format_cmt_timing(timings_df)
        except (KeyError, IndexError, ValueError) as exc:
            logger.warning("Could not summarise the CMT timings: %s", exc)
    return slack.format_cmt_completed(event_id, output_dir, result, timing)


def _failure_message(
    event_id: str, returncode: int, output_dir: Path, log_path: Path
) -> str:
    """
    Build the Slack reply for a failed CMT pipeline.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    returncode : int
        Exit code of the CMT subprocess.
    output_dir : Path
        Directory the CMT pipeline wrote its results to.
    log_path : Path
        Path to the subprocess's combined stdout/stderr log.

    Returns
    -------
    str
        Reply with the failed step, each run's status and the error, falling
        back to the log tail if no traceback is found.
    """
    failed_after, traceback_text = _extract_error(log_path)
    selection_df = _read_csv(output_dir / file_structure.CMTFileNames.CMT_SELECTION)
    run_statuses = (
        slack.format_cmt_run_statuses(selection_df) if selection_df is not None else ""
    )
    return slack.format_cmt_failure(
        event_id,
        returncode,
        log_path,
        failed_after,
        run_statuses,
        traceback_text,
        _tail(log_path),
        LOG_TAIL_LINES,
    )


def _watch_and_notify(
    process: subprocess.Popen,
    event_id: str,
    output_dir: Path,
    log_path: Path,
    slack_thread: slack.EventThread | None,
    busy_marker: Path | None = None,
) -> None:
    """
    Wait for the CMT subprocess to exit and post a Slack reply reporting
    success or failure.

    Runs in a background daemon thread started by launch_cmt_background, so
    the ``process.wait()`` call here does not block the caller.

    Parameters
    ----------
    process : subprocess.Popen
        The running CMT subprocess.
    event_id : str
        GeoNet event/public ID.
    output_dir : Path
        Directory the CMT pipeline writes results to.
    log_path : Path
        Path to the subprocess's combined stdout/stderr log.
    slack_thread : slack.EventThread, optional
        Slack thread of the event to reply into. If None, no Slack message is
        sent.
    busy_marker : Path, optional
        Live busy marker of the CMT, removed once it exits.
    """
    returncode = process.wait()
    if busy_marker is not None:
        busy.clear_busy(busy_marker)

    if slack_thread is None:
        return

    if returncode == 0:
        slack_thread.reply(_completed_message(event_id, output_dir))
        slack_thread.set_status(slack.STATUS_CMT_DONE)
    else:
        slack_thread.reply(_failure_message(event_id, returncode, output_dir, log_path))
        slack_thread.set_status(slack.STATUS_CMT_FAILED)


def launch_cmt_background(
    event_id: str,
    event_csv_path: Path,
    output_dir: Path,
    nz_3dvm_path: Path | None = None,
    real_time: bool = True,
    python_executable: str = sys.executable,
    threads: int | None = None,
    slack_thread: slack.EventThread | None = None,
    update_seismic_now: bool = False,
    profile: bool = True,
    detach: bool = True,
    busy_dir: Path | None = None,
) -> subprocess.Popen:
    """
    Launch the CMT pipeline for one event as a detached background process.

    The pipeline runs from ``nzgmdb.scripts.run_auto_cmt``
    (``real_time.cmt.pipeline``: NonLinLoc relocation, BayesISOLA
    jackknife baseline and automatic pruning), so this function only
    launches and reports on it.
    By default the subprocess is started in its own session (``detach=True``),
    so it keeps running even if the caller's process is later interrupted.
    A daemon thread waits on it in the background and, once it exits, posts
    a Slack reply reporting success or failure - this call itself never
    blocks or waits on the run.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    event_csv_path : Path
        CSV with the event's finalised source parameters (evid, datetime,
        lat, lon, depth, mag, ...) - e.g. the same
        EARTHQUAKE_SOURCE_TABLE_GEONET flatfile NZGMDB already wrote/updated
        for this event.
    output_dir : Path
        Directory CMT results get written to (created if missing), e.g.
        ``event_dir / "cmt_1d"``.
    nz_3dvm_path : Path, optional
        3-D NZ velocity model CSV.
    real_time : bool, optional
        Passed through as ``--real-time`` - defaults to True since NZGMDB
        only calls this once an event has already been confirmed in
        near-real-time and may not have propagated to GeoNet's standard FDSN
        archive yet.
    python_executable : str, optional
        Interpreter to run the CMT pipeline with. Defaults to the interpreter
        running the caller.
    threads : int, optional
        Override the default Axitra/inversion process count.
    slack_thread : slack.EventThread, optional
        Slack thread of the event. If omitted, no Slack notification is sent.
        Otherwise a reply is posted on launch, the pipeline replies after the
        relocation, and a final reply reports the selected solution, the
        pruning outcome, any removed or added stations and the solution's
        magnitude and location, plus a timing summary (or the failed step,
        run errors and traceback on failure).
    update_seismic_now : bool, optional
        Ask SeismicNow to apply the CMT solution once the pipeline finishes,
        by default False.
    profile : bool, optional
        Write a cProfile dump of the relocation and CMT to
        output_dir/cmt_profile.prof, by default True.
    detach : bool, optional
        Start the pipeline in its own session so it outlives the caller, by
        default True. Batch reruns pass False so stopping the caller's process
        group also stops the CMT.
    busy_dir : Path, optional
        Live busy marker folder (see ``real_time.busy``). A marker named
        ``<event_id>.cmt`` holds the CMT's pid until it exits, by default None.

    Returns
    -------
    subprocess.Popen
        Handle to the detached process. Not waited on here - the caller may
        ignore it, or keep it to poll status later via ``.poll()``.
    """
    event_csv_path = Path(event_csv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        python_executable,
        "-m",
        CMT_MODULE,
        CMT_COMMAND,
        event_id,
        str(output_dir),
        "--event-csv",
        str(event_csv_path),
    ]
    if nz_3dvm_path:
        cmd += ["--nz-3dvm-path", str(nz_3dvm_path)]
    if real_time:
        cmd.append("--real-time")
    if threads is not None:
        cmd += ["--threads", str(threads)]
    if update_seismic_now:
        cmd.append("--update-seismic-now")
    if profile:
        cmd.append("--profile")
    if slack_thread is not None and slack_thread.ts is not None:
        cmd += [
            "--slack-thread-ts",
            slack_thread.ts,
            "--slack-summary",
            slack_thread.summary,
        ]

    log_path = output_dir / file_structure.CMTFileNames.PIPELINE_LOG
    # The subprocess keeps its own handle to the log once started
    with open(log_path, "a") as log_file:
        process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=detach,
            # Headless plotting, interactive backends crash forked BayesISOLA workers
            env={**os.environ, "MPLBACKEND": "Agg"},
        )

    logger.info(
        "Launched the CMT pipeline for %s (pid %s), logging to %s",
        event_id,
        process.pid,
        log_path,
    )

    if slack_thread is not None:
        slack_thread.reply(slack.format_cmt_launched(process.pid, log_path))
        slack_thread.set_status(slack.STATUS_CMT_RUNNING)

    busy_marker = (
        busy.mark_busy(busy_dir, f"{event_id}.cmt", pid=process.pid)
        if busy_dir is not None
        else None
    )
    watcher = threading.Thread(
        target=_watch_and_notify,
        args=(process, event_id, output_dir, log_path, slack_thread, busy_marker),
        daemon=True,
    )
    watcher.start()

    return process
