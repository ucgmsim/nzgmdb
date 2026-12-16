"""
Rerun past live events through the real-time pipeline, giving way to new live events.

Each event runs in its own process group (NZGMDB, ShakeMap and the CMT, no Slack).
When the live pipeline marks itself busy (see ``real_time.busy``), the current event
is stopped, its previous folder is put back, and it restarts from the top once the
live work has finished. Progress is written as CSVs for the backfill monitor:
events.csv, steps.csv, live_events.csv and run.csv.
"""

import datetime
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from nzgmdb.management import file_structure
from nzgmdb.real_time import busy

logger = logging.getLogger(__name__)

EVENT_COLUMNS = [
    "evid",
    "origin_time",
    "magnitude",
    "attempt",
    "status",
    "started_at",
    "finished_at",
    "current_step",
    "nzgmdb_s",
    "cmt_s",
    "shakemap_s",
    "total_s",
    "n_stations",
    "n_records",
    "max_pga_g",
    "cmt_mw",
    "cmt_depth_km",
    "cmt_vr_pct",
    "kagan_geonet_deg",
    "pruning",
    "note",
]
STEP_COLUMNS = ["evid", "attempt", "stage", "step", "seconds"]
LIVE_COLUMNS = [
    "live_evid",
    "live_magnitude",
    "detected_at",
    "finished_at",
    "interrupted_evid",
    "interrupted_step",
    "lost_s",
]
RUN_COLUMNS = [
    "run_id",
    "started_at",
    "updated_at",
    "state",
    "current_evid",
    "current_step",
    "nzgmdb_commit",
    "cmt_solutions_version",
    "shakemap",
    "slack",
]

RESULT_FILENAME = "backfill_result.json"
NZGMDB_TIMINGS_FILENAME = "nzgmdb_timings.csv"
# Seconds a stopped event gets to exit before it is killed
STOP_GRACE_S = 30
# Steps of the NZGMDB timer that belong to the ShakeMap or CMT stages
SHAKEMAP_STEPS = ("shakemap_basic", "shakemap_final")
NOT_NZGMDB_STEPS = (*SHAKEMAP_STEPS, "cmt_wait")


def now_iso() -> str:
    """Current UTC time in ISO format with seconds."""
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def find_events(live_dir: Path, years: list[int]) -> list[str]:
    """
    List the events of some years in the live data folder, oldest first

    Parameters
    ----------
    live_dir : Path
        Live data folder with one folder per event
    years : list[int]
        Years to include, from the event ID prefix (e.g. 2025p...)

    Returns
    -------
    list[str]
        Event IDs, sorted
    """
    prefixes = tuple(f"{year}p" for year in years)
    return sorted(
        p.name for p in live_dir.iterdir() if p.is_dir() and p.name.startswith(prefixes)
    )


def _append(table: pd.DataFrame, rows: list[dict], columns: list[str]) -> pd.DataFrame:
    """Append rows to a monitor table, keeping its columns."""
    if not rows:
        return table
    new = pd.DataFrame(rows, columns=columns).astype(object)
    return new if table.empty else pd.concat([table, new], ignore_index=True)


def _read_csv(ffp: Path) -> pd.DataFrame | None:
    """Read a CSV, None if it is missing or unreadable."""
    try:
        return pd.read_csv(ffp)
    except (OSError, ValueError):
        return None


def event_info(event_dir: Path) -> dict:
    """
    Origin time, magnitude, record counts and PGA of a processed event folder

    Parameters
    ----------
    event_dir : Path
        Event folder

    Returns
    -------
    dict
        Values for the events.csv columns that are found
    """
    info = {}
    flatfile_dir = event_dir / "flatfiles"
    source = _read_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_TABLE
    )
    if source is None:
        source = _read_csv(
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_GEONET
        )
    if source is not None and len(source):
        info["origin_time"] = str(source["datetime"].iloc[0])
        info["magnitude"] = round(float(source["mag"].iloc[0]), 2)
    try:
        ims = pd.read_parquet(
            flatfile_dir / "ground_motion_im_table_rotd50_flat.parquet",
            columns=["sta", "PGA"],
        )
    except (OSError, ValueError, KeyError):
        ims = None
    if ims is not None and len(ims):
        info["n_stations"] = int(ims["sta"].nunique())
        info["n_records"] = len(ims)
        info["max_pga_g"] = round(float(ims["PGA"].max()), 5)
    return info


def cmt_info(cmt_dir: Path) -> dict:
    """
    Selected CMT magnitude, depth, VR and pruning outcome of an event

    Parameters
    ----------
    cmt_dir : Path
        The event's cmt_1d folder

    Returns
    -------
    dict
        Values for the events.csv columns that are found
    """
    info = {}
    solution = _read_csv(cmt_dir / file_structure.CMTFileNames.CMT_SOLUTION)
    if solution is not None and len(solution):
        info["cmt_mw"] = round(float(solution["Mw"].iloc[0]), 2)
        info["cmt_depth_km"] = round(float(solution["CD"].iloc[0]), 1)
    selection = _read_csv(cmt_dir / file_structure.CMTFileNames.CMT_SELECTION)
    if selection is not None and "selected" in selection:
        chosen = selection[selection["selected"].astype(str).str.lower() == "true"]
        if len(chosen):
            info["cmt_vr_pct"] = round(
                100 * float(chosen["variance_reduction"].iloc[0]), 1
            )
            dropped = chosen.get("dropped_stations")
            if chosen["run"].iloc[0] == "baseline":
                info["pruning"] = "baseline kept"
            else:
                info["pruning"] = f"trial {chosen['run'].iloc[0]} adopted" + (
                    f" (removed {dropped.iloc[0]})"
                    if dropped is not None and pd.notna(dropped.iloc[0])
                    else ""
                )
    return info


def step_rows(event_dir: Path, evid: str, attempt: int) -> list[dict]:
    """
    Seconds per step of one event attempt, by stage (nzgmdb, shakemap, cmt)

    Parameters
    ----------
    event_dir : Path
        Event folder
    evid : str
        Event ID
    attempt : int
        Attempt number

    Returns
    -------
    list[dict]
        steps.csv rows
    """
    rows = []
    nzgmdb = _read_csv(event_dir / NZGMDB_TIMINGS_FILENAME)
    if nzgmdb is not None:
        for step, seconds in zip(nzgmdb["step"], nzgmdb["seconds"]):
            if step == "cmt_wait":
                continue
            stage = "shakemap" if step in SHAKEMAP_STEPS else "nzgmdb"
            rows.append(
                dict(
                    evid=evid, attempt=attempt, stage=stage, step=step, seconds=seconds
                )
            )
    cmt = _read_csv(
        file_structure.get_cmt_dir(event_dir) / file_structure.CMTFileNames.TIMINGS
    )
    if cmt is not None:
        pipeline = cmt[(cmt["run"] == "pipeline") & (cmt["stage"] != "total")]
        for step, seconds in zip(pipeline["stage"], pipeline["seconds"]):
            rows.append(
                dict(
                    evid=evid, attempt=attempt, stage="cmt", step=step, seconds=seconds
                )
            )
    return rows


def _current_step(event_dir: Path) -> str:
    """Rough step of a running event from the files it has written."""
    cmt_dir = file_structure.get_cmt_dir(event_dir)
    if (cmt_dir / file_structure.CMTFileNames.PIPELINE_LOG).exists():
        return "cmt / run_cmt"
    if (
        event_dir / "flatfiles" / file_structure.FlatfileNames.PHASE_ARRIVAL_TABLE
    ).exists():
        return "nzgmdb / final processing"
    return "nzgmdb / basic processing"


class Backfill:
    """
    Run a list of live events again, one at a time, giving way to live events

    Parameters
    ----------
    live_dir : Path
        Live data folder (event folders and the busy marker folder)
    out_dir : Path
        Folder for the monitor CSVs, logs and the backups of the old event folders
    child_command : Callable[[str, Path], list[str]]
        Command that reruns one event into its folder
    run_info : dict
        Fixed run.csv values (run_id, nzgmdb_commit, cmt_solutions_version, shakemap)
    poll_s : float, optional
        Seconds between checks of the running event and the live markers
    """

    def __init__(  # noqa: D107
        self,
        live_dir: Path,
        out_dir: Path,
        child_command: Callable[[str, Path], list[str]],
        run_info: dict,
        poll_s: float = 10.0,
    ):
        self.live_dir = Path(live_dir)
        self.busy_dir = self.live_dir / busy.BUSY_DIRNAME
        self.out_dir = Path(out_dir)
        self.backup_dir = self.out_dir / "backup"
        self.failed_dir = self.out_dir / "failed"
        self.log_dir = self.out_dir / "logs"
        for folder in (self.backup_dir, self.failed_dir, self.log_dir):
            folder.mkdir(parents=True, exist_ok=True)
        self.child_command = child_command
        self.poll_s = poll_s
        self.run = {c: "" for c in RUN_COLUMNS} | run_info | {"slack": "off"}
        self.events = self._load("events", EVENT_COLUMNS)
        self.steps = self._load("steps", STEP_COLUMNS)
        self.live = self._load("live_events", LIVE_COLUMNS)
        old_run = _read_csv(self.out_dir / "run.csv")
        self.run["started_at"] = (
            str(old_run["started_at"].iloc[0])
            if old_run is not None and len(old_run)
            else now_iso()
        )

    def _load(self, name: str, columns: list[str]) -> pd.DataFrame:
        """Load a monitor table to resume a run, or start an empty one."""
        table = _read_csv(self.out_dir / f"{name}.csv")
        if table is None:
            return pd.DataFrame(columns=columns)
        return table.reindex(columns=columns).astype(object)

    def write(self, state: str, evid: str = "", step: str = "") -> None:
        """
        Write all monitor CSVs (atomically, so a reader never sees half a file)

        Parameters
        ----------
        state : str
            Run state (running, paused_live, done, stopped)
        evid : str, optional
            Event being processed
        step : str, optional
            Its current step
        """
        self.run.update(
            state=state, current_evid=evid, current_step=step, updated_at=now_iso()
        )
        tables = (
            ("events", self.events),
            ("steps", self.steps),
            ("live_events", self.live),
            ("run", pd.DataFrame([self.run], columns=RUN_COLUMNS)),
        )
        for name, table in tables:
            tmp = self.out_dir / f".{name}.csv.tmp"
            table.to_csv(tmp, index=False)
            tmp.replace(self.out_dir / f"{name}.csv")

    def add_events(self, evids: list[str]) -> None:
        """
        Queue events that are not in events.csv yet, with their old origin time and magnitude

        Parameters
        ----------
        evids : list[str]
            Event IDs in run order
        """
        known = set(self.events["evid"].astype(str))
        rows = []
        for evid in evids:
            if evid in known:
                continue
            folder = self.live_dir / evid
            if not folder.exists():
                folder = self.backup_dir / evid
            row = {c: "" for c in EVENT_COLUMNS} | dict(
                evid=evid, attempt=0, status="queued"
            )
            rows.append(row | event_info(folder))
        if rows:
            self.events = _append(self.events, rows, EVENT_COLUMNS)

    def _set(self, evid: str, **values) -> None:
        """Update one event's row."""
        index = self.events.index[self.events["evid"].astype(str) == evid][0]
        for key, value in values.items():
            self.events.at[index, key] = value

    def _get(self, evid: str, key: str):
        """Read one value of an event's row."""
        return self.events.loc[self.events["evid"].astype(str) == evid, key].iloc[0]

    def wait_until_free(self, evid: str = "") -> None:
        """Wait while the live pipeline is busy."""
        while busy.live_jobs(self.busy_dir):
            self.write("paused_live", evid, "waiting for live event")
            time.sleep(self.poll_s)

    def _recover(self, evid: str) -> None:
        """Put the old folder back if the runner itself stopped part way through the event."""
        if (self.backup_dir / evid).exists():
            self._restore(
                evid, f"{evid}_attempt{self._get(evid, 'attempt')}_unfinished"
            )

    def _stash(self, evid: str) -> None:
        """Move the event's current folder to the backup and start a fresh one."""
        live_folder, backup = self.live_dir / evid, self.backup_dir / evid
        if live_folder.exists():
            if backup.exists():
                raise RuntimeError(f"Backup of {evid} already exists: {backup}")
            shutil.move(live_folder, backup)
        live_folder.mkdir()

    def _restore(self, evid: str, keep_as: str) -> None:
        """Move the new folder aside and put the backed up folder back in place."""
        live_folder, backup = self.live_dir / evid, self.backup_dir / evid
        if live_folder.exists():
            target = self.failed_dir / keep_as
            if target.exists():
                shutil.rmtree(target)
            shutil.move(live_folder, target)
        if backup.exists():
            shutil.move(backup, live_folder)

    def _stop(self, process: subprocess.Popen) -> None:
        """Stop an event's whole process group (NZGMDB, ShakeMap and the CMT)."""
        for sig, wait_s in ((signal.SIGTERM, STOP_GRACE_S), (signal.SIGKILL, None)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=wait_s)
                return
            except subprocess.TimeoutExpired:
                continue

    def run_event(self, evid: str) -> str:
        """
        Rerun one event until it finishes, restarting it after each live interruption

        Parameters
        ----------
        evid : str
            Event ID

        Returns
        -------
        str
            Final status: done, skipped or failed
        """
        event_dir = self.live_dir / evid
        while True:
            self.wait_until_free(evid)
            attempt = int(self._get(evid, "attempt") or 0) + 1
            start = time.time()
            self._set(
                evid,
                attempt=attempt,
                status="running",
                started_at=now_iso(),
                finished_at="",
                note="" if attempt == 1 else "Restarted after live event",
            )
            self._stash(evid)
            log = self.log_dir / f"{evid}_attempt{attempt}.log"
            with open(log, "w") as log_file:
                process = subprocess.Popen(
                    self.child_command(evid, event_dir),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                    env={
                        k: v
                        for k, v in os.environ.items()
                        if not k.startswith("SLACK_")
                    },
                )
            interrupted_by = []
            while process.poll() is None:
                step = _current_step(event_dir)
                self._set(evid, current_step=step)
                self.write("running", evid, step)
                interrupted_by = busy.live_jobs(self.busy_dir)
                if interrupted_by:
                    break
                time.sleep(self.poll_s)

            if interrupted_by:
                self._interrupted(evid, attempt, process, interrupted_by, start)
                continue
            return self._finished(evid, attempt, process.returncode, start, log)

    def _interrupted(
        self,
        evid: str,
        attempt: int,
        process: subprocess.Popen,
        live_markers: list[str],
        start: float,
    ) -> None:
        """Stop the event for a live one, put its old folder back and log the pause."""
        step = _current_step(self.live_dir / evid)
        detected = now_iso()
        lost_s = round(time.time() - start, 1)
        self._stop(process)
        self._restore(evid, f"{evid}_attempt{attempt}_interrupted")
        self._set(evid, status="queued", current_step="", note="Stopped for live event")
        live_evids = sorted({m.rsplit(".", 1)[0] for m in live_markers})
        self.wait_until_free(evid)
        for live_evid in live_evids:
            magnitude = event_info(self.live_dir / live_evid).get("magnitude", "")
            row = dict(
                live_evid=live_evid,
                live_magnitude=magnitude,
                detected_at=detected,
                finished_at=now_iso(),
                interrupted_evid=evid,
                interrupted_step=step,
                lost_s=lost_s,
            )
            self.live = _append(self.live, [row], LIVE_COLUMNS)
        self.write("running", evid, "restarting")

    def _finished(
        self, evid: str, attempt: int, returncode: int, start: float, log: Path
    ) -> str:
        """Record a finished event attempt and its timings."""
        event_dir = self.live_dir / evid
        result = {}
        try:
            result = json.loads((event_dir / RESULT_FILENAME).read_text())
        except (OSError, ValueError):
            pass
        total_s = round(time.time() - start, 1)
        if returncode == 0 and result.get("processed"):
            status, note = "done", ""
            # The old folder is kept in the backup until the run is cleaned up
        elif returncode == 0:
            status, note = (
                "skipped",
                "Below the SeismicNow threshold or no stations; old folder restored",
            )
        else:
            lines = (
                log.read_text(errors="replace").strip().splitlines()
                if log.exists()
                else []
            )
            status = "failed"
            note = (lines[-1] if lines else f"exit code {returncode}")[:200]

        steps = step_rows(event_dir, evid, attempt)
        timings = pd.DataFrame(steps, columns=STEP_COLUMNS)
        stage_s = (
            timings.groupby("stage")["seconds"].sum().round(1).to_dict()
            if len(timings)
            else {}
        )
        self.steps = _append(self.steps, steps, STEP_COLUMNS)
        values = dict(
            status=status,
            finished_at=now_iso(),
            current_step="",
            total_s=total_s,
            nzgmdb_s=stage_s.get("nzgmdb", ""),
            shakemap_s=stage_s.get("shakemap", ""),
            cmt_s=stage_s.get("cmt", ""),
            note=note,
        )
        values |= event_info(event_dir)
        if status == "done":
            values |= cmt_info(file_structure.get_cmt_dir(event_dir))
        else:
            self._restore(evid, f"{evid}_attempt{attempt}_{status}")
        self._set(evid, **values)
        self.write("running", evid, "")
        return status

    def run_all(self) -> None:
        """Run every queued or unfinished event in order, then mark the run done."""
        try:
            for evid in self.events["evid"].astype(str):
                if self._get(evid, "status") in ("done", "skipped", "failed"):
                    continue
                if self._get(evid, "status") == "running":
                    self._recover(evid)
                status = self.run_event(evid)
                logger.info("Backfill %s: %s", evid, status)
            self.write("done")
        except BaseException:
            self.write("stopped")
            raise


def child_command(
    nzcvm_data_ffp: Path, machine: str
) -> Callable[[str, Path], list[str]]:
    """
    Command that reruns one event with nzgmdb.scripts.backfill_live run-one

    Parameters
    ----------
    nzcvm_data_ffp : Path
        nzcvm_data repository
    machine : str
        Machine name for the process counts

    Returns
    -------
    Callable[[str, Path], list[str]]
        Builds the command for an event ID and its folder
    """

    def build(evid: str, event_dir: Path) -> list[str]:
        return [
            sys.executable,
            "-m",
            "nzgmdb.scripts.backfill_live",
            "run-one",
            evid,
            str(event_dir),
            str(nzcvm_data_ffp),
            "--machine",
            machine,
        ]

    return build
