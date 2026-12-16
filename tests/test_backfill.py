"""
Tests for the live busy markers and the backfill runner that gives way to live events.
"""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pandas as pd
import pytest

from nzgmdb.real_time import backfill, busy

# Fake event rerun: behaviour picked by the event ID, attempts counted in a file
FAKE_CHILD = """
import json, os, sys, time
from pathlib import Path
evid, event_dir, counter = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
attempt = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(attempt))
(event_dir / "new.txt").write_text(str(attempt))
(event_dir / "slack.txt").write_text(os.environ.get("SLACK_BOT_TOKEN", ""))
if evid == "2025p000003":
    sys.exit("boom")
if evid == "2025p000004" and attempt == 1:
    time.sleep(60)  # stopped by the live event
pd_rows = "step,seconds,percent\\nsite_table,1.5,50\\nshakemap_basic,1.0,30\\ncmt_wait,9,0\\n"
(event_dir / "nzgmdb_timings.csv").write_text(pd_rows)
cmt = event_dir / "cmt_1d"
cmt.mkdir()
(cmt / "timings.csv").write_text(
    "run,stage,seconds,percent,calls,inclusive_s\\n"
    "pipeline,relocation,4.0,40,,\\npipeline,run_cmt,6.0,60,,\\npipeline,total,10.0,100,,\\n"
)
(cmt / "cmt_solution.csv").write_text("PublicID,Mw,CD\\n" + evid + ",4.1,12.34\\n")
(cmt / "cmt_selection.csv").write_text(
    "run,variance_reduction,selected,dropped_stations\\nbaseline,0.5,True,\\n"
)
(event_dir / "backfill_result.json").write_text(json.dumps({"processed": evid != "2025p000002"}))
"""


def test_busy_markers(tmp_path: Path):
    """Markers list running jobs, are removed on exit and cleaned when their process died."""
    busy_dir = tmp_path / busy.BUSY_DIRNAME
    assert busy.live_jobs(busy_dir) == []
    with busy.busy(busy_dir, "2026p1.nzgmdb"):
        assert busy.live_jobs(busy_dir) == ["2026p1.nzgmdb"]
    assert busy.live_jobs(busy_dir) == []
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    busy.mark_busy(busy_dir, "2026p2.cmt", pid=dead.pid)
    assert busy.live_jobs(busy_dir) == []
    assert not (busy_dir / "2026p2.cmt").exists()
    with busy.busy(None, "ignored"):
        pass


@pytest.fixture
def live_dir(tmp_path: Path) -> Path:
    """Live data folder with four old events."""
    live = tmp_path / "live_data"
    for i in range(1, 5):
        folder = live / f"2025p00000{i}"
        folder.mkdir(parents=True)
        (folder / "old.txt").write_text("old")
    (live / "2024p000009").mkdir()
    return live


def _runner(live_dir: Path, out_dir: Path) -> backfill.Backfill:
    """Backfill with the fake child command and fast polling."""
    script = out_dir.parent / "fake_child.py"
    script.write_text(FAKE_CHILD)

    def command(evid: str, event_dir: Path) -> list[str]:
        counter = out_dir.parent / f"{evid}.count"
        return [sys.executable, str(script), evid, str(event_dir), str(counter)]

    return backfill.Backfill(
        live_dir, out_dir, command, {"run_id": "test"}, poll_s=0.05
    )


def test_backfill_runs_and_gives_way(
    live_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Done, skipped, failed and live-interrupted events end up as the monitor expects."""
    monkeypatch.setenv("SLACK_BOT_TOKEN", "secret")
    assert backfill.find_events(live_dir, [2025]) == [
        f"2025p00000{i}" for i in range(1, 5)
    ]
    out_dir = tmp_path / "out"
    runner = _runner(live_dir, out_dir)
    runner.add_events(backfill.find_events(live_dir, [2025]))

    # A live event arrives while 2025p000004 runs and finishes a little later
    def live_event():
        while not (live_dir / "2025p000004" / "new.txt").exists():
            time.sleep(0.02)
        with busy.busy(live_dir / busy.BUSY_DIRNAME, "2026p999999.nzgmdb"):
            time.sleep(0.5)

    thread = threading.Thread(target=live_event)
    thread.start()
    runner.run_all()
    thread.join()

    events = pd.read_csv(out_dir / "events.csv").set_index("evid")
    assert list(events.columns) == backfill.EVENT_COLUMNS[1:]
    status = events["status"].to_dict()
    assert status == {
        "2025p000001": "done",
        "2025p000002": "skipped",
        "2025p000003": "failed",
        "2025p000004": "done",
    }
    done = events.loc["2025p000001"]
    assert (done["nzgmdb_s"], done["shakemap_s"], done["cmt_s"]) == (1.5, 1.0, 10.0)
    assert (done["cmt_mw"], done["cmt_depth_km"], done["cmt_vr_pct"]) == (
        4.1,
        12.3,
        50.0,
    )
    assert done["pruning"] == "baseline kept"
    assert events.loc["2025p000004", "attempt"] == 2
    assert events.loc["2025p000003", "note"] == "boom"

    # Done events keep the new folder and the old one as a backup; others get the old one back
    assert (live_dir / "2025p000001" / "new.txt").exists()
    assert (live_dir / "2025p000001" / "slack.txt").read_text() == ""
    assert (out_dir / "backup" / "2025p000001" / "old.txt").exists()
    for evid in ("2025p000002", "2025p000003"):
        assert (live_dir / evid / "old.txt").exists()
    assert (
        out_dir / "failed" / "2025p000004_attempt1_interrupted" / "new.txt"
    ).exists()

    live = pd.read_csv(out_dir / "live_events.csv")
    assert list(live.columns) == backfill.LIVE_COLUMNS
    assert live[["live_evid", "interrupted_evid"]].values.tolist() == [
        ["2026p999999", "2025p000004"]
    ]
    steps = pd.read_csv(out_dir / "steps.csv")
    assert set(steps["stage"]) == {"nzgmdb", "shakemap", "cmt"}
    assert "cmt_wait" not in set(steps["step"])
    run = pd.read_csv(out_dir / "run.csv")
    assert list(run.columns) == backfill.RUN_COLUMNS
    assert run.loc[0, "state"] == "done" and run.loc[0, "slack"] == "off"


def test_backfill_resumes(live_dir: Path, tmp_path: Path):
    """A second runner on the same folder skips finished events and recovers a half-run one."""
    out_dir = tmp_path / "out"
    runner = _runner(live_dir, out_dir)
    runner.add_events(["2025p000001", "2025p000002"])
    runner.run_event("2025p000001")
    # Simulate the runner dying part way through 2025p000002
    runner._set("2025p000002", status="running", attempt=1)
    runner._stash("2025p000002")
    runner.write("running")

    resumed = _runner(live_dir, out_dir)
    resumed.run_all()
    events = pd.read_csv(out_dir / "events.csv").set_index("evid")
    assert events["status"].to_dict() == {
        "2025p000001": "done",
        "2025p000002": "skipped",
    }
    assert events.loc["2025p000001", "attempt"] == 1
    assert (out_dir / "failed" / "2025p000002_attempt1_unfinished").exists()
    assert json.loads((live_dir / "2025p000001" / "backfill_result.json").read_text())


def test_child_command(tmp_path: Path):
    """The rerun command uses this interpreter and the backfill_live run-one entry point."""
    command = backfill.child_command(tmp_path, "hypocentre")(
        "2025p1", tmp_path / "2025p1"
    )
    assert command[:4] == [
        sys.executable,
        "-m",
        "nzgmdb.scripts.backfill_live",
        "run-one",
    ]
    assert command[-2:] == ["--machine", "hypocentre"]
