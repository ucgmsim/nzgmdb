"""
Tests for the automated CMT pipeline: run folder cleanup and Slack summaries.
"""

from pathlib import Path

import pandas as pd
import pytest

from nzgmdb.management.file_structure import CMTFileNames
from nzgmdb.management.timing import StepTimer
from nzgmdb.real_time import slack
from nzgmdb.real_time.cmt import cleanup as cmt_cleanup
from nzgmdb.real_time.cmt import launch as cmt_launch
from nzgmdb.real_time.cmt import pipeline as cmt_pipeline


def make_run_dir(run_dir: Path) -> Path:
    """
    Create a fake completed CMT run folder.

    Parameters
    ----------
    run_dir : Path
        Run folder to create.

    Returns
    -------
    Path
        The run folder.
    """
    (run_dir / "results").mkdir(parents=True)
    (run_dir / "results" / "solution_summary.csv").write_text("Mw\n4.1\n")
    (run_dir / CMTFileNames.CMT_SOLUTION).write_text("Mw\n4.1\n")
    (run_dir / "cmt_run.log").write_text("log")
    (run_dir / "green").mkdir()
    (run_dir / "green" / "elemse.dat").write_bytes(b"0" * 1000)
    (run_dir / "data.raw").write_bytes(b"0" * 500)
    return run_dir


@pytest.mark.parametrize("dry_run", [True, False])
def test_cleanup_cmt_run(tmp_path: Path, dry_run: bool):
    """Cleanup keeps results, solutions and logs, a dry run deletes nothing."""
    run_dir = make_run_dir(tmp_path / "all_stations")

    freed = cmt_cleanup.cleanup_cmt_run(run_dir, dry_run=dry_run)

    assert freed == 1500
    assert (run_dir / "results" / "solution_summary.csv").is_file()
    assert (run_dir / CMTFileNames.CMT_SOLUTION).is_file()
    assert (run_dir / "cmt_run.log").is_file()
    assert (run_dir / "green").exists() is dry_run
    assert (run_dir / "data.raw").exists() is dry_run


def test_find_cmt_dirs(tmp_path: Path):
    """Run folders and the shared gf_store are found below an event folder."""
    cmt_dir = tmp_path / "2026p000001" / "cmt_1d"
    run_dir = make_run_dir(cmt_dir / "all_stations")
    (cmt_dir / CMTFileNames.GF_STORE).mkdir()

    assert cmt_cleanup.find_cmt_run_dirs(tmp_path) == [run_dir]
    assert cmt_cleanup.find_gf_store_dirs(tmp_path) == [cmt_dir / CMTFileNames.GF_STORE]


def test_cleanup_keeps_pruning_trials(tmp_path: Path):
    """A BayesISOLA 0.4 baseline keeps its pruning trials and audit, each trial is cleaned on its own."""
    baseline_dir = make_run_dir(tmp_path / "cmt_1d" / "baseline")
    trial_dir = make_run_dir(baseline_dir / "candidate_C2")
    (baseline_dir / "pruning_decision.csv").write_text("outcome\nadopt\n")
    (baseline_dir / "metadata").mkdir()
    (baseline_dir / "metadata" / "station_selection.csv").write_text("station\nVRZ\n")

    assert cmt_cleanup.find_cmt_run_dirs(tmp_path) == [baseline_dir, trial_dir]
    for run_dir in cmt_cleanup.find_cmt_run_dirs(tmp_path):
        cmt_cleanup.cleanup_cmt_run(run_dir)

    assert (baseline_dir / "pruning_decision.csv").is_file()
    assert (baseline_dir / "metadata" / "station_selection.csv").is_file()
    assert (trial_dir / "results" / "solution_summary.csv").is_file()
    assert not (trial_dir / "green").exists()
    assert not (baseline_dir / "green").exists()


def test_cleanup_gf_store_name_check(tmp_path: Path):
    """Only a gf_store folder can be deleted as a Green's function store."""
    (tmp_path / "results").mkdir()
    with pytest.raises(ValueError):
        cmt_cleanup.cleanup_gf_store(tmp_path / "results")


def test_format_cmt_result():
    """The summary has the pruning outcome and the removed and added stations."""
    selection_df = pd.DataFrame(
        [
            {
                "run": "baseline",
                "selected": False,
                "variance_reduction": 0.55,
                "dropped_stations": float("nan"),
                "added_stations": float("nan"),
                "prune_outcome": "improved",
                "prune_reason": "",
            },
            {
                "run": "candidate_C1",
                "selected": True,
                "variance_reduction": 0.72,
                "dropped_stations": "NZ.VRZ.10;NZ.HIZ.10",
                "added_stations": "NZ.BKZ.10",
                "prune_outcome": "improved",
                "prune_reason": "VR target reached",
            },
        ]
    )
    solution = pd.Series(
        {"Mw": 4.1, "CD": 221.0, "Latitude": -38.9, "Longitude": 174.8}
    )
    text = slack.format_cmt_result(selection_df, solution)
    assert "selected: candidate_C1 (VR 0.72" in text
    assert "pruning: improved (VR target reached)" in text
    assert "removed: NZ.VRZ.10, NZ.HIZ.10" in text
    assert "added: NZ.BKZ.10" in text


def test_format_cmt_timing():
    """The timing summary lists each pipeline step and the slowest stages."""
    timings_df = pd.DataFrame(
        [
            ("pipeline", "relocation", 100.0),
            ("pipeline", "run_cmt", 300.0),
            ("pipeline", "total", 400.0),
            ("cmt", "baseline", 120.0),
            ("cmt", "pruning", 180.0),
            ("baseline", "greens_functions", 60.0),
            ("baseline", "plots", 90.0),
            ("baseline", "total", 300.0),
        ],
        columns=["run", "stage", "seconds"],
    )
    text = slack.format_cmt_timing(timings_df)
    assert "relocation" in text and "run_cmt" in text
    assert "plots 30%" in text
    # run_cmt is split into baseline and pruning, which are not BayesISOLA stages
    assert "run_cmt 5m00s (baseline 2m00s, pruning 3m00s)" in text
    assert "pruning 60%" not in text


def test_build_timings_df_cmt_split(tmp_path: Path):
    """The baseline / pruning split from cmt_selection.csv is added as run = cmt rows."""
    pd.DataFrame([{"run": "baseline", "baseline_s": 120.0, "prune_s": 180.0}]).to_csv(
        tmp_path / CMTFileNames.CMT_SELECTION, index=False
    )
    timer = StepTimer()
    timer.lap("run_cmt")
    timings_df = cmt_pipeline.build_timings_df(tmp_path, timer)
    cmt_df = timings_df[timings_df["run"] == "cmt"].set_index("stage")
    assert cmt_df["seconds"].to_dict() == {"baseline": 120.0, "pruning": 180.0}
    assert cmt_df["percent"].to_dict() == {"baseline": 40.0, "pruning": 60.0}


def test_launch_passes_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Real-time launches profile the CMT by default."""
    commands = []

    class FakePopen:
        def __init__(self, cmd: list[str], **kwargs):  # noqa: D107  # numpydoc ignore=GL08
            commands.append(cmd)
            self.pid = 1

    monkeypatch.setattr(cmt_launch.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(cmt_launch, "_watch_and_notify", lambda *args: None)
    event_csv = tmp_path / "event.csv"
    event_csv.write_text("evid\n")
    cmt_launch.launch_cmt_background("2024p000001", event_csv, tmp_path / "cmt_1d")
    cmt_launch.launch_cmt_background(
        "2024p000001", event_csv, tmp_path / "cmt_1d", profile=False
    )
    assert "--profile" in commands[0] and "--profile" not in commands[1]
