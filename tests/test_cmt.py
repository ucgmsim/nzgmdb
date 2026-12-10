"""
Tests for the automated CMT pipeline: run folder cleanup, outlier stations and run selection.
"""

from pathlib import Path

import pandas as pd
import pytest

from nzgmdb.management.file_structure import CMTFileNames
from nzgmdb.real_time.cmt import cleanup as cmt_cleanup

cmt_pipeline = pytest.importorskip("nzgmdb.real_time.cmt.pipeline")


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

    assert cmt_cleanup.find_cmt_run_dirs(tmp_path) == [baseline_dir, trial_dir]
    for run_dir in cmt_cleanup.find_cmt_run_dirs(tmp_path):
        cmt_cleanup.cleanup_cmt_run(run_dir)

    assert (baseline_dir / "pruning_decision.csv").is_file()
    assert (trial_dir / "results" / "solution_summary.csv").is_file()
    assert not (trial_dir / "green").exists()
    assert not (baseline_dir / "green").exists()


def test_cleanup_gf_store_name_check(tmp_path: Path):
    """Only a gf_store folder can be deleted as a Green's function store."""
    (tmp_path / "results").mkdir()
    with pytest.raises(ValueError):
        cmt_cleanup.cleanup_gf_store(tmp_path / "results")


def station_vr(outlier_vr: float | None = None, n_stations: int = 10) -> pd.Series:
    """
    Make station VRs around 0.6, with an optional outlier station NZ.BAD.--.

    Parameters
    ----------
    outlier_vr : float, optional
        VR of the outlier station, by default no outlier.
    n_stations : int, optional
        Number of normal stations, by default 10.

    Returns
    -------
    pd.Series
        Station VR indexed by station ID.
    """
    vr = {f"NZ.S{ix:02d}.--": 0.6 + 0.01 * ix for ix in range(n_stations)}
    if outlier_vr is not None:
        vr["NZ.BAD.--"] = outlier_vr
    return pd.Series(vr)


def test_outlier_dropped_when_both_runs_agree():
    """A station that is an outlier in both runs is dropped."""
    dropped, station_vr_df, message = cmt_pipeline.find_outlier_stations(
        station_vr(-3.0), station_vr(-2.5)
    )
    assert dropped == ["NZ.BAD.--"]
    assert station_vr_df["dropped"].sum() == 1
    assert message == ""


def test_outlier_kept_when_one_run_disagrees():
    """A station that is only an outlier in one run is kept."""
    dropped, _, _ = cmt_pipeline.find_outlier_stations(
        station_vr(-3.0), station_vr(0.5)
    )
    assert dropped == []


def test_outlier_kept_with_too_few_stations():
    """No station is dropped if too few would remain."""
    n_stations = cmt_pipeline.MIN_STATIONS_AFTER_DROP - 1
    dropped, station_vr_df, message = cmt_pipeline.find_outlier_stations(
        station_vr(-3.0, n_stations), station_vr(-3.0, n_stations)
    )
    assert dropped == []
    assert not station_vr_df["dropped"].any()
    assert "Not dropping" in message


def test_select_best_run():
    """The successful run with the highest VR is selected, ties go to the first."""
    records = [
        {"run": "all_stations", "status": "ok", "variance_reduction": 0.7},
        {"run": "azimuth", "status": "ok", "variance_reduction": 0.7},
        {"run": "drop_outliers_dev", "status": "failed", "variance_reduction": 0.9},
    ]
    selection_df = cmt_pipeline.select_best_run(records)
    assert selection_df["selected"].tolist() == [True, False, False]


def test_select_best_run_all_failed():
    """Nothing is selected when every run failed."""
    selection_df = cmt_pipeline.select_best_run([{"run": "a", "status": "failed"}])
    assert not selection_df["selected"].any()
