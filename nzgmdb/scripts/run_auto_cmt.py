"""
Run the automated multi-run 1-D CMT pipeline for a single event, and clean up CMT run folders.
"""

import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from auto_cmt.relocate_event import DEFAULT_NLL_BIN, DEFAULT_SFILE
from auto_cmt.run_cmt import DEFAULT_NZ_3DVM_PATH, DEFAULT_THREADS

from nzgmdb.real_time.cmt import pipeline as cmt_pipeline
from nzgmdb.real_time.cmt import pipeline_v04
from nzgmdb.real_time.cmt.cleanup import (
    cleanup_cmt_run,
    cleanup_gf_store,
    find_cmt_run_dirs,
    find_gf_store_dirs,
)
from nzgmdb.real_time.cmt.pipeline import (
    DEFAULT_OUTLIER_VR_FLOOR,
    DEFAULT_OUTLIER_Z,
)
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)

# CMT methods: relocation + BayesISOLA 0.4 jackknife baseline and pruning, or
# the earlier three-run selection
METHOD_V04 = "v04"
METHOD_3RUN = "3run"


@cli.from_docstring(app)
def run_cmt_pipeline(
    event_id: Annotated[str, typer.Argument()],
    output_dir: Annotated[Path, typer.Argument(file_okay=False)],
    event_csv: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    real_time: Annotated[bool, typer.Option(is_flag=True)] = False,
    threads: Annotated[int, typer.Option()] = DEFAULT_THREADS,
    outlier_z: Annotated[float, typer.Option()] = DEFAULT_OUTLIER_Z,
    outlier_vr_floor: Annotated[float, typer.Option()] = DEFAULT_OUTLIER_VR_FLOOR,
    nz_3dvm_path: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_NZ_3DVM_PATH,
    share_work: Annotated[bool, typer.Option()] = True,
    skip_cleanup: Annotated[bool, typer.Option(is_flag=True)] = False,
    profile: Annotated[bool, typer.Option(is_flag=True)] = False,
    slack_thread_ts: Annotated[str | None, typer.Option()] = None,
    slack_summary: Annotated[str, typer.Option()] = "",
    update_seismic_now: Annotated[bool, typer.Option(is_flag=True)] = False,
    method: Annotated[str, typer.Option()] = METHOD_V04,
    event_dir: Annotated[Path | None, typer.Option(file_okay=False)] = None,
    relocate: Annotated[bool, typer.Option()] = True,
    model_sfile: Annotated[Path, typer.Option(dir_okay=False)] = DEFAULT_SFILE,
    nll_bin: Annotated[Path, typer.Option(file_okay=False)] = DEFAULT_NLL_BIN,
) -> pd.DataFrame:
    """
    Run the CMT pipeline for one event.

    The default "v04" method relocates the event with NonLinLoc from the
    NZGMDB PhaseNet picks, then runs a BayesISOLA 0.4 collective jackknife
    baseline and automatic pruning (real_time.cmt.pipeline_v04). The "3run"
    method runs all-stations, then azimuth-control, then a deviatoric inversion
    without the stations that are VR outliers in both, one after another with
    all threads each (as auto_cmt.run_event). Each run's figures and report are
    drawn in the background while the next run starts. The run with the
    highest variance reduction is selected as soon as all solutions exist.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    output_dir : Path
        Event CMT output folder (e.g. event_dir/cmt_1d).
    event_csv : Path, optional
        Event CSV (evid, datetime, lat, lon, depth, mag), e.g. the NZGMDB
        earthquake source table. If None, built from the GeoNet quake API.
    real_time : bool, optional
        Query GeoNet's near-real-time FDSN client, for just-happened events.
    threads : int, optional
        Axitra/inversion processes for each run.
    outlier_z : float, optional
        Robust z-score magnitude a station must fall below to be an outlier.
    outlier_vr_floor : float, optional
        Station VR a station must fall below to be an outlier.
    nz_3dvm_path : Path, optional
        3-D NZ velocity model CSV.
    share_work : bool, optional
        Reuse the all_stations waveforms in later runs and share one Green's
        function store (gf_store/) between runs. Does not change any result.
    skip_cleanup : bool, optional
        Keep all run files and the Green's function store, for debugging.
    profile : bool, optional
        Write a cProfile dump for each run to <run>/results/profile.prof.
    slack_thread_ts : str, optional
        Slack thread of the event to reply into when each run starts and
        has its solution. If None, no Slack messages are sent.
    slack_summary : str, optional
        Event summary shown in the Slack thread's parent message.
    update_seismic_now : bool, optional
        Ask SeismicNow to apply the new CMT solution once the pipeline has
        finished (cmt_selection.csv and figures written), by default False.
    method : str, optional
        "v04" (relocation + BayesISOLA 0.4) or "3run", by default "v04".
    event_dir : Path, optional
        NZGMDB event directory with the phase arrival table, StationXML and
        miniSEED for the relocation, by default output_dir.parent ("v04" only).
    relocate : bool, optional
        Relocate with NonLinLoc before the CMT ("v04" only).
    model_sfile : Path, optional
        3-D velocity model SFile for the relocation ("v04" only).
    nll_bin : Path, optional
        Folder with the NonLinLoc binaries ("v04" only).

    Returns
    -------
    pd.DataFrame
        Selection table, also written to cmt_selection.csv. Step and stage
        timings are written to timings.csv.
    """
    if method == METHOD_V04:
        return pipeline_v04.run_pipeline_v04(
            event_id,
            output_dir,
            event_dir=event_dir,
            event_csv=event_csv,
            real_time=real_time,
            threads=threads,
            nz_3dvm_path=nz_3dvm_path,
            relocate=relocate,
            model_sfile=model_sfile,
            nll_bin=nll_bin,
            skip_cleanup=skip_cleanup,
            slack_thread_ts=slack_thread_ts,
            slack_summary=slack_summary,
            update_seismic_now=update_seismic_now,
        )
    if method != METHOD_3RUN:
        raise ValueError(
            f"Unknown CMT method {method!r}, use {METHOD_V04} or {METHOD_3RUN}"
        )
    return cmt_pipeline.run_pipeline(
        event_id,
        output_dir,
        event_csv=event_csv,
        real_time=real_time,
        threads=threads,
        outlier_z=outlier_z,
        outlier_vr_floor=outlier_vr_floor,
        nz_3dvm_path=nz_3dvm_path,
        share_work=share_work,
        skip_cleanup=skip_cleanup,
        profile=profile,
        slack_thread_ts=slack_thread_ts,
        slack_summary=slack_summary,
        update_seismic_now=update_seismic_now,
    )


@cli.from_docstring(app)
def cleanup_cmt(
    path: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    dry_run: Annotated[bool, typer.Option(is_flag=True)] = False,
) -> None:
    """
    Clean up every CMT run folder and Green's function store at or below a path.

    Parameters
    ----------
    path : Path
        A run folder, an event's CMT folder or a folder of events.
    dry_run : bool, optional
        Only print what would be deleted.
    """
    run_dirs = find_cmt_run_dirs(path)
    gf_store_dirs = find_gf_store_dirs(path)
    total = 0
    for run_dir in run_dirs:
        freed = cleanup_cmt_run(run_dir, dry_run=dry_run)
        total += freed
        print(f"{run_dir}: {freed / 1e9:.2f} GB")
    for gf_store_dir in gf_store_dirs:
        freed = cleanup_gf_store(gf_store_dir, dry_run=dry_run)
        total += freed
        print(f"{gf_store_dir}: {freed / 1e9:.2f} GB")
    action = "would free" if dry_run else "freed"
    print(
        f"{len(run_dirs)} run folder(s), {len(gf_store_dirs)} Green's function "
        f"store(s), {action} {total / 1e9:.2f} GB"
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app()
