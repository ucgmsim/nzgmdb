"""
Run the automated relocation + BayesISOLA CMT pipeline for a single event, and clean up CMT run folders.
"""

import logging
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from auto_cmt.run_cmt import DEFAULT_NZ_3DVM_PATH, DEFAULT_THREADS

from nzgmdb.management import config as cfg
from nzgmdb.real_time.cmt import pipeline as cmt_pipeline
from nzgmdb.real_time.cmt.cleanup import (
    cleanup_cmt_run,
    cleanup_gf_store,
    find_cmt_run_dirs,
    find_gf_store_dirs,
)
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)


@cli.from_docstring(app)
def run_cmt_pipeline(
    event_id: Annotated[str, typer.Argument()],
    output_dir: Annotated[Path, typer.Argument(file_okay=False)],
    event_csv: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    real_time: Annotated[bool, typer.Option(is_flag=True)] = False,
    threads: Annotated[int, typer.Option()] = DEFAULT_THREADS,
    nz_3dvm_path: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = DEFAULT_NZ_3DVM_PATH,
    skip_cleanup: Annotated[bool, typer.Option(is_flag=True)] = False,
    slack_thread_ts: Annotated[str | None, typer.Option()] = None,
    slack_summary: Annotated[str, typer.Option()] = "",
    update_seismic_now: Annotated[bool, typer.Option(is_flag=True)] = False,
    event_dir: Annotated[Path | None, typer.Option(file_okay=False)] = None,
    relocate: Annotated[bool, typer.Option()] = True,
    machine: Annotated[cfg.MachineName, typer.Option()] = cfg.MachineName.LOCAL,
    model_sfile: Annotated[Path | None, typer.Option(dir_okay=False)] = None,
    nll_bin: Annotated[Path | None, typer.Option(file_okay=False)] = None,
) -> pd.DataFrame:
    """
    Run the CMT pipeline for one event.

    Relocates the event with NonLinLoc from the NZGMDB PhaseNet picks, then
    runs a BayesISOLA collective jackknife baseline and automatic pruning
    (real_time.cmt.pipeline).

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
    nz_3dvm_path : Path, optional
        3-D NZ velocity model CSV.
    skip_cleanup : bool, optional
        Keep all run files and the Green's function store, for debugging.
    slack_thread_ts : str, optional
        Slack thread of the event to reply into after the relocation and
        the solution. If None, no Slack messages are sent.
    slack_summary : str, optional
        Event summary shown in the Slack thread's parent message.
    update_seismic_now : bool, optional
        Ask SeismicNow to apply the new CMT solution once the pipeline has
        finished (cmt_selection.csv and figures written), by default False.
    event_dir : Path, optional
        NZGMDB event directory with the phase arrival table, StationXML and
        miniSEED for the relocation, by default output_dir.parent.
    relocate : bool, optional
        Relocate with NonLinLoc before the CMT.
    machine : cfg.MachineName, optional
        Machine whose machine_config.yaml relocation_sfile and nll_bin are used.
    model_sfile : Path, optional
        3-D velocity model SFile for the relocation, by default the machine's
        relocation_sfile.
    nll_bin : Path, optional
        Folder with the NonLinLoc binaries, by default the machine's nll_bin,
        else found on PATH.

    Returns
    -------
    pd.DataFrame
        Selection table, also written to cmt_selection.csv. Step and stage
        timings are written to timings.csv.
    """
    config = cfg.Config()
    return cmt_pipeline.run_pipeline(
        event_id,
        output_dir,
        event_dir=event_dir,
        event_csv=event_csv,
        real_time=real_time,
        threads=threads,
        nz_3dvm_path=nz_3dvm_path,
        relocate=relocate,
        model_sfile=model_sfile or config.get_machine_path(machine, "relocation_sfile"),
        nll_bin=nll_bin or config.get_machine_path(machine, "nll_bin"),
        skip_cleanup=skip_cleanup,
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
