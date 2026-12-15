"""
Automated CMT pipeline for one event: NonLinLoc relocation from NZGMDB's
PhaseNet picks, then a BayesISOLA collective jackknife baseline and automatic pruning.
"""

import logging
import shutil
import time
from pathlib import Path

import matplotlib
import pandas as pd
from auto_cmt.relocate_event import RELOCATED_EVENT_FILENAME, relocate_from_nzgmdb
from auto_cmt.run_cmt import (
    DEFAULT_NZ_3DVM_PATH,
    DEFAULT_THREADS,
    build_nz_velocity_grid,
    load_event_row,
)
from auto_cmt.run_event import BASELINE_DIRNAME, run_event
from auto_cmt.timing import TIMINGS_FILENAME as STAGE_TIMINGS_FILENAME

from nzgmdb.data_retrieval import geonet
from nzgmdb.management import file_structure
from nzgmdb.management.timing import (
    StepTimer,
    format_duration,
    profile_to,
    safe_write_timings,
)
from nzgmdb.real_time import seismic_now, slack
from nzgmdb.real_time.cmt.cleanup import (
    cleanup_cmt_run,
    cleanup_gf_store,
    find_cmt_run_dirs,
)
from nzgmdb.real_time.cmt.launch import CMT_FAILED_STEP_MARKER
from nzgmdb.real_time.shakemap.pipeline import run_shakemap_step

logger = logging.getLogger(__name__)

RELOCATION_DIRNAME = "relocation"
# Environment variables with the relocation SFile and the NonLinLoc bin folder
RELOCATION_SFILE_ENV = "RELOCATION_SFILE"
NLL_BIN_ENV = "NLL_BIN"


def build_event_csv(event_id: str, output_ffp: Path) -> Path:
    """
    Build a one-row event CSV from the GeoNet quake API.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    output_ffp : Path
        Path to write the event CSV to.

    Returns
    -------
    Path
        Path to the written event CSV.
    """
    event_info = geonet.fetch_quake(event_id)
    pd.DataFrame(
        [
            {
                "evid": event_id,
                "datetime": event_info["origin_time"].strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                "lat": event_info["lat"],
                "lon": event_info["lon"],
                "depth": event_info["depth"],
                "mag": event_info["mag"],
            }
        ]
    ).to_csv(output_ffp, index=False)
    return output_ffp


def relocation_inputs(event_dir: Path, event_row: pd.Series) -> tuple[Path, Path, Path]:
    """
    Get NZGMDB's phase arrival table, StationXML and miniSEED folders of an event

    Parameters
    ----------
    event_dir : Path
        NZGMDB event directory
    event_row : pd.Series
        Event row with evid and datetime

    Returns
    -------
    phase_table_ffp : Path
        Phase arrival table CSV in the event's flatfiles
    stationxml_dir : Path
        StationXML folder of the event
    mseed_dir : Path
        MiniSEED folder of the event
    """
    flatfile_dir = file_structure.get_flatfile_dir(event_dir)
    year = pd.Timestamp(str(event_row["datetime"])).year
    return (
        flatfile_dir / file_structure.PreFlatfileNames.PHASE_ARRIVAL_TABLE,
        file_structure.get_stationxml_dir(event_dir),
        file_structure.get_mseed_dir(event_dir, year, str(event_row["evid"])),
    )


def cleanup_event_runs(output_dir: Path) -> None:
    """
    Clean up the baseline and pruning trial folders and delete the Green's function store

    Parameters
    ----------
    output_dir : Path
        Event CMT folder
    """
    for run_dir in find_cmt_run_dirs(output_dir / BASELINE_DIRNAME):
        try:
            freed = cleanup_cmt_run(run_dir)
            logger.info("Cleaned up %s, freed %.2f GB", run_dir, freed / 1e9)
        except (OSError, ValueError) as exc:
            logger.warning("Could not clean up %s: %s", run_dir, exc)
    gf_store_dir = output_dir / file_structure.CMTFileNames.GF_STORE
    if gf_store_dir.is_dir():
        try:
            freed = cleanup_gf_store(gf_store_dir)
            logger.info("Deleted %s (%.2f GB)", gf_store_dir, freed / 1e9)
        except OSError as exc:
            logger.warning("Could not delete %s: %s", gf_store_dir, exc)
    # Travel time grids of the relocation are large and only needed while locating
    grids_dir = output_dir / RELOCATION_DIRNAME / "grids"
    if grids_dir.is_dir():
        shutil.rmtree(grids_dir, ignore_errors=True)


def build_timings_df(output_dir: Path, timer: StepTimer) -> pd.DataFrame:
    """
    Combine the pipeline step timings with the CMT's baseline / pruning split and
    the baseline's BayesISOLA stage timings

    Parameters
    ----------
    output_dir : Path
        Event CMT folder
    timer : StepTimer
        Pipeline step timer

    Returns
    -------
    pd.DataFrame
        Timings with columns run ("pipeline", "cmt" or "baseline"), stage, seconds,
        percent and, for the baseline stages, calls and inclusive_s
    """
    pipeline_df = timer.to_dataframe().rename(columns={"step": "stage"})
    pipeline_df.insert(0, "run", "pipeline")
    timing_dfs = [pipeline_df]
    # run_cmt split into the baseline run and the pruning trials
    selection_ffp = output_dir / file_structure.CMTFileNames.CMT_SELECTION
    if selection_ffp.is_file():
        selection = pd.read_csv(selection_ffp).iloc[0]
        split = {"baseline": selection["baseline_s"], "pruning": selection["prune_s"]}
        cmt_df = pd.DataFrame({"stage": list(split), "seconds": list(split.values())})
        cmt_df["percent"] = (100 * cmt_df["seconds"] / cmt_df["seconds"].sum()).round(1)
        cmt_df.insert(0, "run", "cmt")
        timing_dfs.append(cmt_df)
    stage_ffp = output_dir / BASELINE_DIRNAME / "results" / STAGE_TIMINGS_FILENAME
    if stage_ffp.is_file():
        stage_df = pd.read_csv(stage_ffp).rename(columns={"exclusive_s": "seconds"})
        stage_df.insert(0, "run", BASELINE_DIRNAME)
        timing_dfs.append(stage_df)
    return pd.concat(timing_dfs, ignore_index=True)


def run_pipeline(
    event_id: str,
    output_dir: Path,
    event_dir: Path | None = None,
    event_csv: Path | None = None,
    real_time: bool = False,
    threads: int = DEFAULT_THREADS,
    nz_3dvm_path: Path = DEFAULT_NZ_3DVM_PATH,
    relocate: bool = True,
    model_sfile: Path | None = None,
    nll_bin: Path | None = None,
    skip_cleanup: bool = False,
    slack_thread_ts: str | None = None,
    slack_summary: str = "",
    update_seismic_now: bool = False,
    profile: bool = False,
) -> pd.DataFrame:
    """
    Relocate one event from its NZGMDB picks and run the BayesISOLA CMT

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID
    output_dir : Path
        Event CMT output folder (e.g. event_dir/cmt_1d)
    event_dir : Path, optional
        NZGMDB event directory holding the phase arrival table, StationXML
        and miniSEED, by default output_dir.parent
    event_csv : Path, optional
        Event CSV (evid, datetime, lat, lon, depth, mag). If None, built from
        the GeoNet quake API
    real_time : bool, optional
        Query GeoNet's near-real-time FDSN client, for just-happened events
    threads : int, optional
        Axitra/inversion processes
    nz_3dvm_path : Path, optional
        3-D NZ velocity model CSV for the 1-D Axitra models
    relocate : bool, optional
        Relocate with NonLinLoc before the CMT, by default True
    model_sfile : Path, optional
        3-D velocity model SFile for the relocation, needed when relocate is True
    nll_bin : Path, optional
        Folder with the NonLinLoc Grid2Time and NLLoc binaries, by default
        found on PATH
    skip_cleanup : bool, optional
        Keep all run files, the Green's function store and travel time grids
    slack_thread_ts : str, optional
        Slack thread of the event to reply into. If None, no Slack messages
    slack_summary : str, optional
        Event summary shown in the Slack thread's parent message
    update_seismic_now : bool, optional
        Ask SeismicNow to apply the new CMT solution once finished
    profile : bool, optional
        Write a cProfile dump of the relocation and CMT (main process only) to
        output_dir/cmt_profile.prof, by default False

    Returns
    -------
    pd.DataFrame
        Selection table (baseline and pruning trials), also cmt_selection.csv
    """
    matplotlib.use("Agg")
    event_dir = event_dir or output_dir.parent
    timer = StepTimer()
    thread = slack.EventThread(slack_thread_ts, slack_summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_ffp = output_dir / file_structure.CMTFileNames.PROFILE if profile else None
    try:
        event_csv_ffp = output_dir / file_structure.CMTFileNames.EVENT_CSV
        if event_csv is None:
            build_event_csv(event_id, event_csv_ffp)
        elif event_csv.resolve() != event_csv_ffp.resolve():
            shutil.copy(event_csv, event_csv_ffp)
        event_row = load_event_row(event_id, event_csv_ffp)
        timer.lap("event_csv")

        with profile_to(profile_ffp):
            relocated_event_csv = None
            if relocate:
                if model_sfile is None:
                    raise ValueError(
                        f"No relocation SFile: set {RELOCATION_SFILE_ENV} or pass --model-sfile"
                    )
                start = time.perf_counter()
                relocated_df = relocate_from_nzgmdb(
                    event_row,
                    *relocation_inputs(event_dir, event_row),
                    output_dir / RELOCATION_DIRNAME,
                    model_sfile=model_sfile,
                    nll_bin=nll_bin,
                )
                relocated_event_csv = (
                    output_dir / RELOCATION_DIRNAME / RELOCATED_EVENT_FILENAME
                )
                thread.reply(
                    slack.format_relocation(
                        relocated_df.iloc[0], time.perf_counter() - start
                    )
                )
                timer.lap("relocation")

            logger.info("Building the velocity model grid")
            velocity_model = build_nz_velocity_grid(nz_3dvm_path)
            timer.lap("velocity_grid")

            thread.reply(
                f"{slack.CMT_EMOJI} CMT started: jackknife baseline, "
                f"then automatic pruning, {threads} threads"
            )
            selection_df = run_event(
                event_row,
                output_dir,
                velocity_model,
                real_time=real_time,
                threads=threads,
                relocated_event_csv=relocated_event_csv,
            )
            timer.lap("run_cmt")
    except Exception:
        # Read by real_time.cmt.launch for the Slack failure message
        last_step = timer.rows[-1]["step"] if timer.rows else "start"
        print(f"{CMT_FAILED_STEP_MARKER}{last_step}", flush=True)
        raise
    finally:
        if not skip_cleanup:
            cleanup_event_runs(output_dir)
            timer.lap("cleanup")
        timings_ffp = output_dir / file_structure.CMTFileNames.TIMINGS
        safe_write_timings(build_timings_df(output_dir, timer), timings_ffp)
        logger.info(
            "Timings written to %s (total %s)",
            timings_ffp,
            format_duration(timer.to_dataframe()["seconds"].iloc[-1]),
        )

    if update_seismic_now:
        seismic_now.update_event_cmt(event_id, thread)
        # NZ ShakeMap version with the CMT magnitude and centroid
        run_shakemap_step(
            event_dir,
            "cmt",
            thread,
            cmt_solution_ffp=output_dir / file_structure.CMTFileNames.CMT_SOLUTION,
        )

    return selection_df
