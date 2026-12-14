"""
Script to run the NZGMDB pipeline for a specific event in near-real-time mode.
"""

import datetime
import io
import shutil
import time
from pathlib import Path
from typing import Annotated

import pandas as pd
import requests
import typer

from nzgmdb.data_processing import process_observed
from nzgmdb.management import config as cfg
from nzgmdb.management import custom_errors, file_structure, slack
from nzgmdb.management.background import launch_cmt_background
from nzgmdb.management.seismic_now import SEISMIC_NOW_URL, format_response_error
from nzgmdb.management.timing import StepTimer, profile_to, safe_write_timings
from nzgmdb.scripts import run_gmc, run_nzgmdb
from nzgmdb.scripts.generate_shakemap import run_shakemap_step
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)

# Written into the event directory by run_event
NZGMDB_TIMINGS_FILENAME = "nzgmdb_timings.csv"
NZGMDB_PROFILE_FILENAME = "nzgmdb_profile.prof"

# Events at 'best' quality below this magnitude are not kept on SeismicNow
SEISMIC_NOW_MIN_MAG = 3.5


def download_earthquake_data(
    start_date: datetime, end_date: datetime, mag_filter: float
) -> pd.DataFrame:
    """
    Download the earthquake data from the GeoNet API

    Parameters
    ----------
    start_date : datetime
        Start date to download the data
    end_date : datetime
        End date to download the data
    mag_filter : float
        Minimum magnitude to filter the data

    Returns
    -------
    pd.DataFrame
        Dataframe containing the earthquake data
    """
    # Format the dates in the required format
    start_date_str = start_date.strftime("%Y-%m-%dT%H:%M:%S")
    end_date_str = end_date.strftime("%Y-%m-%dT%H:%M:%S")

    # Define bbox for New Zealand
    config = cfg.Config()
    bbox = ",".join([str(coord) for coord in config.get_value("bbox")])

    # Send API request for the last hour
    geonet_url = config.get_value("geonet_url")
    endpoint = f"{geonet_url}/csv?bbox={bbox}&startdate={start_date_str}&enddate={end_date_str}"
    response = requests.get(endpoint)

    # Check if the response is valid
    if response.status_code != 200:
        raise ValueError("Could not get the earthquake data")

    # Read the response into a dataframe
    df = pd.read_csv(io.StringIO(response.text))

    # Filter by magnitude
    df = df[df["magnitude"] >= mag_filter]

    return df


def fetch_geonet_update(event_id: str) -> dict:
    """
    Fetch the earthquake data from the GeoNet API for the latest update
    on location and magnitude with quality.

    Parameters
    ----------
    event_id : str
        The event ID to check.

    Returns
    -------
    dict
        mag, lat, lon, depth, quality, locality and origin_time (UTC datetime)
        of the event, matching the format_event_summary arguments.
    """
    url = f"https://api.geonet.org.nz/quake/{event_id}"
    headers = {"Accept": "application/vnd.geo+json;version=2"}

    r = requests.get(url, headers=headers)
    feature = r.json()["features"][0]
    properties = feature["properties"]

    return {
        "mag": properties["magnitude"],
        "lat": feature["geometry"]["coordinates"][1],
        "lon": feature["geometry"]["coordinates"][0],
        "depth": properties["depth"],
        "quality": properties["quality"],
        "locality": properties.get("locality"),
        "origin_time": pd.to_datetime(properties["time"], utc=True).to_pydatetime(),
    }


def update_eq_source_table(
    event_dir: Path,
) -> dict:
    """
    Update the earthquake source table with the latest data, such as
    magnitude, latitude, longitude, and depth.

    Parameters
    ----------
    event_dir : Path
        The event directory

    Returns
    -------
    dict
        The latest GeoNet values from fetch_geonet_update
    """
    flatfile_dir = file_structure.get_flatfile_dir(event_dir)
    eq_source_ffp = (
        flatfile_dir / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_GEONET
    )
    eq_source_df = pd.read_csv(eq_source_ffp)

    evid = eq_source_df["evid"].values[0]

    # Get the latest data
    event_info = fetch_geonet_update(evid)

    # Update the data
    for column in ["mag", "lat", "lon", "depth"]:
        eq_source_df[column] = event_info[column]

    # Save the updated data
    eq_source_df.to_csv(eq_source_ffp, index=False)

    return event_info


def is_below_threshold(event_info: dict) -> bool:
    """
    Check if an event is below the SeismicNow magnitude threshold at 'best' quality.

    Parameters
    ----------
    event_info : dict
        The latest GeoNet values from fetch_geonet_update

    Returns
    -------
    bool
        True if the event should not be on SeismicNow
    """
    return event_info["quality"] == "best" and event_info["mag"] < SEISMIC_NOW_MIN_MAG


@cli.from_docstring(app)
def run_event(
    event_id: Annotated[str, typer.Argument()],
    event_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    gm_classifier_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    conda_sh: Annotated[Path, typer.Argument(exists=True, file_okay=True)],
    gmc_activate: Annotated[str, typer.Argument()],
    gmc_predict_activate: Annotated[str, typer.Argument()],
    ko_matrix_path: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    nzcvm_data_ffp: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    add_seismic_now: Annotated[bool, typer.Option(is_flag=True)] = False,
    machine: Annotated[
        cfg.MachineName,
        typer.Option(
            case_sensitive=False,
        ),
    ] = cfg.MachineName.LOCAL,
    profile: Annotated[bool, typer.Option()] = True,
):
    """
    Run the NZGMDB pipeline for a specific event in near-real-time mode.

    Parameters
    ----------
    event_id : str
        The event ID.
    event_dir : Path
        The directory for the event to output to.
    gm_classifier_dir : Path
        Directory for gm_classifier.
    conda_sh : Path
        Path to the conda.sh script for environment activation.
    gmc_activate : str
        Command to activate gmc environment.
    gmc_predict_activate : str
        Command to activate gmc_predict environment.
    ko_matrix_path : Path
        Path to the KO matrix directory.
    nzcvm_data_ffp : Path
        File path to the nzcvm data directory.
    add_seismic_now : bool, optional
        Whether to add the event to SeismicNow (default is False).
    machine : cfg.MachineName, optional
        The machine name to use for the number of processes (default is cfg.MachineName.LOCAL).
    profile : bool, optional
        Write a cProfile dump of the main process to nzgmdb_profile.prof in
        the event directory (default is True). Step timings are always
        written to nzgmdb_timings.csv.

    Returns
    -------
    bool
        True if the event was processed, False if the event was skipped.
    """
    timer = StepTimer()
    thread = slack.EventThread()
    profile_ffp = event_dir / NZGMDB_PROFILE_FILENAME if profile else None
    try:
        with profile_to(profile_ffp):
            return _run_event(
                event_id,
                event_dir,
                gm_classifier_dir,
                conda_sh,
                gmc_activate,
                gmc_predict_activate,
                ko_matrix_path,
                nzcvm_data_ffp,
                add_seismic_now,
                machine,
                timer,
                thread,
            )
    except Exception as exc:
        # Report the crash in the event's thread (if started), then let it propagate
        last_step = timer.rows[-1]["step"] if timer.rows else "start"
        thread.reply(
            f"❌ Processing crashed after step `{last_step}`: "
            f"`{slack.format_error(exc)}`. SW team investigate"
        )
        thread.set_status(slack.STATUS_FAILED)
        raise
    finally:
        # Time since the last finished step (early return, error or final checks)
        timer.lap("other")
        # Skipped events may have had their event directory removed
        safe_write_timings(timer.to_dataframe(), event_dir / NZGMDB_TIMINGS_FILENAME)


def _run_event(
    event_id: str,
    event_dir: Path,
    gm_classifier_dir: Path,
    conda_sh: Path,
    gmc_activate: str,
    gmc_predict_activate: str,
    ko_matrix_path: Path,
    nzcvm_data_ffp: Path,
    add_seismic_now: bool,
    machine: cfg.MachineName,
    timer: StepTimer,
    thread: slack.EventThread,
) -> bool:
    """
    Run the NZGMDB pipeline steps for run_event, recording each step's time.

    Parameters
    ----------
    event_id : str
        The event ID.
    event_dir : Path
        The directory for the event to output to.
    gm_classifier_dir : Path
        Directory for gm_classifier.
    conda_sh : Path
        Path to the conda.sh script for environment activation.
    gmc_activate : str
        Command to activate gmc environment.
    gmc_predict_activate : str
        Command to activate gmc_predict environment.
    ko_matrix_path : Path
        Path to the KO matrix directory.
    nzcvm_data_ffp : Path
        File path to the nzcvm data directory.
    add_seismic_now : bool
        Whether to add the event to SeismicNow.
    machine : cfg.MachineName
        The machine name to use for the number of processes.
    timer : StepTimer
        Timer each finished step is recorded in.
    thread : slack.EventThread
        Slack thread for the event, started here when add_seismic_now is set.

    Returns
    -------
    bool
        True if the event was processed, False if the event was skipped.
    """
    try:
        config = cfg.Config()
        # Execute custom pipeline
        run_nzgmdb.generate_site_table_basin(event_dir, nzcvm_data_ffp)
        timer.lap("site_table")
        # Get geonet data
        run_nzgmdb.fetch_geonet_data(
            event_dir,
            None,
            None,
            config.get_n_procs(machine, cfg.WorkflowStep.GEONET),
            only_event_ids=[event_id],
            real_time=True,
            mp_sites=True,
        )
        timer.lap("geonet_data")
        flatfile_dir = file_structure.get_flatfile_dir(event_dir)

        # Extract waveforms
        run_nzgmdb.extract_waveforms(
            event_dir,
            flatfile_dir
            / file_structure.PreFlatfileNames.STATION_EXTRACTION_TABLE_GEONET,
            config.get_n_procs(machine, cfg.WorkflowStep.EXTRACTION),
            real_time=True,
        )
        timer.lap("extract_waveforms")

        if add_seismic_now:
            # Update with latest info
            event_info = update_eq_source_table(event_dir)

            # Check if quality is best and magnitude is above threshold
            if is_below_threshold(event_info):
                print(
                    f"Event {event_id} has quality 'best' but magnitude {event_info['mag']:.1f} is below threshold, skipping"
                )
                return False

            # Start the event's slack thread to indicate the event is being processed
            thread.start(
                slack.STATUS_PROCESSING,
                slack.format_event_summary(event_id, **event_info),
            )
            timer.lap("seismic_now_start")

        # Tectonic types
        eq_source_ffp = (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_GEONET
        )
        eq_tect_domain_ffp = (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_TECTONIC
        )
        run_nzgmdb.merge_tect_domain(
            eq_source_ffp,
            eq_tect_domain_ffp,
            config.get_n_procs(machine, cfg.WorkflowStep.TEC_DOMAIN),
        )
        timer.lap("tect_domain")
        # Process the records
        process_observed.process_mseeds_to_txt(
            event_dir,
            None,
            None,
            None,
            config.get_n_procs(machine, cfg.WorkflowStep.PROCESS),
        )
        timer.lap("process_mseeds_basic")
        # Run IM_calculation
        im_dir = file_structure.get_im_dir(event_dir)
        im_dir.mkdir(parents=True, exist_ok=True)
        run_nzgmdb.run_im_calculation(
            event_dir,
            ko_matrix_path,
            n_procs=config.get_n_procs(machine, cfg.WorkflowStep.IM),
        )
        timer.lap("im_calculation_basic")
        # Merge results
        run_nzgmdb.merge_im_results(im_dir, flatfile_dir, None, None)
        timer.lap("merge_im_basic")
        # Calculate distances
        run_nzgmdb.distances.calc_distances(
            event_dir, config.get_n_procs(machine, cfg.WorkflowStep.DISTANCES)
        )
        timer.lap("distances_basic")
        # Calculate Aftershocks (Not valid, however is fast and needed for pipeline in marge flatfiles)
        run_nzgmdb.calculate_aftershocks(
            event_dir,
        )
        timer.lap("aftershocks_basic")

        # Merge the flatfiles
        run_nzgmdb.merge_flat_files(event_dir)
        timer.lap("merge_flatfiles_basic")

    except custom_errors.NoStationsError:
        print(f"Event {event_id} has no stations, skipping")
        # Remove the event directory
        shutil.rmtree(event_dir)
        return False

    if add_seismic_now:
        # Get updated values
        event_info = update_eq_source_table(event_dir)
        summary = slack.format_event_summary(event_id, **event_info)
        # Check if quality is best and magnitude is above threshold
        if is_below_threshold(event_info):
            print(
                f"Event {event_id} has quality 'best' but magnitude {event_info['mag']:.2f} is below threshold, skipping"
            )
            thread.reply(
                f"🗑️ Not added to SeismicNow: below the magnitude threshold "
                f"(M{event_info['mag']:.2f} < {SEISMIC_NOW_MIN_MAG} at 'best' quality)"
            )
            thread.set_status(slack.STATUS_REMOVED, summary)
            return False

        # Add the event to SeismicNow, with its slack thread for later replies
        url = f"{SEISMIC_NOW_URL}earthquakes/add"
        params = {"earthquake_id": event_id}
        if thread.ts is not None:
            params["slack_thread_ts"] = thread.ts

        # Send a POST request to the endpoint
        response = requests.post(url, params=params)

        if response.status_code == 200:
            print("Event added successfully")
            thread.reply(
                f"Added to SeismicNow (basic processing): {slack.format_event_line(event_info['mag'], event_info['lat'], event_info['lon'], event_info['depth'], event_info['quality'])}"
            )
            thread.set_status(slack.STATUS_BASIC, summary)
            # First NZ ShakeMap version from the basic processing (SeismicNow reads it from the event folder)
            run_shakemap_step(event_dir, "basic", thread)
            timer.lap("shakemap_basic")

        else:
            print(f"Failed to add event. Status code: {response.status_code}")
            print(f"Response: {response.text}")
            thread.reply(
                f"❌ Failed to add to SeismicNow ({format_response_error(response)}), SW team investigate"
            )
            thread.set_status(slack.STATUS_FAILED, summary)
            return False
        timer.lap("seismic_now_add")

    # Continue the rest of the pipeline
    run_phasenet_script_ffp = (
        Path(__file__).parent.parent / "phase_arrival/run_phasenet.py"
    )
    phase_n_procs = config.get_n_procs(machine, cfg.WorkflowStep.PHASE_TABLE)
    run_nzgmdb.make_phase_arrival_table(
        event_dir,
        run_phasenet_script_ffp,
        conda_sh,
        gmc_activate,
        phase_n_procs,
    )
    timer.lap("phase_arrival")

    phase_table_path = (
        flatfile_dir / file_structure.PreFlatfileNames.PHASE_ARRIVAL_TABLE
    )
    snr_fas_output_dir = file_structure.get_snr_fas_dir(event_dir)
    run_nzgmdb.calculate_snr(
        event_dir,
        ko_matrix_path,
        phase_table_path,
        flatfile_dir,
        snr_fas_output_dir,
        config.get_n_procs(machine, cfg.WorkflowStep.SNR),
    )
    timer.lap("snr")

    waveform_dir = file_structure.get_waveform_dir(event_dir)
    run_nzgmdb.calc_fmax(
        event_dir,
        flatfile_dir,
        waveform_dir,
        snr_fas_output_dir,
        n_procs=config.get_n_procs(machine, cfg.WorkflowStep.FMAX),
    )
    timer.lap("fmax")

    run_gmc.run_gmc_processing(
        event_dir,
        gm_classifier_dir,
        ko_matrix_path,
        conda_sh,
        gmc_activate,
        gmc_predict_activate,
        config.get_n_procs(machine, cfg.WorkflowStep.GMC),
        allow_empty=True,
    )
    timer.lap("gmc")

    run_nzgmdb.process_records(
        event_dir, n_procs=config.get_n_procs(machine, cfg.WorkflowStep.PROCESS)
    )
    timer.lap("process_records")

    run_nzgmdb.run_im_calculation(
        event_dir,
        ko_matrix_path,
        n_procs=config.get_n_procs(machine, cfg.WorkflowStep.IM),
    )
    timer.lap("im_calculation")
    run_nzgmdb.merge_im_results(
        im_dir,
        flatfile_dir,
        flatfile_dir / file_structure.FlatfileNames.GMC_PREDICTIONS,
        flatfile_dir / file_structure.FlatfileNames.FMAX,
    )
    timer.lap("merge_im")

    # Calculate distances
    run_nzgmdb.distances.calc_distances(
        event_dir, config.get_n_procs(machine, cfg.WorkflowStep.DISTANCES)
    )
    timer.lap("distances")
    # Calculate Aftershocks (Not valid, however is fast and needed for pipeline in marge flatfiles)
    run_nzgmdb.calculate_aftershocks(
        event_dir,
    )
    timer.lap("aftershocks")

    run_nzgmdb.merge_flat_files(event_dir)
    timer.lap("merge_flatfiles")

    if add_seismic_now:
        # Get updated values
        event_info = update_eq_source_table(event_dir)
        summary = slack.format_event_summary(event_id, **event_info)
        event_line = slack.format_event_line(
            event_info["mag"],
            event_info["lat"],
            event_info["lon"],
            event_info["depth"],
            event_info["quality"],
        )
        # Check if quality is best and magnitude is above threshold
        if is_below_threshold(event_info):
            print(
                f"Event {event_id} has quality 'best' but magnitude {event_info['mag']:.2f} is below threshold, skipping"
            )
            # Send the delete request to SeismicNow
            url = f"{SEISMIC_NOW_URL}earthquakes/delete"

            payload = {"earthquake_id": event_id}

            response = requests.delete(url, json=payload)

            if response.status_code == 200:
                print("Event removed successfully")
                thread.reply(
                    f"🗑️ Removed from SeismicNow after final processing: below the magnitude threshold "
                    f"(M{event_info['mag']:.2f} < {SEISMIC_NOW_MIN_MAG} at 'best' quality)"
                )
                thread.set_status(slack.STATUS_REMOVED, summary)

            else:
                print(f"Failed to remove event. Status code: {response.status_code}")
                print(f"Response: {response.text}")
                thread.reply(
                    f"❌ Failed to remove from SeismicNow for falling below the magnitude threshold "
                    f"({format_response_error(response)}), SW team investigate"
                )
                thread.set_status(slack.STATUS_FAILED, summary)

            return False

        url = f"{SEISMIC_NOW_URL}earthquakes/update"

        # Create the JSON body
        payload = {"earthquake_id": event_id}

        # Send the POST request with JSON body
        response = requests.post(url, json=payload)

        if response.status_code == 200:
            print("Event added successfully")
            thread.reply(f"Completed final processing: {event_line}")
            thread.set_status(slack.STATUS_FINAL, summary)
            timer.lap("seismic_now_update")

            # NZ ShakeMap version from the final (quality filtered) records
            run_shakemap_step(event_dir, "final", thread)
            timer.lap("shakemap_final")

            # Event is finalised and confirmed in SeismicNow - launch the
            # multi-run 1-D CMT pipeline now, as a detached background process.
            launch_cmt_background(
                event_id,
                eq_source_ffp,
                event_dir / "cmt_1d",
                slack_thread=thread,
                update_seismic_now=True,
            )
            timer.lap("launch_cmt")

        else:
            print(f"Failed to add event. Status code: {response.status_code}")
            print(f"Response: {response.text}")
            thread.reply(
                f"❌ Failed to update on SeismicNow ({format_response_error(response)}), SW team investigate"
            )
            thread.set_status(slack.STATUS_FAILED, summary)
            return False

    return True


@cli.from_docstring(app)
def poll_earthquake_data(
    main_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    gm_classifier_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    conda_sh: Annotated[Path, typer.Argument(exists=True, file_okay=True)],
    gmc_activate: Annotated[str, typer.Argument()],
    gmc_predict_activate: Annotated[str, typer.Argument()],
    ko_matrix_path: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    nzcvm_data_ffp: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    add_seismic_now: Annotated[bool, typer.Option(is_flag=True)] = False,
    machine: Annotated[
        cfg.MachineName,
        typer.Option(
            case_sensitive=False,
        ),
    ] = cfg.MachineName.LOCAL,
    profile: Annotated[bool, typer.Option()] = True,
):
    """
    Poll earthquake data, process events, and run the NZGMDB pipeline for real-time data.

    Parameters
    ----------
    main_dir : Path
        The main directory for earthquake event data.
    gm_classifier_dir : Path
        Directory for gm_classifier.
    conda_sh : Path
        Path to the conda.sh script for environment activation.
    gmc_activate : str
        Command to activate gmc environment.
    gmc_predict_activate : str
        Command to activate gmc_predict environment.
    ko_matrix_path : Path
        Path to the KO matrix directory.
    nzcvm_data_ffp : Path
        File path to the nzcvm data directory.
    add_seismic_now : bool, optional
        Whether to add the event to SeismicNow (default is False).
    machine : cfg.MachineName, optional
        The machine name to use for the number of processes (default is cfg.MachineName.LOCAL).
    profile : bool, optional
        Write a cProfile dump for each event's NZGMDB run (default is True).

    Returns
    -------
    bool
        True if polling and processing were successful, False otherwise.
    """
    # Array to keep track of events that ran but resulted in no stations
    # So that we don't re-run them
    no_stations_events = []

    init_start_date = None
    while True:
        # Get the last 10 minutes worth of data and check if there are any new events
        end_date = datetime.datetime.now(datetime.UTC) - datetime.timedelta(minutes=1)
        # If an event was just executed, ensures we capture any events that may have been missed during the execution
        start_date = (
            end_date - datetime.timedelta(minutes=10)
            if init_start_date is None
            else init_start_date
        )
        init_start_date = None

        try:
            geonet_df = download_earthquake_data(start_date, end_date, mag_filter=3.5)
        except ValueError:
            # Server down temporarily edge case
            print("Could not get the earthquake data, waiting for 1 minute")
            geonet_df = pd.DataFrame()
            init_start_date = start_date

        if not geonet_df.empty:
            # Run every event
            for event_id in geonet_df["publicid"].values:
                event_dir = main_dir / str(event_id)
                # If the event exists skip
                if event_dir.exists() or event_id in no_stations_events:
                    print(f"Event {event_id} already exists")
                    continue
                event_dir.mkdir()

                result = run_event(
                    str(event_id),
                    event_dir,
                    gm_classifier_dir,
                    conda_sh,
                    gmc_activate,
                    gmc_predict_activate,
                    ko_matrix_path,
                    nzcvm_data_ffp,
                    add_seismic_now,
                    machine,
                    profile,
                )

                if not result:
                    # Check if the event directory exists before trying to remove it, in case the error happened before the directory was created
                    if event_dir.exists():
                        # remove the event directory
                        shutil.rmtree(event_dir)
                    # add the event to the no stations events
                    no_stations_events.append(event_id)
                init_start_date = end_date

        time.sleep(60)


if __name__ == "__main__":
    app()
