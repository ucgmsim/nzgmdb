"""
Script to run the NZGMDB pipeline for a specific event in near-real-time mode.
"""

import logging
from pathlib import Path
from typing import Annotated

import typer

from nzgmdb.management import config as cfg
from nzgmdb.real_time import pipeline
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)


@cli.from_docstring(app)
def run_event(
    event_id: Annotated[str, typer.Argument()],
    event_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    gm_classifier_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    conda_sh: Annotated[Path, typer.Argument(exists=True, file_okay=True)],
    gmc_activate: Annotated[str, typer.Argument()],
    gmc_predict_activate: Annotated[str, typer.Argument()],
    ko_matrix_path: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    nzcvm_data_ffp: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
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
        Path to the nzcvm_data repository that stores the basin information.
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
    return pipeline.run_event(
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
        profile,
    )


@cli.from_docstring(app)
def poll_earthquake_data(
    main_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    gm_classifier_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    conda_sh: Annotated[Path, typer.Argument(exists=True, file_okay=True)],
    gmc_activate: Annotated[str, typer.Argument()],
    gmc_predict_activate: Annotated[str, typer.Argument()],
    ko_matrix_path: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    nzcvm_data_ffp: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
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

    Polls every minute until stopped. A GeoNet error is retried on the next
    poll, and an event that crashes is logged and not run again.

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
    """
    pipeline.poll(
        main_dir,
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


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app()
