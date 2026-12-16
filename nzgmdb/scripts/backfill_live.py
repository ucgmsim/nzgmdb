"""
Rerun past live events through the real-time pipeline, giving way to new live events.
"""

import json
import logging
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Annotated

import typer

from nzgmdb.management import config as cfg
from nzgmdb.real_time import backfill, pipeline
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)


def _version(package: str) -> str:
    """Installed version of a package, empty if it is not installed."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return ""


def _git_commit(path: Path) -> str:
    """Short commit of the git checkout holding path, empty if unknown."""
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


@cli.from_docstring(app)
def run(
    live_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    nzcvm_data_ffp: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    out_dir: Annotated[Path, typer.Argument(file_okay=False)],
    years: Annotated[list[int], typer.Option()] = [2025, 2026],  # noqa: B006
    events: Annotated[str | None, typer.Option()] = None,
    limit: Annotated[int | None, typer.Option()] = None,
    machine: Annotated[
        cfg.MachineName, typer.Option(case_sensitive=False)
    ] = cfg.MachineName.HYPOCENTRE,
    run_id: Annotated[str, typer.Option()] = "backfill",
    poll_s: Annotated[float, typer.Option()] = 10.0,
):
    """
    Rerun the live events of some years, oldest first, giving way to new live events.

    The old event folders are moved to out_dir/backup while each event reruns and are
    kept there; failed or stopped attempts are kept in out_dir/failed. Rerunning the
    same command resumes where the run stopped.

    Parameters
    ----------
    live_dir : Path
        Live data folder (e.g. /scratch/SeismicNow/data/live_data).
    nzcvm_data_ffp : Path
        nzcvm_data repository with the basin information.
    out_dir : Path
        Folder for the monitor CSVs (events, steps, live_events, run), logs and backups.
    years : list[int], optional
        Years of events to rerun, by default 2025 and 2026.
    events : str, optional
        Comma separated event IDs to rerun instead of the years, by default None.
    limit : int, optional
        Only queue the first this many events (for a test run), by default None.
    machine : cfg.MachineName, optional
        Machine for the process counts, by default hypocentre.
    run_id : str, optional
        Name of the run shown on the monitor, by default "backfill".
    poll_s : float, optional
        Seconds between checks for live events, by default 10.
    """
    evids = events.split(",") if events else backfill.find_events(live_dir, years)
    if limit is not None:
        evids = evids[:limit]
    run_info = dict(
        run_id=run_id,
        nzgmdb_commit=_git_commit(Path(pipeline.__file__).parent),
        cmt_solutions_version=(
            f"{_version('cmt_solutions')} (BayesISOLA {_version('BayesISOLA')})"
        ),
        shakemap="NZ ShakeMap",
    )
    runner = backfill.Backfill(
        live_dir,
        out_dir,
        backfill.child_command(nzcvm_data_ffp, machine.value),
        run_info,
        poll_s=poll_s,
    )
    runner.add_events(evids)
    runner.write("starting")
    runner.run_all()


@cli.from_docstring(app)
def run_one(
    event_id: Annotated[str, typer.Argument()],
    event_dir: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    nzcvm_data_ffp: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    machine: Annotated[
        cfg.MachineName, typer.Option(case_sensitive=False)
    ] = cfg.MachineName.HYPOCENTRE,
):
    """
    Rerun one event through the real-time pipeline (used by run, no Slack).

    The event is updated on SeismicNow (added if it is missing) and the CMT is waited
    for. Writes backfill_result.json in the event folder.

    Parameters
    ----------
    event_id : str
        Event ID.
    event_dir : Path
        Empty event folder to write to.
    nzcvm_data_ffp : Path
        nzcvm_data repository with the basin information.
    machine : cfg.MachineName, optional
        Machine for the process counts, by default hypocentre.
    """
    processed = pipeline.run_event(
        event_id,
        event_dir,
        nzcvm_data_ffp,
        add_seismic_now=True,
        machine=machine,
        profile=False,
        rerun=True,
    )
    (event_dir / backfill.RESULT_FILENAME).write_text(
        json.dumps({"processed": bool(processed)})
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app()
