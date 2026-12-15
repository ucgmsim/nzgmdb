"""Make NZ ShakeMap versions of events by hand (the real-time pipeline makes them itself)."""

from pathlib import Path
from typing import Annotated

import typer

from nzgmdb.management import file_structure
from nzgmdb.real_time.shakemap.pipeline import run_shakemap_step
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)


@cli.from_docstring(app)
def generate(
    event_dirs: Annotated[list[Path], typer.Argument(exists=True, file_okay=False)],
    stage: Annotated[str, typer.Option()] = "manual",
    use_cmt: Annotated[bool, typer.Option(is_flag=True)] = False,
) -> None:
    """
    Make a new NZ ShakeMap version for each event directory.

    Parameters
    ----------
    event_dirs : list[Path]
        Event directories with merged flatfiles.
    stage : str, optional
        Stage recorded in the version's info.json.
    use_cmt : bool, optional
        Take the magnitude and centroid from the event's CMT solution when it exists.
    """
    for event_dir in event_dirs:
        cmt_ffp = (
            file_structure.get_cmt_dir(event_dir)
            / file_structure.CMTFileNames.CMT_SOLUTION
        )
        run_shakemap_step(
            event_dir,
            stage,
            cmt_solution_ffp=cmt_ffp if use_cmt and cmt_ffp.exists() else None,
        )


if __name__ == "__main__":
    app()
