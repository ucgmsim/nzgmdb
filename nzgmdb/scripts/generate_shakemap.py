"""Make NZ ShakeMap versions of events, by hand or from the real-time pipeline."""

import time
from pathlib import Path
from typing import Annotated, Protocol

import typer

from nzgmdb.calculation import shakemap
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)


class Thread(Protocol):
    """A Slack thread to reply in (e.g. the real-time pipeline's event thread)."""

    def reply(self, message: str) -> None:
        """
        Reply in the thread.

        Parameters
        ----------
        message : str
            The reply
        """


def run_shakemap_step(
    event_dir: Path,
    stage: str,
    thread: Thread | None = None,
    cmt_solution_ffp: Path | None = None,
) -> bool:
    """
    Make a ShakeMap version in the pipeline, never failing it: errors go to the Slack thread.

    Parameters
    ----------
    event_dir : Path
        The event directory
    stage : str
        Pipeline stage (basic, final or cmt)
    thread : Thread, optional
        Slack thread of the event, for the summary or failure reply
    cmt_solution_ffp : Path, optional
        CMT solution to take the magnitude and centroid from

    Returns
    -------
    bool
        True if the version was made
    """
    start = time.monotonic()
    try:
        out_dir = shakemap.generate_shakemap(
            event_dir, stage, cmt_solution_ffp=cmt_solution_ffp
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[shakemap] {stage} ShakeMap failed for {event_dir.name}: {exc!r}")
        if thread is not None:
            thread.reply(
                f"⚠️ NZ ShakeMap ({stage}) failed: `{type(exc).__name__}: {str(exc)[:500]}`"
            )
        return False
    print(f"[shakemap] {out_dir} ({stage}) in {time.monotonic() - start:.1f} s")
    if thread is not None:
        thread.reply(
            f"🗺️ NZ ShakeMap {out_dir.name} ({stage}) in {time.monotonic() - start:.0f} s"
        )
    return True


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
        Take the magnitude and centroid from the event's cmt_1d/cmt_solution.csv when it exists.
    """
    for event_dir in event_dirs:
        cmt_ffp = event_dir / "cmt_1d" / "cmt_solution.csv"
        run_shakemap_step(
            event_dir,
            stage,
            cmt_solution_ffp=cmt_ffp if use_cmt and cmt_ffp.exists() else None,
        )


if __name__ == "__main__":
    app()
