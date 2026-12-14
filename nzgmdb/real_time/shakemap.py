"""NZ ShakeMap step of the real-time pipeline."""

import logging
import time
from pathlib import Path

from nzgmdb.calculation import shakemap
from nzgmdb.real_time import slack

logger = logging.getLogger(__name__)


def run_shakemap_step(
    event_dir: Path,
    stage: str,
    thread: slack.EventThread | None = None,
    cmt_solution_ffp: Path | None = None,
) -> bool:
    """
    Make a NZ ShakeMap version, never failing the pipeline: errors go to the Slack thread.

    Parameters
    ----------
    event_dir : Path
        The event directory
    stage : str
        Pipeline stage (basic, final, cmt or manual)
    thread : slack.EventThread, optional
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
        logger.exception("%s NZ ShakeMap failed for %s", stage, event_dir.name)
        if thread is not None:
            thread.reply(f"⚠️ NZ ShakeMap ({stage}) failed: {slack.format_error(exc)}")
        return False
    seconds = time.monotonic() - start
    logger.info("NZ ShakeMap %s (%s) in %.1f s", out_dir, stage, seconds)
    if thread is not None:
        thread.reply(f"🗺️ NZ ShakeMap {out_dir.name} ({stage}) in {seconds:.0f} s")
    return True
