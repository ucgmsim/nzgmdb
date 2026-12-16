"""
Busy markers the live pipeline leaves while it processes an event, so batch reruns can give way.
"""

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path

# Folder below the live data folder that holds one marker per running live job
BUSY_DIRNAME = ".live_busy"


def _pid_alive(pid: int) -> bool:
    """
    Check whether a process is still running

    Parameters
    ----------
    pid : int
        Process ID

    Returns
    -------
    bool
        True if the process exists
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def mark_busy(busy_dir: Path, name: str, pid: int | None = None) -> Path:
    """
    Write a busy marker for a running live job

    Parameters
    ----------
    busy_dir : Path
        Marker folder, e.g. live_data/.live_busy
    name : str
        Marker name, e.g. "<event_id>.nzgmdb" or "<event_id>.cmt"
    pid : int, optional
        Process doing the work, by default this process

    Returns
    -------
    Path
        The marker file
    """
    busy_dir.mkdir(parents=True, exist_ok=True)
    marker = busy_dir / name
    marker.write_text(str(os.getpid() if pid is None else pid))
    return marker


def clear_busy(marker: Path) -> None:
    """
    Remove a busy marker

    Parameters
    ----------
    marker : Path
        Marker file from mark_busy
    """
    marker.unlink(missing_ok=True)


@contextlib.contextmanager
def busy(busy_dir: Path | None, name: str) -> Iterator[None]:
    """
    Hold a busy marker for this process while the block runs

    Parameters
    ----------
    busy_dir : Path or None
        Marker folder, None to do nothing
    name : str
        Marker name
    """
    if busy_dir is None:
        yield
        return
    marker = mark_busy(busy_dir, name)
    try:
        yield
    finally:
        clear_busy(marker)


def live_jobs(busy_dir: Path) -> list[str]:
    """
    List the live jobs that are running, removing markers of dead processes

    Parameters
    ----------
    busy_dir : Path
        Marker folder

    Returns
    -------
    list[str]
        Names of the markers whose process is still running
    """
    if not busy_dir.is_dir():
        return []
    running = []
    for marker in sorted(busy_dir.iterdir()):
        try:
            pid = int(marker.read_text().strip())
        except (OSError, ValueError):
            continue
        if _pid_alive(pid):
            running.append(marker.name)
        else:
            # Left behind by a crashed or restarted process
            clear_busy(marker)
    return running
