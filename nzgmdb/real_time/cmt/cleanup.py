"""
Clean up BayesISOLA CMT run folders, keeping only results, figures, reports and logs,
and delete the Green's function stores shared by the runs of an event.
"""

import os
import shutil
from pathlib import Path

from nzgmdb.management.file_structure import CMTFileNames

# Files/folders kept in a run folder by cleanup_cmt_run, plus any *.log file
CLEANUP_KEEP = {
    "results",
    "figures",
    "html",
    # Station selection, waveform QC and mouse detection tables (small CSVs)
    "metadata",
    CMTFileNames.CMT_SOLUTION,
    "report.html",
    "index.html",
    "log.txt",
    "log_green.txt",
    # BayesISOLA 0.4 pruning audit, written in the baseline run folder
    "pruning_decision.csv",
    "pruning_trials.csv",
}

# BayesISOLA 0.4 pruning trials are run folders inside the baseline run folder
TRIAL_DIR_PREFIX = "candidate_"


def find_cmt_run_dirs(path: Path) -> list[Path]:
    """
    Find all CMT run folders at or below a path.

    A run folder is any folder containing results/solution_summary.csv,
    including the BayesISOLA 0.4 pruning trials (candidate_*) in a baseline.

    Parameters
    ----------
    path : Path
        A run folder, an event's CMT folder or a folder of events.

    Returns
    -------
    list[Path]
        Sorted run folders.
    """
    run_dirs = []
    for dirpath, dirnames, _ in os.walk(path):
        if (Path(dirpath) / "results" / "solution_summary.csv").is_file():
            run_dirs.append(Path(dirpath))
            # Only descend into pruning trials (e.g. green/ is huge)
            dirnames[:] = [d for d in dirnames if d.startswith(TRIAL_DIR_PREFIX)]
        else:
            dirnames[:] = [d for d in dirnames if d != CMTFileNames.GF_STORE]
    return sorted(run_dirs)


def find_gf_store_dirs(path: Path) -> list[Path]:
    """
    Find all shared Green's function stores at or below a path.

    Parameters
    ----------
    path : Path
        An event's CMT folder or a folder of events.

    Returns
    -------
    list[Path]
        Sorted gf_store folders.
    """
    gf_store_dirs = []
    for dirpath, dirnames, _ in os.walk(path):
        # Don't descend into run folders (their own green/ is cleaned with the run)
        if (Path(dirpath) / "results" / "solution_summary.csv").is_file():
            dirnames[:] = [d for d in dirnames if d.startswith(TRIAL_DIR_PREFIX)]
            continue
        if CMTFileNames.GF_STORE in dirnames:
            gf_store_dirs.append(Path(dirpath) / CMTFileNames.GF_STORE)
            dirnames.remove(CMTFileNames.GF_STORE)
    return sorted(gf_store_dirs)


def _path_size(path: Path) -> int:
    """
    Get the size in bytes of a file or folder.

    Parameters
    ----------
    path : Path
        File or folder.

    Returns
    -------
    int
        Total size in bytes.
    """
    if path.is_symlink() or path.is_file():
        return path.lstat().st_size
    return sum(f.lstat().st_size for f in path.rglob("*") if not f.is_dir())


def cleanup_cmt_run(run_dir: Path, dry_run: bool = False) -> int:
    """
    Delete everything in a CMT run folder except the files in CLEANUP_KEEP, logs and pruning trials.

    Parameters
    ----------
    run_dir : Path
        CMT run folder, must contain a results/ folder.
    dry_run : bool, optional
        Only print what would be deleted, by default False.

    Returns
    -------
    int
        Bytes deleted (or that would be deleted for a dry run).
    """
    if not (run_dir / "results").is_dir():
        raise ValueError(f"{run_dir} does not look like a CMT run folder (no results/)")

    freed = 0
    for path in sorted(run_dir.iterdir()):
        if (
            path.name in CLEANUP_KEEP
            or path.suffix == ".log"
            or path.name.startswith(TRIAL_DIR_PREFIX)
        ):
            continue
        size = _path_size(path)
        freed += size
        if dry_run:
            print(f"[dry-run] would delete {path} ({size / 1e6:.1f} MB)")
        elif path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    return freed


def cleanup_gf_store(gf_store_dir: Path, dry_run: bool = False) -> int:
    """
    Delete a shared Green's function store.

    Parameters
    ----------
    gf_store_dir : Path
        gf_store folder of an event's CMT folder.
    dry_run : bool, optional
        Only print what would be deleted, by default False.

    Returns
    -------
    int
        Bytes deleted (or that would be deleted for a dry run).
    """
    if gf_store_dir.name != CMTFileNames.GF_STORE:
        raise ValueError(f"{gf_store_dir} is not a {CMTFileNames.GF_STORE} folder")
    size = _path_size(gf_store_dir)
    if dry_run:
        print(f"[dry-run] would delete {gf_store_dir} ({size / 1e6:.1f} MB)")
    else:
        shutil.rmtree(gf_store_dir)
    return size
