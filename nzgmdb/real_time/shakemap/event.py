"""
NZ ShakeMap versions of real-time events: the rupture and records from an event's merged
flatfiles, written to <event_dir>/shakemap/v<N>/ where SeismicNow reads them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from nzgmdb.management import file_structure
from nzgmdb.real_time.shakemap import core
from nzgmdb.real_time.shakemap.source import Source

SHAKEMAP_DIR = "shakemap"


def _plane_corners(rows: pd.DataFrame, zbot_km: float):
    """
    (n planes, 4, 3) corners as lat, lon, depth (m) from corner_<i>_lat/lon/depth columns.

    Parameters
    ----------
    rows : pd.DataFrame
        One row per plane
    zbot_km : float
        Bottom of the rupture, km, to tell corner depths in km (current) from m (older flatfiles)

    Returns
    -------
    np.ndarray
        The corners
    """
    corners = np.stack(
        [
            rows[[f"corner_{i}_lat", f"corner_{i}_lon", f"corner_{i}_depth"]].to_numpy(
                float
            )
            for i in range(4)
        ],
        axis=1,
    )
    if np.nanmax(corners[..., 2]) <= 2 * max(zbot_km, 1.0):
        corners[..., 2] *= 1000
    return corners


def source_from_flatfile(event_dir: Path):
    """
    The event's rupture from its earthquake source table (and source geometry table if present).

    Parameters
    ----------
    event_dir : Path
        The event directory

    Returns
    -------
    Source
        The rupture
    """
    flatfile_dir = file_structure.get_flatfile_dir(event_dir)
    row = pd.read_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_TABLE,
        dtype={"evid": str},
    ).iloc[0]
    # Planes are in the geometry table, older flatfiles have one plane in the source table
    planes = row.to_frame().T
    geometry_ffp = (
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_GEOMETRY
    )
    if geometry_ffp.exists():
        geometry = pd.read_csv(geometry_ffp, dtype={"evid": str})
        geometry = geometry[geometry["evid"] == str(row["evid"])]
        if not geometry.empty:
            planes = (
                geometry.sort_values("plane_id") if "plane_id" in geometry else geometry
            )
    first = planes.iloc[0]
    ztor = float(planes["z_tor"].astype(float).min())
    zbot = float(planes["z_bor"].astype(float).max())
    return Source(
        mag=float(row["mag"]),
        hyp_lat=float(first.get("hyp_lat", row["lat"])),
        hyp_lon=float(first.get("hyp_lon", row["lon"])),
        hyp_depth=float(row["depth"]),
        strike=float(first["strike"]),
        dip=float(first["dip"]),
        rake=float(first["rake"]),
        length=float(planes["f_length"].astype(float).sum()),
        width=float(first["f_width"]),
        ztor=ztor,
        zbot=zbot,
        corners=_plane_corners(planes, zbot),
        tect_class=str(row["tect_class"]),
    )


def apply_cmt(source: Source, cmt_solution_ffp: Path):
    """
    The rupture moved to a CMT solution: its Mw, and the plane shifted to its centroid.

    The plane keeps its shape and moves by the hypocentre to centroid offset, in
    latitude, longitude and depth. A shallower centroid moves it up only until its
    top reaches the surface.

    Parameters
    ----------
    source : Source
        The rupture from the flatfile
    cmt_solution_ffp : Path
        cmt_solution.csv of the CMT pipeline (Mw, Latitude, Longitude, CD)

    Returns
    -------
    Source
        The updated rupture
    """
    cmt = pd.read_csv(cmt_solution_ffp).iloc[0]
    d_lat = float(cmt["Latitude"]) - source.hyp_lat
    d_lon = float(cmt["Longitude"]) - source.hyp_lon
    d_depth = max(float(cmt["CD"]) - source.hyp_depth, -source.ztor)
    corners = source.corners.copy()
    corners[..., 0] += d_lat
    corners[..., 1] += d_lon
    corners[..., 2] += d_depth * 1000
    return dataclasses.replace(
        source,
        mag=float(cmt["Mw"]),
        hyp_lat=float(cmt["Latitude"]),
        hyp_lon=float(cmt["Longitude"]),
        hyp_depth=source.hyp_depth + d_depth,
        ztor=source.ztor + d_depth,
        zbot=source.zbot + d_depth,
        corners=corners,
    )


def load_observations(event_dir: Path):
    """
    The event's RotD50 IMs as a make_shakemap station table, one row per station.

    The IMs are the geometric mean of the station's records.

    Records with a GMC score below 0.5 are dropped when scores exist, and pSA beyond the
    usable period (1 / (1.25 fmin)) is set to NaN.

    Parameters
    ----------
    event_dir : Path
        The event directory

    Returns
    -------
    pd.DataFrame
        Columns sta, lat, lon, vs30, z1p0 (km) and PGA / PGV / pSA_T (g, cm/s)
    """
    flatfile_dir = file_structure.get_flatfile_dir(event_dir)
    ffp = flatfile_dir / file_structure.FlatfileNames.GROUND_MOTION_IM_ROTD50_FLAT
    # Older flatfiles are csv
    if not ffp.exists():
        ffp = ffp.with_suffix(".csv")
    if not ffp.exists():
        return pd.DataFrame()
    df = pd.read_parquet(ffp) if ffp.suffix == ".parquet" else pd.read_csv(ffp)
    if {"score_X", "score_Y"} <= set(df.columns):
        score = df[["score_X", "score_Y"]].min(axis=1)
        df = df[score.isna() | (score >= 0.5)]

    keys = list(core.DEFAULT_IMS)
    keys = [k for k in keys if k in df.columns]
    ln = np.log(df[keys].where(df[keys] > 0))
    if "fmin_max" in df.columns:
        max_period = 1 / (1.25 * df["fmin_max"])
        for k in keys:
            if k.startswith("pSA_"):
                ln.loc[float(k.split("_")[1]) > max_period, k] = np.nan
    ln[["sta", "sta_lat", "sta_lon", "Vs30", "Z1.0"]] = df[
        ["sta", "sta_lat", "sta_lon", "Vs30", "Z1.0"]
    ]
    stations = ln.groupby("sta").mean(numeric_only=True).reset_index()
    stations[keys] = np.exp(stations[keys])
    stations["Z1.0"] = stations["Z1.0"] / 1000
    return stations.rename(
        columns={"sta_lat": "lat", "sta_lon": "lon", "Vs30": "vs30", "Z1.0": "z1p0"}
    )


def next_version_dir(event_dir: Path):
    """
    The folder for the next ShakeMap version of an event (v1, v2, ...).

    Parameters
    ----------
    event_dir : Path
        The event directory

    Returns
    -------
    tuple[int, Path]
        The version number and its (not yet created) folder
    """
    root = event_dir / SHAKEMAP_DIR
    versions = [
        int(p.name[1:]) for p in root.glob("v*") if p.is_dir() and p.name[1:].isdigit()
    ]
    version = max(versions, default=0) + 1
    return version, root / f"v{version}"


def generate_shakemap(
    event_dir: Path,
    stage: str,
    cmt_solution_ffp: Path | None = None,
    vs30_ffp: Path | None = None,
):
    """
    Make a new ShakeMap version of a real-time event from its merged flatfiles.

    Parameters
    ----------
    event_dir : Path
        The event directory (with its merged flatfiles)
    stage : str
        Pipeline stage this version is from, e.g. basic, final or cmt
    cmt_solution_ffp : Path, optional
        CMT solution to take the magnitude and centroid from
    vs30_ffp : Path, optional
        Vs30 GeoTIFF, by default the NZGMDB data's NZCVM Vs30 map

    Returns
    -------
    Path
        The new version's folder
    """
    event_dir = Path(event_dir)
    source = source_from_flatfile(event_dir)
    if cmt_solution_ffp is not None:
        source = apply_cmt(source, cmt_solution_ffp)
    shakemap = core.make_shakemap(
        source, load_observations(event_dir), vs30_ffp=vs30_ffp
    )
    shakemap.info["source"]["from_cmt"] = cmt_solution_ffp is not None
    version, out_dir = next_version_dir(event_dir)
    return shakemap.write(
        out_dir, version=version, stage=stage, event_id=event_dir.name
    )
