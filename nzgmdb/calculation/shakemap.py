"""
NZ ShakeMap: gridded PGA / PGV / pSA / MMI for an event, from the NSHM 2022 GMMs conditioned on
the event's recorded IMs (the USGS ShakeMap v4 approach, Worden et al. 2018, for a single IM).

Each run writes a new version to ``<event_dir>/shakemap/v<N>/``: one CoverageJSON grid per IM in
the USGS ShakeMap layout (natural log units for PGA / PGV / pSA, linear MMI), its uncertainty grid
and an ``info.json`` summary. SeismicNow reads these as an IM field source.
"""

from __future__ import annotations

import datetime
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from pyproj import Transformer
from rasterio.crs import CRS

from nzgmdb.management import file_structure
from nzgmdb.management.data_registry import NZGMDB_DATA
from oq_wrapper import constants, estimations, wrapper
from qcore import grid, src_site_dist

SHAKEMAP_DIR = "shakemap"
INFO_FILENAME = "info.json"
METHOD_VERSION = "1.0"
# NZCVM Vs30 map ("Vs30 Map v1.0 (2026)"), as the site table uses for stations without a Vs30
VS30_RASTER = "nzcvm_v1.tif"

PSA_PERIODS = [0.1, 0.3, 0.5, 1.0, 3.0]
# Cells per side are kept at or under this, the spacing grows with the extent instead
MAX_CELLS_PER_SIDE = 150
MIN_SPACING_KM = 1.0
# Fault mesh spacing for the distances
FAULT_POINTS_PER_KM = 2
# Records further than this from the rupture don't condition the field
MAX_OBS_RRUP_KM = 300
# Observations more than this many total sigmas from the prediction are left out (as ShakeMap does)
OUTLIER_SIGMAS = 3.0
# Added to the observation correlation matrix diagonal, so co-located stations stay invertible
CORRELATION_NUGGET = 1e-3

GMM_LOGIC_TREE = constants.GMMLogicTree.NSHM2022
TECT_TYPES = {
    "Crustal": constants.TectType.ACTIVE_SHALLOW,
    "Undetermined": constants.TectType.ACTIVE_SHALLOW,
    "Interface": constants.TectType.SUBDUCTION_INTERFACE,
    "Slab": constants.TectType.SUBDUCTION_SLAB,
    "Outer-rise": constants.TectType.SUBDUCTION_SLAB,
}


@dataclass
class Source:
    """
    Rupture of the event, one or more planes.

    Attributes
    ----------
    mag : float
        Magnitude
    hyp_lat, hyp_lon, hyp_depth : float
        Hypocentre, degrees and km
    strike, dip, rake : float
        Orientation of the first plane, degrees
    length, width : float
        Total length along strike and width down dip of the first plane, km
    ztor, zbot : float
        Depth to the top and bottom of the rupture, km
    corners : np.ndarray
        (n planes, 4, 3) plane corners as lat, lon, depth (m), in the flatfile order
    tect_class : str
        NZGMDB tectonic class (Crustal, Interface, Slab, ...)
    """

    mag: float
    hyp_lat: float
    hyp_lon: float
    hyp_depth: float
    strike: float
    dip: float
    rake: float
    length: float
    width: float
    ztor: float
    zbot: float
    corners: np.ndarray
    tect_class: str

    @property
    def tect_type(self):
        """
        OpenQuake tectonic type of the event (active shallow when unknown).

        Returns
        -------
        constants.TectType
            The tectonic type
        """
        return TECT_TYPES.get(self.tect_class, constants.TectType.ACTIVE_SHALLOW)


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
    corners = source.corners.copy()
    corners[..., 0] += d_lat
    corners[..., 1] += d_lon
    return Source(
        **{
            **source.__dict__,
            "mag": float(cmt["Mw"]),
            "hyp_lat": float(cmt["Latitude"]),
            "hyp_lon": float(cmt["Longitude"]),
            "corners": corners,
        }
    )


def grid_extent_km(mag: float):
    """
    Half width of the grid around the epicentre, growing with magnitude.

    Parameters
    ----------
    mag : float
        Magnitude

    Returns
    -------
    float
        Half width, km (60 km at M3.5, 300 km from about M6.3)
    """
    return float(np.clip(60 * 10 ** (0.25 * (mag - 3.5)), 60, 300))


def make_grid(lat: float, lon: float, mag: float):
    """
    Regular lat / lon grid axes around an epicentre.

    Parameters
    ----------
    lat, lon : float
        Epicentre, degrees
    mag : float
        Magnitude, sets the extent

    Returns
    -------
    lats : np.ndarray
        Latitudes, south to north
    lons : np.ndarray
        Longitudes, west to east
    spacing_km : float
        Cell spacing, km
    """
    half_km = grid_extent_km(mag)
    spacing_km = max(MIN_SPACING_KM, 2 * half_km / (MAX_CELLS_PER_SIDE - 1))
    n = round(2 * half_km / spacing_km) + 1
    km_per_deg_lat = 111.19
    km_per_deg_lon = km_per_deg_lat * math.cos(math.radians(lat))
    lats = lat + np.linspace(-half_km, half_km, n) / km_per_deg_lat
    lons = lon + np.linspace(-half_km, half_km, n) / km_per_deg_lon
    return lats, lons, spacing_km


def sample_vs30(lats: np.ndarray, lons: np.ndarray, raster_ffp: Path | None = None):
    """
    Vs30 on a grid (nearest raster cell), NaN offshore and outside the raster.

    Parameters
    ----------
    lats, lons : np.ndarray
        Grid axes, degrees
    raster_ffp : Path, optional
        Vs30 GeoTIFF (band 1, any CRS), by default the NZGMDB data's NZCVM Vs30 map,
        the one the site table fills missing station Vs30 from

    Returns
    -------
    np.ndarray
        (len(lats), len(lons)) Vs30, m/s
    """
    if raster_ffp is None:
        NZGMDB_DATA.fetch(VS30_RASTER)
        raster_ffp = Path(NZGMDB_DATA.abspath) / VS30_RASTER
    lon_2d, lat_2d = np.meshgrid(lons, lats)
    with rasterio.open(raster_ffp) as ds:
        if ds.crs is not None and ds.crs != CRS.from_epsg(4326):
            transformer = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
            x, y = transformer.transform(lon_2d, lat_2d)
        else:
            x, y = lon_2d, lat_2d
        # Only the part of the raster under the grid, one cell of padding
        pad_x, pad_y = abs(ds.res[0]), abs(ds.res[1])
        window = rasterio.windows.from_bounds(
            x.min() - pad_x,
            y.min() - pad_y,
            x.max() + pad_x,
            y.max() + pad_y,
            ds.transform,
        )
        window = window.round_offsets(op="floor").round_lengths(op="ceil")
        data = ds.read(
            1,
            window=window,
            boundless=True,
            fill_value=ds.nodata if ds.nodata is not None else np.nan,
        ).astype(float)
        if ds.nodata is not None:
            data[data == ds.nodata] = np.nan
        transform = ds.window_transform(window)
    cols, rows = ~transform * (x, y)
    rows = np.floor(rows).astype(int)
    cols = np.floor(cols).astype(int)
    inside = (rows >= 0) & (rows < data.shape[0]) & (cols >= 0) & (cols < data.shape[1])
    vs30 = np.full(rows.shape, np.nan)
    vs30[inside] = data[rows[inside], cols[inside]]
    vs30[~np.isfinite(vs30) | (vs30 <= 0)] = np.nan
    return vs30


def fault_distances(source: Source, lats: np.ndarray, lons: np.ndarray):
    """
    Rrup, Rjb, Rx and Ry from the rupture planes to points at the surface.

    Parameters
    ----------
    source : Source
        The rupture
    lats, lons : np.ndarray
        Point coordinates, degrees (same shape, 1-D)

    Returns
    -------
    pd.DataFrame
        Rrup, Rjb, Rx and Ry (km) per point
    """
    spacing_m = 1000 / FAULT_POINTS_PER_KM
    points, header = [], []
    for plane in source.corners:
        # (n dip, n strike, 3) lat, lon, depth (m)
        mesh = grid.coordinate_meshgrid(plane[0], plane[1], plane[2], spacing_m)
        plane_points = mesh.reshape(-1, 3)[:, [1, 0, 2]]
        plane_points[:, 2] /= 1000
        points.append(plane_points)
        header.append(
            {
                "nstrike": mesh.shape[1],
                "ndip": mesh.shape[0],
                "strike": source.strike,
                "length": source.length,
                "width": source.width,
            }
        )
    fault_points = np.concatenate(points)
    sites = np.column_stack([lons, lats, np.zeros(len(lats))])
    rrup, rjb = src_site_dist.calc_rrup_rjb(fault_points, sites)
    rx, ry = src_site_dist.calc_rx_ry(fault_points, header, sites)
    return pd.DataFrame({"rrup": rrup, "rjb": rjb, "rx": rx, "ry": ry})


def rupture_df(
    source: Source,
    distances: pd.DataFrame,
    vs30: np.ndarray,
    z1p0_km: np.ndarray | None = None,
):
    """
    GMM inputs for a set of sites.

    Parameters
    ----------
    source : Source
        The rupture
    distances : pd.DataFrame
        rrup, rjb, rx, ry per site (km)
    vs30 : np.ndarray
        Vs30 per site, m/s
    z1p0_km : np.ndarray, optional
        Z1.0 per site, km, estimated from Vs30 (Chiou and Youngs 2014) where not given or NaN

    Returns
    -------
    pd.DataFrame
        One row per site with the rupture, distance and site parameters
    """
    vs30 = np.asarray(vs30, dtype=float)
    z1p0_est = estimations.chiou_young_14_calc_z1p0(vs30)
    z1p0 = (
        z1p0_est
        if z1p0_km is None
        else np.where(np.isfinite(z1p0_km), z1p0_km, z1p0_est)
    )
    n = len(vs30)
    return pd.DataFrame(
        {
            **{col: distances[col].to_numpy() for col in ["rrup", "rjb", "rx", "ry"]},
            "vs30": vs30,
            "vs30measured": False,
            "z1pt0": z1p0,
            "z2pt5": estimations.campbell_bozorgina_14_calc_z2p5(vs30),
            "mag": np.full(n, source.mag),
            "rake": np.full(n, source.rake),
            "dip": np.full(n, source.dip),
            "ztor": np.full(n, source.ztor),
            "zbot": np.full(n, source.zbot),
            "hypo_depth": np.full(n, source.hyp_depth),
            "backarc": False,
        }
    )


def im_key(im: str, period: float | None = None):
    """
    Column / file key of an IM, e.g. PGA or pSA_1.0.

    Parameters
    ----------
    im : str
        PGA, PGV or pSA
    period : float, optional
        pSA period, s

    Returns
    -------
    str
        The key
    """
    return f"pSA_{float(period)}" if im == "pSA" else im


def predict(source: Source, sites: pd.DataFrame, im: str, period: float | None = None):
    """
    NSHM 2022 logic tree prediction of one IM, over the models that support it.

    The NSHM 2022 weights are for pSA; for PGA / PGV the models without that IM are
    dropped and the weights renormalised. Between-model spread is added to the within-event variance.

    Parameters
    ----------
    source : Source
        The rupture
    sites : pd.DataFrame
        rupture_df result
    im : str
        PGA, PGV or pSA
    period : float, optional
        pSA period, s

    Returns
    -------
    pd.DataFrame
        Mean (ln, g or cm/s), tau and phi (ln units) per site
    """
    weights = wrapper.load_gmm_logic_tree_config(
        GMM_LOGIC_TREE, source.tect_type, "pSA"
    )
    key = im_key(im, period)
    periods = [period] if im == "pSA" else None
    results = []
    for model_name, branches in weights.items():
        branch_weights = branches if isinstance(branches, dict) else {None: branches}
        for branch, weight in branch_weights.items():
            try:
                result = wrapper.run_gmm(
                    constants.GMM[model_name],
                    source.tect_type,
                    sites,
                    im,
                    periods=periods,
                    **(
                        {"epistemic_branch": constants.EpistemicBranch(branch)}
                        if branch
                        else {}
                    ),
                )
            except ValueError:
                # The model doesn't support this IM
                continue
            results.append((weight, result))
    if not results:
        raise ValueError(
            f"No {GMM_LOGIC_TREE} model supports {key} for {source.tect_type}"
        )

    total = sum(weight for weight, _ in results)
    mean = sum(weight * r[f"{key}_mean"].to_numpy() for weight, r in results) / total
    tau2 = (
        sum(weight * r[f"{key}_std_Inter"].to_numpy() ** 2 for weight, r in results)
        / total
    )
    phi2 = (
        sum(weight * r[f"{key}_std_Intra"].to_numpy() ** 2 for weight, r in results)
        / total
    )
    between = (
        sum(weight * (r[f"{key}_mean"].to_numpy() - mean) ** 2 for weight, r in results)
        / total
    )
    return pd.DataFrame(
        {"mean": mean, "tau": np.sqrt(tau2), "phi": np.sqrt(phi2 + between)}
    )


def correlation_range_km(im: str, period: float | None = None):
    """
    Range of the within-event spatial correlation, Jayaram and Baker (2009) case 1.

    PGA uses the T = 0 range and PGV the T = 1 s range.

    Parameters
    ----------
    im : str
        PGA, PGV or pSA
    period : float, optional
        pSA period, s

    Returns
    -------
    float
        Range b in rho(h) = exp(-3 h / b), km
    """
    t = {"PGA": 0.0, "PGV": 1.0}.get(im, period)
    return 8.5 + 17.2 * t if t < 1 else 22.0 + 3.7 * t


def _pairwise_km(
    lat_1: np.ndarray, lon_1: np.ndarray, lat_2: np.ndarray, lon_2: np.ndarray
):
    """
    Great circle distances between two sets of points.

    Parameters
    ----------
    lat_1, lon_1 : np.ndarray
        First set of points, degrees
    lat_2, lon_2 : np.ndarray
        Second set of points, degrees

    Returns
    -------
    np.ndarray
        (len 1, len 2) distances, km
    """
    p1, p2 = np.radians(lat_1)[:, None], np.radians(lat_2)[None, :]
    dl = np.radians(lon_2)[None, :] - np.radians(lon_1)[:, None]
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@dataclass
class Conditioned:
    """
    A field conditioned on observations.

    Attributes
    ----------
    mean : np.ndarray
        Conditioned ln mean per grid site
    std : np.ndarray
        Conditioned ln standard deviation per grid site
    event_term : float
        Between-event residual (ln units), 0 without observations
    n_obs : int
        Observations used
    """

    mean: np.ndarray
    std: np.ndarray
    event_term: float
    n_obs: int


def condition(
    grid_pred: pd.DataFrame,
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    obs_pred: pd.DataFrame,
    obs_ln: np.ndarray,
    obs_lat: np.ndarray,
    obs_lon: np.ndarray,
    range_km: float,
):
    """
    Condition a GMM prediction on observed ln IMs.

    The between-event term is the random effects estimate from the station residuals; the
    remaining within-event residuals are spread to the grid with simple kriging (conditional
    multivariate normal) under an exponential spatial correlation.

    Parameters
    ----------
    grid_pred : pd.DataFrame
        Prediction (mean, tau, phi) at the grid sites
    grid_lat, grid_lon : np.ndarray
        Grid site coordinates (1-D, same length as grid_pred)
    obs_pred : pd.DataFrame
        Prediction (mean, tau, phi) at the stations
    obs_ln : np.ndarray
        Observed ln IMs at the stations (NaN to skip a station)
    obs_lat, obs_lon : np.ndarray
        Station coordinates
    range_km : float
        Spatial correlation range, km

    Returns
    -------
    Conditioned
        The conditioned field
    """
    mu_g, tau_g, phi_g = (grid_pred[c].to_numpy() for c in ["mean", "tau", "phi"])
    prior_std = np.sqrt(tau_g**2 + phi_g**2)

    residual = np.asarray(obs_ln, dtype=float) - obs_pred["mean"].to_numpy()
    tau_o, phi_o = obs_pred["tau"].to_numpy(), obs_pred["phi"].to_numpy()
    use = np.isfinite(residual) & (
        np.abs(residual) <= OUTLIER_SIGMAS * np.sqrt(tau_o**2 + phi_o**2)
    )
    if not use.any():
        return Conditioned(mu_g, prior_std, 0.0, 0)
    residual, tau_o, phi_o = residual[use], tau_o[use], phi_o[use]
    obs_lat, obs_lon = np.asarray(obs_lat)[use], np.asarray(obs_lon)[use]

    # Between-event term (random effects), with tau taken as the stations' mean
    tau = float(np.mean(tau_o))
    precision = 1 / tau**2 + np.sum(1 / phi_o**2)
    event_term = float(np.sum(residual / phi_o**2) / precision)
    event_var = 1 / precision

    # Within-event residuals, normalised, kriged to the grid
    z_obs = (residual - event_term) / phi_o
    rho_oo = np.exp(-3 * _pairwise_km(obs_lat, obs_lon, obs_lat, obs_lon) / range_km)
    rho_oo[np.diag_indices_from(rho_oo)] += CORRELATION_NUGGET
    rho_go = np.exp(-3 * _pairwise_km(grid_lat, grid_lon, obs_lat, obs_lon) / range_km)
    weights = np.linalg.solve(rho_oo, rho_go.T).T
    z_grid = weights @ z_obs
    explained = np.clip(np.sum(weights * rho_go, axis=1), 0, 1)

    mean = mu_g + event_term + phi_g * z_grid
    std = np.sqrt(phi_g**2 * (1 - explained) + event_var)
    return Conditioned(mean, std, event_term, int(use.sum()))


def mmi_from_pgv(ln_pgv: np.ndarray):
    """
    MMI from PGV, the Worden et al. (2012) GMICE (WGRW12, also used by the USGS ShakeMap).

    Parameters
    ----------
    ln_pgv : np.ndarray
        ln PGV, cm/s

    Returns
    -------
    mmi : np.ndarray
        MMI, clipped to 1 to 10
    slope : np.ndarray
        Derivative dMMI / d ln PGV, for propagating the uncertainty
    """
    log_pgv = np.asarray(ln_pgv) / np.log(10)
    low = log_pgv <= 0.53
    mmi = np.where(low, 3.78 + 1.47 * log_pgv, 2.89 + 3.16 * log_pgv)
    slope = np.where(low, 1.47, 3.16) / np.log(10)
    return np.clip(mmi, 1, 10), slope


def load_observations(event_dir: Path):
    """
    The event's RotD50 IMs, one row per station (log-mean of its records).

    Records with a GMC score below 0.5 are dropped when scores exist, and pSA beyond the
    usable period (1 / (1.25 fmin)) is set to NaN.

    Parameters
    ----------
    event_dir : Path
        The event directory

    Returns
    -------
    pd.DataFrame
        Columns sta, lat, lon, Vs30, Z1.0 (km) and ln PGA / PGV / pSA_T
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

    keys = ["PGA", "PGV", *[im_key("pSA", p) for p in PSA_PERIODS]]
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
    stations["Z1.0"] = stations["Z1.0"] / 1000
    return stations.rename(columns={"sta_lat": "lat", "sta_lon": "lon"})


def covjson(
    lats: np.ndarray,
    lons: np.ndarray,
    values: np.ndarray,
    name: str,
    description: str,
    unit: str,
):
    """
    A CoverageJSON grid in the USGS ShakeMap layout (row 0 at the min latitude).

    Parameters
    ----------
    lats, lons : np.ndarray
        Grid axes
    values : np.ndarray
        (len(lats), len(lons)) values, NaN for no value
    name : str
        Parameter name, e.g. PGA
    description : str
        Parameter description
    unit : str
        Unit label, e.g. ln(g)

    Returns
    -------
    dict
        The CoverageJSON document
    """
    flat = [None if not np.isfinite(v) else round(float(v), 4) for v in values.ravel()]
    return {
        "type": "Coverage",
        "domain": {
            "type": "Domain",
            "domainType": "Grid",
            "axes": {
                "x": {
                    "start": float(lons[0]),
                    "stop": float(lons[-1]),
                    "num": len(lons),
                },
                "y": {
                    "start": float(lats[0]),
                    "stop": float(lats[-1]),
                    "num": len(lats),
                },
            },
            "referencing": [
                {
                    "coordinates": ["x", "y"],
                    "system": {
                        "type": "GeographicCRS",
                        "id": "http://www.opengis.net/def/crs/OGC/1.3/CRS84",
                    },
                }
            ],
        },
        "parameters": {
            name: {
                "type": "Parameter",
                "description": {"en": description},
                "observedProperty": {"label": {"en": name}},
                "unit": {"label": {"en": unit}},
            }
        },
        "ranges": {
            name: {
                "type": "NdArray",
                "dataType": "float",
                "axisNames": ["y", "x"],
                "shape": [len(lats), len(lons)],
                "values": flat,
            }
        },
    }


def file_name(im: str, period: float | None = None):
    """
    USGS style file name part of an IM, e.g. pga, mmi or psa1p0.

    Parameters
    ----------
    im : str
        PGA, PGV, pSA or MMI
    period : float, optional
        pSA period, s

    Returns
    -------
    str
        The name
    """
    return f"psa{float(period):.1f}".replace(".", "p") if im == "pSA" else im.lower()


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
    Make a new ShakeMap version of an event.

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
    started = datetime.datetime.now(datetime.UTC)
    event_dir = Path(event_dir)
    source = source_from_flatfile(event_dir)
    if cmt_solution_ffp is not None:
        source = apply_cmt(source, cmt_solution_ffp)

    # Land cells of the grid only (Vs30 is NaN offshore)
    lats, lons, spacing_km = make_grid(source.hyp_lat, source.hyp_lon, source.mag)
    vs30 = sample_vs30(lats, lons, vs30_ffp)
    grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
    land = np.isfinite(vs30)
    if not land.any():
        raise ValueError(
            f"No land within {grid_extent_km(source.mag):.0f} km of the event"
        )
    g_lat, g_lon = grid_lat[land], grid_lon[land]
    grid_sites = rupture_df(source, fault_distances(source, g_lat, g_lon), vs30[land])

    obs = load_observations(event_dir)
    if not obs.empty:
        obs_dist = fault_distances(source, obs["lat"].to_numpy(), obs["lon"].to_numpy())
        near = obs_dist["rrup"].to_numpy() <= MAX_OBS_RRUP_KM
        obs, obs_dist = (
            obs[near].reset_index(drop=True),
            obs_dist[near].reset_index(drop=True),
        )
        obs_sites = rupture_df(
            source, obs_dist, obs["Vs30"].to_numpy(), obs["Z1.0"].to_numpy()
        )

    version, out_dir = next_version_dir(event_dir)
    out_dir.mkdir(parents=True)
    ims = [("PGA", None), ("PGV", None), *[("pSA", p) for p in PSA_PERIODS]]
    summary = {}
    for im, period in ims:
        key = im_key(im, period)
        grid_pred = predict(source, grid_sites, im, period)
        if obs.empty or key not in obs.columns:
            result = condition(
                grid_pred, g_lat, g_lon, grid_pred.iloc[:0], np.array([]), [], [], 1.0
            )
        else:
            result = condition(
                grid_pred,
                g_lat,
                g_lon,
                predict(source, obs_sites, im, period),
                obs[key].to_numpy(),
                obs["lat"].to_numpy(),
                obs["lon"].to_numpy(),
                correlation_range_km(im, period),
            )
        mean, std = np.full(vs30.shape, np.nan), np.full(vs30.shape, np.nan)
        mean[land], std[land] = result.mean, result.std
        unit = "cm/s" if im == "PGV" else "g"
        name = file_name(im, period)
        _write_json(
            out_dir / f"coverage_{name}.covjson",
            covjson(lats, lons, mean, key, f"{key} (RotD50)", f"ln({unit})"),
        )
        _write_json(
            out_dir / f"uncertainty_{name}.covjson",
            covjson(
                lats, lons, std, f"{key}_std", f"{key} ln standard deviation", "ln"
            ),
        )
        summary[key] = {
            "max": float(np.exp(np.nanmax(mean))),
            "n_obs": result.n_obs,
            "event_term": round(result.event_term, 4),
        }
        if im == "PGV":
            mmi, slope = mmi_from_pgv(mean)
            _write_json(
                out_dir / "coverage_mmi.covjson",
                covjson(
                    lats,
                    lons,
                    mmi,
                    "MMI",
                    "Macroseismic intensity (WGRW12 from PGV)",
                    "intensity",
                ),
            )
            _write_json(
                out_dir / "uncertainty_mmi.covjson",
                covjson(
                    lats,
                    lons,
                    slope * std,
                    "MMI_std",
                    "MMI standard deviation",
                    "intensity",
                ),
            )
            summary["MMI"] = {"max": float(np.nanmax(mmi))}

    info = {
        "version": version,
        "stage": stage,
        "created": started.isoformat(),
        "seconds": round(
            (datetime.datetime.now(datetime.UTC) - started).total_seconds(), 1
        ),
        "method_version": METHOD_VERSION,
        "event_id": event_dir.name,
        "source": {
            "mag": source.mag,
            "lat": source.hyp_lat,
            "lon": source.hyp_lon,
            "depth": source.hyp_depth,
            "strike": source.strike,
            "dip": source.dip,
            "rake": source.rake,
            "tect_class": source.tect_class,
            "from_cmt": cmt_solution_ffp is not None,
        },
        "gmm": str(GMM_LOGIC_TREE),
        "gmice": "WGRW12",
        "spatial_correlation": "JB09",
        "vs30_map": Path(vs30_ffp).name if vs30_ffp is not None else VS30_RASTER,
        "grid": {
            "spacing_km": round(spacing_km, 3),
            "half_width_km": grid_extent_km(source.mag),
            "n_lat": len(lats),
            "n_lon": len(lons),
        },
        "n_stations": len(obs),
        "ims": summary,
    }
    _write_json(out_dir / INFO_FILENAME, info, indent=2)
    return out_dir


def _write_json(ffp: Path, data: dict, indent: int | None = None):
    """
    Write JSON compactly (or indented).

    Parameters
    ----------
    ffp : Path
        Output file
    data : dict
        The JSON data
    indent : int, optional
        Indent, compact without one
    """
    with open(ffp, "w") as f:
        json.dump(data, f, indent=indent, separators=None if indent else (",", ":"))
