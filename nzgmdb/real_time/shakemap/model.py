"""
ShakeMap method: the NSHM 2022 GMM prediction on a Vs30 grid around the rupture, conditioned on
recorded IMs (the USGS ShakeMap v4 approach, Worden et al. 2018, one IM at a time), and MMI from
PGV with Worden et al. (2012).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import rasterio.windows
from pyproj import Transformer
from rasterio.crs import CRS

from nzgmdb.management.data_registry import NZGMDB_DATA
from nzgmdb.real_time.shakemap.source import Source
from oq_wrapper import constants, estimations, wrapper
from qcore import grid, src_site_dist

# NZCVM Vs30 map ("Vs30 Map v1.0 (2026)"), as the site table uses for stations without a Vs30
VS30_RASTER = "nzcvm_v1.tif"
# Cells per side are kept at or under this, the spacing grows with the extent instead
MAX_CELLS_PER_SIDE = 150
MIN_SPACING_KM = 1.0
# Fault mesh spacing for the distances
FAULT_POINTS_PER_KM = 2
# Observations more than this many total sigmas from the prediction are left out (as ShakeMap does)
OUTLIER_SIGMAS = 3.0
# Added to the observation correlation matrix diagonal, so co-located stations stay invertible
CORRELATION_NUGGET = 1e-3
GMM_LOGIC_TREE = constants.GMMLogicTree.NSHM2022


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


def sample_vs30_points(
    lats: np.ndarray, lons: np.ndarray, raster_ffp: Path | None = None
):
    """
    Vs30 at points (nearest raster cell), NaN offshore and outside the raster.

    Parameters
    ----------
    lats, lons : np.ndarray
        Point coordinates, degrees (same shape)
    raster_ffp : Path, optional
        Vs30 GeoTIFF (band 1, any CRS), by default the NZGMDB data's NZCVM Vs30 map,
        the one the site table fills missing station Vs30 from

    Returns
    -------
    np.ndarray
        Vs30 (same shape as lats), m/s
    """
    if raster_ffp is None:
        NZGMDB_DATA.fetch(VS30_RASTER)
        raster_ffp = Path(NZGMDB_DATA.abspath) / VS30_RASTER
    lat_2d, lon_2d = np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)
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


def sample_vs30(lats: np.ndarray, lons: np.ndarray, raster_ffp: Path | None = None):
    """
    Vs30 on a grid (nearest raster cell), NaN offshore and outside the raster.

    Parameters
    ----------
    lats, lons : np.ndarray
        Grid axes, degrees
    raster_ffp : Path, optional
        Vs30 GeoTIFF (band 1, any CRS), by default the NZGMDB data's NZCVM Vs30 map

    Returns
    -------
    np.ndarray
        (len(lats), len(lons)) Vs30, m/s
    """
    lon_2d, lat_2d = np.meshgrid(lons, lats)
    return sample_vs30_points(lat_2d, lon_2d, raster_ffp)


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
