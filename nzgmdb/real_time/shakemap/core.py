"""
Make a ShakeMap from any event: a rupture and a table of station IMs, no NZGMDB folders needed.

Examples
--------
>>> import pandas as pd
>>> from nzgmdb.real_time.shakemap import Source, make_shakemap
>>> source = Source.from_hypocentre(lat=-42.86, lon=172.39, depth=8, mag=5.1)
>>> stations = pd.DataFrame(
...     {"lat": [-42.7, -43.2], "lon": [172.2, 172.6], "PGA": [0.05, 0.02], "PGV": [3.1, 1.2]}
... )
>>> shakemap = make_shakemap(source, stations)  # doctest: +SKIP
>>> shakemap.write("my_shakemap")  # doctest: +SKIP
"""

from __future__ import annotations

import datetime
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from nzgmdb.real_time.shakemap import model
from nzgmdb.real_time.shakemap.source import Source

INFO_FILENAME = "info.json"
METHOD_VERSION = "1.1"
PSA_PERIODS = [0.1, 0.3, 0.5, 1.0, 3.0]
DEFAULT_IMS = ["PGA", "PGV", *[model.im_key("pSA", p) for p in PSA_PERIODS]]
# Records further than this from the rupture don't condition the field
MAX_OBS_RRUP_KM = 300


@dataclass
class Field:
    """
    One IM over the ShakeMap grid.

    Attributes
    ----------
    mean : np.ndarray
        (n lat, n lon) ln IM (g for PGA / pSA, cm/s for PGV), or MMI; NaN offshore
    std : np.ndarray
        (n lat, n lon) ln standard deviation, or the MMI standard deviation
    event_term : float, optional
        Between-event residual from the stations (ln units), None for MMI
    n_obs : int
        Stations that conditioned the field
    """

    mean: np.ndarray
    std: np.ndarray
    event_term: float | None
    n_obs: int


@dataclass
class ShakeMap:
    """
    A ShakeMap: IM fields on a regular latitude / longitude grid.

    Attributes
    ----------
    lats, lons : np.ndarray
        Grid axes, degrees (increasing)
    fields : dict[str, Field]
        Fields by IM key (PGA, PGV, pSA_1.0, MMI, ...)
    info : dict
        Summary of the inputs, method and peak values (written as info.json)
    """

    lats: np.ndarray
    lons: np.ndarray
    fields: dict[str, Field]
    info: dict = field(default_factory=dict)

    def to_dataframe(self):
        """
        The land cells as a table, with the IMs in g, cm/s or MMI.

        Returns
        -------
        pd.DataFrame
            Columns lat, lon and per IM its median and ln (or MMI) standard deviation (<IM>_std)
        """
        lat_2d, lon_2d = np.meshgrid(self.lats, self.lons, indexing="ij")
        columns = {"lat": lat_2d.ravel(), "lon": lon_2d.ravel()}
        for key, f in self.fields.items():
            columns[key] = (f.mean if key == "MMI" else np.exp(f.mean)).ravel()
            columns[f"{key}_std"] = f.std.ravel()
        df = pd.DataFrame(columns)
        return df.dropna(subset=list(self.fields)).reset_index(drop=True)

    def write(self, out_dir: Path, **extra_info: object):
        """
        Write the fields as CoverageJSON grids in the USGS ShakeMap layout, and info.json.

        Parameters
        ----------
        out_dir : Path
            Output folder, created if needed
        **extra_info : object
            Extra info.json entries, placed first (e.g. version, stage, event_id)

        Returns
        -------
        Path
            The output folder
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for key, f in self.fields.items():
            name = file_name(key)
            if key == "MMI":
                desc, unit = "Macroseismic intensity (WGRW12 from PGV)", "intensity"
                std_desc, std_unit = "MMI standard deviation", "intensity"
            else:
                desc = f"{key} (RotD50)"
                unit = f"ln({'cm/s' if key == 'PGV' else 'g'})"
                std_desc, std_unit = f"{key} ln standard deviation", "ln"
            _write_json(
                out_dir / f"coverage_{name}.covjson",
                covjson(self.lats, self.lons, f.mean, key, desc, unit),
            )
            _write_json(
                out_dir / f"uncertainty_{name}.covjson",
                covjson(self.lats, self.lons, f.std, f"{key}_std", std_desc, std_unit),
            )
        _write_json(out_dir / INFO_FILENAME, {**extra_info, **self.info}, indent=2)
        return out_dir


def _station_table(
    source: Source, stations: pd.DataFrame | None, vs30_ffp: Path | None
):
    """
    The stations near the rupture with their site and distance parameters.

    Parameters
    ----------
    source : Source
        The rupture
    stations : pd.DataFrame, optional
        lat, lon, IMs and optional vs30 (m/s) and z1p0 (km) per station
    vs30_ffp : Path, optional
        Vs30 GeoTIFF for stations without a vs30

    Returns
    -------
    stations : pd.DataFrame
        The stations within MAX_OBS_RRUP_KM of the rupture
    sites : pd.DataFrame
        Their rupture, distance and site parameters for the GMMs
    """
    if stations is None or stations.empty:
        return pd.DataFrame(columns=["lat", "lon"]), None
    missing = {"lat", "lon"} - set(stations.columns)
    if missing:
        raise ValueError(f"stations needs the columns {sorted(missing)}")
    stations = stations.reset_index(drop=True).copy()
    lats, lons = stations["lat"].to_numpy(float), stations["lon"].to_numpy(float)
    # Vs30 from the map where the table has none
    vs30 = stations.get("vs30", pd.Series(np.nan, index=stations.index)).to_numpy(float)
    if np.isnan(vs30).any():
        vs30 = np.where(
            np.isnan(vs30), model.sample_vs30_points(lats, lons, vs30_ffp), vs30
        )
    stations["vs30"] = vs30

    distances = model.fault_distances(source, lats, lons)
    near = distances["rrup"].to_numpy() <= MAX_OBS_RRUP_KM
    stations = stations[near].reset_index(drop=True)
    distances = distances[near].reset_index(drop=True)
    z1p0 = stations["z1p0"].to_numpy(float) if "z1p0" in stations else None
    return stations, model.rupture_df(
        source, distances, stations["vs30"].to_numpy(), z1p0
    )


def _parse_im(key: str):
    """
    An IM key as (IM, period).

    Parameters
    ----------
    key : str
        PGA, PGV or pSA_<period>

    Returns
    -------
    tuple[str, float | None]
        The IM and its period (None for PGA / PGV)
    """
    if key.startswith("pSA_"):
        return "pSA", float(key.split("_", 1)[1])
    if key in ("PGA", "PGV"):
        return key, None
    raise ValueError(f"Unknown IM {key}, use PGA, PGV or pSA_<period>")


def make_shakemap(
    source: Source,
    stations: pd.DataFrame | None = None,
    ims: list[str] | None = None,
    vs30_ffp: Path | None = None,
):
    """
    Make a ShakeMap for an event from its rupture and (optionally) its recorded IMs.

    Without stations the ShakeMap is the GMM prediction. MMI is added when PGV is one of the IMs.

    Parameters
    ----------
    source : Source
        The rupture, e.g. Source.from_hypocentre(lat, lon, depth, mag)
    stations : pd.DataFrame, optional
        One row per station: lat, lon and IM columns (PGA and pSA_<period> in g, PGV in cm/s,
        e.g. RotD50), optional vs30 (m/s, the Vs30 map where missing) and z1p0 (km)
    ims : list[str], optional
        IMs to map (PGA, PGV, pSA_<period>), by default PGA, PGV and pSA at PSA_PERIODS
    vs30_ffp : Path, optional
        Vs30 GeoTIFF, by default the NZGMDB data's NZCVM Vs30 map

    Returns
    -------
    ShakeMap
        The fields on the grid around the event
    """
    started = datetime.datetime.now(datetime.UTC)
    ims = DEFAULT_IMS if ims is None else ims
    parsed = {key: _parse_im(key) for key in ims}

    # Land cells of the grid only (Vs30 is NaN offshore)
    lats, lons, spacing_km = model.make_grid(source.hyp_lat, source.hyp_lon, source.mag)
    vs30 = model.sample_vs30(lats, lons, vs30_ffp)
    land = np.isfinite(vs30)
    if not land.any():
        raise ValueError(
            f"No land within {model.grid_extent_km(source.mag):.0f} km of the event"
        )
    grid_lat, grid_lon = np.meshgrid(lats, lons, indexing="ij")
    g_lat, g_lon = grid_lat[land], grid_lon[land]
    grid_sites = model.rupture_df(
        source, model.fault_distances(source, g_lat, g_lon), vs30[land]
    )
    obs, obs_sites = _station_table(source, stations, vs30_ffp)

    fields, summary = {}, {}
    for key, (im, period) in parsed.items():
        grid_pred = model.predict(source, grid_sites, im, period)
        if obs_sites is None or key not in obs.columns:
            result = model.condition(
                grid_pred, g_lat, g_lon, grid_pred.iloc[:0], np.array([]), [], [], 1.0
            )
        else:
            observed = obs[key].to_numpy(float)
            result = model.condition(
                grid_pred,
                g_lat,
                g_lon,
                model.predict(source, obs_sites, im, period),
                np.log(np.where(observed > 0, observed, np.nan)),
                obs["lat"].to_numpy(),
                obs["lon"].to_numpy(),
                model.correlation_range_km(im, period),
            )
        mean, std = np.full(vs30.shape, np.nan), np.full(vs30.shape, np.nan)
        mean[land], std[land] = result.mean, result.std
        fields[key] = Field(mean, std, result.event_term, result.n_obs)
        summary[key] = {
            "max": float(np.exp(np.nanmax(mean))),
            "n_obs": result.n_obs,
            "event_term": round(result.event_term, 4),
        }
    if "PGV" in fields:
        pgv = fields["PGV"]
        mmi, slope = model.mmi_from_pgv(pgv.mean)
        fields["MMI"] = Field(mmi, slope * pgv.std, None, pgv.n_obs)
        summary["MMI"] = {"max": float(np.nanmax(mmi))}

    info = {
        "created": started.isoformat(),
        "seconds": round(
            (datetime.datetime.now(datetime.UTC) - started).total_seconds(), 1
        ),
        "method_version": METHOD_VERSION,
        "source": {
            "mag": source.mag,
            "lat": source.hyp_lat,
            "lon": source.hyp_lon,
            "depth": source.hyp_depth,
            "strike": source.strike,
            "dip": source.dip,
            "rake": source.rake,
            "tect_class": source.tect_class,
        },
        "gmm": str(model.GMM_LOGIC_TREE),
        "gmice": "WGRW12",
        "spatial_correlation": "JB09",
        "vs30_map": Path(vs30_ffp).name if vs30_ffp is not None else model.VS30_RASTER,
        "grid": {
            "spacing_km": round(spacing_km, 3),
            "half_width_km": model.grid_extent_km(source.mag),
            "n_lat": len(lats),
            "n_lon": len(lons),
        },
        "n_stations": len(obs),
        "ims": summary,
    }
    return ShakeMap(lats, lons, fields, info)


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


def file_name(key: str):
    """
    USGS style file name part of an IM key, e.g. pga, mmi or psa1p0.

    Parameters
    ----------
    key : str
        PGA, PGV, MMI or pSA_<period>

    Returns
    -------
    str
        The name
    """
    if key.startswith("pSA_"):
        return f"psa{float(key.split('_', 1)[1]):.1f}".replace(".", "p")
    return key.lower()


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
