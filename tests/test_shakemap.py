"""Tests for the NZ ShakeMap (grid, Vs30 sampling, distances, conditioning, GMICE and outputs)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from nzgmdb.management import file_structure
from nzgmdb.real_time.shakemap import core, event, model, pipeline, source
from qcore import grid

EV_LAT, EV_LON, EV_DEPTH = -43.0, 172.0, 8.0


def write_vs30_tif(ffp: Path, value: float = 400.0, sea_west_of: float | None = None):
    """A WGS84 Vs30 GeoTIFF over the test area (nodata west of a longitude, as the sea)."""
    res = 0.01
    west, north = 170.0, -41.0
    n_lon, n_lat = 400, 400
    data = np.full((n_lat, n_lon), value, dtype="float32")
    if sea_west_of is not None:
        lons = west + (np.arange(n_lon) + 0.5) * res
        data[:, lons < sea_west_of] = -32767
    with rasterio.open(
        ffp,
        "w",
        driver="GTiff",
        height=n_lat,
        width=n_lon,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(west, north, res, res),
        nodata=-32767,
    ) as ds:
        ds.write(data, 1)
    return ffp


def make_source(mag: float = 5.0):
    """A small vertical strike-slip plane centred on the test epicentre."""
    length, width, ztor = 4.0, 3.0, 6.5
    corners = grid.grid_corners(
        np.array([EV_LAT, EV_LON]), 90.0, 180.0, ztor, ztor + width, length, 0.0001
    )
    corners = np.asarray(corners, dtype=float)[None]
    return source.Source(
        mag=mag,
        hyp_lat=EV_LAT,
        hyp_lon=EV_LON,
        hyp_depth=EV_DEPTH,
        strike=90.0,
        dip=89.9,
        rake=180.0,
        length=length,
        width=width,
        ztor=ztor,
        zbot=ztor + width,
        corners=corners,
        tect_class="Crustal",
    )


def source_rows(event_id: str, mag: float = 5.0):
    """Source table and geometry table rows (corner depths in km) for the test plane."""
    source = make_source(mag)
    row = {
        "evid": event_id,
        "lat": EV_LAT,
        "lon": EV_LON,
        "depth": EV_DEPTH,
        "mag": mag,
        "tect_class": "Crustal",
    }
    plane = {
        "evid": event_id,
        "plane_id": 1,
        "strike": 90.0,
        "dip": 89.9,
        "rake": 180.0,
        "f_length": source.length,
        "f_width": source.width,
        "z_tor": source.ztor,
        "z_bor": source.zbot,
        "hyp_lat": EV_LAT,
        "hyp_lon": EV_LON,
    }
    for i, (lat, lon, depth) in enumerate(source.corners[0]):
        plane |= {
            f"corner_{i}_lat": lat,
            f"corner_{i}_lon": lon,
            f"corner_{i}_depth": depth / 1000,
        }
    return row, plane


def write_event(event_dir: Path, stations: pd.DataFrame, mag: float = 5.0):
    """Minimal merged flatfiles for generate_shakemap, as the current pipeline writes them."""
    flatfile_dir = file_structure.get_flatfile_dir(event_dir)
    flatfile_dir.mkdir(parents=True)
    row, plane = source_rows(event_dir.name, mag)
    pd.DataFrame([row]).to_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_TABLE, index=False
    )
    pd.DataFrame([plane]).to_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_GEOMETRY,
        index=False,
    )
    # parquet on main, csv on the real-time branch
    ffp = flatfile_dir / file_structure.FlatfileNames.GROUND_MOTION_IM_ROTD50_FLAT
    if ffp.suffix == ".parquet":
        stations.to_parquet(ffp)
    else:
        stations.to_csv(ffp, index=False)


def test_source_from_geometry_table(tmp_path: Path):
    """Planes come from the geometry table (km depths), older flatfiles from the source table (m)."""
    flatfile_dir = file_structure.get_flatfile_dir(tmp_path)
    flatfile_dir.mkdir(parents=True)
    row, plane = source_rows("2026p000001")
    plane_2 = plane | {"plane_id": 2, "f_length": 6.0, "z_bor": 12.0}
    pd.DataFrame([row]).to_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_TABLE, index=False
    )
    pd.DataFrame([plane_2, plane]).to_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_GEOMETRY,
        index=False,
    )
    source = event.source_from_flatfile(tmp_path)
    assert source.corners.shape == (2, 4, 3)
    np.testing.assert_allclose(source.corners[0], make_source().corners[0])
    assert source.length == pytest.approx(10.0)
    assert source.zbot == 12.0

    # Older layout: one plane in the source table, corner depths in m
    (flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_GEOMETRY).unlink()
    legacy = row | {
        k: v * (1000 if k.endswith("_depth") else 1) for k, v in plane.items()
    }
    pd.DataFrame([legacy]).to_csv(
        flatfile_dir / file_structure.FlatfileNames.EARTHQUAKE_SOURCE_TABLE, index=False
    )
    source = event.source_from_flatfile(tmp_path)
    np.testing.assert_allclose(source.corners, make_source().corners)


def test_make_grid_extent_and_spacing():
    lats, lons, spacing = model.make_grid(EV_LAT, EV_LON, 3.5)
    assert len(lats) == len(lons) <= model.MAX_CELLS_PER_SIDE
    assert spacing >= model.MIN_SPACING_KM
    # 60 km either side at M3.5, capped at 300 km for large events
    assert (lats[-1] - lats[0]) * 111.19 == pytest.approx(120, rel=0.01)
    assert model.grid_extent_km(8.0) == 300
    assert lats[0] < lats[-1] and lons[0] < lons[-1]


def test_sample_vs30_land_and_sea(tmp_path: Path):
    tif = write_vs30_tif(tmp_path / "vs30.tif", value=300.0, sea_west_of=171.0)
    vs30 = model.sample_vs30(np.array([-43.0, -42.5]), np.array([170.5, 172.0]), tif)
    assert vs30.shape == (2, 2)
    assert np.isnan(vs30[:, 0]).all()
    np.testing.assert_allclose(vs30[:, 1], 300.0)


def test_fault_distances():
    source = make_source()
    # Above the plane and 20 km north of it
    dist = model.fault_distances(
        source, np.array([EV_LAT, EV_LAT + 20 / 111.19]), np.array([EV_LON, EV_LON])
    )
    assert dist.loc[0, "rjb"] == pytest.approx(0, abs=0.6)
    assert dist.loc[0, "rrup"] == pytest.approx(source.ztor, abs=0.6)
    assert dist.loc[1, "rjb"] == pytest.approx(20, abs=1.0)


def test_condition_without_observations_is_the_prior():
    pred = pd.DataFrame({"mean": [0.0, 1.0], "tau": [0.3, 0.3], "phi": [0.4, 0.4]})
    result = model.condition(
        pred,
        np.array([0.0, 0.0]),
        np.array([0.0, 1.0]),
        pred.iloc[:0],
        np.array([]),
        [],
        [],
        10,
    )
    np.testing.assert_allclose(result.mean, [0.0, 1.0])
    np.testing.assert_allclose(result.std, 0.5)
    assert result.n_obs == 0


def test_condition_recovers_observations():
    # Prior 0 everywhere, stations on a line all 0.8 above it plus one bump
    obs_lon = np.linspace(172.0, 173.0, 21)
    obs_lat = np.full_like(obs_lon, -43.0)
    obs_ln = np.full_like(obs_lon, 0.8)
    obs_ln[10] = 1.6
    obs_pred = pd.DataFrame(
        {"mean": 0.0, "tau": 0.35, "phi": 0.5}, index=range(len(obs_lon))
    )
    grid_lat = np.array([-43.0, -43.0, -45.0])
    grid_lon = np.array([obs_lon[10], obs_lon[3], 172.5])
    grid_pred = pd.DataFrame({"mean": 0.0, "tau": 0.35, "phi": 0.5}, index=range(3))

    result = model.condition(
        grid_pred, grid_lat, grid_lon, obs_pred, obs_ln, obs_lat, obs_lon, 10.0
    )
    assert result.n_obs == 21
    # The event term takes most of the common offset
    assert 0.7 < result.event_term < 0.95
    # At a station the field matches it, far away it's the prior plus the event term
    assert result.mean[0] == pytest.approx(1.6, abs=0.05)
    assert result.mean[1] == pytest.approx(0.8, abs=0.05)
    assert result.mean[2] == pytest.approx(result.event_term, abs=1e-3)
    assert result.std[0] < 0.2 < result.std[2] < 0.55


def test_condition_drops_outliers():
    obs_pred = pd.DataFrame({"mean": [0.0, 0.0], "tau": 0.3, "phi": 0.4})
    grid_pred = pd.DataFrame({"mean": [0.0], "tau": [0.3], "phi": [0.4]})
    result = model.condition(
        grid_pred,
        np.array([-43.0]),
        np.array([172.0]),
        obs_pred,
        np.array([0.1, 5.0]),
        [-43.0, -43.1],
        [172.0, 172.1],
        10.0,
    )
    assert result.n_obs == 1


def test_mmi_from_pgv():
    mmi, slope = model.mmi_from_pgv(np.log([1.0, 10.0, 1e5]))
    np.testing.assert_allclose(mmi, [3.78, 2.89 + 3.16, 10.0])
    assert slope[1] == pytest.approx(3.16 / np.log(10))


def test_file_names():
    assert core.file_name("pSA_1.0") == "psa1p0"
    assert core.file_name("pSA_0.3") == "psa0p3"
    assert core.file_name("MMI") == "mmi"


def test_generate_shakemap(tmp_path: Path):
    tif = write_vs30_tif(tmp_path / "vs30.tif", sea_west_of=171.0)
    stations = pd.DataFrame(
        {
            "sta": ["AAA", "AAA", "BBB", "CCC"],
            "sta_lat": [-43.1, -43.1, -42.8, -43.3],
            "sta_lon": [172.1, 172.1, 172.3, 171.8],
            "Vs30": [400.0, 400.0, 300.0, 500.0],
            "Z1.0": [200.0, 200.0, 300.0, np.nan],
            "PGA": [0.05, 0.07, 0.02, 0.01],
            "PGV": [3.0, 3.5, 1.0, 0.8],
            **{f"pSA_{p}": [0.05, 0.06, 0.02, 0.01] for p in core.PSA_PERIODS},
        }
    )
    event_dir = tmp_path / "2026p000001"
    write_event(event_dir, stations)

    out = event.generate_shakemap(event_dir, "basic", vs30_ffp=tif)
    assert out == event_dir / "shakemap" / "v1"
    info = json.loads((out / "info.json").read_text())
    assert info["version"] == 1 and info["stage"] == "basic"
    # AAA's two records are one station
    assert info["n_stations"] == 3
    assert info["ims"]["PGA"]["n_obs"] == 3

    pga = json.loads((out / "coverage_pga.covjson").read_text())
    values = pga["ranges"]["PGA"]["values"]
    n_lat, n_lon = pga["ranges"]["PGA"]["shape"]
    assert len(values) == n_lat * n_lon
    # The sea (west of 171) has no values, the land does
    row0 = values[:n_lon]
    lons = np.linspace(
        pga["domain"]["axes"]["x"]["start"], pga["domain"]["axes"]["x"]["stop"], n_lon
    )
    assert all(v is None for v, lon in zip(row0, lons) if lon < 170.99)
    assert all(v is not None for v, lon in zip(row0, lons) if lon > 171.01)
    for name in ["mmi", "pgv", "psa0p1", "psa3p0"]:
        assert (out / f"coverage_{name}.covjson").exists()
        assert (out / f"uncertainty_{name}.covjson").exists()

    # A CMT solution makes the next version with its magnitude
    cmt_ffp = tmp_path / "cmt_solution.csv"
    pd.DataFrame(
        [{"Mw": 4.6, "Latitude": EV_LAT + 0.01, "Longitude": EV_LON, "CD": 9.0}]
    ).to_csv(cmt_ffp, index=False)
    out_2 = event.generate_shakemap(
        event_dir, "cmt", cmt_solution_ffp=cmt_ffp, vs30_ffp=tif
    )
    info_2 = json.loads((out_2 / "info.json").read_text())
    assert out_2.name == "v2"
    assert info_2["source"]["mag"] == 4.6 and info_2["source"]["from_cmt"]


@pytest.mark.parametrize(
    ("centroid_depth", "d_depth"),
    [(12.0, 4.0), (1.0, -6.5)],
)
def test_apply_cmt_moves_plane_to_centroid(
    tmp_path: Path, centroid_depth: float, d_depth: float
):
    """The plane moves to the CMT centroid depth, but never above the surface."""
    src = make_source()
    cmt_ffp = tmp_path / "cmt_solution.csv"
    pd.DataFrame(
        [
            {
                "Mw": 4.6,
                "Latitude": EV_LAT + 0.01,
                "Longitude": EV_LON,
                "CD": centroid_depth,
            }
        ]
    ).to_csv(cmt_ffp, index=False)
    moved = event.apply_cmt(src, cmt_ffp)
    assert moved.mag == 4.6
    assert moved.hyp_depth == pytest.approx(EV_DEPTH + d_depth)
    assert moved.ztor == pytest.approx(src.ztor + d_depth)
    assert moved.zbot == pytest.approx(src.zbot + d_depth)
    np.testing.assert_allclose(
        moved.corners[..., 2], src.corners[..., 2] + d_depth * 1000
    )
    np.testing.assert_allclose(moved.corners[..., 0], src.corners[..., 0] + 0.01)


def test_sample_vs30_projected_raster(tmp_path: Path):
    """A raster in NZTM (like the NZCVM map) is sampled at the right place."""
    from pyproj import Transformer

    x0, y0 = Transformer.from_crs("EPSG:4326", "EPSG:2193", always_xy=True).transform(
        172.0, -43.0
    )
    data = np.full((100, 100), 250.0, dtype="float32")
    data[:, :50] = 600.0
    ffp = tmp_path / "nztm.tif"
    with rasterio.open(
        ffp,
        "w",
        driver="GTiff",
        height=100,
        width=100,
        count=1,
        dtype="float32",
        crs="EPSG:2193",
        transform=from_origin(x0 - 5000, y0 + 5000, 100, 100),
        nodata=-32767,
    ) as ds:
        ds.write(data, 1)
    # 2 km west and east of the centre, and 50 km away (outside)
    vs30 = model.sample_vs30(
        np.array([-43.0]), np.array([172.0 - 2 / 81.3, 172.0 + 2 / 81.3, 172.6]), ffp
    )
    np.testing.assert_allclose(vs30[0, :2], [600.0, 250.0])
    assert np.isnan(vs30[0, 2])


class FakeThread:
    """Collects the Slack replies."""

    def __init__(self):
        self.replies = []

    def reply(self, message: str) -> None:
        """Keep the reply."""
        self.replies.append(message)


def test_run_shakemap_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The pipeline step replies in the thread and never raises."""
    thread = FakeThread()
    # No flatfiles: the failure is a reply, not an exception
    assert not pipeline.run_shakemap_step(tmp_path, "basic", thread)
    assert "NZ ShakeMap (basic) failed" in thread.replies[-1]

    monkeypatch.setattr(
        pipeline.__name__ + ".generate_shakemap",
        lambda event_dir, stage, cmt_solution_ffp=None: event_dir / "shakemap" / "v1",
    )
    assert pipeline.run_shakemap_step(tmp_path, "final", thread)
    assert thread.replies[-1].startswith("🗺️ NZ ShakeMap v1 (final)")


def test_source_from_hypocentre():
    """A point event gets a Wells & Coppersmith sized plane centred on it, below the surface."""
    src = source.Source.from_hypocentre(-43.0, 172.0, 3.0, 6.0, strike=45, dip=60)
    assert src.corners.shape == (1, 4, 3)
    assert src.length == pytest.approx(10 ** (-2.44 + 0.59 * 6))
    assert src.ztor == 0.0
    assert src.corners[..., 2].min() == pytest.approx(0.0)
    # The plane's surface projection is centred on the epicentre
    np.testing.assert_allclose(
        src.corners[0, :, :2].mean(axis=0), [-43.0, 172.0], atol=0.01
    )


def test_make_shakemap_from_a_table(tmp_path: Path):
    """Any rupture and station table (IMs in g / cm/s, Vs30 from the map if missing) works."""
    tif = write_vs30_tif(tmp_path / "vs30.tif", value=350.0)
    src = source.Source.from_hypocentre(EV_LAT, EV_LON, EV_DEPTH, 5.0)
    stations = pd.DataFrame(
        {
            "lat": [-43.1, -42.8, -43.3],
            "lon": [172.1, 172.3, 171.8],
            "PGA": [0.06, 0.02, 0.01],
            "PGV": [3.2, 1.0, 0.8],
        }
    )
    sm = core.make_shakemap(src, stations, ims=["PGA", "PGV"], vs30_ffp=tif)
    assert set(sm.fields) == {"PGA", "PGV", "MMI"}
    assert sm.fields["PGA"].n_obs == 3
    assert sm.fields["PGA"].mean.shape == (len(sm.lats), len(sm.lons))
    assert sm.info["n_stations"] == 3

    df = sm.to_dataframe()
    assert {"lat", "lon", "PGA", "PGA_std", "MMI"} <= set(df.columns)
    # Near the first station the map is close to its record
    near = df.iloc[((df.lat + 43.1) ** 2 + (df.lon - 172.1) ** 2).argmin()]
    assert near["PGA"] == pytest.approx(0.06, rel=0.25)

    out = sm.write(tmp_path / "out", event_id="test")
    assert json.loads((out / "info.json").read_text())["event_id"] == "test"
    assert (out / "coverage_pga.covjson").exists()
    assert (out / "uncertainty_mmi.covjson").exists()

    # Without stations it is the GMM prediction, and MMI needs PGV
    prior = core.make_shakemap(src, ims=["pSA_1.0"], vs30_ffp=tif)
    assert set(prior.fields) == {"pSA_1.0"}
    assert prior.fields["pSA_1.0"].n_obs == 0
    with pytest.raises(ValueError, match="Unknown IM"):
        core.make_shakemap(src, ims=["SA1"], vs30_ffp=tif)
