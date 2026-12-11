"""Tests for the NumPy GMC model and feature extraction against gm_classifier outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace, UTCDateTime
from obspy.core.inventory import Channel, Inventory, Network, Station
from obspy.core.inventory.response import (
    InstrumentSensitivity,
    Response,
    ResponseStage,
)
from obspy.signal.konnoohmachismoothing import calculate_smoothing_matrix
from scipy import signal

from nzgmdb.data_processing import waveform_manipulation
from nzgmdb.gmc import estimate as gmc_estimate
from nzgmdb.gmc import features, gmc_numpy
from nzgmdb.management import config as cfg
from nzgmdb.phase_arrival import estimate as phase_estimate
from nzgmdb.scripts import run_gmc

# Raw features of 30 records (90 components) and the TensorFlow model outputs
TF_REFERENCE_FFP = Path(__file__).parent / "gmc_tf_reference.npz"
# A synthetic record and its features from gm_classifier compute_channel_features
FEATURES_REFERENCE_FFP = Path(__file__).parent / "gmc_features_reference.npz"
# Counts per m/s^2 of the synthetic sensitivity-only records
SENSITIVITY = 1000.0


@pytest.fixture(scope="module")
def model() -> gmc_numpy.GMCModel:
    return gmc_numpy.GMCModel()


def test_model_matches_tf(model: gmc_numpy.GMCModel):
    """Score, Fmin and multi outputs match the Keras model on real features."""
    with np.load(TF_REFERENCE_FFP) as npz:
        ref = dict(npz)
    score, fmin, multi = model.predict(ref["raw_scalar"], ref["raw_snr"])
    np.testing.assert_allclose(score, ref["score"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(fmin, ref["fmin"], rtol=1e-5)
    np.testing.assert_allclose(multi, ref["multi"], rtol=1e-5, atol=1e-6)


def test_predict_df_columns(model: gmc_numpy.GMCModel):
    """predict_df gives the gmc_predictions.csv columns, also for no records."""
    with np.load(TF_REFERENCE_FFP) as npz:
        ref = dict(npz)
    feature_df = pd.DataFrame(
        np.hstack([ref["raw_scalar"], ref["raw_snr"]]),
        columns=[*model.scalar_names, *gmc_numpy.SNR_FEATURE_NAMES],
        index=ref["record_id"],
    )
    feature_df["event_id"] = feature_df.index.str.split("_").str[0]
    feature_df["station"] = feature_df.index.str.split("_").str[1]
    pred = model.predict_df(feature_df)
    expected_cols = [
        "record_id",
        "score_mean",
        "score_std",
        "fmin_mean",
        "fmin_std",
        "multi_mean",
        "multi_std",
        "record",
        "component",
        "station",
        "event_id",
    ]
    assert list(pred.columns) == expected_cols
    assert (pred["record"] + "_" + pred["component"] == pred["record_id"]).all()
    np.testing.assert_allclose(pred["score_mean"], ref["score"], rtol=1e-5, atol=1e-6)
    assert list(model.predict_df(feature_df.iloc[:0]).columns) == expected_cols


def test_empty_batch_predictions():
    """A batch with no features gives an empty predictions dataframe."""
    empty = {comp: pd.DataFrame(index=pd.Index([], name="record_id")) for comp in "XYZ"}
    assert run_gmc.predict_features(empty).empty


def test_channel_features_match_gm_classifier():
    """Channel features of a synthetic record match gm_classifier."""
    with np.load(FEATURES_REFERENCE_FFP) as npz:
        ref = dict(npz)
    dt = float(ref["dt"])
    n_samples = ref["acc"].size

    result = features.compute_channel_features(
        ref["acc"],
        np.arange(n_samples) * dt,
        dt,
        int(ref["p_ix"]),
        (ref["p_prob"], ref["s_prob"]),
    )
    names = [str(name) for name in ref["names"]]
    assert sorted(result) == names
    # SNR features go through FFT and smoothing sums, and the KO matrix is built by
    # IM_calculation rather than obspy, so the last float32 digits differ
    np.testing.assert_allclose(
        [result[name] for name in names], ref["values"], rtol=1e-6, atol=1e-12
    )


@pytest.mark.parametrize("ft_len", [1024, 4096])
def test_konno_matrix_matches_gm_classifier(ft_len: int):
    """The IM_calculation KO matrix matches the gm_classifier (obspy) one."""
    # As gm_classifier gen_konno_matrices.py, the dt does not change the matrix
    dt = 0.005
    freq = (np.arange(0, ft_len / 2 + 1) * (1.0 / (ft_len * dt))).astype(np.float32)
    expected = calculate_smoothing_matrix(freq, bandwidth=30, normalize=True)
    np.testing.assert_allclose(
        features.get_konno_matrix(freq.size), expected, rtol=0, atol=1e-6
    )


def test_ko_matrix_too_large(monkeypatch: pytest.MonkeyPatch):
    """A KO matrix the store cannot hold is reported as a skip reason."""
    monkeypatch.setattr(features.KO_MATRICES, "get", lambda *args: None)
    with pytest.raises(features.GMCFeatureError) as ex:
        features.get_konno_matrix(1025)
    assert ex.value.reason == features.GMCSkipReason.KO_MATRIX_TOO_LARGE


def test_get_gmc_errors(tmp_path: Path):
    """Skipped records are combined over the batches."""
    for ix, reason in enumerate(["early_p_pick", "missing_response"]):
        batch_dir = tmp_path / f"batch_{ix}"
        batch_dir.mkdir()
        pd.DataFrame({"record_id": [f"rec_{ix}"], "reason": [reason]}).to_csv(
            batch_dir / run_gmc.BATCH_SKIPPED_FILENAME, index=False
        )
    errors = run_gmc.get_gmc_errors(
        [tmp_path / "batch_0", tmp_path / "batch_1", tmp_path / "batch_2"]
    )
    assert errors.to_dict("list") == {
        "record_id": ["rec_0", "rec_1"],
        "reason": ["early_p_pick", "missing_response"],
    }


def test_zero_pga_is_reported():
    """An all-zero component is skipped as pga_zero, not as an unknown error."""
    dt, n = 0.01, 4000
    with pytest.raises(features.GMCFeatureError) as err:
        features.compute_channel_features(
            np.zeros(n),
            np.arange(n) * dt,
            dt,
            1000,
            (np.zeros(n), np.zeros(n)),
        )
    assert err.value.reason == features.GMCSkipReason.PGA_ZERO


def test_estimate_gmc(monkeypatch: pytest.MonkeyPatch, model: gmc_numpy.GMCModel):
    """estimate_gmc scores records with the picks joined and both steps' skips listed."""
    with np.load(TF_REFERENCE_FFP) as npz:
        ref = dict(npz)
    ref_df = pd.DataFrame(
        np.hstack([ref["raw_scalar"], ref["raw_snr"]]),
        columns=[*model.scalar_names, *gmc_numpy.SNR_FEATURE_NAMES],
        index=ref["record_id"],
    ).assign(score=ref["score"])
    record_ids = ["2025p985153_FAHS_HN_21", "2025p985153_FXBS_HN_20"]
    feature_dfs = {
        comp: ref_df.loc[[f"{rec}_{comp}" for rec in record_ids]]
        .drop(columns="score")
        .set_axis(pd.Index(record_ids, name="record_id"))
        .assign(event_id="2025p985153", station=["FAHS", "FXBS"])
        for comp in "XYZ"
    }
    picks_df = pd.DataFrame(
        {"record_id": record_ids, "p_wave_ix": [3190, 3278], "s_wave_ix": [6082, 5732]}
    )
    bad_record = pd.DataFrame({"record_id": ["bad"], "reason": ["Invalid mseed file"]})

    monkeypatch.setattr(gmc_estimate, "gather_inventories", lambda *args: None)
    monkeypatch.setattr(
        phase_estimate,
        "estimate_p_wave",
        lambda *args, **kwargs: (picks_df, bad_record),
    )
    monkeypatch.setattr(
        run_gmc,
        "extract_batch_features",
        lambda *args: (feature_dfs, bad_record.assign(reason="empty")),
    )
    results_df, features_df, skipped_df = gmc_estimate.estimate_gmc(
        [Path(f"{rec}.mseed") for rec in [*record_ids, "bad"]]
    )

    assert list(results_df["record_id"]) == [rec for rec in record_ids for _ in "XYZ"]
    assert list(results_df["component"]) == list("XYZ") * 2
    expected = ref_df.loc[results_df["record_id"] + "_" + results_df["component"]]
    np.testing.assert_allclose(results_df["score"], expected["score"], rtol=1e-5)
    assert list(results_df["p_wave_ix"]) == [3190] * 3 + [3278] * 3
    assert len(features_df) == 6 and set(features_df["component"]) == set("XYZ")
    assert list(skipped_df["step"]) == ["phase_arrival", "gmc"]


def sensitivity_only_record(
    tmp_path: Path, components: tuple[tuple[str, float, float], ...]
) -> tuple[Path, Stream]:
    """
    Write a synthetic HN record whose station xml has a sensitivity but no poles/zeros

    Parameters
    ----------
    tmp_path : Path
        Directory for the mseed and NET.STA.xml files
    components : tuple[tuple[str, float, float], ...]
        Channel letter, azimuth and dip of each component

    Returns
    -------
    Path
        The mseed file
    Stream
        The raw stream in counts
    """
    start = UTCDateTime(2025, 1, 1)
    channels = []
    for comp, azimuth, dip in components:
        response = Response(
            instrument_sensitivity=InstrumentSensitivity(
                SENSITIVITY, 1.0, "M/S**2", "COUNTS"
            ),
            response_stages=[ResponseStage(1, SENSITIVITY, 1.0, "M/S**2", "COUNTS")],
        )
        channels.append(
            Channel(
                f"HN{comp}",
                "20",
                -43.5,
                172.6,
                0.0,
                0.0,
                azimuth=azimuth,
                dip=dip,
                sample_rate=100.0,
                response=response,
                start_date=start - 86400,
            )
        )
    station = Station(
        "TEST", -43.5, 172.6, 0.0, channels=channels, start_date=start - 86400
    )
    Inventory(networks=[Network("NZ", stations=[station])]).write(
        str(tmp_path / "NZ.TEST.xml"), format="STATIONXML"
    )

    rng = np.random.default_rng(0)
    st = Stream(
        [
            Trace(
                (rng.normal(size=4000) * 1000).astype(np.float32),
                header={
                    "network": "NZ",
                    "station": "TEST",
                    "location": "20",
                    "channel": f"HN{comp}",
                    "starttime": start,
                    "delta": 0.01,
                },
            )
            for comp, *_ in components
        ]
    )
    mseed_ffp = tmp_path / "2025p000001_TEST_HN_20.mseed"
    st.write(str(mseed_ffp), format="MSEED")
    return mseed_ffp, st


def test_sensitivity_only_response(tmp_path: Path):
    """A response without poles/zeros falls back to remove_sensitivity."""
    _, st = sensitivity_only_record(tmp_path, (("Z", 0.0, -90.0),))
    inventory = features.load_inventory(tmp_path / "NZ.TEST.xml")
    processed = waveform_manipulation.initial_preprocessing(
        st.copy(), apply_taper=False, apply_zero_padding=False, inventory=inventory
    )
    raw = st[0].data.astype(np.float64)
    expected = signal.detrend(raw, type="linear") / (
        SENSITIVITY * cfg.Config().get_value("g")
    )
    np.testing.assert_allclose(processed[0].data, expected, rtol=1e-4, atol=1e-9)


def test_load_record_rotates_to_east_north(tmp_path: Path):
    """load_record gives E, N and Z acceleration in g from 1/2 channels."""
    mseed_ffp, st = sensitivity_only_record(
        tmp_path, (("Z", 0.0, -90.0), ("1", 90.0, 0.0), ("2", 0.0, 0.0))
    )
    acc_e, acc_n, acc_z, dt = features.load_record(mseed_ffp, tmp_path)
    scale = SENSITIVITY * cfg.Config().get_value("g")
    for acc, comp in ((acc_e, "1"), (acc_n, "2"), (acc_z, "Z")):
        raw = st.select(component=comp)[0].data.astype(np.float64)
        expected = signal.detrend(raw / scale, type="linear")
        np.testing.assert_allclose(acc, expected, rtol=1e-4, atol=1e-9)
    assert dt == 0.01


def test_load_record_missing_xml(tmp_path: Path):
    """A record without a station xml is skipped as missing_response."""
    mseed_ffp, _ = sensitivity_only_record(tmp_path, (("Z", 0.0, -90.0),))
    with pytest.raises(features.GMCFeatureError) as err:
        features.load_record(mseed_ffp, tmp_path / "no_xml")
    assert err.value.reason == features.GMCSkipReason.MISSING_RESPONSE
