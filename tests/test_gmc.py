"""Tests for the NumPy GMC model and feature extraction against gm_classifier outputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy.signal.konnoohmachismoothing import calculate_smoothing_matrix

from nzgmdb.gmc import features, gmc_numpy
from nzgmdb.scripts import run_gmc

# Raw features of 30 records (90 components) and the TensorFlow model outputs
TF_REFERENCE_FFP = Path(__file__).parent / "gmc_tf_reference.npz"
# A synthetic record and its features from gm_classifier compute_channel_features
FEATURES_REFERENCE_FFP = Path(__file__).parent / "gmc_features_reference.npz"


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
