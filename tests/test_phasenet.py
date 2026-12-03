"""Tests that the NumPy PhaseNet reproduces the GMC PhaseNet fork (TensorFlow) outputs."""

from pathlib import Path

import numpy as np
import pytest

from nzgmdb.phase_arrival import phasenet_numpy, run_phasenet

# Two records (50 and 200 sps) captured from process_mseed, with the fork's picks and probabilities
REFERENCE_FFP = Path(__file__).parent / "phasenet_fork_reference.npz"


def load_reference() -> list[dict]:
    """Load the reference records as a list of dicts."""
    with np.load(REFERENCE_FFP) as npz:
        ref = dict(npz)
    n_records = len({k.split("_")[0] for k in ref})
    return [
        {k.split("_", 1)[1]: v for k, v in ref.items() if k.startswith(f"r{i}_")}
        for i in range(n_records)
    ]


@pytest.mark.parametrize("record", load_reference(), ids=lambda r: str(r["record_id"]))
def test_run_phase_net_matches_fork(record: dict):
    """Picks and probability series match the fork, including the re-sample to 100 Hz."""
    p_ix, s_ix, p_series, s_series, p_prob, s_prob = run_phasenet.run_phase_net(
        record["x"], float(record["dt"]), return_prob_series=True
    )
    assert p_ix == record["pix"]
    assert s_ix == record["six"]
    np.testing.assert_allclose(p_series, record["p"], atol=1e-4)
    np.testing.assert_allclose(s_series, record["s"], atol=1e-4)
    assert p_prob == pytest.approx(record["p"].max(), abs=1e-4)
    assert s_prob == pytest.approx(record["s"].max(), abs=1e-4)


def test_probabilities_sum_to_one():
    """Noise, P and S probabilities sum to one at every sample, for any record length."""
    model = phasenet_numpy.PhaseNet2018()
    rng = np.random.default_rng(0)
    for n_samples in [7, 1001, 3000, 4097]:
        probs = model.predict(phasenet_numpy.normalise(rng.normal(size=(n_samples, 3))))
        assert probs.shape == (n_samples, 3)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_normalise_dead_channel():
    """A dead (all zero) channel is left at zero and the others are scaled up, as in the fork."""
    rng = np.random.default_rng(1)
    data = rng.normal(size=(500, 3))
    data[:, 0] = 0.0
    out = phasenet_numpy.normalise(data)
    assert np.all(out[:, 0] == 0)
    np.testing.assert_allclose(out[:, 1:].std(axis=0), 1.5, rtol=1e-6)
