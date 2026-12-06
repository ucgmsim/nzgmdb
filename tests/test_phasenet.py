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
        record["x"], float(record["dt"]), return_prob_series=True, pick_method="argmax"
    )[:6]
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


@pytest.mark.parametrize("record", load_reference(), ids=lambda r: str(r["record_id"]))
def test_ptime_est_pick_on_clear_record(record: dict):
    """On a clear record a nearby reference arrival keeps the fork's P pick."""
    dt = float(record["dt"])
    p_ix, s_ix, *_, p_source = run_phasenet.run_phase_net(
        record["x"], dt, return_prob_series=True, p_ref_time=record["pix"] * dt + 1.5
    )
    assert p_source == phasenet_numpy.PickSource.PHASENET
    assert abs(p_ix - record["pix"]) * dt <= 0.05
    assert s_ix > p_ix


def gaussian_peaks(n_samples: int, peaks: list[tuple[int, float]]) -> np.ndarray:
    """Synthetic probability series with Gaussian peaks at (index, height)."""
    t = np.arange(n_samples)
    prob = np.zeros(n_samples)
    for ix, height in peaks:
        prob = np.maximum(prob, height * np.exp(-0.5 * ((t - ix) / 20) ** 2))
    return prob


@pytest.mark.parametrize(
    "peaks, ref_ix, expected_ix, expected_source",
    [
        # Start-of-record spike is ignored, first real peak taken without a reference
        ([(30, 0.9), (1500, 0.6)], None, 1500, "phasenet_first_peak"),
        # Nearest peak to the reference wins over a stronger later peak
        ([(1500, 0.5), (4000, 0.95)], 1450, 1500, "phasenet"),
        # Equal distance: the higher probability wins
        ([(1400, 0.4), (1600, 0.8)], 1500, 1600, "phasenet"),
        # No peak >= 0.3 near the reference, a weaker one inside the window is used
        ([(1500, 0.15), (4000, 0.9)], 1600, 1500, "phasenet_low_prob"),
        # Nothing usable near the reference, the reference itself is used
        ([(4000, 0.9)], 2000, 2000, "ptime_est"),
        # Reference outside the record falls back to the first peak
        ([(1500, 0.6)], -300, 1500, "phasenet_first_peak"),
    ],
)
def test_pick_p_wave(
    peaks: list[tuple[int, float]],
    ref_ix: float | None,
    expected_ix: int,
    expected_source: str,
):
    """Each branch of the reference-guided P pick."""
    prob = gaussian_peaks(6000, peaks)
    p_ix, source = phasenet_numpy.pick_p_wave(prob, ref_ix)
    assert p_ix == expected_ix
    assert source == expected_source


def test_pick_s_wave_after_p():
    """The S pick is the highest S probability after the P pick."""
    prob = gaussian_peaks(6000, [(1000, 0.9), (2500, 0.7)])
    assert phasenet_numpy.pick_s_wave(prob, 1500) == 2500


def test_pick_phases_methods():
    """argmax reproduces the pre-4p4 picks and unknown methods raise."""
    probs = np.zeros((6000, 3))
    probs[:, 1] = gaussian_peaks(6000, [(30, 0.9), (1500, 0.6)])
    probs[:, 2] = gaussian_peaks(6000, [(1000, 0.95), (2500, 0.7)])
    assert run_phasenet.pick_phases(probs, pick_method="argmax")[:2] == (30, 1000)
    assert run_phasenet.pick_phases(probs, p_ref_time=14.0)[:2] == (1500, 2500)
    with pytest.raises(ValueError):
        run_phasenet.pick_phases(probs, pick_method="unknown")
