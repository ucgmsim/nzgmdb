"""Tests for the NumPy PhaseNet, the 100 Hz resample and the P and S pick rules."""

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


def fork_resample(x: np.ndarray, dt: float) -> np.ndarray:
    """Linear interpolation to 100 Hz, as done before the move to polyphase resampling."""
    t = np.arange(x.shape[0]) * dt
    t_new = np.arange(t.max() / 0.01) * 0.01
    return np.stack([np.interp(t_new, t, x[:, c]) for c in range(3)], axis=1)


@pytest.mark.parametrize("record", load_reference(), ids=lambda r: str(r["record_id"]))
def test_network_matches_fork(record: dict):
    """Full-record probabilities and argmax picks match the TensorFlow fork on the same input."""
    dt = float(record["dt"])
    x100 = fork_resample(record["x"][0], dt)
    probs = phasenet_numpy.PhaseNet2018().predict(phasenet_numpy.normalise(x100))
    np.testing.assert_allclose(probs[:, 1], record["p"], atol=1e-4)
    np.testing.assert_allclose(probs[:, 2], record["s"], atol=1e-4)
    p_ix, s_ix, _ = run_phasenet.pick_phases(probs, pick_method="argmax")
    assert round(p_ix * 0.01 / dt) == record["pix"]
    assert round(s_ix * 0.01 / dt) == record["six"]


@pytest.mark.parametrize("sps", [50, 100, 200])
def test_resample_to_phasenet(sps: int):
    """Resampling keeps the signal band and timing and removes energy above 50 Hz."""
    dt = 1 / sps
    t = np.arange(20 * sps) * dt
    keep = np.sin(2 * np.pi * 5 * t)
    alias = 0.5 * np.sin(2 * np.pi * 70 * t) if sps == 200 else 0
    x = np.stack([keep + alias] * 3, axis=1)
    out = run_phasenet.resample_to_phasenet(x, dt)
    assert out.shape == (20 * 100, 3)
    # Away from the record ends, the 100 Hz output is the 5 Hz sine with no 70 Hz alias
    t100 = np.arange(out.shape[0]) * 0.01
    inner = slice(100, -100)
    np.testing.assert_allclose(
        out[inner, 0], np.sin(2 * np.pi * 5 * t100)[inner], atol=0.02
    )


def test_windowed_matches_full_pass_on_short_record():
    """Records of 30 s or less get a single full-record pass."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(2500, 3))
    model = phasenet_numpy.PhaseNet2018()
    np.testing.assert_allclose(
        run_phasenet.predict_probs(x[np.newaxis])[0],
        model.predict(phasenet_numpy.normalise(x)),
    )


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
    """On a clear record a nearby reference arrival gives the fork's P pick (within 0.1 s)."""
    dt = float(record["dt"])
    p_ix, s_ix, *_, p_source = run_phasenet.run_phase_net(
        record["x"], dt, return_prob_series=True, p_ref_time=record["pix"] * dt + 1.5
    )
    assert p_source == phasenet_numpy.PickSource.PHASENET
    assert abs(p_ix - record["pix"]) * dt <= 0.1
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
        # Reference in the last half sample is clipped to the last index
        ([(1500, 0.9)], 5999.7, 5999, "ptime_est"),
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
    """argmax reproduces the v4.4 picks and unknown methods raise."""
    probs = np.zeros((6000, 3))
    probs[:, 1] = gaussian_peaks(6000, [(30, 0.9), (1500, 0.6)])
    probs[:, 2] = gaussian_peaks(6000, [(1000, 0.95), (2500, 0.7)])
    assert run_phasenet.pick_phases(probs, pick_method="argmax")[:2] == (30, 1000)
    assert run_phasenet.pick_phases(probs, p_ref_time=14.0)[:2] == (1500, 2500)
    with pytest.raises(ValueError):
        run_phasenet.pick_phases(probs, pick_method="unknown")
