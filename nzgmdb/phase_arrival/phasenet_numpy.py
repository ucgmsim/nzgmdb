"""
NumPy-only inference for the original PhaseNet model (Zhu & Beroza 2019, weights 190703-214543).

Mirrors the TensorFlow U-Net used by the GMC PhaseNet fork, including TF 'same' padding,
so the probabilities match the fork. Architecture port based on phasenet-pytorch
(https://pypi.org/project/phasenet/, MIT licence, Weiqiang Zhu).
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DEFAULT_WEIGHTS_FFP = Path(__file__).parent / "phasenet2018.npz"
DEPTHS = 5
KERNEL = 7
STRIDE = 4
BN_EPS = 1e-3


class PhaseNet2018:
    """
    Original PhaseNet U-Net with batch norm folded into the conv weights.

    Parameters
    ----------
    weights_ffp : Path, optional
        Path to the .npz weights file, by default DEFAULT_WEIGHTS_FFP
    """

    def __init__(  # noqa: D107  # numpydoc ignore=GL08
        self, weights_ffp: Path = DEFAULT_WEIGHTS_FFP
    ):
        with np.load(weights_ffp) as npz:
            w = dict(npz)
        self.input_conv = self._fold(w, "input_conv", "input_bn")
        self.down1 = [
            self._fold(w, f"down_conv1.{d}", f"down_bn1.{d}") for d in range(DEPTHS)
        ]
        self.down3 = [
            self._fold(w, f"down_conv3.{d}", f"down_bn3.{d}") for d in range(DEPTHS - 1)
        ]
        self.up0 = [
            self._fold(w, f"up_conv0.{i}", f"up_bn0.{i}", transposed=True)
            for i in range(DEPTHS - 1)
        ]
        self.up1 = [
            self._fold(w, f"up_conv1.{i}", f"up_bn1.{i}") for i in range(DEPTHS - 1)
        ]
        self.output_conv = (w["output_conv.weight"][:, :, 0, 0], w["output_conv.bias"])

    @staticmethod
    def _fold(
        w: Mapping[str, np.ndarray], conv: str, bn: str, transposed: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fold a batch norm layer into the preceding conv

        Parameters
        ----------
        w : Mapping[str, np.ndarray]
            Weights by layer name
        conv : str
            Conv layer name
        bn : str
            Batch norm layer name
        transposed : bool, optional
            True for a transposed conv (weight shape in, out, 1, K), by default False

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Kernel (out, in, K) and bias (out,)
        """
        kernel = w[f"{conv}.weight"][:, :, 0, :]
        if transposed:
            kernel = kernel.transpose(1, 0, 2)
        bias = w.get(f"{conv}.bias", np.zeros(kernel.shape[0], dtype=kernel.dtype))
        scale = w[f"{bn}.weight"] / np.sqrt(w[f"{bn}.running_var"] + BN_EPS)
        kernel = kernel * scale[:, None, None]
        bias = (bias - w[f"{bn}.running_mean"]) * scale + w[f"{bn}.bias"]
        return kernel.astype(np.float32), bias.astype(np.float32)

    @staticmethod
    def _conv(
        x: np.ndarray,
        layer: tuple,
        stride: int = 1,
        pad: tuple = (KERNEL // 2, KERNEL // 2),
    ) -> np.ndarray:
        """
        1-D convolution with ReLU, x of shape (channels, nt)

        Parameters
        ----------
        x : np.ndarray
            Input of shape (channels, nt)
        layer : tuple
            Kernel (out, in, K) and bias (out,)
        stride : int, optional
            Stride along time, by default 1
        pad : tuple, optional
            Left and right zero padding, by default (K // 2, K // 2)

        Returns
        -------
        np.ndarray
            Output of shape (out, nt_out)
        """
        kernel, bias = layer
        windows = sliding_window_view(np.pad(x, ((0, 0), pad)), KERNEL, axis=1)[
            :, ::stride
        ]
        out = np.einsum("ctk,ock->ot", windows, kernel, optimize=True) + bias[:, None]
        return np.maximum(out, 0)

    @staticmethod
    def _deconv(x: np.ndarray, layer: tuple) -> np.ndarray:
        """
        Transposed 1-D convolution with ReLU and TF 'same' cropping

        Parameters
        ----------
        x : np.ndarray
            Input of shape (channels, nt)
        layer : tuple
            Kernel (out, in, K) and bias (out,)

        Returns
        -------
        np.ndarray
            Output of shape (out, nt * STRIDE)
        """
        kernel, bias = layer
        nt = x.shape[1]
        contrib = np.einsum("ct,ock->okt", x, kernel, optimize=True)
        out = np.zeros((kernel.shape[0], (nt - 1) * STRIDE + KERNEL), dtype=np.float32)
        for k in range(KERNEL):
            out[:, k : k + STRIDE * nt : STRIDE] += contrib[:, k, :]
        crop = (KERNEL - STRIDE) // 2
        out = out[:, crop : crop + nt * STRIDE] + bias[:, None]
        return np.maximum(out, 0)

    def predict(self, data: np.ndarray) -> np.ndarray:
        """
        Noise, P and S probabilities for a single 3-component record at 100 Hz

        Parameters
        ----------
        data : np.ndarray
            Input of shape (nt, 3), components ordered (E/1, N/2, Z), already normalised

        Returns
        -------
        np.ndarray
            Probabilities of shape (nt, 3) for noise, P and S
        """
        net = self._conv(data.T.astype(np.float32), self.input_conv)

        skips = []
        for d in range(DEPTHS):
            net = self._conv(net, self.down1[d])
            skips.append(net)
            if d < DEPTHS - 1:
                # TF 'same' padding for a strided conv
                r = net.shape[1] % STRIDE
                total = KERNEL - STRIDE if r == 0 else max(KERNEL - r, 0)
                net = self._conv(
                    net, self.down3[d], STRIDE, (total // 2, total - total // 2)
                )

        for i, d in enumerate(range(DEPTHS - 2, -1, -1)):
            net = self._deconv(net, self.up0[i])
            skip = skips[d]
            crop = (net.shape[1] - skip.shape[1]) // 2
            net = np.concatenate([skip, net[:, crop : crop + skip.shape[1]]], axis=0)
            net = self._conv(net, self.up1[i])

        kernel, bias = self.output_conv
        logits = kernel @ net + bias[:, None]
        logits -= logits.max(axis=0, keepdims=True)
        probs = np.exp(logits)
        return (probs / probs.sum(axis=0, keepdims=True)).T


def normalise(x: np.ndarray) -> np.ndarray:
    """
    Demean and scale each component by its own std (PhaseNet training convention)

    Parameters
    ----------
    x : np.ndarray
        Window of shape (nt, 3)

    Returns
    -------
    np.ndarray
        Normalised window
    """
    x = x - x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    nonzero = np.count_nonzero(std)
    std[std == 0] = 1.0
    x = x / std
    if 0 < nonzero < 3:
        x *= 3.0 / nonzero
    return x


def predict_windowed(
    model: PhaseNet2018, data: np.ndarray, window: int | None = 3000
) -> np.ndarray:
    """
    Probabilities over a full record using 50 % overlapping windows

    Parameters
    ----------
    model : PhaseNet2018
        Loaded model
    data : np.ndarray
        Record of shape (nt, 3) at 100 Hz
    window : int | None, optional
        Window length in samples (30 s), None for one full-record pass, by default 3000

    Returns
    -------
    np.ndarray
        Probabilities of shape (nt, 3)
    """
    nt = data.shape[0]
    if window is None or nt <= window:
        return model.predict(normalise(data))
    stride = window // 2
    starts = list(range(0, nt - window + 1, stride))
    if starts[-1] != nt - window:
        starts.append(nt - window)
    acc = np.zeros((nt, 3))
    count = np.zeros((nt, 1))
    for s in starts:
        acc[s : s + window] += model.predict(normalise(data[s : s + window]))
        count[s : s + window] += 1
    return acc / count


class PickSource:
    """Labels for where a P-wave pick came from."""

    PHASENET = "phasenet"
    PHASENET_LOW_PROB = "phasenet_low_prob"
    PTIME_EST = "ptime_est"
    PHASENET_FIRST_PEAK = "phasenet_first_peak"
    PHASENET_ARGMAX = "phasenet_argmax"
    BYPASS = "bypass"


def mask_edges(prob: np.ndarray, edge: int = 100) -> np.ndarray:
    """
    Copy of a probability series with the record edges set to zero

    PhaseNet often gives a false P peak in the first second of a record, so the
    first and last `edge` samples are ignored when picking.

    Parameters
    ----------
    prob : np.ndarray
        Probability series
    edge : int, optional
        Samples to zero at each end (1 s at 100 Hz), by default 100

    Returns
    -------
    np.ndarray
        Masked copy of the series (unmasked if the record is too short)
    """
    prob = prob.copy()
    if len(prob) > 4 * edge:
        prob[:edge] = 0
        prob[-edge:] = 0
    return prob


def local_peaks(prob: np.ndarray, threshold: float, kernel: int = 101) -> np.ndarray:
    """
    Indices of local maxima (within `kernel` samples) at or above a threshold

    Parameters
    ----------
    prob : np.ndarray
        Probability series
    threshold : float
        Minimum peak probability
    kernel : int, optional
        Width for the local-maximum test (about 1 s at 100 Hz), by default 101

    Returns
    -------
    np.ndarray
        Sorted peak indices
    """
    local_max = sliding_window_view(
        np.pad(prob, kernel // 2, constant_values=-1), kernel
    ).max(axis=1)
    return np.flatnonzero((prob == local_max) & (prob >= threshold))


def pick_p_wave(
    p_prob: np.ndarray,
    ref_ix: float | None = None,
    threshold: float = 0.3,
    low_threshold: float = 0.1,
    gate: int = 500,
    edge: int = 100,
) -> tuple[int, str]:
    """
    Pick the P-wave using PhaseNet peaks guided by a reference (theoretical) arrival

    1. Candidates are local P peaks >= `threshold` outside the record edges.
    2. The candidate nearest `ref_ix` within +-`gate` samples is taken (ties go to the higher probability).
    3. Otherwise the highest P probability within +-`gate` of `ref_ix` is taken if >= `low_threshold`.
    4. Otherwise the reference arrival itself is used.
    Without a usable reference the first candidate peak (or the masked argmax) is used.

    Parameters
    ----------
    p_prob : np.ndarray
        P probability series at 100 Hz
    ref_ix : float, optional
        Reference P arrival as a 100 Hz sample index (e.g. from ptime_est), by default None
    threshold : float, optional
        Minimum probability for a candidate peak, by default 0.3
    low_threshold : float, optional
        Minimum probability for a pick inside the reference window, by default 0.1
    gate : int, optional
        Half-width of the reference window in samples (5 s at 100 Hz), by default 500
    edge : int, optional
        Samples ignored at each end of the record (1 s at 100 Hz), by default 100

    Returns
    -------
    int
        P-wave index at 100 Hz
    str
        Pick source, one of the PickSource labels
    """
    prob = mask_edges(p_prob, edge)
    peaks = local_peaks(prob, threshold)
    first = int(peaks[0]) if len(peaks) else int(np.argmax(prob))

    if ref_ix is None or not np.isfinite(ref_ix) or not 0 <= ref_ix < len(prob):
        return first, PickSource.PHASENET_FIRST_PEAK

    # Nearest candidate peak to the reference arrival
    distance = np.abs(peaks - ref_ix)
    near = distance <= gate
    if near.any():
        order = np.lexsort((-prob[peaks[near]], distance[near]))
        return int(peaks[near][order[0]]), PickSource.PHASENET

    # Weaker PhaseNet signal inside the reference window
    start = int(max(0, np.floor(ref_ix - gate)))
    end = int(min(len(prob), np.ceil(ref_ix + gate) + 1))
    window_ix = start + int(np.argmax(prob[start:end]))
    if prob[window_ix] >= low_threshold:
        return window_ix, PickSource.PHASENET_LOW_PROB

    return min(int(np.round(ref_ix)), len(prob) - 1), PickSource.PTIME_EST


def pick_s_wave(s_prob: np.ndarray, p_ix: int, edge: int = 100) -> int:
    """
    Pick the S-wave as the highest S probability after the P-wave pick

    Parameters
    ----------
    s_prob : np.ndarray
        S probability series at 100 Hz
    p_ix : int
        P-wave index at 100 Hz
    edge : int, optional
        Samples ignored at each end of the record (1 s at 100 Hz), by default 100

    Returns
    -------
    int
        S-wave index at 100 Hz
    """
    prob = mask_edges(s_prob, edge)
    if p_ix + 1 >= len(prob):
        return int(np.argmax(prob))
    return p_ix + 1 + int(np.argmax(prob[p_ix + 1 :]))
