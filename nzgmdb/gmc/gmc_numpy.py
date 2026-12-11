"""
NumPy-only inference for the GMC quality and Fmin model (gm_classifier, Dupuis et al. 2023).

Mirrors the Keras model from the gm_classifier repository layer by layer. The saved model
has no dropout layers, so the output is deterministic and matches the TensorFlow model.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS_FFP = Path(__file__).parent / "gmc_model.npz"

# SNR input frequencies (100 log spaced values between 0.01 and 25 Hz)
SNR_FREQS = np.logspace(np.log(0.01), np.log(25), 100, base=np.e)
SNR_FEATURE_NAMES = [f"snr_value_{freq:.3f}" for freq in SNR_FREQS]

SELU_ALPHA = 1.6732632423543772
SELU_SCALE = 1.0507009873554805


def selu(x: np.ndarray) -> np.ndarray:
    """
    SELU activation

    Parameters
    ----------
    x : np.ndarray
        Input values

    Returns
    -------
    np.ndarray
        Activated values
    """
    return SELU_SCALE * np.where(x > 0, x, SELU_ALPHA * np.expm1(np.minimum(x, 0)))


def elu(x: np.ndarray) -> np.ndarray:
    """
    ELU activation (alpha = 1)

    Parameters
    ----------
    x : np.ndarray
        Input values

    Returns
    -------
    np.ndarray
        Activated values
    """
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


def sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Logistic sigmoid

    Parameters
    ----------
    x : np.ndarray
        Input values

    Returns
    -------
    np.ndarray
        Activated values
    """
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def fmin_act(x: np.ndarray) -> np.ndarray:
    """
    Fmin output activation, 3.16 ** (x - 2) clipped to [0.01, 10] Hz

    Parameters
    ----------
    x : np.ndarray
        Input values

    Returns
    -------
    np.ndarray
        Fmin values in Hz
    """
    return np.clip(3.16 ** (x - 2), 0.01, 10.0)


def conv1d_same(x: np.ndarray, kernel: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """
    1D convolution with stride 1 and TF 'same' padding

    Parameters
    ----------
    x : np.ndarray
        Input of shape (n, steps, in_channels)
    kernel : np.ndarray
        Kernel of shape (k, in_channels, out_channels)
    bias : np.ndarray
        Bias of shape (out_channels,)

    Returns
    -------
    np.ndarray
        Output of shape (n, steps, out_channels)
    """
    k = kernel.shape[0]
    left = (k - 1) // 2
    x_pad = np.pad(x, ((0, 0), (left, k - 1 - left), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, k, axis=1)
    # windows shape (n, steps, in, k)
    return np.einsum("nsik,kio->nso", windows, kernel) + bias


def max_pool1d(x: np.ndarray, pool: int = 2) -> np.ndarray:
    """
    1D max pooling with 'valid' padding

    Parameters
    ----------
    x : np.ndarray
        Input of shape (n, steps, channels)
    pool : int, optional
        Pool size and stride, by default 2

    Returns
    -------
    np.ndarray
        Output of shape (n, steps // pool, channels)
    """
    n_steps = x.shape[1] // pool
    return x[:, : n_steps * pool].reshape(x.shape[0], n_steps, pool, -1).max(axis=2)


def lstm(
    x: np.ndarray, kernel: np.ndarray, recurrent_kernel: np.ndarray, bias: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Keras LSTM (tanh / sigmoid, gate order i, f, c, o) over the time axis

    Parameters
    ----------
    x : np.ndarray
        Input of shape (n, steps, features)
    kernel : np.ndarray
        Input kernel of shape (features, 4 * units)
    recurrent_kernel : np.ndarray
        Recurrent kernel of shape (units, 4 * units)
    bias : np.ndarray
        Bias of shape (4 * units,)

    Returns
    -------
    np.ndarray
        Hidden state at every step, shape (n, steps, units)
    np.ndarray
        Final hidden state, shape (n, units)
    np.ndarray
        Final cell state, shape (n, units)
    """
    n, n_steps, _ = x.shape
    units = recurrent_kernel.shape[0]
    x_proj = x @ kernel + bias
    h = np.zeros((n, units))
    c = np.zeros((n, units))
    outputs = np.empty((n, n_steps, units))
    for step in range(n_steps):
        z = x_proj[:, step] + h @ recurrent_kernel
        i, f, g, o = np.split(z, 4, axis=1)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
        outputs[:, step] = h
    return outputs, h, c


class GMCModel:
    """
    GMC model: scalar features and SNR series to quality score, Fmin and multi-event score.

    Parameters
    ----------
    weights_ffp : Path, optional
        Path to the .npz weights file, by default DEFAULT_WEIGHTS_FFP
    """

    def __init__(  # noqa: D107  # numpydoc ignore=GL08
        self, weights_ffp: Path = DEFAULT_WEIGHTS_FFP
    ):
        with np.load(weights_ffp) as npz:
            self.w = {
                key: value.astype(np.float64) if value.dtype.kind == "f" else value
                for key, value in npz.items()
            }
        self.scalar_names = [str(name) for name in self.w["scalar_names"]]

    def _dense(self, x: np.ndarray, name: str) -> np.ndarray:
        """
        Dense layer without activation

        Parameters
        ----------
        x : np.ndarray
            Input of shape (n, features)
        name : str
            Layer name

        Returns
        -------
        np.ndarray
            Output of shape (n, units)
        """
        return x @ self.w[f"{name}.kernel"] + self.w[f"{name}.bias"]

    def _bi_lstm(self, x: np.ndarray, name: str) -> tuple[np.ndarray, list[np.ndarray]]:
        """
        Bidirectional LSTM with concat merge

        Parameters
        ----------
        x : np.ndarray
            Input of shape (n, steps, features)
        name : str
            Layer name

        Returns
        -------
        np.ndarray
            Forward and backward sequences, shape (n, steps, 2 * units)
        list[np.ndarray]
            Final states [fwd_h, fwd_c, bwd_h, bwd_c]
        """
        fwd_seq, fwd_h, fwd_c = lstm(
            x,
            *(
                self.w[f"{name}.fwd.{k}"]
                for k in ("kernel", "recurrent_kernel", "bias")
            ),
        )
        bwd_seq, bwd_h, bwd_c = lstm(
            x[:, ::-1],
            *(
                self.w[f"{name}.bwd.{k}"]
                for k in ("kernel", "recurrent_kernel", "bias")
            ),
        )
        return np.concatenate([fwd_seq, bwd_seq[:, ::-1]], axis=2), [
            fwd_h,
            fwd_c,
            bwd_h,
            bwd_c,
        ]

    def predict(
        self, scalar: np.ndarray, snr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict the quality score, Fmin and multi-event score

        Parameters
        ----------
        scalar : np.ndarray
            Raw scalar features in the order of scalar_names, shape (n, 29)
        snr : np.ndarray
            Raw SNR values at SNR_FREQS, shape (n, 100)

        Returns
        -------
        np.ndarray
            Quality score [0-1], shape (n,)
        np.ndarray
            Fmin in Hz, shape (n,)
        np.ndarray
            Multiple earthquake score [0-1], shape (n,)
        """
        # Standardise the scalar features and take the log of the SNR
        x_scalar = (scalar - self.w["scalar_mu"]) / self.w["scalar_sigma"]
        x_snr = np.log(snr)[..., np.newaxis]

        # Scalar branch
        x_scalar = selu(self._dense(x_scalar, "dense"))
        x_scalar = selu(self._dense(x_scalar, "dense_1"))

        # SNR branch: 2 conv + pool layers, then 3 bidirectional LSTMs
        for name in ("conv1d", "conv1d_1"):
            x_snr = max_pool1d(
                elu(
                    conv1d_same(x_snr, self.w[f"{name}.kernel"], self.w[f"{name}.bias"])
                )
            )
        x_snr, _ = self._bi_lstm(x_snr, "bidirectional")
        x_snr, _ = self._bi_lstm(x_snr, "bidirectional_1")
        _, states = self._bi_lstm(x_snr, "bidirectional_2")

        # Combined and output heads
        x = selu(self._dense(np.concatenate([x_scalar, *states], axis=1), "dense_2"))
        score = sigmoid(self._dense(selu(self._dense(x, "dense_3")), "score"))
        fmin = fmin_act(self._dense(selu(self._dense(x, "dense_4")), "fmin"))
        multi = sigmoid(self._dense(selu(self._dense(x, "dense_5")), "multi"))
        return score[:, 0], fmin[:, 1], multi[:, 0]

    def predict_df(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict for a feature dataframe and return the gmc_predictions columns

        Parameters
        ----------
        feature_df : pd.DataFrame
            Features per record component, indexed by record_id with component suffix
            (e.g. 2026p886116_DCZ_HH_10_X), with event_id and station columns

        Returns
        -------
        pd.DataFrame
            Predictions with record_id, score_mean, score_std, fmin_mean, fmin_std,
            multi_mean, multi_std, record, component, station and event_id columns
        """
        if feature_df.empty:
            score = fmin = multi = np.empty(0)
        else:
            score, fmin, multi = self.predict(
                feature_df[self.scalar_names].to_numpy(dtype=np.float64),
                feature_df[SNR_FEATURE_NAMES].to_numpy(dtype=np.float64),
            )
        record_ids = feature_df.index.astype(str)
        record_comp = record_ids.str.rsplit("_", n=1)
        # The model is deterministic, so the std over repeated predictions is 0
        return pd.DataFrame(
            {
                "record_id": record_ids,
                "score_mean": score,
                "score_std": 0.0,
                "fmin_mean": fmin,
                "fmin_std": 0.0,
                "multi_mean": multi,
                "multi_std": 0.0,
                "record": record_comp.str[0],
                "component": record_comp.str[-1],
                "station": feature_df["station"].astype(str).to_numpy(),
                "event_id": feature_df["event_id"].astype(str).to_numpy(),
            }
        )
