"""
GMC feature extraction for a three component mseed record.

Port of the gm_classifier feature extraction (scalar, SNR, malfunction and multiple
earthquake features) so it runs in the NZGMDB environment. Feature values match the
gm_classifier version for the same record, phase picks and Konno-Ohmachi matrices.
"""

import math
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import Inventory, Stream, UTCDateTime, read, read_inventory
from obspy.signal.konnoohmachismoothing import calculate_smoothing_matrix
from scipy import signal
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import interp1d

from nzgmdb.data_processing import waveform_manipulation
from nzgmdb.gmc import gmc_numpy
from nzgmdb.phase_arrival import run_phasenet

G = 9.80665
KONNO_MATRIX_FILENAME_TEMPLATE = "KO_{}.npy"
# Default sizes made by generate_ko_matrices, covering ~327 s after the P pick at 200 Hz
# (add 65536 with --sizes for longer records)
KO_MATRIX_SIZES = (512, 1024, 2048, 4096, 8192, 16384, 32768)


class GMCSkipReason(StrEnum):
    """Reasons a record has no GMC features, as written to gmc_skipped_records.csv."""

    COMPONENTS_LENGTHS = "components_lengths"
    RECORD_DURATION = "record_duration"
    DT = "dt"
    MISSING_COMPONENTS = "missing_components"
    MISSING_RESPONSE = "missing_response"
    REMOVE_SENSITIVITY = "remove_sensitivity"
    DIFFERENTIATE = "differentiate"
    EMPTY = "empty"
    PGA_ZERO = "pga_zero"
    EARLY_P_PICK = "early_p_pick"
    SHORT_SIGNAL_DURATION = "short_signal_duration"
    MISSING_KO_MATRIX = "missing_ko_matrix"
    UNKNOWN = "unknown"


class GMCFeatureError(Exception):
    """
    A record that cannot be used for GMC features.

    Parameters
    ----------
    message : str
        Description of the problem
    reason : GMCSkipReason
        The skip reason
    """

    def __init__(  # noqa: D107  # numpydoc ignore=GL08
        self, message: str, reason: GMCSkipReason
    ):
        super().__init__(message)
        self.reason = reason


@lru_cache(maxsize=128)
def load_inventory(xml_ffp: Path) -> Inventory:
    """
    Read a station xml file, once per process

    Parameters
    ----------
    xml_ffp : Path
        Path to the NET.STA.xml file

    Returns
    -------
    Inventory
        The station inventory
    """
    return read_inventory(xml_ffp)


@lru_cache(maxsize=None)
def load_konno_matrix(ko_matrices_dir: Path, size: int) -> np.ndarray:
    """
    Load a Konno-Ohmachi smoothing matrix (memory mapped so worker processes share it)

    Parameters
    ----------
    ko_matrices_dir : Path
        Directory with the KO_<size>.npy files
    size : int
        Matrix size (number of FFT frequencies - 1)

    Returns
    -------
    np.ndarray
        The smoothing matrix, shape (size + 1, size + 1)

    Raises
    ------
    GMCFeatureError
        If there is no matrix of that size.
    """
    ko_ffp = ko_matrices_dir / KONNO_MATRIX_FILENAME_TEMPLATE.format(size)
    if not ko_ffp.is_file():
        raise GMCFeatureError(
            f"No Konno matrix of size {size} available",
            GMCSkipReason.MISSING_KO_MATRIX,
        )
    return np.load(ko_ffp, mmap_mode="r")


def generate_ko_matrices(output_dir: Path, sizes: tuple[int, ...] = KO_MATRIX_SIZES):
    """
    Generate the Konno-Ohmachi smoothing matrices (bandwidth 30) used for the GMC features

    Same matrices as gm_classifier gen_konno_matrices.py. Large sizes take a long time
    and a lot of memory (32768 is a 4 GB float32 matrix).

    Parameters
    ----------
    output_dir : Path
        Directory to save the KO_<size>.npy files to
    sizes : tuple[int, ...], optional
        Matrix sizes (number of FFT frequencies - 1), by default KO_MATRIX_SIZES
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for size in sizes:
        print(f"Computing Konno-Ohmachi matrix {size}")
        # The matrix only depends on frequency ratios, so the dt is arbitrary
        ft_len, dt = size * 2, 0.005
        ft_freq = (np.arange(0, ft_len / 2 + 1) * (1.0 / (ft_len * dt))).astype(
            np.float32
        )
        np.save(
            output_dir / KONNO_MATRIX_FILENAME_TEMPLATE.format(size),
            calculate_smoothing_matrix(ft_freq, bandwidth=30, normalize=True),
        )


def stream_to_acc(st: Stream, inventory: Inventory) -> Stream:
    """
    Remove the instrument response or sensitivity and convert to acceleration (m/s^2)

    Parameters
    ----------
    st : Stream
        The raw record
    inventory : Inventory
        Station inventory with the response information

    Returns
    -------
    Stream
        Acceleration in m/s^2

    Raises
    ------
    GMCFeatureError
        If there is no response, or removing it or differentiating fails.
    """
    channel = st[0].stats.channel
    try:
        resp = inventory.get_response(st[0].id, UTCDateTime(st[0].stats.starttime))
        ok, _ = waveform_manipulation.check_sensitivity(resp)
        paz = resp.get_paz()
        has_paz = not (len(paz.poles) == 0 and len(paz.zeros) == 0)

        # Full response removal only with poles and zeros and a consistent sensitivity
        if has_paz and ok:
            if channel[:2] in ["HN", "BN"]:
                st = st.remove_response(inventory=inventory, output="ACC")
            else:
                # Broadband record, so pre-filter and remove to velocity
                f_nyq = 0.5 / st[0].stats.delta
                pre_filt = (0.01, 0.05, 0.9 * f_nyq, f_nyq)
                st = st.remove_response(
                    inventory=inventory,
                    output="VEL",
                    pre_filt=pre_filt,
                    zero_mean=True,
                    taper=True,
                )
        else:
            st = st.remove_sensitivity(inventory=inventory)
    except Exception as ex:  # noqa: BLE001
        if ex.args and ex.args[0] == "No matching response information found.":
            raise GMCFeatureError(
                "No matching response information found",
                GMCSkipReason.MISSING_RESPONSE,
            ) from ex
        raise GMCFeatureError(
            f"Failed to remove the response: {ex}", GMCSkipReason.REMOVE_SENSITIVITY
        ) from ex

    if channel[:2] not in ["HN", "BN"]:
        try:
            # Velocity to acceleration
            st.differentiate()
        except ValueError as ex:
            raise GMCFeatureError(
                "Issue while differentiating", GMCSkipReason.DIFFERENTIATE
            ) from ex
    return st


def load_record(
    mseed_ffp: Path, xml_dir: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Load an mseed record as demeaned and detrended acceleration in g

    Parameters
    ----------
    mseed_ffp : Path
        Path to the mseed file
    xml_dir : Path
        Directory with the NET.STA.xml station files

    Returns
    -------
    np.ndarray
        First horizontal component (X)
    np.ndarray
        Second horizontal component (Y)
    np.ndarray
        Vertical component (Z)
    float
        Sample interval in seconds

    Raises
    ------
    GMCFeatureError
        If the record cannot be used.
    """
    st = read(mseed_ffp)
    if len(st) == 0:
        raise GMCFeatureError("No data in the mseed file", GMCSkipReason.EMPTY)

    xml_ffp = xml_dir / f"{st[0].stats.network}.{st[0].stats.station}.xml"
    if not xml_ffp.is_file():
        raise GMCFeatureError(
            f"No station xml found at {xml_ffp}", GMCSkipReason.MISSING_RESPONSE
        )
    st_acc = stream_to_acc(st, load_inventory(xml_ffp))

    # Acceleration in g, vertical singled out (horizontals kept in stream order)
    dt = st_acc[0].stats.delta
    acc_data, horiz_channels = {}, []
    for trace in st_acc:
        if not np.isclose(trace.stats.delta, dt):
            raise GMCFeatureError(
                "The delta_t values are not matching across the components",
                GMCSkipReason.DT,
            )
        if "Z" in trace.stats.channel:
            acc_data["z"] = trace.data / G
        else:
            horiz_channels.append(trace.stats.channel[-1])
            acc_data[trace.stats.channel[-1]] = trace.data / G

    if len(acc_data) == 1 and "z" in acc_data:
        print(
            f"Record {mseed_ffp.stem} - Missing horizontal components, using vertical"
        )
        acc_1 = acc_2 = acc_v = acc_data["z"]
    elif len(acc_data) < 3:
        raise GMCFeatureError("Missing components", GMCSkipReason.MISSING_COMPONENTS)
    else:
        acc_1, acc_2, acc_v = (
            acc_data[horiz_channels[0]],
            acc_data[horiz_channels[1]],
            acc_data["z"],
        )

    if not acc_1.size == acc_2.size == acc_v.size:
        raise GMCFeatureError(
            "The acceleration timeseries have different lengths",
            GMCSkipReason.COMPONENTS_LENGTHS,
        )
    # Kept from gm_classifier (compares samples / dt, so only catches tiny records)
    if int(math.ceil(acc_v.size) / dt) < 5:
        raise GMCFeatureError(
            "Record duration is not long enough", GMCSkipReason.RECORD_DURATION
        )

    # Demean and detrend each component
    acc = [
        signal.detrend(cur_acc - cur_acc.mean(), type="linear")
        for cur_acc in (acc_1, acc_2, acc_v)
    ]
    return acc[0], acc[1], acc[2], dt


def compute_husid(acc: np.ndarray, t: np.ndarray) -> tuple[int, int, int]:
    """
    Indices where the normalised Arias intensity first exceeds 5, 75 and 95 %

    Parameters
    ----------
    acc : np.ndarray
        Acceleration time series
    t : np.ndarray
        Time values

    Returns
    -------
    int
        5 % index
    int
        75 % index
    int
        95 % index
    """
    husid = np.hstack([0.0, cumulative_trapezoid(acc**2.0, t)])
    ai = husid / max(husid)
    return (
        np.flatnonzero(ai > 0.05)[0],
        np.flatnonzero(ai > 0.75)[0],
        np.flatnonzero(ai > 0.95)[0],
    )


def compute_fourier(
    acc: np.ndarray, dt: float, duration: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fourier transform with a 5 % Hanning taper at the end and power of 2 zero padding

    Parameters
    ----------
    acc : np.ndarray
        Acceleration time series
    dt : float
        Sample interval
    duration : float
        Duration in seconds used for the FFT length

    Returns
    -------
    np.ndarray
        Fourier transform
    np.ndarray
        Frequencies
    """
    acc = acc.copy()
    npts_fft = int(math.ceil(duration) / dt)
    ft_len = int(2.0 ** math.ceil(math.log(npts_fft) / math.log(2.0)))
    if acc.size > ft_len:
        acc = acc[:ft_len]
    npts = acc.size

    # Hanning taper on the last 5 % of the motion
    ntap = int(npts * 0.05)
    acc[npts - ntap :] *= np.hanning(ntap * 2 + 1)[ntap + 1 :]

    ft = np.fft.rfft(np.pad(acc, (0, ft_len - npts)))
    ft_freq = np.arange(0, ft_len / 2 + 1) * (1.0 / (ft_len * dt))
    return ft, ft_freq


def get_freq_ix(ft_freq: np.ndarray, lower: float, upper: float) -> tuple[int, int]:
    """
    First index above lower and last index below upper

    Parameters
    ----------
    ft_freq : np.ndarray
        Frequencies
    lower : float
        Lower frequency
    upper : float
        Upper frequency

    Returns
    -------
    int
        Lower index
    int
        Upper index
    """
    return min(np.flatnonzero(ft_freq > lower)), max(np.flatnonzero(ft_freq < upper))


def compute_fas(
    ft_smooth: np.ndarray, ft_freq: np.ndarray, lower: float, upper: float
) -> float:
    """
    Average smoothed FAS over a frequency band

    Parameters
    ----------
    ft_smooth : np.ndarray
        Smoothed Fourier amplitude spectrum
    ft_freq : np.ndarray
        Frequencies
    lower : float
        Lower frequency
    upper : float
        Upper frequency

    Returns
    -------
    float
        Average FAS
    """
    lower_ix, upper_ix = get_freq_ix(ft_freq, lower, upper)
    if lower_ix == upper_ix:
        return ft_smooth[lower_ix]
    return np.trapezoid(ft_smooth[lower_ix:upper_ix], ft_freq[lower_ix:upper_ix]) / (
        ft_freq[upper_ix] - ft_freq[lower_ix]
    )


def compute_low_freq_fas(
    smooth_ft: np.ndarray, ft_freq: np.ndarray, low_freq: float
) -> float:
    """
    Average smoothed FAS below low_freq (excluding 0 Hz)

    Parameters
    ----------
    smooth_ft : np.ndarray
        Smoothed Fourier amplitude spectrum
    ft_freq : np.ndarray
        Frequencies
    low_freq : float
        Upper frequency of the band

    Returns
    -------
    float
        Average FAS
    """
    low_ix = min(np.flatnonzero(ft_freq > low_freq))
    return np.trapezoid(smooth_ft[1:low_ix], ft_freq[1:low_ix]) / (
        ft_freq[low_ix] - ft_freq[1]
    )


def log_interpolate(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """
    Linear interpolation in log-log space, 1 outside the range of x

    Parameters
    ----------
    x : np.ndarray
        Known x values
    y : np.ndarray
        Known y values
    x_new : np.ndarray
        Values to interpolate at

    Returns
    -------
    np.ndarray
        Interpolated values
    """
    interp = interp1d(
        np.log(x), np.log(y), kind="linear", bounds_error=False, fill_value=(0, 0)
    )
    return np.exp(interp(np.log(x_new)))


def spike_detector(arr: np.ndarray) -> float:
    """
    Largest single sample spike relative to the record amplitude (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Acceleration time series

    Returns
    -------
    float
        Spike factor
    """
    record_amp = np.abs(arr.max() - arr.min())
    return np.abs(np.diff(np.diff(arr))).max() / 2 / record_amp


def jerk_detector(arr: np.ndarray, window: int = 100) -> float:
    """
    Largest baseline offset (jerk) relative to the record amplitude (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Acceleration time series
    window : int, optional
        Half width of the smoothing window, by default 100

    Returns
    -------
    float
        Jerk factor
    """
    record_amp = np.abs(arr.max() - arr.min())
    diff_arr = np.abs(np.diff(arr))
    moving_avg = np.convolve(diff_arr, np.ones(2 * window), "valid") / (2 * window)
    smooth_diff_arr = np.concatenate(
        (np.zeros(window), moving_avg, np.zeros(window - 1))
    )
    return np.abs(diff_arr - smooth_diff_arr).max() / record_amp


def lowres_detector(arr: np.ndarray) -> float:
    """
    Likelihood that the record has a low digitiser resolution (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Acceleration time series

    Returns
    -------
    float
        Low resolution factor
    """
    diff_arr = np.abs(np.diff(arr))
    n_levels = len(np.unique(diff_arr))
    lowres_factor = ((len(diff_arr) - n_levels) / len(diff_arr)) ** 10
    # Linear decay so records with more than 120 levels give 0
    return lowres_factor * max((1.0 - (n_levels - 50) * 0.0125), 0.0)


def flatline_detector(arr: np.ndarray) -> float:
    """
    Longest flat (clipped or saturated) section relative to the strong motion length (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Acceleration time series

    Returns
    -------
    float
        Flatline factor
    """
    record_amp = np.abs(arr.max() - arr.min()) / 2
    strong_idx = np.flatnonzero(np.abs(arr) > 0.1 * record_amp)
    strong_arr = arr[strong_idx.min() : strong_idx.max()]

    # Single large spike, picked up by the spike detector
    if len(strong_arr) < 2:
        return 0.0

    diff_arr = np.abs(np.diff(strong_arr))
    min_diff = diff_arr[np.nonzero(diff_arr)].min()
    mod_diff_arr = np.where(diff_arr <= 10 * min_diff, 0, 1)
    idx_pairs = np.flatnonzero(
        np.diff(np.hstack(([False], mod_diff_arr == 0, [False])))
    ).reshape(-1, 2)
    return np.diff(idx_pairs, axis=1).max() / len(strong_arr)


def gainjump_detector(arr: np.ndarray) -> float:
    """
    Likelihood of a sudden jump in the signal gain (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Acceleration time series

    Returns
    -------
    float
        Gain jump factor
    """
    record_amp = np.abs(arr.max() - arr.min())
    return np.diff(np.abs(np.diff(arr))).max() / record_amp


def find_prob_peaks(
    arr: np.ndarray, height: float, prominence: float, distance: int = 100
) -> np.ndarray:
    """
    Peak indices of a PhaseNet probability series

    Parameters
    ----------
    arr : np.ndarray
        Probability series
    height : float
        Minimum peak height
    prominence : float
        Minimum peak prominence
    distance : int, optional
        Minimum distance between peaks, by default 100

    Returns
    -------
    np.ndarray
        Peak indices
    """
    return signal.find_peaks(
        arr, height=height, distance=distance, prominence=prominence
    )[0]


def numpeaks_detector(arr: np.ndarray) -> float:
    """
    log10 of the number of probability peaks, capped at 1

    Parameters
    ----------
    arr : np.ndarray
        Probability series

    Returns
    -------
    float
        Number of peaks factor
    """
    prob_amp = arr.max()
    if prob_amp <= 0:
        return 0
    num_maxs = len(find_prob_peaks(arr, 0.1, 0.05 * prob_amp))
    return min(np.log10(num_maxs), 1) if num_maxs > 1 else 0


def multimax_detector(arr: np.ndarray) -> float:
    """
    Height of the second largest probability peak, normalised (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Probability series

    Returns
    -------
    float
        Multiple maxima factor
    """
    prob_amp = arr.max()
    low_bound = min(max(0.25, 0.5 * prob_amp), 0.75 * prob_amp)
    if prob_amp <= 0:
        return 0
    max_vals = sorted(arr[find_prob_peaks(arr, low_bound, 0.25 * prob_amp)])
    if len(max_vals) <= 1:
        return 0
    return (np.max(max_vals[:-1]) - low_bound) / (prob_amp - low_bound)


def multidist_detector(arr: np.ndarray) -> float:
    """
    Width of the second widest probability peak relative to the widest (0-1)

    Parameters
    ----------
    arr : np.ndarray
        Probability series

    Returns
    -------
    float
        Multiple distributions factor
    """
    prob_amp = arr.max()
    low_bound = min(max(0.25, 0.5 * prob_amp), 0.75 * prob_amp)
    if prob_amp <= 0:
        return 0
    peaks = find_prob_peaks(arr, low_bound, 0.25 * prob_amp)
    if len(peaks) <= 1:
        return 0
    max_widths = sorted(signal.peak_widths(arr, peaks, rel_height=0.5)[0])
    return np.max(max_widths[:-1]) / np.max(max_widths)


def compute_channel_features(
    acc: np.ndarray,
    t: np.ndarray,
    dt: float,
    p_wave_ix: int,
    prob_series: tuple[np.ndarray, np.ndarray],
    ko_matrices_dir: Path,
) -> dict[str, float]:
    """
    GMC features for one component

    Parameters
    ----------
    acc : np.ndarray
        Acceleration time series in g
    t : np.ndarray
        Time values
    dt : float
        Sample interval
    p_wave_ix : int
        P-wave index
    prob_series : tuple[np.ndarray, np.ndarray]
        PhaseNet P and S probability series
    ko_matrices_dir : Path
        Directory with the Konno-Ohmachi matrices

    Returns
    -------
    dict[str, float]
        Feature name to value

    Raises
    ------
    GMCFeatureError
        If the PGA is zero or no Konno matrix is available.
    """
    sample_rate = 1.0 / dt
    pga = np.max(np.abs(acc))
    if np.isclose(pga, 0):
        raise GMCFeatureError(
            "PGA is zero for one (or more) of the components", GMCSkipReason.PGA_ZERO
        )
    husid_5_ix, husid_75_ix, husid_95_ix = compute_husid(acc, t)

    # Noise, tail and head amplitude ratios
    pn_pga_ratio = np.max(np.abs(acc[:p_wave_ix])) / pga
    tail_length = int(min(5.0, 0.1 * t[-1]) * sample_rate)
    avg_tail_ratio = np.mean(np.abs(acc[-tail_length:])) / pga
    max_tail_length = int(min(2.0, 0.1 * t[-1]) * sample_rate)
    max_tail_ratio = np.max(np.abs(acc[-max_tail_length:])) / pga
    head_length = int(1.0 * sample_rate)
    max_head_ratio = np.max(np.abs(acc[:head_length])) / pga

    # Signal and pre-event noise spectra (noise scaled to the signal length)
    signal_acc, noise_acc = acc[p_wave_ix:], acc[:p_wave_ix]
    signal_duration = t[-1] - t[p_wave_ix]
    ft_signal, ft_freq = compute_fourier(signal_acc, dt, signal_duration)
    ft_pe, _ = compute_fourier(noise_acc, dt, signal_duration)
    ft_pe = np.abs(ft_pe) * np.sqrt(signal_acc.size / noise_acc.size)

    # Konno-Ohmachi smoothing in float32, as in gm_classifier
    ko_matrix = load_konno_matrix(ko_matrices_dir, ft_freq.size - 1)
    smooth_ft_signal = np.dot(np.abs(ft_signal).astype(np.float32), ko_matrix).astype(
        np.float64
    )
    smooth_ft_pe = np.dot(ft_pe.astype(np.float32), ko_matrix).astype(np.float64)

    # SNR min, max and average between 0.1 and 20 Hz
    snr = smooth_ft_signal / smooth_ft_pe
    lower_ix, upper_ix = get_freq_ix(ft_freq, 0.1, 20)
    snr_band = snr[lower_ix:upper_ix]
    snr_avg = np.trapezoid(snr_band, ft_freq[lower_ix:upper_ix]) / (
        ft_freq[upper_ix] - ft_freq[lower_ix]
    )

    # SNR at the model input frequencies
    snr_values = log_interpolate(ft_freq + 1e-17, snr, gmc_numpy.SNR_FREQS)

    # FAS ratios
    fas_0p1_0p2 = compute_fas(smooth_ft_signal, ft_freq, 0.1, 0.2)
    fas_0p2_0p5 = compute_fas(smooth_ft_signal, ft_freq, 0.2, 0.5)
    fas_0p5_1p0 = compute_fas(smooth_ft_signal, ft_freq, 0.5, 1.0)
    fas_max = np.max(smooth_ft_signal)
    lf_fas = compute_low_freq_fas(smooth_ft_signal, ft_freq, 0.1)
    lf_pe_fas = compute_low_freq_fas(smooth_ft_pe, ft_freq, 0.1)

    p_prob_series, s_prob_series = prob_series
    features = {
        "pn_pga_ratio": pn_pga_ratio,
        "average_tail_ratio": avg_tail_ratio,
        "max_tail_ratio": max_tail_ratio,
        "max_head_ratio": max_head_ratio,
        "ds_575": (husid_75_ix - husid_5_ix) * dt,
        "ds_595": (husid_95_ix - husid_5_ix) * dt,
        "signal_pe_ratio_max": lf_pe_fas / fas_max,
        "signal_ratio_max": lf_fas / fas_max,
        "fas_ratio_low": fas_0p1_0p2 / fas_0p2_0p5,
        "fas_ratio_high": fas_0p2_0p5 / fas_0p5_1p0,
        "snr_min": np.min(snr_band),
        "snr_max": np.max(snr_band),
        "snr_average": snr_avg,
        # Named after the old SNR bands, but are the first 6 SNR input values
        "snr_average_0.1_0.2": snr_values[0],
        "snr_average_0.2_0.5": snr_values[1],
        "snr_average_0.5_1.0": snr_values[2],
        "snr_average_1.0_2.0": snr_values[3],
        "snr_average_2.0_5.0": snr_values[4],
        "snr_average_5.0_10.0": snr_values[5],
        # Malfunction features
        "spike_detector": spike_detector(acc),
        "jerk_detector": jerk_detector(acc),
        "lowres_detector": lowres_detector(acc),
        "gainjump_detector": gainjump_detector(acc),
        "flatline_detector": flatline_detector(acc),
        # Multiple earthquake features
        "p_numpeaks_detector": numpeaks_detector(p_prob_series),
        "p_multimax_detector": multimax_detector(p_prob_series),
        "p_multidist_detector": multidist_detector(p_prob_series),
        "s_numpeaks_detector": numpeaks_detector(s_prob_series),
        "s_multimax_detector": multimax_detector(s_prob_series),
        "s_multidist_detector": multidist_detector(s_prob_series),
    }
    features.update(
        {name: value for name, value in zip(gmc_numpy.SNR_FEATURE_NAMES, snr_values)}
    )
    return features


def get_phase_picks(
    record_id: str,
    acc: np.ndarray,
    dt: float,
    phase_table: pd.DataFrame,
    prob_series_ffp: Path,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """
    P and S picks and probability series from the phase arrival step, or PhaseNet if missing

    Parameters
    ----------
    record_id : str
        The record id
    acc : np.ndarray
        Acceleration, shape (n_samples, 3)
    dt : float
        Sample interval
    phase_table : pd.DataFrame
        Phase arrival table indexed by record_id
    prob_series_ffp : Path
        Path to the prob_series.h5 file

    Returns
    -------
    int
        P-wave index
    int
        S-wave index
    np.ndarray
        P-wave probability series
    np.ndarray
        S-wave probability series
    """
    if record_id in phase_table.index:
        with h5py.File(prob_series_ffp, "r") as f:
            if record_id in f:
                return (
                    int(phase_table.at[record_id, "p_wave_ix"]),
                    int(phase_table.at[record_id, "s_wave_ix"]),
                    f[record_id]["p_prob_series"][:],
                    f[record_id]["s_prob_series"][:],
                )
        print(f"Record {record_id} not in the prob series file, re-running PhaseNet")
    else:
        print(f"Record {record_id} not in the phase arrival table, running PhaseNet")
    p_wave_ix, s_wave_ix, p_prob_series, s_prob_series, *_ = run_phasenet.run_phase_net(
        acc[np.newaxis], dt, return_prob_series=True
    )
    return p_wave_ix, s_wave_ix, p_prob_series, s_prob_series


def get_record_features(
    mseed_ffp: Path,
    xml_dir: Path,
    ko_matrices_dir: Path,
    phase_table: pd.DataFrame,
    prob_series_ffp: Path,
) -> dict[str, dict[str, float]]:
    """
    GMC features for each component of a record

    Parameters
    ----------
    mseed_ffp : Path
        Path to the mseed file
    xml_dir : Path
        Directory with the NET.STA.xml station files
    ko_matrices_dir : Path
        Directory with the Konno-Ohmachi matrices
    phase_table : pd.DataFrame
        Phase arrival table indexed by record_id
    prob_series_ffp : Path
        Path to the prob_series.h5 file

    Returns
    -------
    dict[str, dict[str, float]]
        Features for the X, Y and Z components

    Raises
    ------
    GMCFeatureError
        If the record cannot be used.
    """
    acc_1, acc_2, acc_v, dt = load_record(mseed_ffp, xml_dir)
    n_samples = acc_v.size
    t = np.arange(n_samples) * dt

    p_wave_ix, s_wave_ix, p_prob_series, s_prob_series = get_phase_picks(
        mseed_ffp.stem,
        np.stack((acc_1, acc_2, acc_v), axis=1),
        dt,
        phase_table,
        prob_series_ffp,
    )

    if (n_samples - p_wave_ix) * dt <= 10.24:
        raise GMCFeatureError(
            "Signal duration is less than 10.24 seconds",
            GMCSkipReason.SHORT_SIGNAL_DURATION,
        )
    if p_wave_ix * dt < 2.5:
        raise GMCFeatureError(
            "P-wave pick is less than 2.5s from the start of the record",
            GMCSkipReason.EARLY_P_PICK,
        )

    # (t_s - t_p) / (t_end - t_s), for records truncated too early
    s_wave_ratio = ((s_wave_ix * dt) - (p_wave_ix * dt)) / (t[-1] - (s_wave_ix * dt))

    features = {}
    for comp, acc in zip(["X", "Y", "Z"], [acc_1, acc_2, acc_v]):
        features[comp] = compute_channel_features(
            acc, t, dt, p_wave_ix, (p_prob_series, s_prob_series), ko_matrices_dir
        )
        features[comp]["is_vertical"] = 1 if comp == "Z" else 0
    features["X"]["s_wave_ratio"] = s_wave_ratio
    return features
