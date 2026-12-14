"""
Run PhaseNet on mseed files, pick the P and S waves and save the probability series to an HDF5 file.
"""

from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.core.inventory import Inventory
from scipy import signal

from nzgmdb.data_processing import waveform_manipulation
from nzgmdb.data_retrieval import inventory_xml
from nzgmdb.management import custom_errors
from nzgmdb.mseed_management import reading
from nzgmdb.phase_arrival import phasenet_numpy

# Skip reasons for the shared pre-processing errors (same wording as the SNR step)
PREPROCESSING_ERRORS = {
    custom_errors.InvalidMseedFileError: "Invalid mseed file",
    custom_errors.All3ComponentsNotPresentError: "File did not contain 3 components",
    custom_errors.DetrendError: "Failed to demean and detrend the data",
    custom_errors.InventoryNotFoundError: "Failed to find inventory information",
    custom_errors.SensitivityRemovalError: "Failed to remove sensitivity",
    custom_errors.DiffrentiateError: "Unable to differentiate record",
    custom_errors.RotationError: "Failed to rotate the data",
    custom_errors.InvalidTraceLengthError: "Invalid trace length from mseed file",
}

# PhaseNet was trained on 100 Hz data, normalised in 30 s windows
PHASENET_SPS = 100
WINDOW_SAMPLES = 3000

# Loaded on first use, once per process
_PHASENET_MODEL: phasenet_numpy.PhaseNet2018 | None = None


def resample_to_phasenet(data: np.ndarray, dt: float) -> np.ndarray:
    """
    Resample a record to 100 Hz with an anti-alias filter (polyphase FIR)

    Parameters
    ----------
    data : np.ndarray
        Record of shape (n_samples, 3)
    dt : float
        Sample interval of the record in seconds

    Returns
    -------
    np.ndarray
        Record at 100 Hz, sample k at time k / 100 s from the record start
    """
    ratio = Fraction(PHASENET_SPS * dt).limit_denominator(1000)
    if ratio == 1:
        return data
    return signal.resample_poly(data, ratio.numerator, ratio.denominator, axis=0)


def predict_probs(input_data: np.ndarray) -> np.ndarray:
    """
    Noise, P and S probabilities from PhaseNet for a single 100 Hz record

    Averages 50 % overlapping 30 s windows, each normalised on its own as in training,
    so a large S wave does not suppress the P onset on long records.

    Parameters
    ----------
    input_data : np.ndarray
        The input data at 100 Hz. Shape (1, n_samples, 3)

    Returns
    -------
    np.ndarray
        Probabilities for noise, P and S. Shape (1, n_samples, 3)
    """
    global _PHASENET_MODEL
    if _PHASENET_MODEL is None:
        _PHASENET_MODEL = phasenet_numpy.PhaseNet2018()
    return phasenet_numpy.predict_windowed(
        _PHASENET_MODEL, input_data[0], WINDOW_SAMPLES
    )[np.newaxis]


PICK_METHODS = ("ptime_est", "argmax")


def pick_phases(
    probs: np.ndarray, p_ref_time: float | None = None, pick_method: str = "ptime_est"
) -> tuple[int, int, str]:
    """
    Pick the P and S wave indices from 100 Hz PhaseNet probabilities

    Parameters
    ----------
    probs : np.ndarray
        Noise, P and S probabilities at 100 Hz. Shape (n_samples, 3)
    p_ref_time : float, optional
        Reference (theoretical) P arrival in seconds from the record start, by default None
    pick_method : str, optional
        "ptime_est" picks the PhaseNet peak nearest the reference arrival (see
        phasenet_numpy.pick_p_wave) and the S-wave after it. "argmax" takes the highest
        P and S probabilities (the v4.4 behaviour), by default "ptime_est"

    Returns
    -------
    int
        P-wave index at 100 Hz
    int
        S-wave index at 100 Hz
    str
        P-wave pick source, one of the phasenet_numpy.PickSource labels

    Raises
    ------
    ValueError
        If the pick method is not known.
    """
    if pick_method == "argmax":
        return (
            int(np.argmax(probs[:, 1])),
            int(np.argmax(probs[:, 2])),
            phasenet_numpy.PickSource.PHASENET_ARGMAX,
        )
    if pick_method != "ptime_est":
        raise ValueError(
            f"Unknown pick_method {pick_method}, use one of {PICK_METHODS}"
        )
    ref_ix = None if p_ref_time is None else p_ref_time * 100
    p_wave_ix, p_source = phasenet_numpy.pick_p_wave(probs[:, 1], ref_ix)
    s_wave_ix = phasenet_numpy.pick_s_wave(probs[:, 2], p_wave_ix)
    return p_wave_ix, s_wave_ix, p_source


def run_phase_net(
    input_data: np.ndarray,
    dt: float,
    return_prob_series: bool = False,
    p_ref_time: float | None = None,
    pick_method: str = "ptime_est",
):
    """
    Uses PhaseNet to get the p- & s-wave pick

    Parameters
    ----------
    input_data : np.ndarray
        The input data to run PhaseNet on. Shape (1, n_samples, 3)
    dt : float
        The sample interval of the input data in seconds
    return_prob_series : bool, optional
        Whether to return the probability series, by default False
    p_ref_time : float, optional
        Reference (theoretical) P arrival in seconds from the record start, by default None
    pick_method : str, optional
        "ptime_est" (default) or "argmax", see pick_phases

    Returns
    -------
    int: p_wave_ix
        The p-wave index
    int: s_wave_ix
        The s-wave index
    np.ndarray: p_prob_series
        The p-wave probability series at 100 Hz (only if return_prob_series)
    np.ndarray: s_prob_series
        The s-wave probability series at 100 Hz (only if return_prob_series)
    float: p_prob
        The p-wave probability at the pick (only if return_prob_series)
    float: s_prob
        The s-wave probability at the pick (only if return_prob_series)
    str: p_source
        Where the p-wave pick came from (only if return_prob_series)
    """
    # Only supports a single record
    assert input_data.shape[0] == 1

    input_resampled = resample_to_phasenet(input_data[0], dt)[np.newaxis]

    probs = predict_probs(input_resampled)[0]
    p_wave_ix, s_wave_ix, p_source = pick_phases(probs, p_ref_time, pick_method)

    # Get the probability of the p and s wave
    p_prob, s_prob = probs[p_wave_ix, 1], probs[s_wave_ix, 2]

    # Convert the 100 Hz indices back to the original sample rate
    scale, last_ix = 1 / (PHASENET_SPS * dt), input_data.shape[1] - 1
    p_wave_ix = min(int(np.round(scale * p_wave_ix)), last_ix)
    s_wave_ix = min(int(np.round(scale * s_wave_ix)), last_ix)

    if return_prob_series:
        return (
            p_wave_ix,
            s_wave_ix,
            probs[:, 1],
            probs[:, 2],
            p_prob,
            s_prob,
            p_source,
        )

    return p_wave_ix, s_wave_ix


def process_mseed(
    mseed_file: Path,
    h5_ffp: Path | None,
    bypass_row: pd.Series | None = None,
    xml_dir: Path | None = None,
    ptime_est: UTCDateTime | None = None,
    pick_method: str = "ptime_est",
    inventory: Inventory | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Process an mseed file and return the phase arrival data.

    Parameters
    ----------
    mseed_file : Path
        Path to the mseed file.
    h5_ffp : Path | None
        Path to the HDF5 file to save the probability series, None to not save them.
    bypass_row : pd.Series, optional
        A row from the bypass file with known p and s wave datetimes, by default None
    xml_dir : Path, optional
        Directory of the saved NET.STA.xml station files used for sensitivity removal, by default None
    ptime_est : UTCDateTime, optional
        Theoretical P arrival (from the station extraction table) used to guide the pick, by default None
    pick_method : str, optional
        "ptime_est" (default) or "argmax", see pick_phases
    inventory : Inventory, optional
        Station inventory for sensitivity removal, by default None (loaded from xml_dir or FDSN)

    Returns
    -------
    pd.DataFrame | None
        The phase arrival data.
    pd.DataFrame | None
        The skipped record data.
    """
    try:
        mseed = reading.read_mseed_to_stream(mseed_file)
        if len(mseed) != 3:
            raise custom_errors.All3ComponentsNotPresentError
        if inventory is None and xml_dir is not None:
            inventory = inventory_xml.load_station_inventory(
                xml_dir, mseed[0].stats.network, mseed[0].stats.station
            )
        # Same pre-processing as the SNR step (response removal and rotation to ZNE)
        mseed = waveform_manipulation.initial_preprocessing(
            mseed, apply_taper=False, apply_zero_padding=False, inventory=inventory
        )
        # PhaseNet component order is E, N, Z (unrotated X/Y keep stream order, Z last)
        traces = sorted(mseed, key=lambda tr: tr.stats.component == "Z")
        if {tr.stats.component for tr in mseed} == set("ENZ"):
            traces = [mseed.select(component=comp)[0] for comp in "ENZ"]
        try:
            data = np.stack([tr.data for tr in traces], axis=1)
        except ValueError:
            raise custom_errors.InvalidTraceLengthError
    except tuple(PREPROCESSING_ERRORS) as e:
        skipped_record = pd.DataFrame(
            {"record_id": [mseed_file.stem], "reason": [PREPROCESSING_ERRORS[type(e)]]}
        )
        return None, skipped_record

    try:
        p_ref_time = (
            None if ptime_est is None else float(ptime_est - mseed[0].stats.starttime)
        )
        (
            p_wave_ix,
            s_wave_ix,
            p_prob_series,
            s_prob_series,
            p_prob,
            s_prob,
            p_source,
        ) = run_phase_net(
            data[np.newaxis, ...],
            mseed[0].stats["delta"],
            return_prob_series=True,
            p_ref_time=p_ref_time,
            pick_method=pick_method,
        )
    except ValueError:
        skipped_record = pd.DataFrame(
            {
                "record_id": [mseed_file.stem],
                "reason": ["Zero size array after re-sample"],
            }
        )
        return None, skipped_record

    # Save the prob_series
    if h5_ffp is not None:
        with h5py.File(h5_ffp, "a") as f:
            group = f.create_group(mseed_file.stem)
            for name, series in (
                ("p_prob_series", p_prob_series),
                ("s_prob_series", s_prob_series),
            ):
                group.create_dataset(
                    name, data=series.astype(np.float32), compression="lzf"
                )

    # Get the extra datetime columns of p and s wave
    tr1 = mseed[0]
    start_time = tr1.stats.starttime
    end_time = tr1.stats.endtime
    times = np.linspace(start_time.timestamp, end_time.timestamp, tr1.stats.npts)

    if bypass_row is not None:
        p_wave_val = bypass_row["p_wave_time"]
        s_wave_val = bypass_row["s_wave_time"]

        if p_wave_val is not None and not pd.isna(p_wave_val):
            p_wave_datetime = UTCDateTime(p_wave_val)
            p_wave_ix = int((p_wave_datetime - start_time) * tr1.stats.sampling_rate)
            p_prob = 1.0
            p_source = phasenet_numpy.PickSource.BYPASS
        else:
            p_wave_datetime = UTCDateTime(times[p_wave_ix])

        if s_wave_val is not None and not pd.isna(s_wave_val):
            s_wave_datetime = UTCDateTime(s_wave_val)
            s_wave_ix = int((s_wave_datetime - start_time) * tr1.stats.sampling_rate)
            s_prob = 1.0
        else:
            s_wave_datetime = UTCDateTime(times[s_wave_ix])
    else:
        p_wave_datetime = UTCDateTime(times[p_wave_ix])
        s_wave_datetime = UTCDateTime(times[s_wave_ix])

    return (
        pd.DataFrame(
            {
                "record_id": [mseed_file.stem],
                "p_wave_ix": [p_wave_ix],
                "p_wave_datetime": [p_wave_datetime],
                "p_wave_prob": [p_prob],
                "p_wave_source": [p_source],
                "s_wave_ix": [s_wave_ix],
                "s_wave_datetime": [s_wave_datetime],
                "s_wave_prob": [s_prob],
            }
        ),
        None,
    )


def run_phasenet(
    mseed_files_ffp: Path,
    output_dir: Path,
    bypass_ffp: Path | None = None,
    xml_dir: Path | None = None,
    station_extraction_ffp: Path | None = None,
    pick_method: str = "ptime_est",
):
    """
    Run PhaseNet on the mseed files.

    Parameters
    ----------
    mseed_files_ffp : Path
        Full File path to a list of mseed full file paths to process.
    output_dir : Path
        Output directory for skipped records and phase arrival information.
    bypass_ffp : Path, optional
        Optional bypass file path with known p and s wave datetimes, by default None
    xml_dir : Path, optional
        Optional directory of saved NET.STA.xml station files to use for sensitivity removal, by default None
    station_extraction_ffp : Path, optional
        Station extraction table with the theoretical P arrival (ptime_est) per evid and station,
        used to guide the pick, by default None (picks fall back to the first PhaseNet peak)
    pick_method : str, optional
        "ptime_est" (default) or "argmax", see pick_phases
    """
    # Theoretical P arrivals keyed by (evid, station)
    ptime_ests = {}
    if station_extraction_ffp is not None and station_extraction_ffp.exists():
        extraction_df = pd.read_csv(station_extraction_ffp, dtype={"evid": str})
        extraction_df = extraction_df.dropna(subset=["ptime_est"]).drop_duplicates(
            ["evid", "sta"]
        )
        ptime_ests = dict(
            zip(
                zip(extraction_df["evid"], extraction_df["sta"]),
                extraction_df["ptime_est"],
            )
        )

    # Read the .txt for the mseed files to process
    mseed_files = mseed_files_ffp.read_text().splitlines()

    skipped_records = []
    phase_arrival_table = []
    h5_ffp = output_dir / "prob_series.h5"

    # Ensure output directory exists and start a fresh HDF5 container
    # (a re-run batch may have a partial file, which would fail on duplicate groups)
    output_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_ffp, "w"):
        pass

    if bypass_ffp is not None:
        # Read the bypass file
        bypass_df = pd.read_csv(bypass_ffp)

    # Process each mseed file
    for mseed_file in mseed_files:
        mseed_file = mseed_file.strip()
        mseed_file = Path(mseed_file)
        bypass_row = None
        if bypass_ffp is not None:
            bypass_rows = bypass_df.loc[bypass_df["record_id"] == mseed_file.stem]
            if len(bypass_rows) > 0:
                bypass_row = bypass_rows.iloc[0]

        evid, station = mseed_file.stem.split("_")[:2]
        ptime_est = ptime_ests.get((evid, station))
        phase_arrival, skipped_record = process_mseed(
            mseed_file,
            h5_ffp,
            bypass_row,
            xml_dir=xml_dir,
            ptime_est=None if ptime_est is None else UTCDateTime(ptime_est),
            pick_method=pick_method,
        )
        if phase_arrival is not None:
            phase_arrival_table.append(phase_arrival)
        if skipped_record is not None:
            skipped_records.append(skipped_record)

    # Combine the phase arrival data
    if len(phase_arrival_table) > 0:
        phase_arrival_table = pd.concat(phase_arrival_table)
    else:
        phase_arrival_table = pd.DataFrame(
            columns=[
                "record_id",
                "p_wave_ix",
                "p_wave_datetime",
                "p_wave_prob",
                "p_wave_source",
                "s_wave_ix",
                "s_wave_datetime",
                "s_wave_prob",
            ]
        )
    phase_arrival_table.to_csv(output_dir / "phase_arrival_table.csv", index=False)

    # Combine the skipped records
    if len(skipped_records) > 0:
        skipped_records = pd.concat(skipped_records)
    else:
        skipped_records = pd.DataFrame(columns=["record_id", "reason"])
    skipped_records.to_csv(output_dir / "skipped_records.csv", index=False)
