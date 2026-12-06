"""
Script to run PhaseNet on mseed files, predict p and s waves as well as save the probability series to an HDF5 file.
"""

import argparse
from pathlib import Path

import h5py
import mseedlib
import numpy as np
import pandas as pd
from obspy import Stream, Trace, UTCDateTime, read_inventory
from obspy.clients.fdsn import Client as FDSN_Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.core.inventory.response import Response

from nzgmdb.phase_arrival import phasenet_numpy

# Loaded on first use, once per process
_PHASENET_MODEL: phasenet_numpy.PhaseNet2018 | None = None


def check_sensitivity(
    resp: Response,
    threshold: float = 10.0,
) -> tuple[bool, float]:
    """
    Returns True if full response removal is safe,
    False if sensitivity mismatch suggests using remove_sensitivity().
    Copy of waveform_manipulation.check_sensitivity, as nzgmdb is not installed in the PhaseNet environment.

    Parameters
    ----------
    resp : Response
        The response object to check the sensitivity of
    threshold : float, optional
        The percentage difference threshold to determine if the sensitivity mismatch is acceptable, by default 10.0

    Returns
    -------
    bool
        True if the percentage difference is less than or equal to the threshold, False otherwise
    float
        The percentage difference between the total sensitivity and the stage sensitivity

    References
    ----------
        USGS gmprocess instrument-response helper:
        https://ghsc.code-pages.usgs.gov/esi/groundmotion-processing/_modules/gmprocess/waveform_processing/instrument_response.html
    """
    stages = resp.response_stages

    # Total sensitivity
    total = resp.instrument_sensitivity.value

    # Stage sensitivity (product of stage gains)
    stage = 1.0
    for s in stages:
        stage *= s.stage_gain

    # Percent difference
    pct_diff = 200.0 * abs(total - stage) / (total + stage)

    return pct_diff <= threshold, pct_diff


def predict_probs(input_data: np.ndarray) -> np.ndarray:
    """
    Noise, P and S probabilities from PhaseNet for a single 100 Hz record

    Runs one full-record pass with the same normalisation as the GMC PhaseNet fork,
    so the output matches the fork.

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
    return _PHASENET_MODEL.predict(phasenet_numpy.normalise(input_data[0]))[np.newaxis]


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
        P and S probabilities (the pre-4p4 behaviour), by default "ptime_est"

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
    t: np.ndarray = None,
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
        The sampling rate of the input data
    t : np.ndarray, optional
        The time vector of the input data, by default None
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

    t = t if t is not None else np.arange(input_data.shape[1]) * dt

    # Have to re-sample
    dt_new = 1 / 100
    if not np.isclose(dt, dt_new):
        t_new = np.arange(t.max() / dt_new) * dt_new
        input_resampled = np.full((1, t_new.shape[0], 3), np.nan)
        input_resampled[0, :, 0] = np.interp(t_new, t, input_data[0, :, 0])
        input_resampled[0, :, 1] = np.interp(t_new, t, input_data[0, :, 1])
        input_resampled[0, :, 2] = np.interp(t_new, t, input_data[0, :, 2])

        assert not np.any(np.isnan(input_resampled))
    else:
        input_resampled = input_data

    probs = predict_probs(input_resampled)[0]
    p_wave_ix, s_wave_ix, p_source = pick_phases(probs, p_ref_time, pick_method)

    # Get the probability of the p and s wave
    p_prob, s_prob = probs[p_wave_ix, 1], probs[s_wave_ix, 2]

    # Adjust for original dt
    if not np.isclose(dt, dt_new):
        p_wave_ix = int(np.round((dt_new / dt) * p_wave_ix))
        s_wave_ix = int(np.round((dt_new / dt) * s_wave_ix))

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
    h5_ffp: Path,
    bypass_row: pd.Series | None = None,
    xml_dir: Path | None = None,
    geonet_networks: list[str] | None = None,
    ptime_est: UTCDateTime | None = None,
    pick_method: str = "ptime_est",
):
    """
    Process an mseed file and return the phase arrival data.

    Parameters
    ----------
    mseed_file : Path
        Path to the mseed file.
    h5_ffp : Path
        Path to the HDF5 file to save the probability series.
    bypass_row : pd.Series, optional
        A row from the bypass file with known p and s wave datetimes, by default None
    xml_dir : Path, optional
        Directory of the saved NET.STA.xml station files used for sensitivity removal, by default None
    geonet_networks : list[str], optional
        Networks that can fall back to the GeoNet FDSN when no station xml is saved, by default None
        Other networks (temporary arrays) must use the saved station xml
    ptime_est : UTCDateTime, optional
        Theoretical P arrival (from the station extraction table) used to guide the pick, by default None
    pick_method : str, optional
        "ptime_est" (default) or "argmax", see pick_phases

    Returns
    -------
    pd.DataFrame | None
        The phase arrival data.
    pd.DataFrame | None
        The skipped record data.
    """
    mseed = Stream()
    nptype = {"i": np.int32, "f": np.float32, "d": np.float64, "t": np.char}
    mstl = mseedlib.MSTraceList()
    try:
        mstl.read_file(str(mseed_file), unpack_data=False, record_list=True)
    except mseedlib.exceptions.MseedLibError:
        skipped_record = pd.DataFrame(
            {
                "record_id": [mseed_file.stem],
                "reason": ["Failed to read mseed file with mseedlib"],
            }
        )
        return None, skipped_record

    for traceid in mstl.traceids():
        for segment in traceid.segments():
            # Determine data type and allocate array
            (sample_size, sample_type) = segment.sample_size_type
            dtype = nptype[sample_type]
            data_samples = np.zeros(segment.samplecnt, dtype=dtype)

            # Unpack data samples
            segment.unpack_recordlist(
                buffer_pointer=np.ctypeslib.as_ctypes(data_samples),
                buffer_bytes=data_samples.nbytes,
            )

            # Get metadata
            sourceid = traceid.sourceid.split("FDSN:")[1]
            parts = sourceid.split("_")
            if len(parts) > 4:
                network, station, location, *channel = parts
                channel = "".join(channel)
            else:
                network, station, location, channel = parts
            start_time = UTCDateTime(segment.starttime_seconds)
            sampling_rate = segment.samprate

            # Create ObsPy Trace and add to Stream
            trace = Trace(data=data_samples)
            trace.stats.network = network
            trace.stats.station = station
            trace.stats.location = location
            trace.stats.channel = channel
            trace.stats.starttime = start_time
            trace.stats.sampling_rate = sampling_rate
            mseed.append(trace)

    if len(mseed) != 3:
        skipped_record = pd.DataFrame(
            {
                "record_id": [mseed_file.stem],
                "reason": ["File did not contain 3 components"],
            }
        )
        return None, skipped_record

    # Small Processing
    mseed.detrend("demean")
    mseed.detrend("linear")

    # Get the inventory information
    network = mseed[0].stats.network
    station = mseed[0].stats.station
    location = mseed[0].stats.location
    channel = mseed[0].stats.channel[:2]

    inv = None
    if xml_dir is not None:
        xml_ffp = xml_dir / f"{network}.{station}.xml"
        if xml_ffp.is_file():
            inv = read_inventory(xml_ffp)

    # Only fall back to FDSN for GeoNet networks, temp array requests can hang
    if inv is None and network in (geonet_networks or []):
        try:
            client_NZ = FDSN_Client("GEONET")
            inv = client_NZ.get_stations(
                level="response",
                network=network,
                station=station,
                location=location,
                channel=f"{channel}?",
            )
        except FDSNNoDataException:
            inv = None

    if inv is None:
        skipped_record = pd.DataFrame(
            {
                "record_id": [mseed_file.stem],
                "reason": ["Failed to find Inventory information"],
            }
        )
        return None, skipped_record

    try:
        # Apply the correct sensitivity removal based on the check_sensitivity function
        t = UTCDateTime(mseed[0].stats.starttime)
        resp = inv.get_response(mseed[0].id, t)
        ok, diff = check_sensitivity(resp)
        paz = resp.get_paz()
        has_paz = not (len(paz.poles) == 0 and len(paz.zeros) == 0)

        # Checks that the response has poles and zeros and that the sensitivity mismatch is acceptable before applying the full remove_response method.
        if has_paz and ok:
            if channel[:2] in ["HN", "BN"]:
                mseed = mseed.remove_response(inventory=inv, output="ACC")
            else:
                # We have a broadband record so need to apply some pre-filters
                f_nyq = 0.5 / mseed[0].stats.delta
                f3 = 0.9 * f_nyq
                pre_filt = (0.01, 0.05, f3, f_nyq)
                mseed = mseed.remove_response(
                    inventory=inv,
                    output="VEL",
                    pre_filt=pre_filt,
                    zero_mean=True,
                    taper=True,
                )
        else:
            # Now we must use remove sensitivity instead
            mseed = mseed.remove_sensitivity(inventory=inv)
    except Exception:  # noqa: BLE001
        skipped_record = pd.DataFrame(
            {
                "record_id": [mseed_file.stem],
                "reason": ["Failed to remove sensitivity"],
            }
        )
        return None, skipped_record

    if channel[:2] not in ["HN", "BN"]:
        try:
            # differentiate data i.e., m/s to m/s^2
            mseed.differentiate()
        except ValueError:
            skipped_record = pd.DataFrame(
                {
                    "record_id": [mseed_file.stem],
                    "reason": [
                        "Failed to differentiate data after sensitivity removal"
                    ],
                }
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
            np.stack([trace.data for trace in mseed], axis=1)[np.newaxis, ...],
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
    with h5py.File(h5_ffp, "a") as f:
        group = f.create_group(mseed_file.stem)
        group.create_dataset(
            "p_prob_series",
            data=p_prob_series.astype(np.float32),
            dtype="float32",
            compression="lzf",
        )
        group.create_dataset(
            "s_prob_series",
            data=s_prob_series.astype(np.float32),
            dtype="float32",
            compression="lzf",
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
    geonet_networks: list[str] | None = None,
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
    geonet_networks : list[str], optional
        Networks that can fall back to the GeoNet FDSN when no station xml is saved, by default None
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
            geonet_networks=geonet_networks,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PhaseNet on mseed files.")
    parser.add_argument(
        "mseed_files_ffp",
        type=Path,
        help="File path to a list of mseed files to process.",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Output directory for skipped records and phase arrival information.",
    )
    parser.add_argument(
        "--bypass_ffp",
        type=Path,
        help="Optional bypass file path with known p and s wave datetimes.",
        default=None,
    )
    parser.add_argument(
        "--xml_dir",
        type=Path,
        help="Optional directory containing station xml files to use for sensitivity removal.",
        default=None,
    )
    parser.add_argument(
        "--geonet_networks",
        type=lambda networks: networks.split(","),
        help="Comma separated networks that can fall back to the GeoNet FDSN, e.g. NZ,IU.",
        default=None,
    )
    parser.add_argument(
        "--station_extraction_ffp",
        type=Path,
        help="Optional station extraction table with ptime_est used to guide the P pick.",
        default=None,
    )
    parser.add_argument(
        "--pick_method",
        choices=PICK_METHODS,
        help="P/S pick method: ptime_est (default) or argmax (pre-4p4 behaviour).",
        default="ptime_est",
    )
    args = parser.parse_args()
    run_phasenet(
        args.mseed_files_ffp,
        args.output_dir,
        args.bypass_ffp,
        args.xml_dir,
        args.geonet_networks,
        args.station_extraction_ffp,
        args.pick_method,
    )
