"""
File that contains the function scripts that can be called to run the NZGMDB pipeline.
"""

from datetime import datetime
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from obspy import UTCDateTime
from obspy.core.event import Origin

from IM.ims import IM
from nzgmdb.calculation import aftershocks, distances, fmax, ims, snr
from nzgmdb.data_processing import merge_flatfiles, process_observed, quality_db
from nzgmdb.data_retrieval import geonet, sites, tect_domain, waveform_extraction
from nzgmdb.gmc import estimate as gmc_estimate
from nzgmdb.management import config as cfg
from nzgmdb.management import file_structure
from nzgmdb.phase_arrival import estimate, gen_phase_arrival_table
from nzgmdb.scripts import run_gmc, upload_to_dropbox
from qcore import cli

app = typer.Typer(pretty_exceptions_enable=False)


@cli.from_docstring(app)
def fetch_geonet_data(
    main_dir: Annotated[Path, typer.Argument(file_okay=False)],
    start_date: Annotated[datetime, typer.Argument()],
    end_date: Annotated[datetime, typer.Argument()],
    n_procs: Annotated[int, typer.Option()] = 1,
    batch_size: Annotated[int, typer.Option()] = 500,
    only_event_ids: Annotated[
        list[str], typer.Option(callback=lambda x: [] if x is None else x[0].split(","))
    ] = None,
    only_sites: Annotated[
        list[str], typer.Option(callback=lambda x: [] if x is None else x[0].split(","))
    ] = None,
    only_record_ids_ffp: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = None,
    real_time: Annotated[bool, typer.Option()] = False,
    mp_sites: Annotated[bool, typer.Option()] = False,
    add_tmp_arrays: Annotated[
        bool,
        typer.Option(
            is_flag=True,
        ),
    ] = False,
):
    """
    Fetch earthquake data from Geonet and generate the earthquake source and station magnitude tables.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (highest level directory).
    start_date : datetime
        The start date to filter the earthquake data.
    end_date : datetime
        The end date to filter the earthquake data.
    n_procs : int, optional
        Number of processes to use (default is 1).
    batch_size : int, optional
        The batch size for the Geonet data retrieval, specifying how many events to process at a time (default is 500).
    only_event_ids : list[str], optional
        A list of event IDs to filter the earthquake data, separated by commas (default is None).
    only_sites : list[str], optional
        A list of site names to filter the earthquake data, separated by commas (default is None).
    only_record_ids_ffp : Path, optional
        The full file path to a set of record IDs to only run for (default is None).
    real_time : bool, optional
        If True, the function will run in real-time mode by using a different client (default is False).
    mp_sites : bool, optional
        If True, the function will use multiprocessing over sites instead of events (default is False).
    add_tmp_arrays : bool, optional
        If True, temporary arrays will be added to the database run (default is False).
    """
    geonet.parse_geonet_information(
        main_dir,
        start_date,
        end_date,
        n_procs,
        batch_size,
        only_event_ids,
        only_sites,
        only_record_ids_ffp,
        real_time,
        mp_sites,
        add_tmp_arrays,
    )


@cli.from_docstring(app)
def extract_waveforms(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    station_extraction_table_ffp: Annotated[
        Path,
        typer.Argument(
            exists=True,
            dir_okay=False,
        ),
    ],
    n_procs: Annotated[int, typer.Option()] = 1,
    only_record_ids_ffp: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    batch_size: Annotated[
        int,
        typer.Option(),
    ] = 1000,
    tmp_array_dir: Annotated[
        Path,
        typer.Option(
            exists=True,
            file_okay=False,
        ),
    ] = None,
    real_time: Annotated[bool, typer.Option()] = False,
):
    """
    Extract waveforms using the station extraction table and save them as MiniSEED files.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    station_extraction_table_ffp : Path
        The full file path to the station extraction table, which contains the information on which stations to extract waveforms from
        and the parameters for the extraction.
    n_procs : int, optional
        The number of processes to use for waveform extraction (default is 1).
    only_record_ids_ffp : Path, optional
        The full file path to a set of record IDs to only run for. If provided, only these records will be processed.
    batch_size : int, optional
        The batch size for how many extracted waveforms to process before checkpointing (default is 1000).
    tmp_array_dir : Path, optional
        The directory the saved temporary array data is to be used for waveform extraction.
    real_time : bool, optional
        If True, the function will run in real-time mode by using a different client (default is False).
    """
    waveform_extraction.extract_waveforms(
        main_dir,
        station_extraction_table_ffp,
        n_procs,
        only_record_ids_ffp,
        batch_size,
        tmp_array_dir,
        real_time,
    )


@cli.from_docstring(app)
def merge_tect_domain(
    eq_source_ffp: Annotated[
        Path,
        typer.Argument(
            readable=True,
            exists=True,
        ),
    ],
    out_ffp: Annotated[
        Path,
        typer.Argument(
            dir_okay=False,
        ),
    ],
    n_procs: Annotated[int, typer.Option()] = 1,
):
    """
    Add tectonic domains to the earthquake source table.

    Parameters
    ----------
    eq_source_ffp : Path
        The file path to the earthquake source table.
    out_ffp : Path
        The output csv file for the earthquake source table with tectonic domains.
    n_procs : int, optional
        Number of processes to use (default is 1).
    """
    tect_domain.add_tect_domain(eq_source_ffp, out_ffp, n_procs)


@cli.from_docstring(app)
def make_phase_arrival_table(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    n_procs: Annotated[int, typer.Option()] = 1,
    n_batches: Annotated[
        int,
        typer.Option(),
    ] = None,
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Generate the phase arrival table using mseed data and a P-wave picker.

    This function requires the mseed files to be generated beforehand.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
        Glob is used to find all mseed files recursively.
    n_procs : int, optional
        Number of processes to use (default is 1).
    n_batches : int, optional
        The number of batches to split the mseed files into for processing.
        If not provided, it will be determined automatically based on the number of mseed files and n_procs.
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file for custom P-wave index values.
        This allows you to specify custom P-wave index values for records that may not be
        processed by PhaseNet or done incorrectly.
    """
    gen_phase_arrival_table.generate_phase_arrival_table(
        main_dir,
        n_procs,
        n_batches,
        bypass_records_ffp,
        xml_dir=file_structure.get_stationxml_dir(main_dir),
    )


def make_origin(
    origin_time: str | None,
    origin_lat: float | None,
    origin_lon: float | None,
    origin_depth_km: float | None,
) -> Origin | None:
    """
    Event origin from the estimate command options

    Parameters
    ----------
    origin_time : str | None
        Event origin time (ISO format), None for no origin
    origin_lat : float | None
        Event latitude
    origin_lon : float | None
        Event longitude
    origin_depth_km : float | None
        Event depth in km

    Returns
    -------
    Origin | None
        The origin (depth in m), or None if no origin_time is given

    Raises
    ------
    typer.BadParameter
        If origin_time is given without the location and depth.
    """
    if origin_time is None:
        return None
    if None in (origin_lat, origin_lon, origin_depth_km):
        raise typer.BadParameter(
            "origin_time needs origin_lat, origin_lon and origin_depth_km"
        )
    return Origin(
        time=UTCDateTime(origin_time),
        latitude=origin_lat,
        longitude=origin_lon,
        depth=origin_depth_km * 1000,
    )


@cli.from_docstring(app)
def estimate_p_wave(
    mseed_files: Annotated[
        list[Path],
        typer.Argument(exists=True, dir_okay=False),
    ],
    output_ffp: Annotated[Path, typer.Option(dir_okay=False)] = None,
    xml_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)] = None,
    station_extraction_ffp: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = None,
    origin_time: Annotated[str, typer.Option()] = None,
    origin_lat: Annotated[float, typer.Option()] = None,
    origin_lon: Annotated[float, typer.Option()] = None,
    origin_depth_km: Annotated[float, typer.Option()] = None,
):
    """
    Pick the P and S waves for a few mseed files, guided by the theoretical P arrival.

    The theoretical P comes from the given origin, else the station extraction table,
    else the event id in the file name looked up with the FDSN event providers in
    config.yaml (event_providers). Without one, the first PhaseNet peak is used.

    Parameters
    ----------
    mseed_files : list[Path]
        Mseed files named <evid>_<sta>_<chan>_<loc>.mseed
    output_ffp : Path, optional
        CSV to save the picks to, by default None (printed only)
    xml_dir : Path, optional
        Directory of saved NET.STA.xml station files, by default None (FDSN is used)
    station_extraction_ffp : Path, optional
        Station extraction table with ptime_est per evid and station, by default None
    origin_time : str, optional
        Event origin time (ISO format) to use for every record, by default None
    origin_lat : float, optional
        Event latitude, needed with origin_time
    origin_lon : float, optional
        Event longitude, needed with origin_time
    origin_depth_km : float, optional
        Event depth in km, needed with origin_time
    """
    origin = make_origin(origin_time, origin_lat, origin_lon, origin_depth_km)
    picks_df, skipped_df = estimate.estimate_p_wave(
        mseed_files, origin, xml_dir, station_extraction_ffp
    )
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(picks_df)
        if not skipped_df.empty:
            print(skipped_df)
    if output_ffp is not None:
        picks_df.to_csv(output_ffp, index=False)


@cli.from_docstring(app)
def estimate_gmc(
    mseed_files: Annotated[
        list[Path],
        typer.Argument(exists=True, dir_okay=False),
    ],
    output_ffp: Annotated[Path, typer.Option(dir_okay=False)] = None,
    features_ffp: Annotated[Path, typer.Option(dir_okay=False)] = None,
    xml_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)] = None,
    station_extraction_ffp: Annotated[
        Path, typer.Option(exists=True, dir_okay=False)
    ] = None,
    origin_time: Annotated[str, typer.Option()] = None,
    origin_lat: Annotated[float, typer.Option()] = None,
    origin_lon: Annotated[float, typer.Option()] = None,
    origin_depth_km: Annotated[float, typer.Option()] = None,
):
    """
    GMC quality score, Fmin and multi-earthquake probability for a few mseed files.

    The P and S picks are made as in estimate-p-wave (guided by the theoretical P from
    the given origin, the station extraction table or the FDSN event providers), then
    the GMC features and model run as in a full run.

    Parameters
    ----------
    mseed_files : list[Path]
        Mseed files named <evid>_<sta>_<chan>_<loc>.mseed
    output_ffp : Path, optional
        CSV to save the scores to, by default None (printed only)
    features_ffp : Path, optional
        CSV to save the GMC features to, by default None (not saved)
    xml_dir : Path, optional
        Directory of saved NET.STA.xml station files, by default None (FDSN is used)
    station_extraction_ffp : Path, optional
        Station extraction table with ptime_est per evid and station, by default None
    origin_time : str, optional
        Event origin time (ISO format) to use for every record, by default None
    origin_lat : float, optional
        Event latitude, needed with origin_time
    origin_lon : float, optional
        Event longitude, needed with origin_time
    origin_depth_km : float, optional
        Event depth in km, needed with origin_time
    """
    origin = make_origin(origin_time, origin_lat, origin_lon, origin_depth_km)
    results_df, features_df, skipped_df = gmc_estimate.estimate_gmc(
        mseed_files, origin, xml_dir, station_extraction_ffp
    )
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(results_df)
        if not skipped_df.empty:
            print(skipped_df)
    if output_ffp is not None:
        results_df.to_csv(output_ffp, index=False)
    if features_ffp is not None:
        features_df.to_csv(features_ffp, index_label="record_id")


@cli.from_docstring(app)
def calculate_snr(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    phase_table_path: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
        ),
    ] = None,
    meta_output_dir: Annotated[
        Path,
        typer.Option(
            file_okay=False,
        ),
    ] = None,
    snr_fas_output_dir: Annotated[
        Path,
        typer.Option(
            file_okay=False,
        ),
    ] = None,
    n_procs: Annotated[int, typer.Option()] = 1,
    batch_size: Annotated[
        int,
        typer.Option(),
    ] = 5000,
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Calculate the signal-to-noise ratio (SNR) of waveforms and compute the Fourier Amplitude Spectrum (FAS).

    This function requires the phase arrival table and mseed files to be generated beforehand.
    Allows custom output directories for metadata, SNR, and FAS output. If not provided,
    the default directories are used as if running the full NZGMDB pipeline.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    phase_table_path : Path, optional
        Path to the phase arrival table. If not provided, defaults to the expected location.
    meta_output_dir : Path, optional
        Path to the output directory for metadata and skipped records. Defaults to the expected location.
    snr_fas_output_dir : Path, optional
        Path to the output directory for the SNR and FAS data. Defaults to the expected location.
    n_procs : int, optional
        Number of processes to use (default is 1).
    batch_size : int, optional
        The batch size for SNR calculation (default is 5000).
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file for custom P-wave index values.
    """
    if phase_table_path is None:
        phase_table_path = (
            file_structure.get_flatfile_dir(main_dir)
            / file_structure.PreFlatfileNames.PHASE_ARRIVAL_TABLE
        )
    if meta_output_dir is None:
        meta_output_dir = file_structure.get_flatfile_dir(main_dir)
    if snr_fas_output_dir is None:
        snr_fas_output_dir = file_structure.get_snr_fas_dir(main_dir)

    snr.compute_snr_for_mseed_data(
        main_dir,
        phase_table_path,
        meta_output_dir,
        snr_fas_output_dir,
        n_procs,
        batch_size=batch_size,
        bypass_records_ffp=bypass_records_ffp,
    )


@cli.from_docstring(app)
def calc_fmax(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    meta_output_dir: Annotated[
        Path,
        typer.Option(
            file_okay=False,
        ),
    ] = None,
    waveform_dir: Annotated[
        Path,
        typer.Option(
            file_okay=False,
        ),
    ] = None,
    snr_fas_output_dir: Annotated[
        Path,
        typer.Option(
            file_okay=False,
        ),
    ] = None,
    batches_dir: Annotated[
        Path,
        typer.Option(
            file_okay=False,
        ),
    ] = None,
    n_procs: Annotated[int, typer.Option()] = 1,
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    batch_size: Annotated[int, typer.Option()] = 20000,
):
    """
    Calculate the maximum usable frequency (fmax) for waveforms.

    This function requires the SNR/FAS files and SNR metadata. Several parameters
    are configured in the config file.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    meta_output_dir : Path, optional
        Path to the output directory for metadata and skipped records. Defaults to the expected location.
    waveform_dir : Path, optional
        Path to the directory containing the mseed files to process. Defaults to the expected location.
    snr_fas_output_dir : Path, optional
        Path to the output directory for the SNR and FAS data. Defaults to the expected location.
    batches_dir : Path, optional
        Path to the directory to save the batch files for processing. Defaults to a "fmax" directory within the main directory.
    n_procs : int, optional
        Number of processes to use (default is 1).
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file for custom fmax values.
    batch_size : int, optional
        The number of mseed files to process in each batch, by default 20000.
    """
    if meta_output_dir is None:
        meta_output_dir = file_structure.get_flatfile_dir(main_dir)
    if waveform_dir is None:
        waveform_dir = file_structure.get_waveform_dir(main_dir)
    if snr_fas_output_dir is None:
        snr_fas_output_dir = file_structure.get_snr_fas_dir(main_dir)
    if batches_dir is None:
        batches_dir = file_structure.get_fmax_dir(main_dir)

    fmax.run_full_fmax_calc(
        meta_output_dir,
        waveform_dir,
        snr_fas_output_dir,
        batches_dir,
        n_procs,
        bypass_records_ffp,
        batch_size,
    )


@cli.from_docstring(app)
def process_records(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    gmc_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
        ),
    ] = None,
    fmax_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
        ),
    ] = None,
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    n_procs: Annotated[int, typer.Option()] = 1,
):
    """
    Process mseed files into txt files and log skipped records.

    This function converts mseed files to txt format and saves skipped records
    with reasons in a CSV file.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    gmc_ffp : Path, optional
        The full file path to the GMC predictions file. Defaults to the expected location.
    fmax_ffp : Path, optional
        The full file path to the Fmax file. Defaults to the expected location.
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file.
    n_procs : int, optional
        The number of processes to use (default is 1).
    """
    if gmc_ffp is None:
        gmc_ffp = (
            file_structure.get_flatfile_dir(main_dir)
            / file_structure.FlatfileNames.GMC_PREDICTIONS
        )
    if fmax_ffp is None:
        fmax_ffp = (
            file_structure.get_flatfile_dir(main_dir)
            / file_structure.FlatfileNames.FMAX
        )

    process_observed.process_mseeds_to_txt(
        main_dir, gmc_ffp, fmax_ffp, bypass_records_ffp, n_procs
    )


@cli.from_docstring(app)
def run_im_calculation(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    n_procs: Annotated[int, typer.Option()] = 1,
    intensity_measures: Annotated[
        str | None,
        typer.Option(
            callback=lambda x: (
                None
                if x is None or (isinstance(x, (list, tuple)) and not x)
                else [
                    IM(i.strip())
                    for i in (x[0] if isinstance(x, (list, tuple)) else x).split(",")
                    if i.strip()
                ]
            ),
        ),
    ] = None,
    batch_size: Annotated[int, typer.Option()] = 5000,
    force_recompute: Annotated[bool, typer.Option()] = False,
):
    """
    Run IM Calculation on processed waveform files.

    This function computes intensity measures (IMs) for processed waveform files in batches,
    saving a parquet file per batch for each component in the IM merge directory.
    Batches that are already complete are skipped.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    n_procs : int, optional
        The number of processes to use (default is 1).
    intensity_measures : list[IM], optional
        The list of intensity measures to calculate, by default None and will use the config file.
    batch_size : int, optional
        The number of records in each batch (default is 5000).
    force_recompute : bool, optional
        Recalculate every batch, ignoring completed batches of an earlier run (default is False).
        Needed if the records were reprocessed since the earlier run.
    """
    ims.compute_ims_for_all_processed_records(
        main_dir, n_procs, intensity_measures, batch_size, force_recompute
    )


@cli.from_docstring(app)
def generate_site_table_basin(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    nzcvm_data_ffp: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    add_tmp_arrays: Annotated[
        bool,
        typer.Option(
            is_flag=True,
        ),
    ] = False,
):
    """
    Generate the site table basin flatfile.

    This function creates a site table with basin information and saves it as a flatfile.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    nzcvm_data_ffp : Path
        The full file path to the nzcvm_data repository that stores the basin information.
    add_tmp_arrays : bool, optional
        If True, temporary arrays will be added to the site table (default is False).
    """
    main_dir.mkdir(parents=True, exist_ok=True)
    # Generate the site basin flatfile
    flatfile_dir = file_structure.get_flatfile_dir(main_dir)
    flatfile_dir.mkdir(parents=True, exist_ok=True)

    site_df, station_df = sites.create_site_table_response(add_tmp_arrays)
    site_df = sites.add_site_basins(site_df, nzcvm_data_ffp)

    station_df.to_csv(
        flatfile_dir / file_structure.PreFlatfileNames.STATION_TABLE, index=False
    )
    site_df.to_csv(
        flatfile_dir / file_structure.PreFlatfileNames.SITE_TABLE, index=False
    )


@cli.from_docstring(app)
def calculate_distances(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    n_procs: Annotated[int, typer.Option(help="The number of processes to use")] = 1,
):
    """
    Calculate the distances between the earthquake source and the station.

    This function computes the distances between earthquake sources and seismic stations
    and saves the results to the appropriate output location.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    n_procs : int, optional
        The number of processes to use, by default 1.
    """
    distances.calc_distances(main_dir, n_procs)


@cli.from_docstring(app)
def calculate_aftershocks(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
):
    """
    Calculate the aftershock flags for the earthquake source table.

    This function determines whether earthquakes in the source table are classified as aftershocks
    based on predefined criteria and updates the table accordingly.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    """
    aftershocks.merge_aftershocks(main_dir)


@cli.from_docstring(app)
def merge_flat_files(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Merge all flatfiles together for final output and ensure correct filtering for only results with IM values.

    This function consolidates various flatfiles into a single output file while ensuring that only results
    containing IM values are included. It also integrates bypass records if provided.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file, if applicable.
    """
    merge_flatfiles.merge_flatfiles(main_dir, bypass_records_ffp)


@cli.from_docstring(app)
def create_quality_db(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            readable=True,
            exists=True,
            dir_okay=False,
        ),
    ] = None,
):
    """
    Create a quality database for the NZGMDB results by running quality checks.

    This function generates a quality database by performing various quality checks on the NZGMDB results.
    It ensures that data integrity and consistency are maintained across the dataset.

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file, if applicable.
    """
    quality_db.create_quality_db(main_dir, bypass_records_ffp)


@cli.from_docstring(app)
def run_full_nzgmdb(
    main_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    start_date: Annotated[
        datetime,
        typer.Argument(),
    ],
    end_date: Annotated[
        datetime,
        typer.Argument(),
    ],
    nzcvm_data_ffp: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    n_procs: Annotated[int, typer.Option()] = 1,
    checkpoint: Annotated[
        bool,
        typer.Option(),
    ] = False,
    only_event_ids: Annotated[
        list[str],
        typer.Option(
            callback=lambda x: [] if x is None else x[0].split(","),
        ),
    ] = None,
    only_sites: Annotated[
        list[str],
        typer.Option(
            callback=lambda x: [] if x is None else x[0].split(","),
        ),
    ] = None,
    only_record_ids_ffp: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    geonet_batch_size: Annotated[
        int,
        typer.Option(),
    ] = 100,
    snr_batch_size: Annotated[
        int,
        typer.Option(),
    ] = 5000,
    phase_arrival_n_batches: Annotated[
        int,
        typer.Option(),
    ] = None,
    gmc_n_batches: Annotated[
        int,
        typer.Option(),
    ] = None,
    real_time: Annotated[
        bool,
        typer.Option(),
    ] = False,
    upload: Annotated[
        bool,
        typer.Option(),
    ] = False,
    create_quality_db: Annotated[
        bool,
        typer.Option(),
    ] = False,
    bypass_records_ffp: Annotated[
        Path,
        typer.Option(
            exists=True,
            dir_okay=False,
        ),
    ] = None,
    add_tmp_arrays: Annotated[
        bool,
        typer.Option(),
    ] = False,
    tmp_array_data_dir: Annotated[
        Path,
        typer.Option(
            exists=True,
            file_okay=False,
        ),
    ] = None,
    machine: Annotated[
        cfg.MachineName,
        typer.Option(
            case_sensitive=False,
        ),
    ] = None,
):
    """
    Run the Entire NZGMDB pipeline.

    This function orchestrates the full pipeline of NZGMDB, executing all necessary steps sequentially.

    Steps Included:
    - Generate site table with basin information
    - Fetch Geonet data
    - Waveform extraction
    - Merge tectonic domains
    - Generate phase arrival table
    - Calculate SNR
    - Calculate Fmax
    - Run GMC
    - Process and filter waveform data to txt files
    - Calculate IMs (batched parquet files, merged in merge flat files)
    - Calculate distances
    - Merge aftershocks
    - Merge flat files
    - Create the quality database (if specified)
    - Upload results to Dropbox (if specified)

    Parameters
    ----------
    main_dir : Path
        The main directory of the NZGMDB results (Highest level directory).
    start_date : datetime
        The start date to filter the earthquake data.
    end_date : datetime
        The end date to filter the earthquake data.
    nzcvm_data_ffp : Path
        The full file path to the nzcvm_data repository that stores the basin information.
    n_procs : int, optional
        The number of processes to use (default is 1).
    checkpoint : bool, optional
        If True, the function will check for already completed files and skip them (default is False).
    only_event_ids : list[str], optional
        A list of event ids to filter the earthquake data, separated by commas.
    only_sites : list[str], optional
        A list of site names to filter the earthquake data, separated by commas.
    only_record_ids_ffp : Path, optional
        The full file path to a set of record_ids to process only those records.
    geonet_batch_size : int, optional
        The batch size for Geonet data retrieval (default is 500).
    snr_batch_size : int, optional
        The batch size for the SNR calculation (default is 5000).
    phase_arrival_n_batches : int, optional
        The number of batches to split the phase arrival calculation into
        (default is None, which will automatically determine the number of batches based on the number of records and n_procs).
    gmc_n_batches : int, optional
        The number of batches to split the GMC prediction step into
        (default is None, which will automatically determine the number of batches based on the number of records and gmc_procs).
    real_time : bool, optional
        If True, the function will run in real-time mode using a different client (default is False).
    upload : bool, optional
        If True, the function will upload the results to Dropbox (default is False).
    create_quality_db : bool, optional
        If True, the function will create a quality database (default is False).
    bypass_records_ffp : Path, optional
        The full file path to the bypass records file, if applicable.
    add_tmp_arrays : bool, optional
        If True, temporary arrays will be added to the database run (default is False).
    tmp_array_data_dir : Path, optional
        The directory containing temporary array data, required if add_tmp_arrays is True.
    machine : cfg.MachineName, optional
        The machine name to use for process configuration (default is None).
    """
    main_dir.mkdir(parents=True, exist_ok=True)
    config = cfg.Config()

    # Check that if add_tmp_arrays is True, tmp_array_data_dir is provided
    if add_tmp_arrays and tmp_array_data_dir is None:
        raise ValueError(
            "tmp_array_data_dir must be provided if add_tmp_arrays is True."
        )

    # Generate the site basin flatfile
    flatfile_dir = file_structure.get_flatfile_dir(main_dir)
    flatfile_dir.mkdir(parents=True, exist_ok=True)
    if not (
        checkpoint
        and (flatfile_dir / file_structure.PreFlatfileNames.SITE_TABLE).exists()
    ):
        print("Generating site table basin flatfile")
        generate_site_table_basin(main_dir, nzcvm_data_ffp, add_tmp_arrays)

    # Fetch the Geonet data
    if not (
        checkpoint
        and (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_GEONET
        ).exists()
    ):
        print("Fetching Geonet data")
        geo_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.GEONET)
        )
        geonet.parse_geonet_information(
            main_dir,
            start_date,
            end_date,
            geo_n_procs,
            geonet_batch_size,
            only_event_ids,
            only_sites,
            only_record_ids_ffp,
            real_time,
            add_tmp_arrays=add_tmp_arrays,
        )

    # Extract Waveforms
    if not (
        checkpoint
        and (
            flatfile_dir
            / file_structure.PreFlatfileNames.STATION_MAGNITUDE_TABLE_EXTRACTION
        ).exists()
    ):
        print("Extracting waveforms")
        extract_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.EXTRACTION)
        )
        waveform_extraction.extract_waveforms(
            main_dir,
            flatfile_dir
            / file_structure.PreFlatfileNames.STATION_EXTRACTION_TABLE_GEONET,
            extract_n_procs,
            only_record_ids_ffp,
            batch_size=geonet_batch_size,
            tmp_array_dir=tmp_array_data_dir,
        )

    # Merge the tectonic domains
    if not (
        checkpoint
        and (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_TECTONIC
        ).exists()
    ):
        print("Merging tectonic domains")
        eq_source_ffp = (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_GEONET
        )
        eq_tect_domain_ffp = (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_TECTONIC
        )
        tect_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.TEC_DOMAIN)
        )
        tect_domain.add_tect_domain(eq_source_ffp, eq_tect_domain_ffp, tect_n_procs)

    # Generate the phase arrival table
    if not (
        checkpoint
        and (
            flatfile_dir / file_structure.PreFlatfileNames.PHASE_ARRIVAL_TABLE
        ).exists()
    ):
        print("Generating phase arrival table")
        phase_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.PHASE_TABLE)
        )
        gen_phase_arrival_table.generate_phase_arrival_table(
            main_dir,
            phase_n_procs,
            phase_arrival_n_batches,
            bypass_records_ffp,
            xml_dir=file_structure.get_stationxml_dir(main_dir),
        )

    # Generate SNR
    snr_fas_output_dir = file_structure.get_snr_fas_dir(main_dir)
    if not (
        checkpoint
        and (flatfile_dir / file_structure.FlatfileNames.SNR_METADATA).exists()
    ):
        print("Calculating SNR")
        phase_table_path = (
            flatfile_dir / file_structure.PreFlatfileNames.PHASE_ARRIVAL_TABLE
        )
        snr_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.SNR)
        )
        calculate_snr(
            main_dir,
            phase_table_path,
            flatfile_dir,
            snr_fas_output_dir,
            snr_n_procs,
            batch_size=snr_batch_size,
            bypass_records_ffp=bypass_records_ffp,
        )

    # Calculate Fmax
    if not (checkpoint and (flatfile_dir / file_structure.FlatfileNames.FMAX).exists()):
        print("Calculating Fmax")
        waveform_dir = file_structure.get_waveform_dir(main_dir)
        fmax_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.FMAX)
        )
        calc_fmax(
            main_dir,
            flatfile_dir,
            waveform_dir,
            snr_fas_output_dir,
            n_procs=fmax_n_procs,
            bypass_records_ffp=bypass_records_ffp,
        )

    # Run GMC
    if not (
        checkpoint
        and (flatfile_dir / file_structure.FlatfileNames.GMC_PREDICTIONS).exists()
    ):
        print("Running GMC")
        gmc_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.GMC)
        )
        run_gmc.run_gmc_processing(
            main_dir,
            gmc_n_procs,
            gmc_n_batches,
            bypass_records_ffp=bypass_records_ffp,
        )

    # Run filtering and processing of mseeds
    gmc_ffp = flatfile_dir / file_structure.FlatfileNames.GMC_PREDICTIONS
    fmax_ffp = flatfile_dir / file_structure.FlatfileNames.FMAX
    if not (
        checkpoint
        and (
            flatfile_dir
            / file_structure.SkippedRecordFilenames.PROCESSING_SKIPPED_RECORDS
        ).exists()
    ):
        print("Processing records")
        process_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.PROCESS)
        )
        process_records(
            main_dir, gmc_ffp, fmax_ffp, bypass_records_ffp, process_n_procs
        )

    # Run IM calculation
    print("Checking Im Calculations")
    if not (
        checkpoint
        and (
            flatfile_dir / file_structure.SkippedRecordFilenames.IM_CALC_SKIPPED_RECORDS
        ).exists()
    ):
        im_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.IM)
        )
        print("Calculating IMs")
        run_im_calculation(main_dir, im_n_procs)

    # Calculate distances
    if not (
        checkpoint
        and (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_DISTANCES
        ).exists()
    ):
        print("Calculating distances")
        dist_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.DISTANCES)
        )
        distances.calc_distances(main_dir, dist_n_procs)

    # Calculate aftershocks
    if not (
        checkpoint
        and (
            flatfile_dir
            / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_AFTERSHOCKS
        ).exists()
    ):
        print("Calculating aftershocks")
        aftershocks.merge_aftershocks(main_dir)

    # Merge flat files
    if not (
        checkpoint
        and (
            flatfile_dir / file_structure.FlatfileNames.GROUND_MOTION_IM_EAS_FAS_FLAT
        ).exists()
    ):
        print("Merging flat files")
        merge_flat_files(main_dir, bypass_records_ffp)

    if create_quality_db:
        print("Creating quality database")
        quality_db.create_quality_db(main_dir, bypass_records_ffp)

    # Upload to dropbox
    if upload:
        print("Uploading to Dropbox")
        up_n_procs = (
            n_procs
            if machine is None
            else config.get_n_procs(machine, cfg.WorkflowStep.UPLOAD)
        )
        upload_to_dropbox.upload_to_dropbox(main_dir, n_procs=up_n_procs)


@cli.from_docstring(app)
def merge_databases(
    flatfile_db_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    to_merge_db_dir: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=False,
        ),
    ],
    output_ffp: Annotated[
        Path,
        typer.Argument(),
    ],
):
    """
    Merge two databases together, allowing one to overwrite the other if duplicates are found.

    Parameters
    ----------
    flatfile_db_dir : Path
        The flatfile directory of the NZGMDB results (where the flatfiles are located).
    to_merge_db_dir : Path
        The flatfile directory of the NZGMDB results to replace and add to the main database.
    output_ffp : Path
        The full file path to place the output flatfiles for the merged database.
    """
    merge_flatfiles.merge_dbs(flatfile_db_dir, to_merge_db_dir, output_ffp)


if __name__ == "__main__":
    app()
