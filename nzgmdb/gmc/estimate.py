"""GMC quality scores for a few mseed files, without a full NZGMDB run."""

import tempfile
from pathlib import Path

import pandas as pd
from obspy.core.event import Origin
from obspy.core.inventory import Inventory

from nzgmdb.management import custom_errors, file_structure
from nzgmdb.mseed_management import reading
from nzgmdb.phase_arrival import estimate as phase_estimate
from nzgmdb.scripts import run_gmc

# Columns kept from the picks for the estimate output
PICK_COLUMNS = [
    "p_wave_ix",
    "s_wave_ix",
    "p_wave_datetime",
    "s_wave_datetime",
    "p_wave_source",
    "ptime_source",
]


def gather_inventories(
    mseed_files: list[Path], xml_dir: Path | None, output_dir: Path
) -> None:
    """
    Save the station inventory of each record as NET.STA.xml, from xml_dir or FDSN

    Records of the same station share one file, so each station is fetched once
    per channel group.

    Parameters
    ----------
    mseed_files : list[Path]
        Mseed files named <evid>_<sta>_<chan>_<loc>.mseed
    xml_dir : Path | None
        Directory of saved NET.STA.xml station files, None to only use FDSN
    output_dir : Path
        Directory to write the NET.STA.xml files to
    """
    inventories: dict[tuple[str, str], Inventory] = {}
    fetched = set()
    for mseed_file in mseed_files:
        try:
            stats = reading.read_mseed_to_stream(mseed_file)[0].stats
        except (custom_errors.InvalidMseedFileError, IndexError):
            # Reported as skipped by the pick and feature steps
            continue
        key = (stats.network, stats.station, stats.location, stats.channel[:2])
        if key in fetched:
            continue
        fetched.add(key)
        inventory = phase_estimate.fetch_station_inventory(
            stats.network, stats.station, stats.location, stats.channel, xml_dir
        )
        if inventory is None:
            continue
        station_key = (stats.network, stats.station)
        if station_key in inventories:
            inventories[station_key] += inventory
        else:
            inventories[station_key] = inventory

    for (network, station), inventory in inventories.items():
        inventory.write(
            str(file_structure.get_stationxml_ffp(output_dir, network, station)),
            format="STATIONXML",
        )


def estimate_gmc(
    mseed_files: list[Path],
    origin: Origin | None = None,
    xml_dir: Path | None = None,
    station_extraction_ffp: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    GMC score, Fmin and multi-earthquake probability for each component of a few records

    P and S picks come from estimate_p_wave (guided by the theoretical P, as in a full
    run), then the GMC features and model run as in run_gmc.

    Parameters
    ----------
    mseed_files : list[Path]
        Mseed files named <evid>_<sta>_<chan>_<loc>.mseed
    origin : Origin, optional
        Event origin to use for every record (depth in m), by default None
    xml_dir : Path, optional
        Directory of saved NET.STA.xml station files, by default None (FDSN is used)
    station_extraction_ffp : Path, optional
        Station extraction table with ptime_est per evid and station, by default None

    Returns
    -------
    pd.DataFrame
        One row per record component: record_id, component, score, fmin, multi
        and the P and S picks used
    pd.DataFrame
        The GMC features per record component, indexed by record_id
    pd.DataFrame
        Skipped records and the reasons, with the step (phase_arrival or gmc)
    """
    mseed_files = [Path(mseed_file) for mseed_file in mseed_files]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_xml_dir = tmp_dir / "stationxml"
        tmp_xml_dir.mkdir()
        gather_inventories(mseed_files, xml_dir, tmp_xml_dir)

        # Picks and probability series, as the phase arrival step makes them
        prob_series_ffp = tmp_dir / "prob_series.h5"
        picks_df, phase_skipped_df = phase_estimate.estimate_p_wave(
            mseed_files,
            origin,
            tmp_xml_dir,
            station_extraction_ffp,
            h5_ffp=prob_series_ffp,
        )
        phase_table = (
            picks_df.drop_duplicates("record_id").set_index("record_id")
            if not picks_df.empty
            else pd.DataFrame(index=pd.Index([], name="record_id"))
        )

        # Records without picks go through the GMC PhaseNet fallback, as in run_gmc
        feature_dfs, gmc_skipped_df = run_gmc.extract_batch_features(
            mseed_files, tmp_xml_dir, phase_table, prob_series_ffp
        )

    predictions = run_gmc.predict_features(feature_dfs)
    results_df = pd.DataFrame(
        {
            "record_id": predictions["record"],
            "component": predictions["component"],
            "score": predictions["score_mean"],
            "fmin": predictions["fmin_mean"],
            "multi": predictions["multi_mean"],
        }
    )
    results_df = results_df.join(
        phase_table.reindex(columns=PICK_COLUMNS), on="record_id"
    ).sort_values(["record_id", "component"], ignore_index=True)

    features_df = pd.concat(
        [df.assign(component=comp) for comp, df in feature_dfs.items()]
    ).sort_index(kind="stable")
    skipped_df = pd.concat(
        [
            phase_skipped_df.assign(step="phase_arrival"),
            gmc_skipped_df.assign(step="gmc"),
        ],
        ignore_index=True,
    )
    return results_df, features_df, skipped_df
