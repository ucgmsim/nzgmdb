"""Estimate P and S picks for a few mseed files, without running the full phase arrival step."""

import functools
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client as FDSN_Client
from obspy.core.event import Origin
from obspy.core.inventory import Inventory
from obspy.core.trace import Stats

from nzgmdb.data_retrieval import geonet, inventory_xml
from nzgmdb.management import config as cfg
from nzgmdb.management import custom_errors
from nzgmdb.mseed_management import reading
from nzgmdb.phase_arrival import run_phasenet, theoretical


class PtimeSource:
    """Labels for where the theoretical P arrival (ptime_est) came from."""

    ORIGIN = "origin"
    STATION_EXTRACTION = "station_extraction"
    NONE = "none"


@functools.cache
def fetch_event_origin(event_id: str) -> tuple[Origin, str] | None:
    """
    Preferred origin of an event from the first configured FDSN event provider that has it

    Parameters
    ----------
    event_id : str
        Event id in the provider's catalogue (e.g. a GeoNet public id)

    Returns
    -------
    tuple[Origin, str] | None
        The preferred origin and the provider it came from, or None if no provider has it
    """
    for provider in cfg.Config().get_value("event_providers"):
        try:
            event = FDSN_Client(provider).get_events(eventid=event_id)[0]
        except Exception:  # noqa: BLE001
            # obspy raises plain Exceptions for unknown ids and unreachable services
            continue
        origin, _ = geonet.get_preferred_origin_magnitude(event)
        if origin is not None:
            return origin, provider
    return None


def fetch_station_inventory(
    network: str,
    station: str,
    location: str,
    channel: str,
    xml_dir: Path | None = None,
) -> Inventory | None:
    """
    Station inventory with responses, from saved StationXML or the network's FDSN provider

    Parameters
    ----------
    network : str
        Network code
    station : str
        Station code
    location : str
        Location code
    channel : str
        Channel code of one component, e.g. HNZ
    xml_dir : Path, optional
        Directory of saved NET.STA.xml station files, by default None

    Returns
    -------
    Inventory | None
        The inventory, or None if it can't be found
    """
    if xml_dir is not None:
        inventory = inventory_xml.load_station_inventory(xml_dir, network, station)
        if inventory is not None:
            return inventory

    config = cfg.Config()
    provider_networks = {
        **config.get_value("main_providers_networks"),
        **config.get_value("tmp_array_providers_networks"),
    }
    provider = next(
        (prov for prov, nets in provider_networks.items() if network in nets), None
    )
    if provider is None:
        return None
    try:
        return FDSN_Client(provider).get_stations(
            level="response",
            network=network,
            station=station,
            location=location,
            channel=f"{channel[:2]}?",
        )
    except Exception:  # noqa: BLE001
        # obspy raises plain Exceptions for missing stations and unreachable services
        return None


def estimate_ptime(
    mseed_file: Path,
    stats: Stats,
    inventory: Inventory | None,
    origin: Origin | None = None,
    ptime_ests: dict[tuple[str, str], str] | None = None,
) -> tuple[UTCDateTime | None, str | None, str]:
    """
    Theoretical P arrival for a record, from the best available source

    The order is: the given origin, the station extraction table, then the event id
    in the file name looked up with the configured FDSN event providers.

    Parameters
    ----------
    mseed_file : Path
        Path to the mseed file, named <evid>_<sta>_<chan>_<loc>.mseed
    stats : Stats
        Header of one trace of the record
    inventory : Inventory | None
        Station inventory, needed for the station location
    origin : Origin, optional
        Event origin to use for every record, by default None
    ptime_ests : dict[tuple[str, str], str], optional
        ptime_est by (evid, sta) from a station extraction table, by default None

    Returns
    -------
    UTCDateTime | None
        The theoretical P arrival, None if it can't be estimated
    str | None
        The TauP phase name (None from the station extraction table or no estimate)
    str
        Where the estimate came from: origin, station_extraction, an FDSN provider or none
    """
    evid, station = mseed_file.stem.split("_")[:2]
    if origin is None and ptime_ests and (evid, station) in ptime_ests:
        return (
            UTCDateTime(ptime_ests[(evid, station)]),
            None,
            PtimeSource.STATION_EXTRACTION,
        )

    source = PtimeSource.ORIGIN
    if origin is None:
        fetched = fetch_event_origin(evid)
        if fetched is None:
            return None, None, PtimeSource.NONE
        origin, source = fetched

    if inventory is None:
        return None, None, PtimeSource.NONE
    try:
        coords = inventory.get_coordinates(
            f"{stats.network}.{stats.station}.{stats.location}.{stats.channel}",
            stats.starttime,
        )
    except Exception:  # noqa: BLE001
        # obspy raises plain Exceptions when the channel is not in the inventory
        return None, None, PtimeSource.NONE

    arrival = theoretical.theoretical_p_arrival(
        origin.time,
        origin.latitude,
        origin.longitude,
        (origin.depth or 0.0) / 1000,
        coords["latitude"],
        coords["longitude"],
    )
    if arrival is None:
        return None, None, PtimeSource.NONE
    return arrival[0], arrival[1], source


def estimate_p_wave(
    mseed_files: list[Path],
    origin: Origin | None = None,
    xml_dir: Path | None = None,
    station_extraction_ffp: Path | None = None,
    pick_method: str | None = None,
    h5_ffp: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pick the P and S waves for mseed files, with the theoretical P guiding the P pick

    Without an origin or a station extraction table, the event id in the file name is
    looked up with the FDSN event providers in config.yaml (event_providers). Records with
    no theoretical P fall back to the first PhaseNet peak.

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
    pick_method : str, optional
        "ptime_est" or "argmax", by default None (phase_pick_method in config.yaml)
    h5_ffp : Path, optional
        HDF5 file to save the probability series to, by default None (not saved)

    Returns
    -------
    pd.DataFrame
        One row per picked record: the phase arrival table columns plus
        ptime_est, ptime_phase and ptime_source
    pd.DataFrame
        Skipped records and the reasons
    """
    if pick_method is None:
        pick_method = cfg.Config().get_value("phase_pick_method")
    if pick_method not in run_phasenet.PICK_METHODS:
        raise ValueError(
            f"Unknown pick_method {pick_method}, use one of {run_phasenet.PICK_METHODS}"
        )

    ptime_ests = None
    if station_extraction_ffp is not None:
        extraction_df = pd.read_csv(station_extraction_ffp, dtype={"evid": str})
        extraction_df = extraction_df.dropna(subset=["ptime_est"])
        ptime_ests = dict(
            zip(
                zip(extraction_df["evid"], extraction_df["sta"]),
                extraction_df["ptime_est"],
            )
        )

    picks, skipped = [], []
    for mseed_file in map(Path, mseed_files):
        try:
            stats = reading.read_mseed_to_stream(mseed_file)[0].stats
        except custom_errors.InvalidMseedFileError:
            skipped.append(
                pd.DataFrame(
                    {"record_id": [mseed_file.stem], "reason": ["Invalid mseed file"]}
                )
            )
            continue
        inventory = fetch_station_inventory(
            stats.network, stats.station, stats.location, stats.channel, xml_dir
        )
        ptime_est, ptime_phase, ptime_source = estimate_ptime(
            mseed_file, stats, inventory, origin, ptime_ests
        )
        pick, skip = run_phasenet.process_mseed(
            mseed_file,
            h5_ffp,
            xml_dir=xml_dir,
            ptime_est=ptime_est,
            pick_method=pick_method,
            inventory=inventory,
        )
        if pick is not None:
            picks.append(
                pick.assign(
                    ptime_est=ptime_est,
                    ptime_phase=ptime_phase,
                    ptime_source=ptime_source,
                )
            )
        if skip is not None:
            skipped.append(skip)

    picks_df = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()
    skipped_df = (
        pd.concat(skipped, ignore_index=True)
        if skipped
        else pd.DataFrame(columns=["record_id", "reason"])
    )
    return picks_df, skipped_df
