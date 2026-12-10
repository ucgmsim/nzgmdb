"""Theoretical P-wave arrival (ptime_est) from TauP iasp91, shared by extraction and P-wave estimation."""

import functools

from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel

from nzgmdb.management import config as cfg


@functools.cache
def _taup_model() -> TauPyModel:
    """
    The iasp91 TauP model, loaded once per process

    Returns
    -------
    TauPyModel
        The iasp91 model
    """
    return TauPyModel(model="iasp91")


def p_travel_time(depth_km: float, distance_deg: float) -> tuple[float, str] | None:
    """
    First P travel time, trying the configured priority phases in order

    Parameters
    ----------
    depth_km : float
        Source depth in km
    distance_deg : float
        Epicentral distance in degrees

    Returns
    -------
    tuple[float, str] | None
        Travel time in seconds and the phase name, or None if no phase arrives
    """
    for phase in cfg.Config().get_value("priority_phase_list"):
        arrivals = _taup_model().get_travel_times(
            source_depth_in_km=max(depth_km, 0.0),
            distance_in_degree=distance_deg,
            phase_list=[phase],
        )
        if arrivals:
            return arrivals[0].time, arrivals[0].name
    return None


def theoretical_p_arrival(
    origin_time: UTCDateTime,
    origin_lat: float,
    origin_lon: float,
    depth_km: float,
    station_lat: float,
    station_lon: float,
) -> tuple[UTCDateTime, str] | None:
    """
    Theoretical P arrival time at a station for an event origin

    Parameters
    ----------
    origin_time : UTCDateTime
        Event origin time
    origin_lat : float
        Event latitude
    origin_lon : float
        Event longitude
    depth_km : float
        Event depth in km
    station_lat : float
        Station latitude
    station_lon : float
        Station longitude

    Returns
    -------
    tuple[UTCDateTime, str] | None
        P arrival time and phase name, or None if no phase arrives
    """
    dist_m, _, _ = gps2dist_azimuth(origin_lat, origin_lon, station_lat, station_lon)
    travel = p_travel_time(depth_km, kilometers2degrees(dist_m / 1000))
    if travel is None:
        return None
    return origin_time + travel[0], travel[1]
