"""
Requests to the SeismicNow API, each reported in the event's Slack thread.
"""

import logging

import requests

from nzgmdb.management import config as cfg
from nzgmdb.management import slack

logger = logging.getLogger(__name__)

# Seconds to wait for SeismicNow, which re-reads the event's flatfiles on add / update
SEISMIC_NOW_TIMEOUT_S = 120


def is_below_threshold(event_info: dict) -> bool:
    """
    Check if an event is below the SeismicNow magnitude threshold at 'best' quality.

    Parameters
    ----------
    event_info : dict
        The latest GeoNet values from geonet.fetch_quake.

    Returns
    -------
    bool
        True if the event should not be on SeismicNow.
    """
    min_mag = cfg.Config().get_value("seismic_now_min_mag")
    return event_info["quality"] == "best" and event_info["mag"] < min_mag


def below_threshold_reason(event_info: dict) -> str:
    """
    Explain why an event is not kept on SeismicNow.

    Parameters
    ----------
    event_info : dict
        The latest GeoNet values from geonet.fetch_quake.

    Returns
    -------
    str
        Reason text for Slack.
    """
    return slack.format_below_threshold(
        event_info["mag"], cfg.Config().get_value("seismic_now_min_mag")
    )


def _request(method: str, endpoint: str, **kwargs) -> str | None:
    """
    Send a request to the SeismicNow API.

    Parameters
    ----------
    method : str
        HTTP method, e.g. "POST".
    endpoint : str
        API endpoint, e.g. "earthquakes/add".
    **kwargs
        Passed to requests.request (params, json).

    Returns
    -------
    str or None
        None on success, otherwise the error text for Slack.
    """
    url = f"{cfg.Config().get_url('seismic_now_api_url')}/{endpoint}"
    try:
        response = requests.request(
            method, url, timeout=SEISMIC_NOW_TIMEOUT_S, **kwargs
        )
    except requests.RequestException as exc:
        error = slack.format_error(exc)
    else:
        if response.ok:
            logger.info("SeismicNow %s %s: %s", method, endpoint, response.text)
            return None
        error = slack.format_response_error(response)
    logger.error("SeismicNow %s %s failed: %s", method, endpoint, error)
    return error


def add_event(event_id: str, event_info: dict, thread: slack.EventThread) -> bool:
    """
    Add an event to SeismicNow at basic processing, with its Slack thread for later replies.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    event_info : dict
        The latest GeoNet values from geonet.fetch_quake.
    thread : slack.EventThread
        Slack thread of the event.

    Returns
    -------
    bool
        True if SeismicNow added the event.
    """
    summary = slack.format_event_summary(event_id, **event_info)
    params = {"earthquake_id": event_id}
    if thread.ts is not None:
        params["slack_thread_ts"] = thread.ts
    error = _request("POST", "earthquakes/add", params=params)
    if error is not None:
        thread.reply(slack.format_request_failure("add to SeismicNow", error))
        thread.set_status(slack.STATUS_FAILED, summary)
        return False
    thread.reply(
        f"Added to SeismicNow (basic processing): {slack.format_event_line(**event_info)}"
    )
    thread.set_status(slack.STATUS_BASIC, summary)
    return True


def update_event(event_id: str, event_info: dict, thread: slack.EventThread) -> bool:
    """
    Update an event on SeismicNow with its final processing.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    event_info : dict
        The latest GeoNet values from geonet.fetch_quake.
    thread : slack.EventThread
        Slack thread of the event.

    Returns
    -------
    bool
        True if SeismicNow updated the event.
    """
    summary = slack.format_event_summary(event_id, **event_info)
    error = _request("POST", "earthquakes/update", json={"earthquake_id": event_id})
    if error is not None:
        thread.reply(slack.format_request_failure("update on SeismicNow", error))
        thread.set_status(slack.STATUS_FAILED, summary)
        return False
    thread.reply(f"Completed final processing: {slack.format_event_line(**event_info)}")
    thread.set_status(slack.STATUS_FINAL, summary)
    return True


def remove_event(event_id: str, event_info: dict, thread: slack.EventThread) -> bool:
    """
    Remove an event that fell below the magnitude threshold from SeismicNow.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    event_info : dict
        The latest GeoNet values from geonet.fetch_quake.
    thread : slack.EventThread
        Slack thread of the event.

    Returns
    -------
    bool
        True if SeismicNow removed the event.
    """
    summary = slack.format_event_summary(event_id, **event_info)
    reason = below_threshold_reason(event_info)
    error = _request("DELETE", "earthquakes/delete", json={"earthquake_id": event_id})
    if error is not None:
        thread.reply(
            slack.format_request_failure(
                f"remove from SeismicNow for falling {reason}", error
            )
        )
        thread.set_status(slack.STATUS_FAILED, summary)
        return False
    thread.reply(f"🗑️ Removed from SeismicNow after final processing: {reason}")
    thread.set_status(slack.STATUS_REMOVED, summary)
    return True


def update_event_cmt(event_id: str, thread: slack.EventThread) -> bool:
    """
    Ask SeismicNow to update an event, applying its new CMT solution and runs.

    SeismicNow replies in the event's Slack thread when the solution is applied,
    so only failures are reported here.

    Parameters
    ----------
    event_id : str
        GeoNet event/public ID.
    thread : slack.EventThread
        Slack thread of the event, for failure replies.

    Returns
    -------
    bool
        True if SeismicNow updated the event.
    """
    error = _request("POST", "earthquakes/update", json={"earthquake_id": event_id})
    if error is not None:
        thread.reply(
            slack.format_request_failure("add the CMT solution to SeismicNow", error)
        )
        return False
    return True
