"""
Tests for refreshing the real-time earthquake source table from the GeoNet quake API.
"""

import datetime
from pathlib import Path

import pandas as pd
import pytest

from nzgmdb.data_retrieval import geonet
from nzgmdb.management import file_structure
from nzgmdb.real_time import pipeline

# 2026p944753: first fetch got the preliminary origin, GeoNet's final origin
# kept the location but moved the origin time 7.26 s later
PRELIMINARY_ROW = {
    "evid": "2026p944753",
    "datetime": "2026-12-16T13:24:21.337495Z",
    "lat": -37.210731506,
    "lon": 176.777923584,
    "depth": 206.49197387695312,
    "loc_type": "LOCSAT",
    "mag": 4.56,
}
FINAL_INFO = {
    "mag": 4.552225484106201,
    "lat": -37.218009949,
    "lon": 176.760299683,
    "depth": 206.08383178710938,
    "quality": "best",
    "locality": "70 km north-east of Tauranga",
    "origin_time": datetime.datetime(
        2026, 12, 16, 13, 24, 28, 600000, tzinfo=datetime.UTC
    ),
}


def test_update_eq_source_table_refreshes_origin_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The origin time is refreshed with the location, other columns are kept."""
    flatfile_dir = file_structure.get_flatfile_dir(tmp_path)
    flatfile_dir.mkdir(parents=True)
    eq_source_ffp = (
        flatfile_dir / file_structure.PreFlatfileNames.EARTHQUAKE_SOURCE_TABLE_GEONET
    )
    pd.DataFrame([PRELIMINARY_ROW]).to_csv(eq_source_ffp, index=False)
    monkeypatch.setattr(geonet, "fetch_quake", lambda evid: FINAL_INFO)

    event_info = pipeline.update_eq_source_table(tmp_path)

    row = pd.read_csv(eq_source_ffp).iloc[0]
    assert event_info is FINAL_INFO
    assert row["datetime"] == "2026-12-16T13:24:28.600000Z"
    for column in ["mag", "lat", "lon", "depth"]:
        assert row[column] == pytest.approx(FINAL_INFO[column])
    assert row["loc_type"] == "LOCSAT"
