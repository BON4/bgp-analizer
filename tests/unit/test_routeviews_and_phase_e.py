"""Unit tests for RouteViews downloader (E5) and Phase E policy/delta features."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.bgp.models import NormalizedBGPRecord
from src.correlation.correlator import CorrelatorConfig, EventCorrelator
from src.features.extractor import extract_features_from_correlation
from src.ingestion.routeviews import build_routeviews_update_urls


def test_routeviews_url_builder_15min_slots() -> None:
    t0 = datetime(2024, 1, 15, 0, 5, 0, tzinfo=timezone.utc)
    t1 = datetime(2024, 1, 15, 0, 30, 0, tzinfo=timezone.utc)

    amsix = build_routeviews_update_urls("route-views.amsix", t0, t1)
    assert [s.filename for s in amsix] == [
        "updates.20240115.0000.bz2",
        "updates.20240115.0015.bz2",
    ]
    assert amsix[0].url == "https://archive.routeviews.org/route-views.amsix/bgpdata/2024.01/UPDATES/updates.20240115.0000.bz2"

    rv2 = build_routeviews_update_urls("route-views2", t0, t1)
    assert rv2[0].url == "https://archive.routeviews.org/bgpdata/2024.01/UPDATES/updates.20240115.0000.bz2"


def test_policy_presence_and_as_path_length_delta_features() -> None:
    base = datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc)
    recs = [
        # Window 1: normal announcements, length 3, no MED/communities
        NormalizedBGPRecord(
            timestamp=base,
            source_type="bmp",
            source_id="frr_bmp:r1",
            collector_id="r1",
            peer_asn=65002,
            peer_address="10.100.12.12",
            record_type="announcement",
            prefix="192.0.2.0/25",
            as_path=[65001, 65002, 65004],
            next_hop="10.100.12.12",
        ),
        # Window 2 (after 5s gap): POLICY_CHANGE with MED=250, community, and +2 AS prepend (length 5)
        NormalizedBGPRecord(
            timestamp=base + timedelta(seconds=5.0),
            source_type="bmp",
            source_id="frr_bmp:r1",
            collector_id="r1",
            peer_asn=65002,
            peer_address="10.100.12.12",
            record_type="announcement",
            prefix="192.0.2.0/25",
            as_path=[65001, 65002, 65002, 65002, 65004],
            next_hop="10.100.12.12",
            attributes={"med": 250, "communities": ["65002:999"]},
        ),
    ]
    cfg = CorrelatorConfig(
        window_type="idle_time",
        window_size_seconds=None,
        idle_timeout_seconds=2.0,
        grouping_key="peer",
        retain_member_records=True,
    )
    vecs = extract_features_from_correlation(EventCorrelator(cfg).correlate(recs))
    assert len(vecs) == 2

    assert vecs[0].med_present_fraction == pytest.approx(0.0)
    assert vecs[0].community_present_fraction == pytest.approx(0.0)
    assert vecs[0].as_path_length_delta_prev_window is None

    assert vecs[1].med_present_fraction == pytest.approx(1.0)
    assert vecs[1].community_present_fraction == pytest.approx(1.0)
    assert vecs[1].as_path_length_delta_prev_window == pytest.approx(2.0)
