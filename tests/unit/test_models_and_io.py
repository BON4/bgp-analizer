"""Unit tests for NormalizedBGPRecord, UTC handling, parsing, basic feature primitives, and JSONL/Parquet I/O."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest

from src.bgp.io import load_normalized_records, read_jsonl, read_parquet, write_jsonl, write_parquet
from src.bgp.models import (
    NormalizedBGPRecord,
    ensure_utc,
    format_utc_iso,
    parse_as_path,
    parse_utc_iso,
    validate_prefix,
)
from src.features.basic import jaccard_similarity, safe_ratio


def test_utc_enforcement_and_conversion() -> None:
    naive = datetime(2024, 1, 15, 0, 0, 0)
    with pytest.raises(ValueError, match="Naive datetime"):
        ensure_utc(naive)

    tz_plus2 = timezone(timedelta(hours=2))
    aware = datetime(2024, 1, 15, 2, 0, 0, tzinfo=tz_plus2)
    utc = ensure_utc(aware)
    assert utc.tzinfo == timezone.utc
    assert format_utc_iso(utc) == "2024-01-15T00:00:00.000000Z"
    assert parse_utc_iso("2024-01-15T00:00:00Z") == utc


def test_parse_as_path_variants() -> None:
    # Missing field -> None (never [])
    assert parse_as_path(None) == (None, False, False)
    # Observed empty AS_PATH -> []
    assert parse_as_path("") == ([], False, False)
    # Standard sequence
    assert parse_as_path("3356 174 15169") == ([3356, 174, 15169], False, False)
    # AS_SET handling
    assert parse_as_path("3356 {64513,64512} 15169") == ([3356, 64512, 64513, 15169], True, False)
    # 4-byte ASDOT
    assert parse_as_path("1.10 65536") == ([65546, 65536], False, False)
    # Malformed token
    parsed, has_set, malformed = parse_as_path("3356 INVALID 15169")
    assert parsed == [3356, 15169]
    assert has_set is False
    assert malformed is True


def test_validate_prefix() -> None:
    assert validate_prefix("203.0.113.0/24") == "203.0.113.0/24"
    assert validate_prefix("2001:db8::/32") == "2001:db8::/32"
    assert validate_prefix("not-a-prefix") is None
    assert validate_prefix(None) is None
    assert validate_prefix("") is None


def test_missing_fields_never_substituted_with_zero_or_false(tmp_path: Path) -> None:
    ts = datetime(2024, 1, 15, 0, 0, 5, tzinfo=timezone.utc)
    withdrawal = NormalizedBGPRecord(
        timestamp=ts,
        source_type="mrt",
        source_id="ris:rrc00:updates.20240115.0000.gz",
        collector_id="rrc00",
        peer_asn=None,
        peer_address="192.0.2.1",
        peer_state=None,
        record_type="withdrawal",
        prefix="198.51.100.0/24",
        as_path=None,
        next_hop=None,
    )

    assert withdrawal.peer_asn is None
    assert withdrawal.peer_state is None
    assert withdrawal.as_path is None
    assert withdrawal.next_hop is None
    assert "peer_state" in withdrawal.missing_fields
    assert "as_path" in withdrawal.missing_fields
    assert "peer_asn" in withdrawal.missing_fields
    assert "prefix" in withdrawal.observed_fields
    assert "peer_state" not in withdrawal.observed_fields

    # JSONL roundtrip preserves null (not 0 / false)
    jsonl_path = tmp_path / "records.jsonl"
    assert write_jsonl([withdrawal], jsonl_path) == 1
    raw_json = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
    assert raw_json["peer_asn"] is None
    assert raw_json["peer_state"] is None
    assert raw_json["as_path"] is None
    assert raw_json["next_hop"] is None
    loaded_jsonl = list(read_jsonl(jsonl_path))
    assert loaded_jsonl == [withdrawal]

    # Parquet roundtrip preserves null and UTC
    parquet_path = tmp_path / "records.parquet"
    assert write_parquet([withdrawal], parquet_path) == 1
    loaded_parquet = read_parquet(parquet_path)
    assert loaded_parquet == [withdrawal]
    assert load_normalized_records(parquet_path) == [withdrawal]
    assert load_normalized_records(jsonl_path) == [withdrawal]


def test_safe_ratio_and_jaccard() -> None:
    assert safe_ratio(10, 5) == 2.0
    assert safe_ratio(10, 0) is None
    assert safe_ratio(0, 0) is None

    assert jaccard_similarity({"192.0.2.0/24", "198.51.100.0/24"}, {"198.51.100.0/24", "203.0.113.0/24"}) == pytest.approx(1.0 / 3.0)
    assert jaccard_similarity(set(), set()) is None
    assert jaccard_similarity(set(), set(), empty_value=0.0) == 0.0
    assert jaccard_similarity({"a"}, set()) == 0.0
