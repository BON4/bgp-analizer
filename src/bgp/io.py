"""Deterministic JSONL and Parquet I/O for NormalizedBGPRecord.

Preserves explicit nulls for missing attributes (never substitutes 0 or False).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from src.bgp.models import NormalizedBGPRecord, ensure_utc

NORMALIZED_PARQUET_SCHEMA = pa.schema(
    [
        pa.field("timestamp", pa.timestamp("us", tz="UTC"), nullable=False),
        pa.field("source_type", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("collector_id", pa.string(), nullable=True),
        pa.field("peer_asn", pa.int64(), nullable=True),
        pa.field("peer_address", pa.string(), nullable=True),
        pa.field("peer_state", pa.string(), nullable=True),
        pa.field("record_type", pa.string(), nullable=False),
        pa.field("prefix", pa.string(), nullable=True),
        pa.field("as_path", pa.list_(pa.int64()), nullable=True),
        pa.field("next_hop", pa.string(), nullable=True),
        pa.field("attributes_json", pa.string(), nullable=True),
        pa.field("observed_fields", pa.list_(pa.string()), nullable=False),
        pa.field("missing_fields", pa.list_(pa.string()), nullable=False),
    ]
)


def write_jsonl(records: Iterable[NormalizedBGPRecord], output_path: Path | str) -> int:
    """Write NormalizedBGPRecord items deterministically to a JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            line = json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"))
            fh.write(line + "\n")
            count += 1
    return count


def read_jsonl(input_path: Path | str) -> Iterator[NormalizedBGPRecord]:
    """Stream NormalizedBGPRecord items from a JSONL file."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            yield NormalizedBGPRecord.from_dict(payload)


def write_parquet(records: Sequence[NormalizedBGPRecord], output_path: Path | str) -> int:
    """Write NormalizedBGPRecord items to Parquet using an explicit nullable PyArrow schema."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    timestamps = [ensure_utc(r.timestamp) for r in records]
    source_types = [r.source_type for r in records]
    source_ids = [r.source_id for r in records]
    collector_ids = [r.collector_id for r in records]
    peer_asns = [r.peer_asn for r in records]
    peer_addresses = [r.peer_address for r in records]
    peer_states = [r.peer_state for r in records]
    record_types = [r.record_type for r in records]
    prefixes = [r.prefix for r in records]
    as_paths = [list(r.as_path) if r.as_path is not None else None for r in records]
    next_hops = [r.next_hop for r in records]
    attributes_json = [
        json.dumps(r.attributes, sort_keys=True, separators=(",", ":"))
        if r.attributes
        else None
        for r in records
    ]
    observed_fields = [list(r.observed_fields) for r in records]
    missing_fields = [list(r.missing_fields) for r in records]

    table = pa.table(
        {
            "timestamp": pa.array(timestamps, type=pa.timestamp("us", tz="UTC")),
            "source_type": pa.array(source_types, type=pa.string()),
            "source_id": pa.array(source_ids, type=pa.string()),
            "collector_id": pa.array(collector_ids, type=pa.string()),
            "peer_asn": pa.array(peer_asns, type=pa.int64()),
            "peer_address": pa.array(peer_addresses, type=pa.string()),
            "peer_state": pa.array(peer_states, type=pa.string()),
            "record_type": pa.array(record_types, type=pa.string()),
            "prefix": pa.array(prefixes, type=pa.string()),
            "as_path": pa.array(as_paths, type=pa.list_(pa.int64())),
            "next_hop": pa.array(next_hops, type=pa.string()),
            "attributes_json": pa.array(attributes_json, type=pa.string()),
            "observed_fields": pa.array(observed_fields, type=pa.list_(pa.string())),
            "missing_fields": pa.array(missing_fields, type=pa.list_(pa.string())),
        },
        schema=NORMALIZED_PARQUET_SCHEMA,
    )
    pq.write_table(table, path, compression="snappy")
    return len(records)


def read_parquet(input_path: Path | str) -> list[NormalizedBGPRecord]:
    """Read NormalizedBGPRecord items from a Parquet file, preserving nulls and UTC."""
    path = Path(input_path)
    table = pq.read_table(path)
    rows = table.to_pylist()
    records: list[NormalizedBGPRecord] = []
    for row in rows:
        attr_str = row.get("attributes_json")
        attrs = json.loads(attr_str) if attr_str else {}
        records.append(
            NormalizedBGPRecord(
                timestamp=ensure_utc(row["timestamp"]),
                source_type=row["source_type"],
                source_id=row["source_id"],
                collector_id=row["collector_id"],
                peer_asn=row["peer_asn"],
                peer_address=row["peer_address"],
                peer_state=row["peer_state"],
                record_type=row["record_type"],
                prefix=row["prefix"],
                as_path=list(row["as_path"]) if row["as_path"] is not None else None,
                next_hop=row["next_hop"],
                attributes=attrs,
                observed_fields=tuple(row["observed_fields"] or ()),
                missing_fields=tuple(row["missing_fields"] or ()),
            )
        )
    return records


def load_normalized_records(input_path: Path | str) -> list[NormalizedBGPRecord]:
    """Load NormalizedBGPRecord list from either `.jsonl` or `.parquet`."""
    path = Path(input_path)
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return list(read_jsonl(path))
    if suffix == ".parquet":
        return read_parquet(path)
    raise ValueError(f"Unsupported normalized data format: {path.suffix!r} (expected .jsonl or .parquet)")
