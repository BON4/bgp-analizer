"""Independent Ground Truth journal for FRR/BMP laboratory scenarios.

Follows DATASETS.md, SPEC.md, AGENTS.md, and ADR-008:
- Stored completely separately from NormalizedBGPRecord features (never fed to classifiers).
- Records scenario_id, incident_id, class, seed, UTC injection start/end, topology version,
  topology_graph.json reference, affected peers/prefixes, optional epicenter fields
  (`root_cause_node_id`, `root_cause_edge_id`), software versions, and FRR state snapshots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Optional

from src.bgp.models import ensure_utc, format_utc_iso

VALID_GROUND_TRUTH_CLASSES: frozenset[str] = frozenset(
    {
        "CLIENT_RECONNECT",
        "PEER_FAILURE",
        "ROUTE_INSTABILITY",
        "POLICY_CHANGE",
        "TOPOLOGY_CHANGE",
        "NORMAL_CONVERGENCE",
        "NORMAL_BACKGROUND",
        "UNKNOWN",
    }
)


@dataclass(frozen=True)
class GroundTruthEntry:
    """One labeled laboratory incident injected in the FRR testbed."""

    schema_version: str
    run_id: str
    scenario_id: str
    incident_id: str
    label_class: str
    seed: int
    injection_start_utc: str
    injection_end_utc: str
    topology_version: str
    topology_graph_path: str
    affected_peers: list[str]
    affected_prefixes: list[str]
    root_cause_node_id: Optional[str] = None
    root_cause_edge_id: Optional[str] = None
    parameters: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    frr_verification: dict[str, Any] = field(default_factory=dict)
    notes: Optional[str] = None

    def __post_init__(self) -> None:
        if self.label_class not in VALID_GROUND_TRUTH_CLASSES:
            raise ValueError(
                f"Invalid label_class={self.label_class!r}; expected one of {sorted(VALID_GROUND_TRUTH_CLASSES)}"
            )
        if not self.scenario_id or not self.incident_id:
            raise ValueError("scenario_id and incident_id must be non-empty")

    @classmethod
    def create(
        cls,
        run_id: str,
        scenario_id: str,
        incident_id: str,
        label_class: str,
        seed: int,
        injection_start_utc: datetime,
        injection_end_utc: datetime,
        topology_version: str,
        topology_graph_path: str,
        affected_peers: list[str],
        affected_prefixes: list[str],
        root_cause_node_id: Optional[str] = None,
        root_cause_edge_id: Optional[str] = None,
        parameters: Optional[dict[str, Any]] = None,
        environment: Optional[dict[str, Any]] = None,
        frr_verification: Optional[dict[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> "GroundTruthEntry":
        start = ensure_utc(injection_start_utc)
        end = ensure_utc(injection_end_utc)
        if end < start:
            raise ValueError("injection_end_utc must be >= injection_start_utc")
        return cls(
            schema_version="1.0",
            run_id=run_id,
            scenario_id=scenario_id,
            incident_id=incident_id,
            label_class=label_class,
            seed=int(seed),
            injection_start_utc=format_utc_iso(start),
            injection_end_utc=format_utc_iso(end),
            topology_version=topology_version,
            topology_graph_path=topology_graph_path,
            affected_peers=sorted(affected_peers),
            affected_prefixes=sorted(affected_prefixes),
            root_cause_node_id=root_cause_node_id,
            root_cause_edge_id=root_cause_edge_id,
            parameters=dict(parameters or {}),
            environment=dict(environment or {}),
            frr_verification=dict(frr_verification or {}),
            notes=notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GroundTruthJournal:
    """Append-only JSONL journal for laboratory Ground Truth entries."""

    def __init__(self, journal_path: Path | str) -> None:
        self.path = Path(journal_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, entry: GroundTruthEntry) -> None:
        line = json.dumps(entry.to_dict(), sort_keys=True, separators=(",", ":"))
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def read_all(self) -> list[GroundTruthEntry]:
        if not self.path.exists():
            return []
        entries: list[GroundTruthEntry] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line:
                    continue
                entries.append(GroundTruthEntry(**json.loads(line)))
        return entries
