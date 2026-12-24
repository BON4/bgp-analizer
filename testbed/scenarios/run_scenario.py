#!/usr/bin/env python3
"""Controlled FRR BGP scenario injector with independent Ground Truth journaling.

Injects reproducible BGP scenarios into the 4-node FRR Docker Compose testbed
(`testbed/docker-compose.yml`), verifies FRR BGP/BMP state via `vtysh`, and appends
ground-truth entries (including epicenter metadata for future ST-GNN localization)
to an independent JSONL journal.

Documentary RFC 5737 prefixes only:
- Baseline (r4): 192.0.2.0/25, 192.0.2.128/25, 198.51.100.0/25, 198.51.100.128/25,
                 203.0.113.0/25, 203.0.113.128/25
- Dynamic scenario /28 prefixes:
  - ROUTE_INSTABILITY:  203.0.113.{0,16,32,...}/28
  - NORMAL_CONVERGENCE: 198.51.100.{0,16,32,...}/28
  - NORMAL_BACKGROUND:  192.0.2.{0,16,32,...}/28
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.ground_truth import GroundTruthEntry, GroundTruthJournal
from src.ingestion.ripe_ris import get_git_commit

logger = logging.getLogger(__name__)

TOPOLOGY_GRAPH_PATH = REPO_ROOT / "testbed" / "topology_graph.json"

BASELINE_PREFIXES = [
    "192.0.2.0/25",
    "192.0.2.128/25",
    "198.51.100.0/25",
    "198.51.100.128/25",
    "203.0.113.0/25",
    "203.0.113.128/25",
]


def _docker_vtysh(container: str, commands: list[str], timeout: int = 15) -> str:
    cmd = ["docker", "exec", container, "vtysh"]
    for c in commands:
        cmd.extend(["-c", c])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return res.stdout


def _get_frr_version(container: str) -> str:
    try:
        out = _docker_vtysh(container, ["show version"])
        for line in out.splitlines():
            if line.strip().startswith("FRRouting"):
                return line.strip()
        return out.splitlines()[0].strip() if out.splitlines() else "unknown"
    except Exception as exc:
        return f"error: {exc}"


def _get_bgp_summary_json(container: str) -> dict[str, Any]:
    out = _docker_vtysh(container, ["show bgp ipv4 unicast summary json"])
    return json.loads(out) if out.strip() else {}


def _get_bmp_targets_text(container: str = "bgp-poc-r1") -> str:
    try:
        return _docker_vtysh(container, ["show bmp"]).strip()
    except Exception as exc:
        return f"error: {exc}"


def wait_for_bgp_established(
    containers: tuple[str, ...] = ("bgp-poc-r1", "bgp-poc-r2", "bgp-poc-r3", "bgp-poc-r4"),
    timeout_seconds: float = 45.0,
) -> dict[str, Any]:
    """Wait until all eBGP sessions across the 4-node testbed reach Established state."""
    deadline = time.monotonic() + timeout_seconds
    last_states: dict[str, Any] = {}
    while time.monotonic() < deadline:
        all_ok = True
        states: dict[str, Any] = {}
        for c in containers:
            try:
                summary = _get_bgp_summary_json(c)
                peers = summary.get("peers", {})
                if not peers:
                    all_ok = False
                peer_states = {ip: info.get("state") for ip, info in peers.items()}
                states[c] = peer_states
                if any(st != "Established" for st in peer_states.values()):
                    all_ok = False
            except Exception as exc:
                states[c] = f"error: {exc}"
                all_ok = False
        last_states = states
        if all_ok:
            return states
        time.sleep(1.0)
    raise TimeoutError(f"FRR BGP sessions did not converge within {timeout_seconds}s: {last_states}")


def _make_doc_slash28_prefixes(base_third_octet: str, count: int) -> list[str]:
    if not (1 <= count <= 16):
        raise ValueError("count for documentary /28 block must be in [1, 16]")
    return [f"{base_third_octet}.{i * 16}/28" for i in range(count)]


def _announce_prefixes_on_r4(prefixes: list[str]) -> None:
    cmds = ["configure terminal"]
    for p in prefixes:
        cmds.append(f"ip route {p} blackhole")
    cmds.extend(["router bgp 65004", "address-family ipv4 unicast"])
    for p in prefixes:
        cmds.append(f"network {p}")
    cmds.extend(["exit-address-family", "end"])
    _docker_vtysh("bgp-poc-r4", cmds)


def _withdraw_prefixes_on_r4(prefixes: list[str]) -> None:
    cmds = ["configure terminal", "router bgp 65004", "address-family ipv4 unicast"]
    for p in prefixes:
        cmds.append(f"no network {p}")
    cmds.extend(["exit-address-family", "exit"])
    for p in prefixes:
        cmds.append(f"no ip route {p} blackhole")
    cmds.append("end")
    _docker_vtysh("bgp-poc-r4", cmds)


def inject_scenario(
    scenario: str,
    run_id: str,
    seed: int,
    journal: GroundTruthJournal,
    prefix_count: int = 8,
    flaps: int = 4,
    flap_interval_sec: float = 1.0,
    hold_down_sec: float = 4.0,
    post_injection_quiet_sec: float = 3.0,
    restore_after: bool = True,
    topology_graph_path: Optional[Path] = None,
    containers: tuple[str, ...] = ("bgp-poc-r1", "bgp-poc-r2", "bgp-poc-r3", "bgp-poc-r4"),
    remote_link_neighbor: str = "10.100.24.14",
    remote_link_edge_id: str = "r2-r4",
) -> GroundTruthEntry:
    """Inject one controlled BGP scenario and write its independent Ground Truth entry."""
    rng = random.Random(seed)
    topo_path = topology_graph_path or TOPOLOGY_GRAPH_PATH
    topo = json.loads(topo_path.read_text(encoding="utf-8"))
    topo_version = str(topo["topology_version"])

    logger.info("Verifying baseline FRR BGP convergence before scenario=%s (topo=%s)", scenario, topo_version)
    pre_states = wait_for_bgp_established(containers=containers)
    pre_bmp = _get_bmp_targets_text("bgp-poc-r1")
    frr_ver = _get_frr_version("bgp-poc-r1")

    incident_ts = datetime.now(timezone.utc)
    scenario_id = f"{scenario.lower()}_seed{seed}"
    incident_id = f"{run_id}_{scenario_id}_{incident_ts.strftime('%Y%m%dT%H%M%SZ')}"

    affected_peers: list[str] = []
    affected_prefixes: list[str] = []
    root_node: Optional[str] = None
    root_edge: Optional[str] = None
    params: dict[str, Any] = {}
    notes = ""

    injection_start = datetime.now(timezone.utc)

    if scenario == "PEER_FAILURE":
        affected_peers = ["10.100.12.12"]
        affected_prefixes = list(BASELINE_PREFIXES)
        root_node = "r2"
        root_edge = "r1-r2"
        params = {"hold_down_sec": hold_down_sec, "restore_after": restore_after}
        logger.info("Injecting PEER_FAILURE: shutting down r2 -> r1 (10.100.12.11)")
        _docker_vtysh(
            "bgp-poc-r2",
            ["configure terminal", "router bgp 65002", "neighbor 10.100.12.11 shutdown", "end"],
        )
        time.sleep(hold_down_sec)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        if restore_after:
            # Wait > tau_idle before restoring so recovery does not merge into PEER_FAILURE
            time.sleep(post_injection_quiet_sec)
            logger.info("Restoring r2 -> r1 after PEER_FAILURE observation window")
            _docker_vtysh(
                "bgp-poc-r2",
                ["configure terminal", "router bgp 65002", "no neighbor 10.100.12.11 shutdown", "end"],
            )
            wait_for_bgp_established(containers=containers)
        notes = "Direct eBGP session r1-r2 administratively shut down on r2; BMP emits Peer Down."

    elif scenario == "CLIENT_RECONNECT":
        affected_peers = ["10.100.12.12"]
        affected_prefixes = list(BASELINE_PREFIXES)
        root_node = "r2"
        root_edge = "r1-r2"
        params = {"reconnect_pause_sec": hold_down_sec}
        logger.info("Injecting CLIENT_RECONNECT: bouncing r2 -> r1 (pause=%.1fs)", hold_down_sec)
        _docker_vtysh(
            "bgp-poc-r2",
            ["configure terminal", "router bgp 65002", "neighbor 10.100.12.11 shutdown", "end"],
        )
        time.sleep(hold_down_sec)
        _docker_vtysh(
            "bgp-poc-r2",
            ["configure terminal", "router bgp 65002", "no neighbor 10.100.12.11 shutdown", "end"],
        )
        wait_for_bgp_established(containers=containers)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        notes = "Direct eBGP session r1-r2 bounced (Peer Down -> Peer Up -> full re-advertisement)."

    elif scenario == "ROUTE_INSTABILITY":
        prefixes = _make_doc_slash28_prefixes("203.0.113", prefix_count)
        rng.shuffle(prefixes)
        affected_peers = ["10.100.12.12", "10.100.13.13"]
        affected_prefixes = list(prefixes)
        root_node = "r4"
        root_edge = None
        params = {"prefix_count": prefix_count, "flaps": flaps, "flap_interval_sec": flap_interval_sec}
        logger.info("Injecting ROUTE_INSTABILITY: %d flaps across %d prefixes on r4", flaps, prefix_count)
        for cycle in range(flaps):
            _announce_prefixes_on_r4(prefixes)
            time.sleep(flap_interval_sec)
            _withdraw_prefixes_on_r4(prefixes)
            if cycle < flaps - 1:
                time.sleep(flap_interval_sec)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        notes = "Repeated announce/withdraw oscillations on r4 with intact r1 BMP sessions."

    elif scenario == "POLICY_CHANGE":
        affected_peers = ["10.100.12.12"]
        affected_prefixes = list(BASELINE_PREFIXES)
        root_node = "r2"
        root_edge = "r1-r2"
        med_val = rng.choice([200, 250, 300])
        params = {"as_path_prepend": "65002 65002", "med": med_val, "community": "65002:999"}
        logger.info("Injecting POLICY_CHANGE on r2 route-map RM_TO_R1 (MED=%d)", med_val)
        _docker_vtysh(
            "bgp-poc-r2",
            [
                "configure terminal",
                "route-map RM_TO_R1 permit 10",
                "set as-path prepend 65002 65002",
                f"set metric {med_val}",
                "set community 65002:999",
                "end",
                "clear bgp 10.100.12.11 soft out",
            ],
        )
        time.sleep(hold_down_sec)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        if restore_after:
            time.sleep(post_injection_quiet_sec)
            _docker_vtysh(
                "bgp-poc-r2",
                [
                    "configure terminal",
                    "route-map RM_TO_R1 permit 10",
                    "no set as-path prepend",
                    "no set metric",
                    "no set community",
                    "end",
                    "clear bgp 10.100.12.11 soft out",
                ],
            )
            time.sleep(2.0)
        notes = "Outbound export policy change on r2 (AS_PATH prepend + MED + community) without Peer Down."

    elif scenario == "TOPOLOGY_CHANGE":
        affected_peers = ["10.100.12.12"]
        affected_prefixes = list(BASELINE_PREFIXES)
        root_node = "r2"
        root_edge = remote_link_edge_id
        params = {"hold_down_sec": hold_down_sec, "restore_after": restore_after, "remote_neighbor": remote_link_neighbor}
        logger.info("Injecting TOPOLOGY_CHANGE: shutting down remote link %s (%s)", remote_link_edge_id, remote_link_neighbor)
        _docker_vtysh(
            "bgp-poc-r2",
            ["configure terminal", "router bgp 65002", f"neighbor {remote_link_neighbor} shutdown", "end"],
        )
        time.sleep(hold_down_sec)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        if restore_after:
            time.sleep(post_injection_quiet_sec)
            _docker_vtysh(
                "bgp-poc-r2",
                ["configure terminal", "router bgp 65002", f"no neighbor {remote_link_neighbor} shutdown", "end"],
            )
            wait_for_bgp_established(containers=containers)
        notes = f"Remote transit link {remote_link_edge_id} shut down; r1-r2 session remains UP while r2 reroutes/withdraws r4 prefixes."

    elif scenario == "NORMAL_CONVERGENCE":
        prefixes = _make_doc_slash28_prefixes("198.51.100", prefix_count)
        affected_peers = ["10.100.12.12", "10.100.13.13"]
        affected_prefixes = list(prefixes)
        root_node = "r4"
        root_edge = None
        params = {"prefix_count": prefix_count, "settle_sec": hold_down_sec, "restore_after": restore_after}
        logger.info("Injecting NORMAL_CONVERGENCE: single clean announcement of %d prefixes on r4", prefix_count)
        _announce_prefixes_on_r4(prefixes)
        time.sleep(hold_down_sec)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        if restore_after:
            time.sleep(post_injection_quiet_sec)
            _withdraw_prefixes_on_r4(prefixes)
            time.sleep(2.0)
        notes = "Single clean prefix addition on r4 converging across both transit paths."

    elif scenario == "NORMAL_BACKGROUND":
        bg_prefixes = _make_doc_slash28_prefixes("192.0.2", 2)
        affected_peers = ["10.100.12.12", "10.100.13.13"]
        affected_prefixes = bg_prefixes[:1]
        root_node = "r4"
        root_edge = None
        params = {"duration_sec": hold_down_sec}
        logger.info("Observing NORMAL_BACKGROUND window (%.1fs)", hold_down_sec)
        time.sleep(hold_down_sec / 2.0)
        _announce_prefixes_on_r4(bg_prefixes[:1])
        time.sleep(hold_down_sec / 2.0)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        if restore_after:
            time.sleep(post_injection_quiet_sec)
            _withdraw_prefixes_on_r4(bg_prefixes[:1])
            time.sleep(1.5)
        notes = "Low-rate background observation window with a single isolated route update."

    elif scenario == "UNKNOWN":
        # E8 compound/unknown scenario: simultaneous POLICY_CHANGE on r2 + ROUTE_INSTABILITY flaps on r4 + PEER bounce
        prefixes = _make_doc_slash28_prefixes("203.0.113", max(4, prefix_count // 2))
        affected_peers = ["10.100.12.12", "10.100.13.13"]
        affected_prefixes = sorted(set(BASELINE_PREFIXES) | set(prefixes))
        root_node = "r2"
        root_edge = "r1-r2"
        params = {"compound": ["POLICY_CHANGE", "ROUTE_INSTABILITY"], "prefix_count": len(prefixes)}
        logger.info("Injecting UNKNOWN (E8 compound: simultaneous POLICY_CHANGE + ROUTE_INSTABILITY)")
        _docker_vtysh(
            "bgp-poc-r2",
            [
                "configure terminal",
                "route-map RM_TO_R1 permit 10",
                "set as-path prepend 65002 65002 65002",
                "set metric 450",
                "set community 65002:777",
                "end",
                "clear bgp 10.100.12.11 soft out",
            ],
        )
        for _ in range(2):
            _announce_prefixes_on_r4(prefixes)
            time.sleep(0.8)
            _withdraw_prefixes_on_r4(prefixes)
            time.sleep(0.8)
        injection_end = datetime.now(timezone.utc)
        post_states = {"r1": _get_bgp_summary_json("bgp-poc-r1").get("peers", {})}
        if restore_after:
            time.sleep(post_injection_quiet_sec)
            _docker_vtysh(
                "bgp-poc-r2",
                [
                    "configure terminal",
                    "route-map RM_TO_R1 permit 10",
                    "no set as-path prepend",
                    "no set metric",
                    "no set community",
                    "end",
                    "clear bgp 10.100.12.11 soft out",
                ],
            )
            time.sleep(2.0)
        notes = "E8 compound/out-of-distribution incident combining simultaneous policy prepend and prefix flapping."
    else:
        raise ValueError(f"Unsupported scenario: {scenario!r}")

    post_bmp = _get_bmp_targets_text("bgp-poc-r1")

    entry = GroundTruthEntry.create(
        run_id=run_id,
        scenario_id=scenario_id,
        incident_id=incident_id,
        label_class=scenario,
        seed=seed,
        injection_start_utc=injection_start,
        injection_end_utc=injection_end,
        topology_version=topo_version,
        topology_graph_path=str(topo_path.relative_to(REPO_ROOT)),
        affected_peers=affected_peers,
        affected_prefixes=affected_prefixes,
        root_cause_node_id=root_node,
        root_cause_edge_id=root_edge,
        parameters=params,
        environment={
            "git_commit": get_git_commit(),
            "frr_version": frr_ver,
        },
        frr_verification={
            "pre_bgp_states": pre_states,
            "post_r1_peers": {
                ip: {"state": info.get("state"), "pfxRcd": info.get("pfxRcd")}
                for ip, info in post_states.get("r1", {}).items()
            },
            "pre_bmp_targets": pre_bmp,
            "post_bmp_targets": post_bmp,
        },
        notes=notes,
    )
    journal.append(entry)
    return entry


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inject controlled BGP scenarios into the FRR/BMP testbed with Ground Truth logging."
    )
    parser.add_argument(
        "--scenario",
        required=True,
        choices=[
            "PEER_FAILURE",
            "CLIENT_RECONNECT",
            "ROUTE_INSTABILITY",
            "POLICY_CHANGE",
            "TOPOLOGY_CHANGE",
            "NORMAL_CONVERGENCE",
            "NORMAL_BACKGROUND",
            "UNKNOWN",
        ],
    )
    parser.add_argument("--run-id", required=True, help="Experiment run identifier (matches BMP_RUN_ID).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--journal", help="Path to ground_truth.jsonl (default: data/processed/frr_bmp/<run-id>/ground_truth.jsonl).")
    parser.add_argument("--prefix-count", type=int, default=8)
    parser.add_argument("--flaps", type=int, default=4)
    parser.add_argument("--flap-interval-sec", type=float, default=1.0)
    parser.add_argument("--hold-down-sec", type=float, default=4.0)
    parser.add_argument("--no-restore", action="store_true", help="Do not restore topology state after scenario.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)sZ [%(levelname)s] %(name)s: %(message)s",
    )
    journal_path = (
        Path(args.journal)
        if args.journal
        else Path("data/processed/frr_bmp") / args.run_id / "ground_truth.jsonl"
    )
    journal = GroundTruthJournal(journal_path)
    entry = inject_scenario(
        scenario=args.scenario,
        run_id=args.run_id,
        seed=args.seed,
        journal=journal,
        prefix_count=args.prefix_count,
        flaps=args.flaps,
        flap_interval_sec=args.flap_interval_sec,
        hold_down_sec=args.hold_down_sec,
        restore_after=not args.no_restore,
    )
    print(json.dumps(entry.to_dict(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
