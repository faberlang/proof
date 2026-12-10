#!/usr/bin/env python3
"""Paper 02 multi-node GPU cluster benchmark harness for faber.

Executes reproducible multi-pod scaling studies across unchanged single-source
Faber workloads (`nvlink-stencil`, `exl3-trellis-slab`, `fusion-containment`)
plus optional matched PyTorch/ExLlamaV3 distributed baselines, capturing:
  - Per-pod hardware, driver, CUDA/NCCL/PyTorch/Triton, and Faber digest metadata
  - Pairwise M x M TCP RTT and pure-Python 1-stream / 4-stream TCP roofline calibration
  - Two-point slope timing (`n_lo` vs `n_hi`, `reps` repeats) with per-partition
    `gpu_busy_ns` and full `span` interconnect telemetry
  - Cost-effective multi-pod-first GPU candidate ranking (>= 24 GB VRAM default)
  - Zero-dollar `--local-loopback` mode emitting schema-identical scrubbed receipts
  - Strict receipt scrubbing (zero raw IPs, pod IDs, tokens, or local paths)
    plus `SHA256SUMS.txt`

Configuration (CLI flags or environment variables, cloud mode):
  CLUSTER_API_BASE / --api-base        HTTPS cloud pod v2 REST API base URL
  CLUSTER_API_KEY  / --api-key-file    Bearer API key or path to key file
  CLUSTER_IMAGE    / --image           CUDA container image with Python 3, curl, git
  CLUSTER_DNS_SUFFIX / --dns-suffix    Optional internal DNS suffix fallback
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import ipaddress
import json
import math
import os
import pathlib
import platform
import re
import secrets
import shlex
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

# Import stable transport, provisioning, and clique helpers from ../pre-work/cluster_smoke.py
_PREWORK_DIR = pathlib.Path(__file__).resolve().parent.parent / "pre-work"
if str(_PREWORK_DIR) not in sys.path:
    sys.path.insert(0, str(_PREWORK_DIR))

import cluster_smoke as cs  # noqa: E402

DEFAULT_FABER_URL = (
    "https://github.com/faberlang/releases/releases/download/"
    "faber-edge/faber-v1.35.0-x86_64-unknown-linux-gnu.tar.gz"
)

SCHEMA_VERSION = 2
SCHEMA_NAME = "paper02-cluster-bench-v2"

VALID_STUDIES = (
    "dry-run-smoke",
    "study1-topology",
    "study2-scaling",
    "study3-distance-het",
    "study4-baselines",
)
VALID_TIERS = ("auto", "smoke", "24gb", "48gb", "80gb")
VALID_SCALING_MODES = ("auto", "smoke", "strong", "weak", "both", "fixed_p_topology")
VALID_WORKLOADS = ("nvlink-stencil", "exl3-trellis-slab", "fusion-containment")

# Cost-effective >= 24 GB VRAM GPU SKUs ranked ahead of expensive flagships.
# Flagship H100/H200/B200/B300 cards are excluded by default unless explicitly
# requested via --prefer-sku.
COST_EFFECTIVE_SKU_PREFERENCE = (
    "NVIDIA A40",
    "NVIDIA GeForce RTX 4090",
    "NVIDIA L40S",
    "NVIDIA RTX A5000",
    "NVIDIA RTX A6000",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA L40",
    "NVIDIA RTX 6000 Ada Generation",
    "NVIDIA GeForce RTX 5090",
    "NVIDIA A100 80GB PCIe",
    "NVIDIA A100-SXM4-80GB",
)

KNOWN_SKU_VRAM_GB: dict[str, int] = {
    "NVIDIA A40": 48,
    "NVIDIA GeForce RTX 4090": 24,
    "NVIDIA L40S": 48,
    "NVIDIA L40": 48,
    "NVIDIA RTX A5000": 24,
    "NVIDIA RTX A6000": 48,
    "NVIDIA GeForce RTX 3090": 24,
    "NVIDIA GeForce RTX 3090 Ti": 24,
    "NVIDIA GeForce RTX 5090": 32,
    "NVIDIA RTX 6000 Ada Generation": 48,
    "NVIDIA RTX PRO 6000 Blackwell": 96,
    "NVIDIA A100 80GB PCIe": 80,
    "NVIDIA A100-SXM4-80GB": 80,
    "NVIDIA H100 80GB HBM3": 80,
    "NVIDIA H100 PCIe": 80,
    "NVIDIA H100 NVL": 94,
    "NVIDIA H200": 141,
    "NVIDIA B200": 180,
    "NVIDIA B300": 268,
    "NVIDIA RTX A4000": 16,
    "NVIDIA RTX A4500": 20,
    "NVIDIA RTX 4000 Ada Generation": 20,
    "NVIDIA RTX 2000 Ada Generation": 16,
    "NVIDIA L4": 24,
    "NVIDIA T4": 16,
    "NVIDIA GeForce RTX 4080": 16,
    "NVIDIA GeForce RTX 4070": 12,
    "NVIDIA GeForce RTX 5070": 12,
    "NVIDIA GeForce RTX 5080": 16,
    "NVIDIA GeForce RTX 3080": 10,
    "NVIDIA GeForce RTX 3070": 8,
}

EXPENSIVE_FLAGSHIP_TOKENS = ("H100", "H200", "B200", "B300")
DEFAULT_MIN_VRAM_GB = 24

_VRAM_HINT_RE = re.compile(r"(\d+)\s*gb\b", re.IGNORECASE)
_IPV4_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?(?![A-Za-z0-9_.])")
_IPV6_BRACKET_RE = re.compile(r"\[[0-9a-fA-F:]{2,}\](?::\d+)?")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
_HEX_SECRET_RE = re.compile(r"(?i)(token|api[_-]?key|secret)\s*[:=]\s*['\"]?[A-Za-z0-9._~+/=-]{16,}['\"]?")
_FILE_URI_RE = re.compile(r"file://[^\s\"'`,;)]+")
_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])/(?:Users|users|Home|home|Volumes|volumes|tmp|root|workspace|var|opt|etc|mnt|srv|usr)/[^\s\"'`,;)]+"
)
_STENCIL_CHECK_RE = re.compile(
    r"nvlink-stencil,seam-checks,(\d+),mismatches,(\d+),max-err,([0-9eE.+-]+)"
)
_FUSION_CONSERVATION_RE = re.compile(
    r"fusion_scale,conservation,max_e_drift,([0-9eE.+-]+),max_pphi_drift,([0-9eE.+-]+),seam_checks,(\d+),mismatches,(\d+)"
)
_FUSION_CENSUS_RE = re.compile(
    r"fusion_scale,bank0_census,\d+,\d+,\d+,\d+,\d+,bank0_steps,(\d+),est_vram_bytes,(\d+)"
)
_OOM_RE = re.compile(
    r"(out of memory|CUDA_ERROR_OUT_OF_MEMORY|OutOfMemoryError|exceeds.*memory budget|insufficient.*memory)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Pure Helpers: SKU Ranking, Tier Selection, Rungs, Classification, Scrubbing
# ---------------------------------------------------------------------------


def sku_estimated_vram_gb(sku_id: str) -> int | None:
    """Return estimated VRAM in GB for a GPU SKU string, or None if unknown."""
    if sku_id in KNOWN_SKU_VRAM_GB:
        return KNOWN_SKU_VRAM_GB[sku_id]
    low = sku_id.lower()
    for name, gb in KNOWN_SKU_VRAM_GB.items():
        if name.lower() == low:
            return gb
    m = _VRAM_HINT_RE.search(sku_id)
    if m:
        return int(m.group(1))
    return None


def is_expensive_flagship_sku(sku_id: str) -> bool:
    upper = sku_id.upper()
    return any(tok in upper for tok in EXPENSIVE_FLAGSHIP_TOKENS)


def rank_cost_effective_candidates(
    candidates: list[tuple[str, int, list[str], float]],
    *,
    prefer_skus: list[str] | None = None,
    min_vram_gb: int = DEFAULT_MIN_VRAM_GB,
    exclude_dcs: set[str] | None = None,
    same_dc: bool = False,
) -> list[tuple[str, int, list[str], float]]:
    """Filter and rank live GPU candidates by cheapest valid cost-effective rate first.

    By default, excludes flagship H100/H200/B200/B300 cards and GPUs with
    < min_vram_gb VRAM so multi-pod studies prioritize affordable >=24 GB cards
    (A40, RTX 4090, L40S, RTX A5000, RTX A6000, RTX 3090, A100) unless
    `prefer_skus` is explicitly specified.
    """
    excluded = exclude_dcs or set()
    pref_list = [s.strip() for s in (prefer_skus or []) if s.strip()]
    pref_rank = {sku: idx for idx, sku in enumerate(COST_EFFECTIVE_SKU_PREFERENCE)}
    explicit_pref = {sku.lower(): idx for idx, sku in enumerate(pref_list)}

    filtered: list[tuple[str, int, list[str], float]] = []
    for sku_id, gpu_count, dcs, unit_price in candidates:
        valid_dcs = [dc for dc in dcs if dc not in excluded]
        if not valid_dcs:
            continue
        if explicit_pref:
            if sku_id.lower() not in explicit_pref:
                continue
        else:
            if is_expensive_flagship_sku(sku_id):
                continue
            vram = sku_estimated_vram_gb(sku_id)
            if vram is None or vram < min_vram_gb:
                continue
        if same_dc:
            for dc in valid_dcs:
                filtered.append((sku_id, gpu_count, [dc], unit_price))
        else:
            filtered.append((sku_id, gpu_count, valid_dcs, unit_price))

    def sort_key(item: tuple[str, int, list[str], float]) -> tuple[float, int, int, str, str]:
        sku_id, gpu_count, dcs, unit_price = item
        pod_rate = round(unit_price * gpu_count, 6)
        if explicit_pref:
            return (explicit_pref[sku_id.lower()], pod_rate, gpu_count, sku_id, dcs[0])
        is_known_ce = 0 if sku_id in pref_rank else 1
        return (pod_rate, is_known_ce, pref_rank.get(sku_id, 999), sku_id, dcs[0])

    filtered.sort(key=sort_key)
    return filtered


def _finite_positive_number(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f <= 0.0:
        return None
    return f


def _finite_nonneg_number(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _exact_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def verify_discovered_vram_floor(
    pod_envs: list[dict[str, Any]],
    *,
    expected_gpus_per_pod: list[int] | None = None,
    min_vram_gb: int = DEFAULT_MIN_VRAM_GB,
    tier_requested: str = "auto",
    resolved_tier: str | None = None,
    allow_low_vram: bool = False,
) -> float | None:
    """Verify finite VRAM readings for every allocated GPU and enforce min_vram_gb floor.

    - On non-smoke runs (including `tier_requested == "auto"`), every pod MUST report
      a finite positive `memory_total_mib` reading for every allocated GPU
      (`len(finite_readings) == expected_gpus_for_pod`).
    - Enforces `min(all_vram_mibs) / 1024.0 >= min_vram_gb * 0.90` unless
      `allow_low_vram=True` is explicitly passed (never implicitly waived by `--prefer-sku`).
    - Returns the minimum finite `memory_total_mib` across all GPUs (or `None` on smoke
      runs with no readings).
    """
    is_smoke = (resolved_tier == "smoke") or (resolved_tier is None and tier_requested == "smoke")
    if not pod_envs:
        if not is_smoke:
            raise RuntimeError("no pod environment telemetry available to verify per-GPU VRAM")
        return None

    if expected_gpus_per_pod is not None:
        if len(expected_gpus_per_pod) != len(pod_envs):
            raise RuntimeError(
                f"pod_envs count ({len(pod_envs)}) does not match expected_gpus_per_pod ({len(expected_gpus_per_pod)})"
            )
        expected_counts = [int(g) for g in expected_gpus_per_pod]
    else:
        expected_counts = [max(1, int(env.get("gpus") or 1)) for env in pod_envs]

    all_vram_mibs: list[float] = []
    for idx, (env, exp_gpus) in enumerate(zip(pod_envs, expected_counts)):
        smi_rows = env.get("nvidia_smi")
        readings: list[float] = []
        if isinstance(smi_rows, list):
            for g in smi_rows:
                if not isinstance(g, dict):
                    continue
                val = _finite_positive_number(g.get("memory_total_mib"))
                if val is not None:
                    readings.append(val)
        if not is_smoke and len(readings) != exp_gpus:
            raise RuntimeError(
                f"pod-{idx} reported {len(readings)}/{exp_gpus} finite positive nvidia-smi VRAM readings; "
                f"cannot proceed on tier={resolved_tier or tier_requested!r}"
            )
        all_vram_mibs.extend(readings)

    if not all_vram_mibs:
        if not is_smoke:
            raise RuntimeError(
                f"unable to verify per-GPU VRAM from nvidia-smi against --min-vram-gb {min_vram_gb}"
            )
        return None

    min_vram_mib = min(all_vram_mibs)
    if not is_smoke and not allow_low_vram and min_vram_gb > 0:
        min_gib = min_vram_mib / 1024.0
        required_gib = float(min_vram_gb) * 0.90
        if min_gib < required_gib:
            raise RuntimeError(
                f"discovered minimum per-GPU VRAM ({min_gib:.2f} GiB) is below "
                f"--min-vram-gb floor ({min_vram_gb} GB; threshold {required_gib:.2f} GiB); "
                "pass --allow-low-vram to waive explicitly"
            )
    return min_vram_mib


def resolve_tier(requested_tier: str, min_vram_mib: float | None) -> str:
    """Resolve `auto` tier to `24gb`, `48gb`, or `80gb` from minimum per-GPU VRAM (MiB)."""
    if requested_tier not in VALID_TIERS:
        raise ValueError(f"unsupported tier: {requested_tier!r}")
    if requested_tier != "auto":
        return requested_tier
    if min_vram_mib is None or not math.isfinite(min_vram_mib):
        return "24gb"
    vram_gib = min_vram_mib / 1024.0
    if vram_gib >= 72.0:
        return "80gb"
    if vram_gib >= 42.0:
        return "48gb"
    return "24gb"


def _effective_scaling_modes(study: str, scaling_mode: str, tier: str) -> tuple[bool, bool, str]:
    """Return (include_strong, include_weak, tag_override_or_empty)."""
    if tier == "smoke" or study == "dry-run-smoke" or scaling_mode == "smoke":
        return True, False, "smoke"
    if scaling_mode == "fixed_p_topology" or (study == "study1-topology" and scaling_mode == "auto"):
        return True, False, "fixed_p_topology"
    if scaling_mode == "strong":
        return True, False, "strong"
    if scaling_mode == "weak":
        return False, True, "weak"
    if scaling_mode == "both" or (study == "study2-scaling" and scaling_mode == "auto"):
        return True, True, ""
    # Default for study3 / study4 when scaling_mode == "auto"
    return True, False, "strong"


def build_workload_rungs(
    tier: str,
    partitions: int,
    *,
    study: str = "study2-scaling",
    scaling_mode: str = "auto",
    workloads: tuple[str, ...] = VALID_WORKLOADS,
    reps_override: int | None = None,
) -> list[dict[str, Any]]:
    """Build ordered benchmark case specs for a resolved tier and partition count P."""
    if tier not in ("smoke", "24gb", "48gb", "80gb"):
        raise ValueError(f"resolved tier must be one of smoke/24gb/48gb/80gb, got {tier!r}")
    p = max(1, int(partitions))
    inc_strong, inc_weak, tag_override = _effective_scaling_modes(study, scaling_mode, tier)
    cases: list[dict[str, Any]] = []

    def _reps(default_reps: int) -> int:
        return max(1, int(reps_override)) if reps_override is not None else default_reps

    if tier == "smoke":
        sm = tag_override or "smoke"
        if "nvlink-stencil" in workloads:
            cases.append({
                "workload": "nvlink-stencil",
                "scaling_mode": sm,
                "label": "rows=256",
                "rows": 256,
                "n_lo": 4,
                "n_hi": 16,
                "reps": _reps(2),
            })
        if "exl3-trellis-slab" in workloads:
            cases.append({
                "workload": "exl3-trellis-slab",
                "scaling_mode": sm,
                "label": "16Kx2L",
                "rows": 16384,
                "layers": 2,
                "n_lo": 2,
                "n_hi": 10,
                "reps": _reps(2),
            })
        if "fusion-containment" in workloads:
            cases.append({
                "workload": "fusion-containment",
                "scaling_mode": sm,
                "label": f"65.5Kx4_S16_P{p}",
                "particles": 65536,
                "banks": 4,
                "epochs": 2,
                "steps": 16,
                "ripple_bps": 150,
                "coll_bps": 0,
                "reps": _reps(2),
            })
        return cases

    # Production tiers: 24gb, 48gb, 80gb
    if "nvlink-stencil" in workloads:
        if inc_strong:
            sm = tag_override or "strong"
            strong_rows = {
                "24gb": (4096, 8192),
                "48gb": (4096, 8192, 16384),
                "80gb": (8192, 16384, 32760),
            }[tier]
            for rows in strong_rows:
                cases.append({
                    "workload": "nvlink-stencil",
                    "scaling_mode": sm,
                    "label": f"rows={rows}",
                    "rows": rows,
                    "n_lo": 4,
                    "n_hi": 12,
                    "reps": _reps(3),
                })
        if inc_weak:
            sm = tag_override or "weak"
            rows_per_gpu = {"24gb": 1024, "48gb": 2048, "80gb": 4096}[tier]
            weak_rows = rows_per_gpu * p
            cases.append({
                "workload": "nvlink-stencil",
                "scaling_mode": sm,
                "label": f"weak_rows={weak_rows}",
                "rows": weak_rows,
                "n_lo": 4,
                "n_hi": 12,
                "reps": _reps(3),
            })

    if "exl3-trellis-slab" in workloads:
        if inc_strong:
            sm = tag_override or "strong"
            strong_shapes = {
                "24gb": ((262144, 2, "4.30GB_8.59B"), (1048320, 1, "8.59GB_17.2B")),
                "48gb": (
                    (262144, 2, "4.30GB_8.59B"),
                    (1048320, 1, "8.59GB_17.2B"),
                    (1048320, 2, "17.2GB_34.4B"),
                ),
                "80gb": (
                    (1048320, 1, "8.59GB_17.2B"),
                    (1048320, 4, "34.4GB_68.7B"),
                ),
            }[tier]
            for rows, layers, label in strong_shapes:
                cases.append({
                    "workload": "exl3-trellis-slab",
                    "scaling_mode": sm,
                    "label": label,
                    "rows": rows,
                    "layers": layers,
                    "n_lo": 2,
                    "n_hi": 10,
                    "reps": _reps(3),
                })
        if inc_weak:
            sm = tag_override or "weak"
            layers_per_gpu = {"24gb": 2, "48gb": 4, "80gb": 8}[tier]
            weak_layers = min(256, max(1, layers_per_gpu * p))
            gb = round((weak_layers * (1048320 * 8192 + 1048320 * 4) + 65536) / 1e9, 1)
            cases.append({
                "workload": "exl3-trellis-slab",
                "scaling_mode": sm,
                "label": f"weak_{gb}GB_{weak_layers}L",
                "rows": 1048320,
                "layers": weak_layers,
                "n_lo": 2,
                "n_hi": 10,
                "reps": _reps(3),
            })

    if "fusion-containment" in workloads:
        if inc_strong:
            sm = tag_override or "strong"
            strong_banks = {"24gb": 4, "48gb": 4, "80gb": 8}[tier]
            cases.append({
                "workload": "fusion-containment",
                "scaling_mode": sm,
                "label": f"33.6Mx{strong_banks}_P{p}",
                "particles": 33554432,
                "banks": strong_banks,
                "epochs": 2,
                "steps": 128,
                "ripple_bps": 150,
                "coll_bps": 0,
                "reps": _reps(3),
            })
        if inc_weak:
            sm = tag_override or "weak"
            banks_per_gpu = {"24gb": 2, "48gb": 4, "80gb": 8}[tier]
            weak_banks = min(512, max(1, banks_per_gpu * p))
            cases.append({
                "workload": "fusion-containment",
                "scaling_mode": sm,
                "label": f"weak_33.6Mx{weak_banks}_P{p}",
                "particles": 33554432,
                "banks": weak_banks,
                "epochs": 2,
                "steps": 128,
                "ripple_bps": 150,
                "coll_bps": 0,
                "reps": _reps(3),
            })

    return cases


def _region_continent(region: str) -> str:
    up = (region or "").upper()
    if up.startswith(("US-", "CA-", "NA-")):
        return "NA"
    if up.startswith(("EU-", "EUR-", "UK-")):
        return "EU"
    if up.startswith(("AP-", "AS-", "JP-", "SG-", "AU-", "OC-")):
        return "AP"
    if up.startswith(("SA-", "BR-")):
        return "SA"
    if up in ("LOCAL", "LOOPBACK", ""):
        return "LOCAL"
    return up.split("-", 1)[0]


def classify_topology_and_network(
    nodes_meta: list[dict[str, Any]],
    *,
    local_loopback: bool = False,
    network_regime_override: str = "",
    topology_class_override: str = "",
) -> tuple[str, str]:
    """Derive (network_regime, topology_class) from participating pod metadata."""
    if topology_class_override:
        topo_class = topology_class_override
    elif local_loopback:
        topo_class = "local_loopback"
    elif len(nodes_meta) <= 1:
        topo_class = "single_node"
    else:
        gpu_counts = {int(n.get("gpus", 1)) for n in nodes_meta}
        skus = {str(n.get("sku", "")) for n in nodes_meta}
        if len(gpu_counts) > 1:
            topo_class = "asymmetric_multipod"
        elif len(skus) > 1:
            topo_class = "heterogeneous_multipod"
        else:
            topo_class = "homogeneous_multipod"

    if network_regime_override:
        net_regime = network_regime_override
    elif local_loopback:
        net_regime = "local_loopback"
    elif len(nodes_meta) <= 1:
        net_regime = "intra_node_only"
    else:
        regions = {str(n.get("region") or n.get("dc") or "unknown") for n in nodes_meta}
        if len(regions) <= 1:
            net_regime = "same_dc_overlay"
        else:
            continents = {_region_continent(r) for r in regions}
            net_regime = "worldwide_wan" if len(continents) > 1 else "cross_dc_wan"

    return net_regime, topo_class


def derive_hardware_tier(nodes_meta: list[dict[str, Any]], topology: str, *, local_loopback: bool = False) -> str:
    """Build a concise, deterministic hardware_tier label for Paper 02 tables."""
    if local_loopback:
        dev = str(nodes_meta[0].get("sku", "local")).lower()
        dev_slug = re.sub(r"[^a-z0-9]+", "_", dev).strip("_")[:24] or "local"
        return f"{topology}_{dev_slug}"
    skus = [str(n.get("sku", "gpu")) for n in nodes_meta]
    unique_skus = sorted(set(skus))
    if len(unique_skus) == 1:
        s = unique_skus[0].lower()
        s = s.replace("nvidia ", "").replace("geforce ", "")
        slug = re.sub(r"[^a-z0-9]+", "_", s).strip("_")[:28]
        return f"{topology}_{slug}"
    return f"{topology}_het_{len(unique_skus)}skus"


def _scrub_string(
    text: str,
    *,
    pod_ids: tuple[str, ...] = (),
    ip_addresses: tuple[str, ...] = (),
    tokens: tuple[str, ...] = (),
    hostnames: tuple[str, ...] = (),
) -> str:
    out = text
    for tok in tokens:
        if tok and len(tok) >= 6:
            out = out.replace(tok, "<redacted-token>")
    for ip in ip_addresses:
        if ip:
            out = out.replace(ip, "<overlay-ip>")
    for pid in pod_ids:
        if pid and len(pid) >= 4:
            out = out.replace(pid, "<pod-id>")
    for host in hostnames:
        if host and len(host) >= 3 and host.lower() not in ("localhost", "local"):
            out = out.replace(host, "<host>")
    out = _BEARER_RE.sub("Bearer <redacted-token>", out)
    out = _HEX_SECRET_RE.sub(lambda m: f"{m.group(1)}=<redacted-token>", out)
    out = _FILE_URI_RE.sub("<local-uri>", out)
    out = _LOCAL_PATH_RE.sub("<path>", out)
    out = _IPV6_BRACKET_RE.sub("<ip>", out)

    def _replace_ipv4(m: re.Match[str]) -> str:
        raw = m.group(0)
        addr, _, port = raw.partition(":")
        octets = addr.split(".")
        if len(octets) == 4 and all(o.isdigit() and 0 <= int(o) <= 255 for o in octets):
            return "<ip>:<port>" if port else "<ip>"
        return raw

    out = _IPV4_RE.sub(_replace_ipv4, out)
    return out


def scrub_receipt(
    obj: Any,
    *,
    pod_ids: list[str] | tuple[str, ...] = (),
    ip_addresses: list[str] | tuple[str, ...] = (),
    tokens: list[str] | tuple[str, ...] = (),
    hostnames: list[str] | tuple[str, ...] = (),
) -> Any:
    """Recursively scrub IPs, pod IDs, tokens, local paths, and hostnames from a receipt."""
    pids = tuple(sorted({p for p in pod_ids if p}, key=len, reverse=True))
    ips = tuple(sorted({i for i in ip_addresses if i}, key=len, reverse=True))
    toks = tuple(sorted({t for t in tokens if t}, key=len, reverse=True))
    hosts = tuple(sorted({h for h in hostnames if h}, key=len, reverse=True))

    def _walk(val: Any) -> Any:
        if isinstance(val, str):
            return _scrub_string(val, pod_ids=pids, ip_addresses=ips, tokens=toks, hostnames=hosts)
        if isinstance(val, list):
            return [_walk(v) for v in val]
        if isinstance(val, dict):
            return {
                _scrub_string(str(k), pod_ids=pids, ip_addresses=ips, tokens=toks, hostnames=hosts): _walk(v)
                for k, v in val.items()
            }
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val

    return _walk(obj)


def extract_and_strip_env_hostnames(pod_envs: list[dict[str, Any]]) -> list[str]:
    """Pop private hostname fields from pod_envs and return them for scrubbing."""
    hosts: list[str] = []
    for env in pod_envs:
        if not isinstance(env, dict):
            continue
        raw_list = env.pop("_hostnames", None)
        if isinstance(raw_list, list):
            for h in raw_list:
                if isinstance(h, str) and h.strip():
                    hosts.append(h.strip())
        for key in ("_hostname", "hostname"):
            val = env.pop(key, None)
            if isinstance(val, str) and val.strip():
                hosts.append(val.strip())
    return hosts


def write_sha256sums(out_dir: pathlib.Path) -> pathlib.Path:
    """Write deterministic SHA256SUMS.txt covering all non-checksum files in out_dir."""
    entries: list[str] = []
    for path in sorted(out_dir.iterdir()):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(f"{digest}  {path.name}\n")
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("".join(entries), encoding="utf-8")
    return sums_path


# ---------------------------------------------------------------------------
# Stats Extraction & Two-Point Slope Math
# ---------------------------------------------------------------------------


def extract_partition_gpu_busy_ns(stats: dict[str, Any] | None) -> dict[int, int]:
    """Extract per-partition gpu_busy_ns from device.cluster.workers[].partitions[]."""
    if not isinstance(stats, dict):
        return {}
    cluster = ((stats.get("device") or {}).get("cluster")) or {}
    out: dict[int, int] = {}
    for worker in cluster.get("workers") or []:
        if not isinstance(worker, dict):
            continue
        for part in worker.get("partitions") or []:
            if not isinstance(part, dict):
                continue
            pid = part.get("id")
            gns = part.get("gpu_busy_ns")
            if pid is not None and gns is not None:
                out[int(pid)] = int(gns)
    return out


def _extract_entries_gpu_us_strict(stats: dict[str, Any] | None) -> tuple[dict[str, float], bool]:
    """Extract {entry_name: gpu_us} and report whether stats.device.entries has zero incomplete rows."""
    if not isinstance(stats, dict):
        return {}, False
    dev = stats.get("device")
    if not isinstance(dev, dict):
        return {}, False
    raw_entries = dev.get("entries")
    if raw_entries is None:
        return {}, True
    if not isinstance(raw_entries, list):
        return {}, False
    out: dict[str, float] = {}
    for row in raw_entries:
        if not isinstance(row, dict):
            return {}, False
        name = row.get("entry")
        gpu_us = _finite_nonneg_number(row.get("gpu_us"))
        if not isinstance(name, str) or not name.strip() or gpu_us is None:
            return {}, False
        out[name] = out.get(name, 0.0) + gpu_us
    return out, True


def extract_entries_gpu_us(stats: dict[str, Any] | None) -> dict[str, float]:
    """Extract {entry_name: gpu_us} from stats.device.entries."""
    if not isinstance(stats, dict):
        return {}
    entries = (stats.get("device") or {}).get("entries") or []
    out: dict[str, float] = {}
    for row in entries:
        if not isinstance(row, dict):
            continue
        name = row.get("entry")
        gpu_us = _finite_nonneg_number(row.get("gpu_us"))
        if name is not None and gpu_us is not None:
            out[str(name)] = out.get(str(name), 0.0) + gpu_us
    return out


def extract_span_summary(stats: dict[str, Any] | None) -> dict[str, Any]:
    """Extract normalized span interconnect and capacity telemetry from a faber stats JSON."""
    dev = (stats or {}).get("device") or {}
    rt = dev.get("runtime") or {}
    span = rt.get("span") or {}
    cap = span.get("capacity") or {}
    syncs_out: list[dict[str, Any]] = []
    for s in span.get("syncs") or []:
        if not isinstance(s, dict):
            continue
        syncs_out.append({
            "kind": str(s.get("kind", "")),
            "count": int(s.get("count", 0)),
            "bytes": int(s.get("bytes", 0)),
            "peer_bytes": int(s.get("peer_bytes", 0)),
            "network_bytes": int(s.get("network_bytes", 0)),
            "blocked_ns": int(s.get("blocked_ns", 0)),
        })
    links_out: list[dict[str, Any]] = []
    for lnk in span.get("links") or []:
        if not isinstance(lnk, dict):
            continue
        links_out.append({
            "from": int(lnk.get("from", 0)),
            "to": int(lnk.get("to", 0)),
            "class": str(lnk.get("class", "")),
            "transfers": int(lnk.get("transfers", 0)),
            "bytes": int(lnk.get("bytes", 0)),
        })
    peak_per_part = [int(x) for x in (cap.get("peak_per_partition") or [])]
    return {
        "partitions": int(span.get("partitions") or (stats or {}).get("partitions") or 1),
        "moved_bytes": int(span.get("moved_bytes", 0)),
        "transfers": int(span.get("transfers", 0)),
        "peer_bytes": int(span.get("peer_bytes", 0)),
        "network_bytes": int(span.get("network_bytes", 0)),
        "host_staged_bytes": int(span.get("host_staged_bytes", 0)),
        "blocking_wait_ns": int(rt.get("blocking_wait_ns", 0)),
        "host_blocked_ns": int(dev.get("host_blocked_ns", 0)),
        "peak_allocated_bytes": int(rt.get("peak_allocated_bytes", 0)),
        "capacity": {
            "sum_budget": int(cap.get("sum_budget", 0)),
            "min_budget": int(cap.get("min_budget", 0)),
            "slab_bytes": int(cap.get("slab_bytes", 0)),
            "replicated_bytes": int(cap.get("replicated_bytes", 0)),
            "peak_per_partition": peak_per_part,
        },
        "syncs": syncs_out,
        "links": links_out,
    }


def compute_two_point_slope(
    stats_lo: dict[str, Any],
    stats_hi: dict[str, Any],
    n_lo: int,
    n_hi: int,
    *,
    backend: str | None = None,
) -> dict[str, Any]:
    """Compute Paper 01/02 two-point steady-state slope metrics from paired stats JSONs.

    - `loop_gpu_ms` = sum_k(T_k(n_hi) - T_k(n_lo)) / ((n_hi - n_lo) * P)
      (falling back to `gpu_busy_ns` delta when `device.entries` is absent)
    - `gpu_busy_slope_ms` = (gpu_busy_ns(n_hi) - gpu_busy_ns(n_lo)) / ((n_hi - n_lo) * P * 1e6)
    - `max_partition_gpu_ms` = max_p(part_gpu_busy_ns_hi[p] - part_gpu_busy_ns_lo[p]) / ((n_hi - n_lo) * 1e6)
    - `exec_ms` = (execution_ns(n_hi) - execution_ns(n_lo)) / ((n_hi - n_lo) * 1e6)
    """
    delta = int(n_hi) - int(n_lo)
    if delta <= 0:
        raise ValueError(f"n_hi ({n_hi}) must be greater than n_lo ({n_lo})")
    if not isinstance(stats_lo, dict) or not isinstance(stats_hi, dict):
        raise ValueError("stats_lo and stats_hi must both be dicts")

    dev_lo = stats_lo.get("device")
    dev_hi = stats_hi.get("device")
    if not isinstance(dev_lo, dict) or not isinstance(dev_hi, dict):
        raise ValueError("missing device timing dictionary in stats_lo or stats_hi")
    p = max(1, int(stats_hi.get("partitions") or stats_lo.get("partitions") or 1))

    exec_ns_lo = _finite_nonneg_number(dev_lo.get("execution_ns"))
    exec_ns_hi = _finite_nonneg_number(dev_hi.get("execution_ns"))
    if exec_ns_lo is None or exec_ns_hi is None:
        raise ValueError("missing or invalid device.execution_ns in stats_lo or stats_hi")
    exec_ms = (exec_ns_hi - exec_ns_lo) / (delta * 1e6)

    gbusy_ns_lo = _finite_nonneg_number(dev_lo.get("gpu_busy_ns"))
    gbusy_ns_hi = _finite_nonneg_number(dev_hi.get("gpu_busy_ns"))
    if backend != "cpu":
        if gbusy_ns_lo is None or gbusy_ns_hi is None:
            raise ValueError("missing or invalid device.gpu_busy_ns in stats_lo or stats_hi")
        gpu_busy_slope_ms = (gbusy_ns_hi - gbusy_ns_lo) / (delta * p * 1e6)
    else:
        gpu_busy_slope_ms = (
            (gbusy_ns_hi - gbusy_ns_lo) / (delta * p * 1e6)
            if (gbusy_ns_lo is not None and gbusy_ns_hi is not None)
            else 0.0
        )

    if backend != "cpu":
        ent_lo, lo_entries_ok = _extract_entries_gpu_us_strict(stats_lo)
        ent_hi, hi_entries_ok = _extract_entries_gpu_us_strict(stats_hi)
        if not lo_entries_ok or not hi_entries_ok:
            raise ValueError("incomplete or malformed device.entries timing row in stats_lo or stats_hi")
        if ent_lo or ent_hi:
            if set(ent_lo.keys()) != set(ent_hi.keys()):
                raise ValueError(
                    f"mismatched device.entries keys between stats_lo ({sorted(ent_lo)}) "
                    f"and stats_hi ({sorted(ent_hi)})"
                )
            sum_delta_us = sum(ent_hi[k] - ent_lo[k] for k in ent_hi)
            loop_gpu_ms = (sum_delta_us / 1000.0) / (delta * p)
        else:
            loop_gpu_ms = gpu_busy_slope_ms
    else:
        ent_lo = extract_entries_gpu_us(stats_lo)
        ent_hi = extract_entries_gpu_us(stats_hi)
        if ent_hi and set(ent_hi.keys()) == set(ent_lo.keys()):
            sum_delta_us = sum(ent_hi[k] - ent_lo[k] for k in ent_hi)
            loop_gpu_ms = (sum_delta_us / 1000.0) / (delta * p)
        else:
            loop_gpu_ms = gpu_busy_slope_ms

    part_lo = extract_partition_gpu_busy_ns(stats_lo)
    part_hi = extract_partition_gpu_busy_ns(stats_hi)
    max_part_gpu_ms: float | None = None
    if part_hi and set(part_hi.keys()).issubset(set(part_lo.keys())):
        part_deltas = [part_hi[pid] - part_lo[pid] for pid in sorted(part_hi)]
        max_part_gpu_ms = max(part_deltas) / (delta * 1e6)

    wall_lo = (stats_lo.get("run") or {}).get("wall_ms")
    wall_hi = (stats_hi.get("run") or {}).get("wall_ms")
    wall_slope_ms = (
        (float(wall_hi) - float(wall_lo)) / delta
        if wall_lo is not None and wall_hi is not None
        else None
    )

    span_lo = extract_span_summary(stats_lo)
    span_hi = extract_span_summary(stats_hi)

    peer_per_iter = (span_hi["peer_bytes"] - span_lo["peer_bytes"]) / delta
    net_per_iter = (span_hi["network_bytes"] - span_lo["network_bytes"]) / delta
    host_per_iter = (span_hi["host_staged_bytes"] - span_lo["host_staged_bytes"]) / delta

    return {
        "partitions": p,
        "n_lo": int(n_lo),
        "n_hi": int(n_hi),
        "delta": delta,
        "loop_gpu_ms": round(loop_gpu_ms, 6),
        "gpu_busy_slope_ms": round(gpu_busy_slope_ms, 6),
        "max_partition_gpu_ms": round(max_part_gpu_ms, 6) if max_part_gpu_ms is not None else None,
        "exec_ms": round(exec_ms, 6),
        "wall_ms": round(wall_slope_ms, 6) if wall_slope_ms is not None else None,
        "peer_bytes_per_iter": round(peer_per_iter, 2),
        "network_bytes_per_iter": round(net_per_iter, 2),
        "host_staged_bytes_per_iter": round(host_per_iter, 2),
        "peak_gb": round(span_hi["peak_allocated_bytes"] / 1e9, 4),
        "span": span_hi,
    }


def classify_run_status(coord_rc: int, worker_rcs: list[int], stdout: str, stderr: str, timed_out: bool = False) -> str:
    if timed_out:
        return "timeout"
    combined = (stdout or "") + "\n" + (stderr or "")
    if _OOM_RE.search(combined):
        return "oom"
    if coord_rc == 0 and all(rc == 0 for rc in worker_rcs):
        return "ok"
    return "error"


def count_eof_noise(stderrs: list[str]) -> int:
    return sum(1 for txt in stderrs if "UnexpectedEof" in (txt or "") or "worker channel ended" in (txt or ""))


def parse_workload_verification(workload: str, stdout: str, status: str) -> dict[str, Any]:
    """Parse explicit oracle verification output for each Faber workload."""
    if workload == "nvlink-stencil":
        m = _STENCIL_CHECK_RE.search(stdout or "")
        if not m:
            return {"seams": None, "mismatches": None, "max_err": None, "verified": None}
        seams = int(m.group(1))
        mm = int(m.group(2))
        max_err = float(m.group(3))
        return {
            "seams": seams,
            "mismatches": mm,
            "max_err": max_err,
            "verified": (status == "ok" and seams > 0 and mm == 0),
        }

    if workload == "exl3-trellis-slab":
        seams_m = re.search(r"^seam_checks\s+(\d+)\s*$", stdout or "", re.MULTILINE)
        mm_m = re.search(r"^mismatches\s+(\d+)\s*$", stdout or "", re.MULTILINE)
        if not mm_m:
            return {"seams": None, "mismatches": None, "verified": None}
        seams = int(seams_m.group(1)) if seams_m else None
        mm = int(mm_m.group(1))
        return {
            "seams": seams,
            "mismatches": mm,
            "verified": (status == "ok" and (seams is None or seams > 0) and mm == 0),
        }

    if workload == "fusion-containment":
        m = _FUSION_CONSERVATION_RE.search(stdout or "")
        cm = _FUSION_CENSUS_RE.search(stdout or "")
        bank0_steps = int(cm.group(1)) if cm else None
        if not m:
            return {
                "seams": None,
                "mismatches": None,
                "max_e_drift": None,
                "max_pphi_drift": None,
                "bank0_steps": bank0_steps,
                "verified": None,
            }
        max_e = float(m.group(1))
        max_pphi = float(m.group(2))
        seams = int(m.group(3))
        mm = int(m.group(4))
        return {
            "seams": seams,
            "mismatches": mm,
            "max_e_drift": max_e,
            "max_pphi_drift": max_pphi,
            "bank0_steps": bank0_steps,
            "verified": (status == "ok" and seams > 0 and mm == 0),
        }

    return {"seams": None, "mismatches": None, "verified": None}


def _median_or_none(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return round(statistics.median(clean), 6) if clean else None


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil((pct / 100.0) * len(sorted_vals))) - 1))
    return sorted_vals[idx]


# ---------------------------------------------------------------------------
# Remote Environment & Network Roofline Scripts (Pure Stdlib Python)
# ---------------------------------------------------------------------------

ENV_PROBE_PY = r"""
import hashlib, json, os, platform, shutil, socket, subprocess, sys

def run_cmd(cmd):
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=15)
        return out.strip()
    except Exception:
        return None

gpus = []
smi_raw = run_cmd([
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,clocks.max.sm,clocks.max.mem,power.limit,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
])
if smi_raw:
    for line in smi_raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 8:
            def _num(s, cast):
                try:
                    return cast(s)
                except Exception:
                    return None
            gpus.append({
                "index": _num(parts[0], int),
                "name": parts[1],
                "memory_total_mib": _num(parts[2], float),
                "clocks_max_sm_mhz": _num(parts[3], int),
                "clocks_max_mem_mhz": _num(parts[4], int),
                "power_limit_w": _num(parts[5], float),
                "driver_version": parts[6],
                "compute_cap": parts[7],
            })

topo_summary = "n/a"
topo_raw = run_cmd(["nvidia-smi", "topo", "-m"])
if topo_raw:
    link_tokens = set()
    for line in topo_raw.splitlines():
        if line.startswith("GPU"):
            for tok in line.split()[1:]:
                if tok in ("PIX", "PXB", "PHB", "NODE", "SYS") or tok.startswith("NV"):
                    link_tokens.add(tok)
    topo_summary = ",".join(sorted(link_tokens)) if link_tokens else ("single-gpu" if len(gpus) == 1 else "unknown")

nvcc_raw = run_cmd(["nvcc", "--version"])
nvcc_version = None
if nvcc_raw:
    for line in nvcc_raw.splitlines():
        if "release" in line.lower():
            nvcc_version = line.strip()
            break
    if not nvcc_version:
        nvcc_version = nvcc_raw.splitlines()[-1].strip()

torch_version = None
torch_cuda_version = None
nccl_version = None
try:
    import torch
    torch_version = getattr(torch, "__version__", None)
    torch_cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        nv = torch.cuda.nccl.version()
        if isinstance(nv, tuple):
            nccl_version = ".".join(str(x) for x in nv)
        elif nv is not None:
            nccl_version = str(nv)
    except Exception:
        nccl_version = None
except Exception:
    pass

triton_version = None
try:
    import triton
    triton_version = getattr(triton, "__version__", None)
except Exception:
    pass

exllamav3_available = False
try:
    import exllamav3_ext  # noqa: F401
    exllamav3_available = True
except Exception:
    pass

faber_bin = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else (shutil.which("faber") or "")
faber_version = run_cmd([faber_bin, "--version"]) if faber_bin else None
faber_bin_sha = None
if faber_bin and os.path.exists(faber_bin):
    real_bin = os.path.realpath(faber_bin)
    h = hashlib.sha256()
    with open(real_bin, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    faber_bin_sha = h.hexdigest()

print(json.dumps({
    "nvidia_smi": gpus,
    "topo_matrix_summary": topo_summary,
    "nvcc_version": nvcc_version,
    "python_version": platform.python_version(),
    "torch_version": torch_version,
    "torch_cuda_version": torch_cuda_version,
    "nccl_version": nccl_version,
    "triton_version": triton_version,
    "exllamav3_available": exllamav3_available,
    "faber_version": faber_version,
    "faber_binary_sha256": faber_bin_sha,
    "os_info": f"{platform.system()}-{platform.machine()}",
    "_hostnames": sorted({h for h in (platform.node(), socket.gethostname()) if h}),
}))
""".strip()


RTT_SERVER_PY = r"""
import socket, sys, threading, time
port = int(sys.argv[1]); dur = float(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", port))
s.listen(256)
s.settimeout(0.5)
end = time.monotonic() + dur
def handle(c):
    try:
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        c.settimeout(5.0)
        while True:
            d = c.recv(16)
            if not d:
                break
            c.sendall(b"OK")
    except Exception:
        pass
    finally:
        try: c.close()
        except Exception: pass
while time.monotonic() < end:
    try:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()
    except socket.timeout:
        pass
    except Exception:
        break
s.close()
""".strip()


RTT_CLIENT_PY = r"""
import json, math, socket, statistics, sys, time
targets = json.loads(sys.argv[1]); my_rank = int(sys.argv[2]); port = int(sys.argv[3]); probes = int(sys.argv[4])
out = {}
for j, ip in enumerate(targets):
    if j == my_rank:
        continue
    samples = []
    for _ in range(probes):
        t0 = time.monotonic()
        try:
            s = socket.create_connection((ip, port), timeout=4.0)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.sendall(b"HI")
            b = s.recv(4)
            s.close()
            if b == b"OK":
                samples.append((time.monotonic() - t0) * 1000.0)
        except Exception:
            pass
    samples.sort()
    if samples:
        p95_idx = min(len(samples) - 1, max(0, int(math.ceil(0.95 * len(samples))) - 1))
        out[str(j)] = {
            "samples_ok": len(samples),
            "min_ms": round(samples[0], 3),
            "median_ms": round(statistics.median(samples), 3),
            "p95_ms": round(samples[p95_idx], 3),
            "max_ms": round(samples[-1], 3),
        }
    else:
        out[str(j)] = {"samples_ok": 0, "min_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None}
print(json.dumps(out))
""".strip()


TCP_BW_SERVER_PY = r"""
import socket, sys, threading, time
port = int(sys.argv[1]); dur = float(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", port))
s.listen(64)
s.settimeout(0.5)
end = time.monotonic() + dur
def handle(c):
    try:
        c.settimeout(30.0)
        hdr = b""
        while len(hdr) < 8:
            chunk = c.recv(8 - len(hdr))
            if not chunk:
                return
            hdr += chunk
        expect = int.from_bytes(hdr, "big")
        got = 0
        buf = bytearray(262144)
        mv = memoryview(buf)
        while got < expect:
            n = c.recv_into(mv, min(len(buf), expect - got))
            if n <= 0:
                break
            got += n
        if got == expect:
            c.sendall(b"OK")
    except Exception:
        pass
    finally:
        try: c.close()
        except Exception: pass
while time.monotonic() < end:
    try:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()
    except socket.timeout:
        pass
    except Exception:
        break
s.close()
""".strip()


TCP_BW_CLIENT_PY = r"""
import concurrent.futures, json, socket, sys, time
ip = sys.argv[1]; port = int(sys.argv[2]); mib = int(sys.argv[3])
total_bytes = mib * 1024 * 1024
chunk = bytes(262144)
def send_one(nbytes):
    s = socket.create_connection((ip, port), timeout=10.0)
    s.settimeout(30.0)
    s.sendall(nbytes.to_bytes(8, "big"))
    sent = 0
    mv = memoryview(chunk)
    while sent < nbytes:
        piece = mv[: min(len(chunk), nbytes - sent)]
        s.sendall(piece)
        sent += len(piece)
    ack = s.recv(4)
    s.close()
    if ack != b"OK":
        raise RuntimeError(f"bad ack: {ack!r}")
def measure(streams):
    per = total_bytes // streams
    actual = per * streams
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as ex:
        list(ex.map(send_one, [per] * streams))
    dt = max(1e-6, time.monotonic() - t0)
    return round((actual * 8.0) / (dt * 1e9), 4)
res = {"transfer_mib": mib, "tcp_1stream_gbps": None, "tcp_4stream_gbps": None}
try:
    res["tcp_1stream_gbps"] = measure(1)
    res["tcp_4stream_gbps"] = measure(4)
except Exception as exc:
    res["error"] = str(exc)[:200]
print(json.dumps(res))
""".strip()


# ---------------------------------------------------------------------------
# Local Loopback TCP Roofline & Runner ($0 Local End-to-End Mode)
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_local_loopback_roofline(transfer_mib: int = 4, probes: int = 10) -> dict[str, Any]:
    """Run real stdlib TCP RTT + 1-stream / 4-stream throughput probes on 127.0.0.1."""
    rtt_port = _find_free_port()
    bw_port = _find_free_port()
    stop_ev = threading.Event()

    def _rtt_srv() -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", rtt_port))
        s.listen(64)
        s.settimeout(0.2)
        try:
            while not stop_ev.is_set():
                try:
                    c, _ = s.accept()
                except socket.timeout:
                    continue
                try:
                    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    if c.recv(16):
                        c.sendall(b"OK")
                finally:
                    c.close()
        finally:
            s.close()

    def _bw_srv() -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", bw_port))
        s.listen(64)
        s.settimeout(0.2)

        def _handle(c: socket.socket) -> None:
            try:
                c.settimeout(15.0)
                hdr = b""
                while len(hdr) < 8:
                    d = c.recv(8 - len(hdr))
                    if not d:
                        return
                    hdr += d
                expect = int.from_bytes(hdr, "big")
                got = 0
                buf = bytearray(262144)
                mv = memoryview(buf)
                while got < expect:
                    n = c.recv_into(mv, min(len(buf), expect - got))
                    if n <= 0:
                        break
                    got += n
                if got == expect:
                    c.sendall(b"OK")
            finally:
                c.close()

        try:
            while not stop_ev.is_set():
                try:
                    c, _ = s.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=_handle, args=(c,), daemon=True).start()
        finally:
            s.close()

    t1 = threading.Thread(target=_rtt_srv, daemon=True)
    t2 = threading.Thread(target=_bw_srv, daemon=True)
    t1.start()
    t2.start()
    time.sleep(0.05)

    try:
        samples: list[float] = []
        for _ in range(probes):
            t0 = time.monotonic()
            with socket.create_connection(("127.0.0.1", rtt_port), timeout=3.0) as c:
                c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                c.sendall(b"HI")
                if c.recv(4) == b"OK":
                    samples.append((time.monotonic() - t0) * 1000.0)
        samples.sort()
        rtt_row = {
            "from_node": "pod-0",
            "to_node": "pod-0",
            "from_region": "local",
            "to_region": "local",
            "samples_ok": len(samples),
            "min_ms": round(samples[0], 3) if samples else None,
            "median_ms": round(statistics.median(samples), 3) if samples else None,
            "p95_ms": round(_percentile(samples, 95.0), 3) if samples else None,
            "max_ms": round(samples[-1], 3) if samples else None,
        }

        total_bytes = max(1, transfer_mib) * 1024 * 1024
        chunk = bytes(262144)

        def _send_one(nbytes: int) -> None:
            with socket.create_connection(("127.0.0.1", bw_port), timeout=5.0) as c:
                c.settimeout(15.0)
                c.sendall(nbytes.to_bytes(8, "big"))
                sent = 0
                mv = memoryview(chunk)
                while sent < nbytes:
                    piece = mv[: min(len(chunk), nbytes - sent)]
                    c.sendall(piece)
                    sent += len(piece)
                if c.recv(4) != b"OK":
                    raise RuntimeError("loopback tcp ack failed")

        def _measure(streams: int) -> float:
            per = total_bytes // streams
            actual = per * streams
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as ex:
                list(ex.map(_send_one, [per] * streams))
            dt = max(1e-6, time.monotonic() - t0)
            return round((actual * 8.0) / (dt * 1e9), 4)

        bw1 = _measure(1)
        bw4 = _measure(4)
        tcp_row = {
            "from_node": "pod-0",
            "to_node": "pod-0",
            "from_region": "local",
            "to_region": "local",
            "transfer_mib": transfer_mib,
            "tcp_1stream_gbps": bw1,
            "tcp_4stream_gbps": bw4,
        }
        return {
            "rtt_probes_per_pair": probes,
            "rtt_matrix_ms": [rtt_row],
            "rtt_summary_ms": {
                "min_ms": rtt_row["min_ms"],
                "median_ms": rtt_row["median_ms"],
                "p95_ms": rtt_row["p95_ms"],
                "max_ms": rtt_row["max_ms"],
            },
            "tcp_transfer_mib": transfer_mib,
            "tcp_throughput": [tcp_row],
            "tcp_summary_gbps": {
                "min_1stream_gbps": bw1,
                "median_1stream_gbps": bw1,
                "min_4stream_gbps": bw4,
                "median_4stream_gbps": bw4,
            },
        }
    finally:
        stop_ev.set()
        t1.join(timeout=1.0)
        t2.join(timeout=1.0)


def _probe_local_env(faber_bin: str) -> dict[str, Any]:
    out = subprocess.check_output(
        [sys.executable, "-c", ENV_PROBE_PY, faber_bin],
        text=True,
        timeout=25,
    )
    return json.loads(out.strip())


def _build_workload_faber_args(
    workload: str,
    case: dict[str, Any],
    *,
    proof_root: str,
    library_home: str,
    n_value: int | None = None,
) -> list[str]:
    if workload == "nvlink-stencil":
        steps = int(n_value if n_value is not None else case["n_hi"])
        return [f"{proof_root}/simulations/nvlink-stencil", "--", str(steps), str(case["rows"])]
    if workload == "exl3-trellis-slab":
        iters = int(n_value if n_value is not None else case["n_hi"])
        return [
            "--library-home",
            library_home,
            f"{proof_root}/inference/exl3-trellis-slab/main.fab",
            "--",
            str(iters),
            str(case["rows"]),
            str(case["layers"]),
        ]
    if workload == "fusion-containment":
        return [
            f"{proof_root}/simulations/fusion-containment",
            "--",
            str(case["particles"]),
            str(case["steps"]),
            str(case["epochs"]),
            str(case["banks"]),
            str(case["ripple_bps"]),
            str(case["coll_bps"]),
        ]
    raise ValueError(f"unsupported workload: {workload!r}")


def _exec_local_faber_once(
    faber_bin: str,
    device: str,
    pods: int,
    gpus_per_pod: int,
    workload_args: list[str],
    *,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Execute one Faber invocation locally (1-pod direct or N-pod loopback mTLS cluster)."""
    if pods > 1 and gpus_per_pod != 1:
        raise ValueError(
            "multi-pod --local-loopback requires gpus_per_pod == 1 "
            "(local multi-process loopback binds 1 partition per OS worker process)"
        )
    expected_partitions = max(1, pods) * max(1, gpus_per_pod)
    with tempfile.TemporaryDirectory(prefix="faber_p02_local_") as tmpdir:
        stats_path = pathlib.Path(tmpdir) / "stats.json"
        t0 = time.monotonic()
        if pods <= 1:
            cmd = [
                faber_bin,
                "run",
                "--device",
                device,
                "--partitions",
                str(max(1, gpus_per_pod)),
                "--stats-file",
                str(stats_path),
                *workload_args,
            ]
            timed_out = False
            try:
                cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
                c_rc, c_out, c_err = cp.returncode, cp.stdout, cp.stderr
            except subprocess.TimeoutExpired as exc:
                timed_out = True
                c_rc = 124
                c_out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                c_err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            w_rcs: list[int] = []
            w_errs: list[str] = []
        else:
            tok_path = pathlib.Path(tmpdir) / "cluster.token"
            tok_path.write_text(secrets.token_hex(32) + "\n", encoding="utf-8")
            os.chmod(tok_path, 0o600)
            port = _find_free_port()
            env = dict(os.environ)
            env.update({
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
                "NODE_RANK": "0",
                "NUM_NODES": str(pods),
            })
            coord_cmd = [
                faber_bin,
                "run",
                "--device",
                device,
                "--cluster",
                "env",
                "--token-file",
                str(tok_path),
                "--join-timeout-ms",
                "120000",
                "--stats-file",
                str(stats_path),
                *workload_args,
            ]
            worker_cmd = [
                faber_bin,
                "worker",
                "--join",
                f"127.0.0.1:{port}",
                "--device",
                device,
                "--bind",
                "127.0.0.1:0",
                "--token-file",
                str(tok_path),
                "--join-timeout-ms",
                "120000",
            ]
            coord_proc = subprocess.Popen(coord_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
            time.sleep(0.5)
            worker_procs = [
                subprocess.Popen(worker_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for _ in range(pods - 1)
            ]
            timed_out = False
            w_rcs = []
            w_errs = []
            try:
                c_out, c_err = coord_proc.communicate(timeout=timeout_s)
                c_rc = int(coord_proc.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
                coord_proc.kill()
                c_out, c_err = coord_proc.communicate()
                c_rc = 124
            for wp in worker_procs:
                try:
                    _, we = wp.communicate(timeout=15.0 if not timed_out else 2.0)
                    w_rcs.append(int(wp.returncode))
                    w_errs.append(we)
                except subprocess.TimeoutExpired:
                    wp.kill()
                    _, we = wp.communicate()
                    w_rcs.append(124)
                    w_errs.append(we)

        elapsed_s = time.monotonic() - t0
        stats_json = None
        if stats_path.is_file():
            raw = stats_path.read_text(encoding="utf-8").strip()
            if raw:
                try:
                    stats_json = json.loads(raw)
                except json.JSONDecodeError:
                    stats_json = None

        status = classify_run_status(c_rc, w_rcs, c_out, c_err + "\n" + "\n".join(w_errs), timed_out=timed_out)
        if status == "ok":
            actual_p = int(stats_json.get("partitions") or 0) if isinstance(stats_json, dict) else 0
            if actual_p != expected_partitions:
                status = "error"
        eof_noise = count_eof_noise([c_err, *w_errs])
        return {
            "coord_rc": c_rc,
            "worker_rcs": w_rcs,
            "status": status,
            "eof_noise": eof_noise,
            "elapsed_s": round(elapsed_s, 3),
            "stdout": c_out,
            "coord_stderr": c_err,
            "stats": stats_json,
        }


# ---------------------------------------------------------------------------
# Workload Measurement Orchestration (Works Identically for Cloud & Local)
# ---------------------------------------------------------------------------


def _classify_error_token(
    stderr: str,
    coord_rc: int,
    worker_rcs: list[int] | tuple[int, ...] = (),
    *,
    prefix: str = "",
    default_token: str = "runtime_error",
) -> str:
    """Classify a failure into a concise public-safe error token (no raw stderr/paths/hosts)."""
    low = (stderr or "").lower()
    if _OOM_RE.search(stderr or ""):
        tok = "oom"
    elif coord_rc == 124 or any(rc == 124 for rc in worker_rcs) or "timed out" in low or "timeout" in low:
        tok = "timeout"
    elif "unexpectedeof" in low or "worker channel ended" in low:
        tok = "eof_noise"
    elif "nccl" in low and ("error" in low or "failed" in low or "timeout" in low):
        tok = "nccl_error"
    elif "connection refused" in low or "broken pipe" in low or "connection reset" in low:
        tok = "network_error"
    elif "no such file" in low or "not found" in low:
        tok = "missing_artifact"
    elif "mismatches" in low or "verification" in low:
        tok = "verification_failed"
    elif coord_rc == 0 and any(rc != 0 for rc in worker_rcs):
        tok = "worker_nonzero_exit"
    elif coord_rc != 0:
        tok = default_token if default_token != "runtime_error" else f"coord_exit_{coord_rc}"
    elif any(rc != 0 for rc in worker_rcs):
        tok = "worker_nonzero_exit"
    else:
        tok = default_token
    return f"{prefix}{tok}" if prefix else tok


def _validate_stats_device_timings(stats: dict[str, Any], *, backend: str = "cuda") -> str | None:
    """Validate required stats.device timing fields so missing counters never default to 0."""
    dev = stats.get("device")
    if not isinstance(dev, dict):
        return "missing_device_timings"
    exec_ns = _finite_nonneg_number(dev.get("execution_ns"))
    if exec_ns is None:
        return "missing_device_timings"
    if backend != "cpu":
        gbusy_ns = _finite_nonneg_number(dev.get("gpu_busy_ns"))
        if gbusy_ns is None:
            return "missing_device_timings"
        entries, entries_complete = _extract_entries_gpu_us_strict(stats)
        if not entries_complete:
            return "incomplete_entry_timings"
        timed_launches = _finite_nonneg_number(dev.get("timed_launches"))
        has_gpu_activity = (
            gbusy_ns > 0.0
            or any(v > 0.0 for v in entries.values())
            or (timed_launches is not None and timed_launches > 0.0)
        )
        if not entries or not has_gpu_activity:
            return "missing_device_timings"
    return None


def _point_failure_reason(
    res: dict[str, Any],
    ver: dict[str, Any],
    *,
    prefix: str = "",
    expected_partitions: int | None = None,
    backend: str = "cuda",
) -> tuple[str, str] | None:
    """Return (status, classified_error_token) if a single execution point failed, else None."""
    raw_status = str(res.get("status") or "error")
    c_rc = int(res.get("coord_rc", 1))
    w_rcs = [int(rc) for rc in (res.get("worker_rcs") or [])]
    eof_noise = int(res.get("eof_noise", 0))
    stats = res.get("stats")

    if raw_status == "oom":
        return "oom", f"{prefix}oom" if prefix else "oom"
    if raw_status == "timeout":
        return "timeout", f"{prefix}timeout" if prefix else "timeout"
    if c_rc != 0:
        return "error", _classify_error_token(res.get("coord_stderr", ""), c_rc, w_rcs, prefix=prefix)
    if any(rc != 0 for rc in w_rcs):
        return "error", f"{prefix}worker_nonzero_exit"
    if eof_noise != 0:
        return "error", f"{prefix}eof_noise"
    if not isinstance(stats, dict):
        return "error", f"{prefix}missing_stats"
    if expected_partitions is not None:
        actual_p = int(stats.get("partitions") or 0)
        if actual_p != expected_partitions:
            return "error", f"{prefix}partition_count_mismatch"
    timing_err = _validate_stats_device_timings(stats, backend=backend)
    if timing_err is not None:
        return "error", f"{prefix}{timing_err}"
    if raw_status != "ok":
        return "error", _classify_error_token(res.get("coord_stderr", ""), c_rc, w_rcs, prefix=prefix)
    if ver.get("verified") is not True:
        return "error", f"{prefix}verification_failed"
    return None


def _aggregate_iterative_case(
    workload: str,
    case: dict[str, Any],
    repeat_records: list[dict[str, Any]],
    partitions_fallback: int,
    backend: str,
    transport_stack: str,
) -> dict[str, Any]:
    """Summarize paired (n_lo, n_hi) repeats into one structured Paper 02 benchmark record."""
    requested_reps = int(case.get("reps", len(repeat_records) or 1))
    ok_reps = [r for r in repeat_records if r["status"] == "ok" and r.get("slope")]
    eof_total = sum(int(r.get("eof_noise", 0)) for r in repeat_records)
    last = repeat_records[-1] if repeat_records else {}
    statuses = [r["status"] for r in repeat_records]
    if ok_reps and len(ok_reps) == len(repeat_records) and len(repeat_records) == requested_reps:
        status = "ok"
    elif "oom" in statuses:
        status = "oom"
    elif "timeout" in statuses:
        status = "timeout"
    else:
        status = "error"

    p = ok_reps[0]["slope"]["partitions"] if ok_reps else partitions_fallback
    loop_ms = _median_or_none([r["slope"]["loop_gpu_ms"] for r in ok_reps])
    gbusy_ms = _median_or_none([r["slope"]["gpu_busy_slope_ms"] for r in ok_reps])
    max_part_ms = _median_or_none([r["slope"]["max_partition_gpu_ms"] for r in ok_reps])
    if backend == "cpu" and (loop_ms == 0.0 or loop_ms is None):
        loop_ms = None
        gbusy_ms = None
    exec_ms = _median_or_none([r["slope"]["exec_ms"] for r in ok_reps])
    wall_ms = _median_or_none([r["slope"]["wall_ms"] for r in ok_reps])
    peak_gb = _median_or_none([r["slope"]["peak_gb"] for r in ok_reps])
    peer_iter = _median_or_none([r["slope"]["peer_bytes_per_iter"] for r in ok_reps])
    net_iter = _median_or_none([r["slope"]["network_bytes_per_iter"] for r in ok_reps])
    host_iter = _median_or_none([r["slope"]["host_staged_bytes_per_iter"] for r in ok_reps])

    ver_vals = [r["verification"].get("verified") for r in repeat_records if r.get("verification")]
    if status == "ok" and ver_vals and len(ver_vals) == len(repeat_records) and all(v is True for v in ver_vals):
        verified: bool | None = True
    elif any(v is False for v in ver_vals) or status == "error":
        verified = False
    else:
        verified = None

    last_ver = (ok_reps[-1] if ok_reps else last).get("verification") or {}
    last_span = (ok_reps[-1]["slope"]["span"] if ok_reps else {})
    notes: list[str] = []
    if status != "ok":
        if ok_reps:
            notes.append("partial_repeat_failure")
        for r in repeat_records:
            en = str(r.get("error_note") or "").strip()
            if en and en not in notes:
                notes.append(en)
    if status == "ok":
        if exec_ms is not None and exec_ms <= 0:
            notes.append("cross-process two-point exec_ms <= 0 (startup/network jitter exceeded delta work)")
        elif exec_ms is not None and loop_ms is not None and exec_ms < loop_ms:
            notes.append("cross-process two-point exec_ms < loop_gpu_ms (short-run subtraction variance)")
        if wall_ms is not None and wall_ms <= 0:
            notes.append("cross-process two-point wall_ms <= 0 (startup/network jitter exceeded delta work)")
    prov_note = "; ".join(notes)

    timing_scope = "exec" if backend == "cpu" else "loop_gpu"
    rec: dict[str, Any] = {
        "workload": workload,
        "scaling_mode": case["scaling_mode"],
        "framework": "faber",
        "variant": f"faber_{backend}" if backend == "cpu" else "faber",
        "backend": backend,
        "transport_stack": transport_stack,
        "timing_scope": timing_scope,
        "label": case["label"],
        "partitions": p,
        "n_lo": case["n_lo"],
        "n_hi": case["n_hi"],
        "reps": len(repeat_records),
        "status": status,
        "verified": verified,
        "eof_noise": eof_total,
        "worker_rcs": last.get("worker_rcs", []),
        "loop_gpu_ms": loop_ms,
        "gpu_busy_slope_ms": gbusy_ms,
        "max_partition_gpu_ms": max_part_ms,
        "exec_ms": exec_ms,
        "wall_ms": wall_ms,
        "peak_gb": peak_gb,
        "peer_bytes_per_iter": peer_iter,
        "network_bytes_per_iter": net_iter,
        "host_staged_bytes_per_iter": host_iter,
        "span": last_span,
        "verification": last_ver,
        "repeats": repeat_records,
        "provenance_note": prov_note,
    }

    if workload == "nvlink-stencil":
        rows = int(case["rows"])
        cells = rows * 65536
        gcells_loop = round((cells / (loop_ms / 1e3)) / 1e9, 4) if loop_ms and loop_ms > 0 else None
        gcells_exec = round((cells / (exec_ms / 1e3)) / 1e9, 4) if exec_ms and exec_ms > 0 else None
        halo_mb = (
            round(((peer_iter or 0.0) + (net_iter or 0.0)) / 1e6, 4)
            if (peer_iter is not None or net_iter is not None)
            else None
        )
        rec.update({
            "rows": rows,
            "cells": cells,
            "gcells_loop": gcells_loop,
            "gcells_exec": gcells_exec,
            "eff_gb_s_loop": round(gcells_loop * 16.0, 3) if gcells_loop is not None else None,
            "eff_gb_s_exec": round(gcells_exec * 16.0, 3) if gcells_exec is not None else None,
            "halo_mb_per_step": halo_mb,
        })
    elif workload == "exl3-trellis-slab":
        rows = int(case["rows"])
        layers = int(case["layers"])
        rb_gb = round((layers * (rows * 8192 + rows * 4) + 65536) / 1e9, 5)
        fp16_gb = (layers * (rows * 8192 * 4 + rows * 4) + 65536) / 1e9
        real_loop = round(rb_gb / (loop_ms / 1e3), 3) if loop_ms and loop_ms > 0 else None
        real_exec = round(rb_gb / (exec_ms / 1e3), 3) if exec_ms and exec_ms > 0 else None
        fp16_loop = round(fp16_gb / (loop_ms / 1e3), 3) if loop_ms and loop_ms > 0 else None
        tok_loop = round(1000.0 / loop_ms, 3) if loop_ms and loop_ms > 0 else None
        tok_exec = round(1000.0 / exec_ms, 3) if exec_ms and exec_ms > 0 else None
        rec.update({
            "rows": rows,
            "layers": layers,
            "codebook": "trellis_4bpw",
            "shape_id": None,
            "rb_gb": rb_gb,
            "real_gb_s_loop": real_loop,
            "real_gb_s_exec": real_exec,
            "fp16_equiv_gb_s_loop": fp16_loop,
            "decode_tok_s_loop": tok_loop,
            "decode_tok_s_exec": tok_exec,
        })

    return rec


def _aggregate_fusion_case(
    case: dict[str, Any],
    repeat_records: list[dict[str, Any]],
    partitions_fallback: int,
    backend: str,
    transport_stack: str,
) -> dict[str, Any]:
    requested_reps = int(case.get("reps", len(repeat_records) or 1))
    ok_reps = [r for r in repeat_records if r["status"] == "ok" and r.get("metrics")]
    eof_total = sum(int(r.get("eof_noise", 0)) for r in repeat_records)
    last = repeat_records[-1] if repeat_records else {}
    statuses = [r["status"] for r in repeat_records]
    if ok_reps and len(ok_reps) == len(repeat_records) and len(repeat_records) == requested_reps:
        status = "ok"
    elif "oom" in statuses:
        status = "oom"
    elif "timeout" in statuses:
        status = "timeout"
    else:
        status = "error"

    p = ok_reps[0]["metrics"]["partitions"] if ok_reps else partitions_fallback
    ver_vals = [r["verification"].get("verified") for r in repeat_records if r.get("verification")]
    if status == "ok" and ver_vals and len(ver_vals) == len(repeat_records) and all(v is True for v in ver_vals):
        verified: bool | None = True
    elif any(v is False for v in ver_vals) or status == "error":
        verified = False
    else:
        verified = None

    last_ver = (ok_reps[-1] if ok_reps else last).get("verification") or {}
    last_span = (ok_reps[-1]["metrics"]["span"] if ok_reps else {})
    notes: list[str] = []
    if status != "ok":
        if ok_reps:
            notes.append("partial_repeat_failure")
        for r in repeat_records:
            en = str(r.get("error_note") or "").strip()
            if en and en not in notes:
                notes.append(en)
    prov_note = "; ".join(notes)
    gbusy_med = _median_or_none([r["metrics"]["gpu_busy_ms"] for r in ok_reps])
    gbusy_pp_med = _median_or_none([r["metrics"]["gpu_busy_per_part_ms"] for r in ok_reps])
    if backend == "cpu" and gbusy_med == 0.0:
        gbusy_med = None
        gbusy_pp_med = None

    return {
        "workload": "fusion-containment",
        "scaling_mode": case["scaling_mode"],
        "framework": "faber",
        "variant": "faber_f32",
        "precision": "f32",
        "backend": backend,
        "transport_stack": transport_stack,
        "timing_scope": "exec" if backend == "cpu" else "gpu_busy_per_part",
        "label": case["label"],
        "partitions": p,
        "particles_per_bank": int(case["particles"]),
        "num_banks": int(case["banks"]),
        "total_particles": int(case["particles"]) * int(case["banks"]),
        "epochs": int(case["epochs"]),
        "steps_per_epoch": int(case["steps"]),
        "ripple_bps": int(case["ripple_bps"]),
        "coll_bps": int(case["coll_bps"]),
        "reps": len(repeat_records),
        "status": status,
        "verified": verified,
        "eof_noise": eof_total,
        "worker_rcs": last.get("worker_rcs", []),
        "gpu_busy_ms_median": gbusy_med,
        "gpu_busy_per_part_ms_median": gbusy_pp_med,
        "max_partition_gpu_ms_median": _median_or_none([r["metrics"]["max_partition_gpu_ms"] for r in ok_reps]),
        "exec_ms_median": _median_or_none([r["metrics"]["exec_ms"] for r in ok_reps]),
        "wall_ms_median": _median_or_none([r["metrics"]["wall_ms"] for r in ok_reps]),
        "sat_pct_median": _median_or_none([r["metrics"]["saturation_pct"] for r in ok_reps]),
        "peak_gb": _median_or_none([r["metrics"]["peak_gb"] for r in ok_reps]),
        "span": last_span,
        "verification": last_ver,
        "repeats": repeat_records,
        "provenance_note": prov_note,
    }


def _extract_fusion_metrics(stats: dict[str, Any] | None, elapsed_s: float) -> dict[str, Any] | None:
    if not isinstance(stats, dict):
        return None
    dev = stats.get("device") or {}
    p = max(1, int(stats.get("partitions") or 1))
    gpu_busy_ms = int(dev.get("gpu_busy_ns", 0)) / 1e6
    gpu_busy_per_part_ms = gpu_busy_ms / p
    exec_ms = int(dev.get("execution_ns", 0)) / 1e6
    wall_ms_raw = (stats.get("run") or {}).get("wall_ms")
    wall_ms = float(wall_ms_raw) if wall_ms_raw is not None else (elapsed_s * 1000.0)
    sat_pct = (100.0 * gpu_busy_ms / (p * exec_ms)) if (p * exec_ms) > 0 else None
    part_ns = extract_partition_gpu_busy_ns(stats)
    max_part_ms = (max(part_ns.values()) / 1e6) if part_ns else None
    span = extract_span_summary(stats)
    return {
        "partitions": p,
        "gpu_busy_ms": round(gpu_busy_ms, 4),
        "gpu_busy_per_part_ms": round(gpu_busy_per_part_ms, 4),
        "max_partition_gpu_ms": round(max_part_ms, 4) if max_part_ms is not None else None,
        "exec_ms": round(exec_ms, 4),
        "wall_ms": round(wall_ms, 4),
        "saturation_pct": round(sat_pct, 3) if sat_pct is not None else None,
        "peak_gb": round(span["peak_allocated_bytes"] / 1e9, 4),
        "span": span,
    }


def run_benchmark_cases(
    cases: list[dict[str, Any]],
    exec_fn,
    *,
    proof_root: str,
    library_home: str,
    partitions_fallback: int,
    backend: str,
    transport_stack: str,
    expected_partitions: int | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Execute all Faber workload cases using `exec_fn(tag, workload_args)` and return (records, faber_commit)."""
    out_records: list[dict[str, Any]] = []
    faber_commit: str | None = None

    for c_idx, case in enumerate(cases):
        wl = case["workload"]
        reps = int(case.get("reps", 1))
        repeat_records: list[dict[str, Any]] = []

        if wl in ("nvlink-stencil", "exl3-trellis-slab"):
            n_lo = int(case["n_lo"])
            n_hi = int(case["n_hi"])
            for rep in range(reps):
                lo_args = _build_workload_faber_args(
                    wl, case, proof_root=proof_root, library_home=library_home, n_value=n_lo
                )
                hi_args = _build_workload_faber_args(
                    wl, case, proof_root=proof_root, library_home=library_home, n_value=n_hi
                )
                lo_res = exec_fn(f"c{c_idx}_r{rep}_lo", lo_args)
                if lo_res.get("stats") and not faber_commit:
                    faber_commit = (lo_res["stats"].get("faber") or {}).get("commit")
                lo_ver = parse_workload_verification(wl, lo_res.get("stdout", ""), lo_res["status"])
                lo_fail = _point_failure_reason(
                    lo_res, lo_ver, prefix="low_point_", expected_partitions=expected_partitions, backend=backend
                )
                if lo_fail is not None:
                    st, note = lo_fail
                    rep_ver = {**lo_ver, "verified": False} if st == "error" else lo_ver
                    repeat_records.append({
                        "rep": rep,
                        "status": st,
                        "eof_noise": int(lo_res.get("eof_noise", 0)),
                        "coord_rc": int(lo_res.get("coord_rc", 1)),
                        "worker_rcs": list(lo_res.get("worker_rcs") or []),
                        "error_note": note,
                        "verification": rep_ver,
                        "slope": None,
                    })
                    if st in ("oom", "timeout"):
                        break
                    continue

                hi_res = exec_fn(f"c{c_idx}_r{rep}_hi", hi_args)
                if hi_res.get("stats") and not faber_commit:
                    faber_commit = (hi_res["stats"].get("faber") or {}).get("commit")
                hi_ver = parse_workload_verification(wl, hi_res.get("stdout", ""), hi_res["status"])
                hi_fail = _point_failure_reason(
                    hi_res, hi_ver, prefix="high_point_", expected_partitions=expected_partitions, backend=backend
                )
                slope: dict[str, Any] | None = None
                if hi_fail is None:
                    try:
                        slope = compute_two_point_slope(lo_res["stats"], hi_res["stats"], n_lo, n_hi, backend=backend)
                    except Exception:
                        hi_fail = ("error", "invalid_two_point_slope")
                if hi_fail is not None or slope is None:
                    st, note = hi_fail if hi_fail is not None else ("error", "invalid_two_point_slope")
                    rep_ver = {**hi_ver, "verified": False} if st == "error" else hi_ver
                    repeat_records.append({
                        "rep": rep,
                        "status": st,
                        "eof_noise": int(lo_res.get("eof_noise", 0)) + int(hi_res.get("eof_noise", 0)),
                        "coord_rc": int(hi_res.get("coord_rc", 1)),
                        "worker_rcs": list(hi_res.get("worker_rcs") or []),
                        "error_note": note,
                        "verification": rep_ver,
                        "slope": None,
                    })
                    if st in ("oom", "timeout"):
                        break
                    continue

                repeat_records.append({
                    "rep": rep,
                    "status": "ok",
                    "eof_noise": int(lo_res.get("eof_noise", 0)) + int(hi_res.get("eof_noise", 0)),
                    "coord_rc": int(hi_res.get("coord_rc", 0)),
                    "worker_rcs": list(hi_res.get("worker_rcs") or []),
                    "error_note": "",
                    "verification": hi_ver,
                    "slope": slope,
                })

            out_records.append(
                _aggregate_iterative_case(wl, case, repeat_records, partitions_fallback, backend, transport_stack)
            )
        else:
            for rep in range(reps):
                f_args = _build_workload_faber_args(wl, case, proof_root=proof_root, library_home=library_home)
                res = exec_fn(f"c{c_idx}_r{rep}_fu", f_args)
                if res.get("stats") and not faber_commit:
                    faber_commit = (res["stats"].get("faber") or {}).get("commit")
                ver = parse_workload_verification(wl, res.get("stdout", ""), res["status"])
                fail = _point_failure_reason(res, ver, expected_partitions=expected_partitions, backend=backend)
                metrics = _extract_fusion_metrics(res.get("stats"), res["elapsed_s"]) if fail is None else None
                if fail is None and metrics is None:
                    fail = ("error", "missing_metrics")
                if fail is not None:
                    st, note = fail
                    rep_ver = {**ver, "verified": False} if st == "error" else ver
                    repeat_records.append({
                        "rep": rep,
                        "status": st,
                        "eof_noise": int(res.get("eof_noise", 0)),
                        "coord_rc": int(res.get("coord_rc", 1)),
                        "worker_rcs": list(res.get("worker_rcs") or []),
                        "error_note": note,
                        "verification": rep_ver,
                        "metrics": None,
                    })
                    if st in ("oom", "timeout"):
                        break
                    continue

                repeat_records.append({
                    "rep": rep,
                    "status": "ok",
                    "eof_noise": int(res.get("eof_noise", 0)),
                    "coord_rc": int(res.get("coord_rc", 0)),
                    "worker_rcs": list(res.get("worker_rcs") or []),
                    "error_note": "",
                    "verification": ver,
                    "metrics": metrics,
                })

            out_records.append(
                _aggregate_fusion_case(case, repeat_records, partitions_fallback, backend, transport_stack)
            )

    return out_records, faber_commit


# ---------------------------------------------------------------------------
# Cloud Multi-Pod Helpers (Environment, Roofline, Faber & PyTorch Baselines)
# ---------------------------------------------------------------------------


def _cloud_collect_envs(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    created_ids: list[str],
    created_meta: list[dict[str, Any]],
    faber_release: str,
    faber_tarball_sha256: str,
    deadline: float,
) -> list[dict[str, Any]]:
    def _one(idx_pid: tuple[int, str]) -> dict[str, Any]:
        idx, pid = idx_pid
        res = cs.exec_short(
            api_base,
            api_origin,
            key,
            pid,
            ["python3", "-c", ENV_PROBE_PY, "/usr/local/bin/faber"],
            timeout_s=25,
            deadline=deadline,
            retry=True,
        )
        parsed = json.loads((res.get("stdout") or "{}").strip())
        meta = created_meta[idx]
        parsed.update({
            "node": f"pod-{idx}",
            "sku": meta["sku"],
            "gpus": int(meta["gpus"]),
            "region": str(meta.get("dc") or "unknown"),
            "rate_usd_per_hr": float(meta["cost"]),
            "faber_release": faber_release,
            "faber_tarball_sha256": faber_tarball_sha256,
        })
        return parsed

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, max(1, len(created_ids)))) as pool:
        return list(pool.map(_one, enumerate(created_ids)))


def _cloud_measure_roofline(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    created_ids: list[str],
    pod_ips: list[str],
    created_meta: list[dict[str, Any]],
    *,
    rtt_probes: int,
    transfer_mib: int,
    deadline: float,
) -> dict[str, Any]:
    """Measure pairwise M x M TCP RTT and 1-stream / 4-stream TCP throughput across pods."""
    n = len(created_ids)
    if n <= 1:
        return {
            "rtt_probes_per_pair": rtt_probes,
            "rtt_matrix_ms": [],
            "rtt_summary_ms": {"min_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None},
            "tcp_transfer_mib": transfer_mib,
            "tcp_throughput": [],
            "tcp_summary_gbps": {
                "min_1stream_gbps": None,
                "median_1stream_gbps": None,
                "min_4stream_gbps": None,
                "median_4stream_gbps": None,
            },
        }

    rtt_port = 29597
    bw_port = 29598
    rtt_srv_script = f"#!/bin/sh\nexec python3 -c {shlex.quote(RTT_SERVER_PY)} {rtt_port} 35\n"
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, n)) as pool:
        list(
            pool.map(
                lambda pid: cs.start_bg(api_base, api_origin, key, pid, "rf_rtt_srv", rtt_srv_script, deadline=deadline),
                created_ids,
            )
        )
    cs.bounded_sleep(1.0, deadline)

    targets_json = json.dumps(pod_ips)

    def _rtt_from(idx_pid: tuple[int, str]) -> tuple[int, dict[str, Any]]:
        idx, pid = idx_pid
        res = cs.exec_short(
            api_base,
            api_origin,
            key,
            pid,
            ["python3", "-c", RTT_CLIENT_PY, targets_json, str(idx), str(rtt_port), str(rtt_probes)],
            timeout_s=25,
            deadline=deadline,
            retry=True,
        )
        try:
            return idx, json.loads((res.get("stdout") or "{}").strip())
        except Exception:
            return idx, {}

    rtt_matrix: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, n)) as pool:
        for i, row_map in sorted(pool.map(_rtt_from, enumerate(created_ids))):
            for j in range(n):
                if i == j:
                    continue
                entry = row_map.get(str(j)) or {}
                rtt_matrix.append({
                    "from_node": f"pod-{i}",
                    "to_node": f"pod-{j}",
                    "from_region": str(created_meta[i].get("dc") or "unknown"),
                    "to_region": str(created_meta[j].get("dc") or "unknown"),
                    "samples_ok": int(entry.get("samples_ok", 0)),
                    "min_ms": entry.get("min_ms"),
                    "median_ms": entry.get("median_ms"),
                    "p95_ms": entry.get("p95_ms"),
                    "max_ms": entry.get("max_ms"),
                })

    medians = [r["median_ms"] for r in rtt_matrix if r.get("median_ms") is not None]
    mins = [r["min_ms"] for r in rtt_matrix if r.get("min_ms") is not None]
    p95s = [r["p95_ms"] for r in rtt_matrix if r.get("p95_ms") is not None]
    maxs = [r["max_ms"] for r in rtt_matrix if r.get("max_ms") is not None]

    # Raw TCP throughput from pod-0 to each remote pod-1..pod-(M-1)
    bw_srv_script = f"#!/bin/sh\nexec python3 -c {shlex.quote(TCP_BW_SERVER_PY)} {bw_port} 60\n"
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, n - 1)) as pool:
        list(
            pool.map(
                lambda pid: cs.start_bg(api_base, api_origin, key, pid, "rf_bw_srv", bw_srv_script, deadline=deadline),
                created_ids[1:],
            )
        )
    cs.bounded_sleep(1.0, deadline)

    tcp_rows: list[dict[str, Any]] = []
    pod0_id = created_ids[0]
    for j in range(1, n):
        cs.remaining_time(deadline)
        job_name = f"rf_bw_c{j}"
        cli_script = (
            "#!/bin/sh\n"
            f"exec python3 -c {shlex.quote(TCP_BW_CLIENT_PY)} {shlex.quote(pod_ips[j])} {bw_port} {transfer_mib}\n"
        )
        cs.start_bg(api_base, api_origin, key, pod0_id, job_name, cli_script, deadline=deadline)
        rc, out, _ = cs.poll_bg(api_base, api_origin, key, pod0_id, job_name, deadline)
        parsed = {}
        if rc == 0 and out.strip():
            try:
                parsed = json.loads(out.strip().splitlines()[-1])
            except Exception:
                parsed = {}
        tcp_rows.append({
            "from_node": "pod-0",
            "to_node": f"pod-{j}",
            "from_region": str(created_meta[0].get("dc") or "unknown"),
            "to_region": str(created_meta[j].get("dc") or "unknown"),
            "transfer_mib": transfer_mib,
            "tcp_1stream_gbps": parsed.get("tcp_1stream_gbps"),
            "tcp_4stream_gbps": parsed.get("tcp_4stream_gbps"),
        })

    bw1_vals = [r["tcp_1stream_gbps"] for r in tcp_rows if r.get("tcp_1stream_gbps") is not None]
    bw4_vals = [r["tcp_4stream_gbps"] for r in tcp_rows if r.get("tcp_4stream_gbps") is not None]

    return {
        "rtt_probes_per_pair": rtt_probes,
        "rtt_matrix_ms": rtt_matrix,
        "rtt_summary_ms": {
            "min_ms": round(min(mins), 3) if mins else None,
            "median_ms": round(statistics.median(medians), 3) if medians else None,
            "p95_ms": round(max(p95s), 3) if p95s else None,
            "max_ms": round(max(maxs), 3) if maxs else None,
        },
        "tcp_transfer_mib": transfer_mib,
        "tcp_throughput": tcp_rows,
        "tcp_summary_gbps": {
            "min_1stream_gbps": round(min(bw1_vals), 4) if bw1_vals else None,
            "median_1stream_gbps": round(statistics.median(bw1_vals), 4) if bw1_vals else None,
            "min_4stream_gbps": round(min(bw4_vals), 4) if bw4_vals else None,
            "median_4stream_gbps": round(statistics.median(bw4_vals), 4) if bw4_vals else None,
        },
    }


def _cloud_detect_overlay_iface(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    pod_id: str,
    pod_ip: str,
    deadline: float,
) -> str:
    cmd = (
        f"ip -o addr show 2>/dev/null | awk -v ip={shlex.quote(pod_ip)} "
        "'$4 ~ (\"^\" ip \"/\") {print $2; exit}'"
    )
    try:
        res = cs.exec_short(api_base, api_origin, key, pod_id, ["sh", "-c", cmd], timeout_s=10, deadline=deadline, retry=True)
        iface = (res.get("stdout") or "").strip().splitlines()[0].strip() if (res.get("stdout") or "").strip() else ""
        return iface
    except Exception:
        return ""


def compute_exllamav3_padded_rows(orig_rows: int, orig_label: str, total_gpus: int) -> tuple[int, str, str]:
    """Compute ExLlamaV3 256*P-aligned rows, output label, and provenance note.

    When padding is required (`exl3_rows != orig_rows`), emit a distinct label
    `<orig_label>_padded_<exl3_rows>` and provenance note
    `unmatched_row_padding:padded_from_<orig_rows>_to_<exl3_rows>` so padded
    baseline rows are never conflated with exact-shape Faber rungs.
    """
    tile_align = 256 * max(1, int(total_gpus))
    exl3_rows = ((int(orig_rows) + tile_align - 1) // tile_align) * tile_align
    if exl3_rows != int(orig_rows):
        return (
            exl3_rows,
            f"{orig_label}_padded_{exl3_rows}",
            f"unmatched_row_padding:padded_from_{int(orig_rows)}_to_{exl3_rows}",
        )
    return exl3_rows, str(orig_label), ""


def build_pytorch_stencil_baseline_record(
    case: dict[str, Any],
    *,
    variant: str,
    transport_stack: str,
    total_gpus: int,
    reps: int,
    steps: int | None = None,
    c_rc: int,
    w_rcs: list[int],
    c_out: str,
    c_err: str,
    w_errs: list[str] = (),
    raw_json: str = "",
) -> dict[str, Any]:
    """Build one scrubbed, exit-checked PyTorch distributed stencil baseline record."""
    rows = int(case["rows"])
    expected_steps = (
        int(steps)
        if steps is not None
        else (max(4, int(case["n_hi"]) - int(case["n_lo"])) if ("n_hi" in case and "n_lo" in case) else None)
    )
    proc_ok = (int(c_rc) == 0) and all(int(rc) == 0 for rc in w_rcs)
    all_err = (c_err or "") + "\n" + "\n".join(w_errs)
    parsed_rows: list[dict[str, Any]] = []
    if (raw_json or "").strip():
        try:
            loaded = json.loads(raw_json)
            raw_list = loaded if isinstance(loaded, list) else loaded.get("rows", [])
            if isinstance(raw_list, list):
                parsed_rows = [r for r in raw_list if isinstance(r, dict)]
        except Exception:
            parsed_rows = []

    if parsed_rows:
        r0 = parsed_rows[-1]
        st = str(r0.get("status", "error")).lower()
        mm = r0.get("mismatches")
        seams = r0.get("seams")
        gpu_ms = _finite_positive_number(r0.get("gpu_ms_median"))
        wall_ms = _finite_positive_number(r0.get("wall_ms_median"))
        gcells = _finite_positive_number(r0.get("gcells_per_s"))
        eff_gbs = _finite_positive_number(r0.get("eff_gb_per_s"))
        peak_total = _finite_positive_number(r0.get("peak_gb_total"))
        peak_per_gpu = _finite_positive_number(r0.get("peak_gb_per_gpu"))
        peak_gb = (
            peak_total
            if peak_total is not None
            else (round(peak_per_gpu * total_gpus, 4) if peak_per_gpu is not None else None)
        )
        seams_ok = (
            seams is not None
            and not isinstance(seams, bool)
            and isinstance(seams, (int, float))
            and math.isfinite(float(seams))
            and int(seams) > 0
        )
        mm_ok = (
            mm is not None
            and not isinstance(mm, bool)
            and isinstance(mm, (int, float))
            and math.isfinite(float(mm))
            and int(mm) == 0
        )
        oracle_verified = bool(seams_ok and mm_ok)
        expected_compiled = variant == "pytorch_compile"
        r_rows = _exact_int(r0.get("rows"))
        r_parts = _exact_int(r0.get("partitions"))
        r_compiled = r0.get("compiled")
        r_reps = _exact_int(r0.get("reps"))
        r_steps = _exact_int(r0.get("steps"))
        steps_ok = (
            r_steps == expected_steps
            if expected_steps is not None
            else (r_steps is not None and r_steps > 0)
        )
        identity_ok = (
            r_rows == rows
            and r_parts == total_gpus
            and isinstance(r_compiled, bool)
            and r_compiled is expected_compiled
            and r_reps == int(reps)
            and steps_ok
        )
        if not proc_ok:
            status = "error"
            verified: bool | None = False
            prov_note = _classify_error_token(all_err, c_rc, w_rcs, default_token="baseline_exit_nonzero")
        elif st == "oom":
            status = "oom"
            verified = False
            prov_note = _classify_error_token(
                str(r0.get("error", "")) + "\n" + all_err,
                c_rc,
                w_rcs,
                default_token="oom",
            )
        elif st != "ok":
            status = "error"
            verified = False
            prov_note = _classify_error_token(
                str(r0.get("error", "")) + "\n" + all_err,
                c_rc,
                w_rcs,
                default_token="baseline_error",
            )
        elif not all(v is not None for v in (gpu_ms, wall_ms, gcells, eff_gbs, peak_gb)):
            status = "error"
            verified = False
            prov_note = "incomplete_baseline_row"
        elif not identity_ok:
            status = "error"
            verified = False
            prov_note = "baseline_workload_mismatch"
        elif not oracle_verified:
            status = "error"
            verified = False
            prov_note = "baseline_verification_failed"
        else:
            status = "ok"
            verified = True
            prov_note = ""
        return {
            "workload": "nvlink-stencil",
            "scaling_mode": case["scaling_mode"],
            "framework": "pytorch",
            "variant": variant,
            "backend": "cuda",
            "transport_stack": transport_stack,
            "timing_scope": "nccl_event",
            "label": case["label"],
            "rows": rows,
            "cells": rows * 65536,
            "partitions": total_gpus,
            "reps": reps,
            "status": status,
            "verified": verified,
            "eof_noise": 0,
            "worker_rcs": list(w_rcs),
            "gpu_ms_median": gpu_ms,
            "wall_ms_median": wall_ms,
            "gcells_loop": gcells,
            "eff_gb_s_loop": eff_gbs,
            "peak_gb_per_gpu": peak_per_gpu,
            "peak_gb": peak_gb,
            "verification": {
                "seams": seams,
                "mismatches": mm,
                "max_err": r0.get("max_err"),
            },
            "provenance_note": prov_note,
        }

    cls_status = classify_run_status(c_rc, w_rcs, c_out, all_err)
    status = "error" if cls_status == "ok" else cls_status
    prov_note = (
        "missing_baseline_json"
        if proc_ok
        else _classify_error_token(all_err, c_rc, w_rcs, default_token="baseline_exit_nonzero")
    )
    return {
        "workload": "nvlink-stencil",
        "scaling_mode": case["scaling_mode"],
        "framework": "pytorch",
        "variant": variant,
        "backend": "cuda",
        "transport_stack": transport_stack,
        "timing_scope": "nccl_event",
        "label": case["label"],
        "rows": rows,
        "cells": rows * 65536,
        "partitions": total_gpus,
        "reps": reps,
        "status": status,
        "verified": False,
        "eof_noise": 0,
        "worker_rcs": list(w_rcs),
        "gpu_ms_median": None,
        "wall_ms_median": None,
        "gcells_loop": None,
        "eff_gb_s_loop": None,
        "peak_gb": None,
        "verification": {"seams": None, "mismatches": None, "max_err": None},
        "provenance_note": prov_note,
    }


def build_exllamav3_baseline_records(
    case: dict[str, Any],
    *,
    transport_stack: str,
    total_gpus: int,
    reps: int,
    iters: int | None = None,
    expected_shapes: tuple[int, ...] = (0,),
    expected_codebook: str = "MUL1",
    c_rc: int,
    w_rcs: list[int],
    c_out: str,
    c_err: str,
    w_errs: list[str] = (),
    raw_json: str = "",
) -> list[dict[str, Any]]:
    """Build scrubbed, exit-checked ExLlamaV3 baseline record(s); never returns an empty list."""
    orig_rows = int(case["rows"])
    orig_label = str(case["label"])
    exl3_rows, exl3_label, padding_note = compute_exllamav3_padded_rows(orig_rows, orig_label, total_gpus)
    layers = int(case["layers"])
    expected_iters = (
        int(iters)
        if iters is not None
        else (max(2, int(case["n_hi"]) - int(case["n_lo"])) if ("n_hi" in case and "n_lo" in case) else None)
    )
    proc_ok = (int(c_rc) == 0) and all(int(rc) == 0 for rc in w_rcs)
    all_err = (c_err or "") + "\n" + "\n".join(w_errs)

    parsed_rows: list[dict[str, Any]] = []
    if (raw_json or "").strip():
        try:
            loaded = json.loads(raw_json)
            raw_list = loaded if isinstance(loaded, list) else loaded.get("rows", [])
            if isinstance(raw_list, list):
                parsed_rows = [r for r in raw_list if isinstance(r, dict)]
        except Exception:
            parsed_rows = []

    if not parsed_rows:
        cls_status = classify_run_status(c_rc, w_rcs, c_out, all_err)
        status = "error" if cls_status == "ok" else cls_status
        err_tok = (
            "missing_baseline_json"
            if proc_ok
            else _classify_error_token(all_err, c_rc, w_rcs, default_token="baseline_exit_nonzero")
        )
        notes = [n for n in (padding_note, err_tok) if n]
        return [{
            "workload": "exl3-trellis-slab",
            "scaling_mode": case["scaling_mode"],
            "framework": "exllamav3",
            "variant": "exllamav3",
            "backend": "cuda",
            "transport_stack": transport_stack,
            "timing_scope": "nccl_event",
            "label": exl3_label,
            "rows": exl3_rows,
            "layers": layers,
            "codebook": "MUL1",
            "shape_id": None,
            "partitions": total_gpus,
            "reps": reps,
            "status": status,
            "verified": False,
            "eof_noise": 0,
            "worker_rcs": list(w_rcs),
            "gpu_ms_median": None,
            "wall_ms_median": None,
            "real_gb_s_loop": None,
            "fp16_equiv_gb_s_loop": None,
            "vram_per_gpu_gb": None,
            "peak_gb": None,
            "provenance_note": "; ".join(notes),
        }]

    out: list[dict[str, Any]] = []
    for r0 in parsed_rows:
        st = str(r0.get("status", "error")).lower()
        gpu_ms = _finite_positive_number(r0.get("gpu_ms_median"))
        wall_ms = _finite_positive_number(r0.get("wall_ms_median"))
        real_gbs = _finite_positive_number(r0.get("real_gb_per_s"))
        vram_total = _finite_positive_number(r0.get("vram_gb_total"))
        vram_per_gpu = _finite_positive_number(r0.get("vram_gb_per_gpu"))
        peak_gb = (
            vram_total
            if vram_total is not None
            else (round(vram_per_gpu * total_gpus, 4) if vram_per_gpu is not None else None)
        )
        r_rows = _exact_int(r0.get("rows"))
        r_layers = _exact_int(r0.get("layers"))
        r_parts = _exact_int(r0.get("partitions"))
        r_shape = _exact_int(r0.get("shape"))
        r_codebook = r0.get("codebook")
        r_reps = _exact_int(r0.get("reps"))
        r_iters = _exact_int(r0.get("iters"))
        iters_ok = (
            r_iters == expected_iters
            if expected_iters is not None
            else (r_iters is not None and r_iters > 0)
        )
        identity_ok = (
            r_rows == exl3_rows
            and r_layers == layers
            and r_parts == total_gpus
            and r_shape is not None
            and r_shape in expected_shapes
            and isinstance(r_codebook, str)
            and r_codebook == expected_codebook
            and r_reps == int(reps)
            and iters_ok
        )
        if not proc_ok:
            status = "error"
            verified: bool | None = False
            err_tok = _classify_error_token(all_err, c_rc, w_rcs, default_token="baseline_exit_nonzero")
        elif st == "oom":
            status = "oom"
            verified = False
            err_tok = _classify_error_token(
                str(r0.get("error", "")) + "\n" + all_err,
                c_rc,
                w_rcs,
                default_token="oom",
            )
        elif st != "ok":
            status = "error"
            verified = False
            err_tok = _classify_error_token(
                str(r0.get("error", "")) + "\n" + all_err,
                c_rc,
                w_rcs,
                default_token="baseline_error",
            )
        elif not all(v is not None for v in (gpu_ms, wall_ms, real_gbs, peak_gb)):
            status = "error"
            verified = False
            err_tok = "incomplete_baseline_row"
        elif not identity_ok:
            status = "error"
            verified = False
            err_tok = "baseline_workload_mismatch"
        else:
            status = "ok"
            verified = None
            err_tok = ""
        notes = [n for n in (padding_note, err_tok) if n]
        out_shape_id = r_shape if (r_shape is not None and r_shape >= 0) else None
        out.append({
            "workload": "exl3-trellis-slab",
            "scaling_mode": case["scaling_mode"],
            "framework": "exllamav3",
            "variant": f"exllamav3_shape{out_shape_id}" if out_shape_id is not None else "exllamav3",
            "backend": "cuda",
            "transport_stack": transport_stack,
            "timing_scope": "nccl_event",
            "label": exl3_label,
            "rows": r_rows if r_rows is not None else exl3_rows,
            "layers": r_layers if r_layers is not None else layers,
            "codebook": r_codebook if isinstance(r_codebook, str) and r_codebook.strip() else "",
            "shape_id": out_shape_id,
            "partitions": total_gpus,
            "reps": reps,
            "status": status,
            "verified": verified,
            "eof_noise": 0,
            "worker_rcs": list(w_rcs),
            "gpu_ms_median": gpu_ms,
            "wall_ms_median": wall_ms,
            "real_gb_s_loop": real_gbs,
            "fp16_equiv_gb_s_loop": round(real_gbs * 4.0, 2) if real_gbs is not None else None,
            "vram_per_gpu_gb": vram_per_gpu,
            "peak_gb": peak_gb,
            "provenance_note": "; ".join(notes),
        })
    return out


def _cloud_run_pytorch_baselines(
    api_base: str,
    api_origin: tuple[str, str, int],
    key: str,
    created_ids: list[str],
    pod_ips: list[str],
    created_meta: list[dict[str, Any]],
    pod_envs: list[dict[str, Any]],
    cases: list[dict[str, Any]],
    *,
    deadline: float,
    proof_ref: str = "main",
) -> list[dict[str, Any]]:
    """Run matched multi-node PyTorch (--distributed NCCL over TCP) & optional ExLlamaV3 baselines."""
    records: list[dict[str, Any]] = []
    num_nodes = len(created_ids)
    total_gpus = sum(int(m["gpus"]) for m in created_meta)
    gpus_per_node = int(created_meta[0]["gpus"])
    # Standard torchrun multi-node NCCL requires homogeneous GPUs per node.
    if len({int(m["gpus"]) for m in created_meta}) != 1:
        records.append({
            "workload": "nvlink-stencil",
            "scaling_mode": cases[0]["scaling_mode"] if cases else "strong",
            "framework": "pytorch",
            "variant": "pytorch_eager",
            "backend": "cuda",
            "transport_stack": "pytorch_nccl_tcp",
            "timing_scope": "nccl_event",
            "label": "asymmetric_unsupported",
            "partitions": total_gpus,
            "status": "error",
            "verified": None,
            "eof_noise": 0,
            "provenance_note": "torchrun assumes uniform --nproc_per_node across pods; skipped on asymmetric topology",
        })
        return records

    # Discover overlay interface on each pod for NCCL_SOCKET_IFNAME / GLOO_SOCKET_IFNAME
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes)) as pool:
        ifaces = list(
            pool.map(
                lambda pair: _cloud_detect_overlay_iface(api_base, api_origin, key, pair[0], pair[1], deadline),
                zip(created_ids, pod_ips),
            )
        )

    # Ensure proof checkout exists on worker pods too for baseline scripts
    q_ref = shlex.quote(proof_ref)
    clone_script = (
        "#!/bin/sh\nset -eu\n"
        "mkdir -p /tmp/work\n"
        f"if [ ! -d /tmp/work/proof ]; then git clone --depth 1 --branch {q_ref} https://github.com/faberlang/proof.git /tmp/work/proof; fi\n"
    )
    if num_nodes > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes - 1)) as pool:
            list(
                pool.map(
                    lambda pid: cs.start_bg(api_base, api_origin, key, pid, "pt_clone", clone_script, deadline=deadline),
                    created_ids[1:],
                )
            )
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes - 1)) as pool:
            list(
                pool.map(
                    lambda pid: cs.poll_bg(api_base, api_origin, key, pid, "pt_clone", deadline),
                    created_ids[1:],
                )
            )

    stencil_cases = [c for c in cases if c["workload"] == "nvlink-stencil"]
    master_ip = pod_ips[0]
    transport_stack = "pytorch_nccl_local" if num_nodes == 1 else "pytorch_nccl_tcp"

    for c_idx, case in enumerate(stencil_cases):
        for compiled in (False, True):
            cs.remaining_time(deadline)
            variant = "pytorch_compile" if compiled else "pytorch_eager"
            port = 29640 + c_idx * 2 + (1 if compiled else 0)
            json_out = f"/tmp/pt_stencil_{c_idx}_{int(compiled)}.json"
            job_name = f"pt_st_{c_idx}_{int(compiled)}"
            comp_flag = " --compiled" if compiled else " --eager"
            rows = int(case["rows"])
            steps = max(4, int(case["n_hi"]) - int(case["n_lo"]))
            reps = int(case.get("reps", 2))

            def _launch_node(rank: int) -> None:
                iface = ifaces[rank]
                iface_exports = (
                    f"export NCCL_SOCKET_IFNAME={shlex.quote(iface)}\n"
                    f"export GLOO_SOCKET_IFNAME={shlex.quote(iface)}\n"
                    if iface
                    else ""
                )
                script = (
                    "#!/bin/sh\nset -eu\n"
                    f"{iface_exports}"
                    "export NCCL_IB_DISABLE=1\n"
                    "export NCCL_DEBUG=WARN\n"
                    f"rm -f {shlex.quote(json_out)}\n"
                    f"exec torchrun --nnodes={num_nodes} --nproc_per_node={gpus_per_node} "
                    f"--node_rank={rank} --master_addr={shlex.quote(master_ip)} --master_port={port} "
                    "/tmp/work/proof/simulations/nvlink-stencil/reference/nvlink_stencil_pytorch.py "
                    f"--distributed --rows {rows} --steps {steps} --reps {reps}{comp_flag} "
                    f"--json-out {shlex.quote(json_out)}\n"
                )
                cs.start_bg(api_base, api_origin, key, created_ids[rank], job_name, script, deadline=deadline)

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes)) as pool:
                list(pool.map(_launch_node, range(num_nodes)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes)) as pool:
                node_res = list(pool.map(lambda pid: cs.poll_bg(api_base, api_origin, key, pid, job_name, deadline), created_ids))

            c_rc, c_out, c_err = node_res[0]
            w_rcs = [r[0] for r in node_res[1:]]
            w_errs = [r[2] for r in node_res[1:]]
            raw_json = cs.exec_short(
                api_base,
                api_origin,
                key,
                created_ids[0],
                ["sh", "-c", f"cat {shlex.quote(json_out)} 2>/dev/null || true"],
                timeout_s=15,
                deadline=deadline,
                retry=True,
            ).get("stdout") or ""
            records.append(
                build_pytorch_stencil_baseline_record(
                    case,
                    variant=variant,
                    transport_stack=transport_stack,
                    total_gpus=total_gpus,
                    reps=reps,
                    steps=steps,
                    c_rc=c_rc,
                    w_rcs=w_rcs,
                    c_out=c_out,
                    c_err=c_err,
                    w_errs=w_errs,
                    raw_json=raw_json,
                )
            )

    # Optional ExLlamaV3 baseline if installed on all participating pods
    if all(bool(env.get("exllamav3_available")) for env in pod_envs):
        exl_cases = [c for c in cases if c["workload"] == "exl3-trellis-slab"]
        exl_transport = "exllamav3_nccl_local" if num_nodes == 1 else "exllamav3_nccl_tcp"
        for c_idx, case in enumerate(exl_cases):
            cs.remaining_time(deadline)
            port = 29680 + c_idx
            json_out = f"/tmp/exl3_base_{c_idx}.json"
            job_name = f"exl3_b_{c_idx}"
            orig_rows = int(case["rows"])
            rows, _exl3_label, _padding_note = compute_exllamav3_padded_rows(
                orig_rows, str(case["label"]), total_gpus
            )
            layers = int(case["layers"])
            iters = max(2, int(case["n_hi"]) - int(case["n_lo"]))
            reps = int(case.get("reps", 2))

            def _launch_exl(rank: int) -> None:
                iface = ifaces[rank]
                iface_exports = (
                    f"export NCCL_SOCKET_IFNAME={shlex.quote(iface)}\n"
                    f"export GLOO_SOCKET_IFNAME={shlex.quote(iface)}\n"
                    if iface
                    else ""
                )
                script = (
                    "#!/bin/sh\nset -eu\n"
                    f"{iface_exports}"
                    "export NCCL_IB_DISABLE=1\n"
                    f"rm -f {shlex.quote(json_out)}\n"
                    f"exec torchrun --nnodes={num_nodes} --nproc_per_node={gpus_per_node} "
                    f"--node_rank={rank} --master_addr={shlex.quote(master_ip)} --master_port={port} "
                    "/tmp/work/proof/inference/exl3-trellis-slab/reference/bench_exllamav3.py "
                    f"--distributed --rows {rows} --layers {layers} --iters {iters} --reps {reps} "
                    "--shape 0 --codebook MUL1 "
                    f"--json-out {shlex.quote(json_out)}\n"
                )
                cs.start_bg(api_base, api_origin, key, created_ids[rank], job_name, script, deadline=deadline)

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes)) as pool:
                list(pool.map(_launch_exl, range(num_nodes)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes)) as pool:
                node_res = list(pool.map(lambda pid: cs.poll_bg(api_base, api_origin, key, pid, job_name, deadline), created_ids))

            c_rc, c_out, c_err = node_res[0]
            w_rcs = [r[0] for r in node_res[1:]]
            w_errs = [r[2] for r in node_res[1:]]
            raw_json = cs.exec_short(
                api_base,
                api_origin,
                key,
                created_ids[0],
                ["sh", "-c", f"cat {shlex.quote(json_out)} 2>/dev/null || true"],
                timeout_s=15,
                deadline=deadline,
                retry=True,
            ).get("stdout") or ""
            records.extend(
                build_exllamav3_baseline_records(
                    case,
                    transport_stack=exl_transport,
                    total_gpus=total_gpus,
                    reps=reps,
                    iters=iters,
                    expected_shapes=(0,),
                    expected_codebook="MUL1",
                    c_rc=c_rc,
                    w_rcs=w_rcs,
                    c_out=c_out,
                    c_err=c_err,
                    w_errs=w_errs,
                    raw_json=raw_json,
                )
            )

    return records


# ---------------------------------------------------------------------------
# Main Entrypoint (Local Loopback & Cloud Multi-Pod)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    # Study / benchmark controls
    ap.add_argument("--study", choices=VALID_STUDIES, default="dry-run-smoke", help="Paper 02 study preset")
    ap.add_argument("--tier", choices=VALID_TIERS, default="auto", help="Rung sizing tier (auto detects from min GPU VRAM)")
    ap.add_argument("--scaling-mode", choices=VALID_SCALING_MODES, default="auto", help="Scaling rung mode")
    ap.add_argument(
        "--workloads",
        type=str,
        default=",".join(VALID_WORKLOADS),
        help="Comma-separated subset of workloads (nvlink-stencil,exl3-trellis-slab,fusion-containment)",
    )
    ap.add_argument("--reps", type=int, default=None, help="Override repeat count per rung")
    ap.add_argument("--roofline-mib", type=int, default=16, help="Payload size in MiB for TCP roofline throughput probe")
    ap.add_argument("--roofline-probes", type=int, default=10, help="TCP RTT probes per ordered pod pair")
    ap.add_argument("--run-baselines", action="store_true", help="Also run matched PyTorch (--distributed) & optional ExLlamaV3 baselines")
    ap.add_argument("--network-regime", type=str, default="", help="Override network_regime discriminator tag")
    ap.add_argument("--topology-class", type=str, default="", help="Override topology_class discriminator tag")
    ap.add_argument("--out-dir", type=str, default="./paper02-bench-out", help="Directory to write scrubbed receipt JSON and SHA256SUMS.txt")
    ap.add_argument("--receipt-name", type=str, default="", help="Optional output receipt filename (defaults to <study>-<topology>-<run_id>.json)")

    # Zero-dollar local loopback mode
    ap.add_argument("--local-loopback", action="store_true", help="Run zero-dollar local OS process benchmark emitting a schema-identical scrubbed receipt")
    ap.add_argument("--local-device", choices=("cpu", "metal", "cuda"), default="cpu", help="Device backend for --local-loopback mode")
    ap.add_argument("--faber-bin", type=str, default="", help="Path to local faber binary for --local-loopback mode")
    ap.add_argument("--proof-root", type=str, default="", help="Path to local proof checkout for --local-loopback mode")
    ap.add_argument("--library-home", type=str, default="", help="Parent directory containing gradus/ for --local-loopback mode")

    # Cloud provider configuration (never hardcoded)
    ap.add_argument("--api-base", type=str, default=os.environ.get("CLUSTER_API_BASE", ""), help="HTTPS cloud pod v2 REST API base URL (or CLUSTER_API_BASE)")
    ap.add_argument("--api-key", type=str, default="", help="Bearer API key (prefer CLUSTER_API_KEY env var or --api-key-file)")
    ap.add_argument("--api-key-file", type=str, default="", help="Path to file containing the Bearer API key")
    ap.add_argument("--image", type=str, default=os.environ.get("CLUSTER_IMAGE", ""), help="Container image with CUDA, Python 3, curl, git (or CLUSTER_IMAGE)")
    ap.add_argument("--dns-suffix", type=str, default=os.environ.get("CLUSTER_DNS_SUFFIX", ""), help="Optional internal DNS suffix fallback")
    ap.add_argument("--faber-url", type=str, default=DEFAULT_FABER_URL, help="HTTPS release tarball URL for Linux faber binary (expects .sha256 sidecar)")
    ap.add_argument("--proof-ref", type=str, default="main", help="Git branch or tag of faberlang/proof to clone on cloud pods")

    # Cluster topology & cost controls
    ap.add_argument("--pods", type=int, default=2, help="Number of pods (1+ in local-loopback, 1+ in cloud)")
    ap.add_argument("--spare", type=int, default=0, help="Extra spare pods to allocate and prune to exact full-mesh N-pod clique")
    ap.add_argument("--gpus-per-pod", type=str, default="1", help="Comma-separated GPU-per-pod preference list, e.g. '1' or '2,1'")
    ap.add_argument("--pod-gpu-counts", type=str, default="", help="Comma-separated asymmetric per-pod GPU counts, e.g. '3,2,1,1,1'")
    ap.add_argument("--prefer-sku", action="append", default=None, help="Explicit GPU SKU preference(s); required to select H100/H200/B200/B300")
    ap.add_argument("--min-vram-gb", type=int, default=DEFAULT_MIN_VRAM_GB, help="Minimum per-GPU VRAM (GB) for default cost-effective ranking")
    ap.add_argument("--allow-low-vram", action="store_true", help="Explicitly waive the post-boot --min-vram-gb floor check on non-smoke tiers")
    ap.add_argument("--same-dc", action="store_true", help="Require all pods in the same datacenter")
    ap.add_argument("--exclude-dc", action="append", default=[], help="Exclude specific datacenter IDs")
    ap.add_argument("--allow-heterogeneous", action="store_true", help="Fill remaining pods from other cheap overlay-capable SKUs")
    ap.add_argument("--heterogeneous-only", action="store_true", help="Allocate cheapest overlay-capable pods across regions/SKUs")
    ap.add_argument("--one-per-sku-dc", action="store_true", help="Prefer at most 1 pod per (dc, sku) on Pass 1")
    ap.add_argument("--max-cost-hr", type=float, default=15.0, help="Hard hourly spend cap in USD")
    ap.add_argument("--deadline-min", type=float, default=15.0, help="Hard wall-clock deadline in minutes")
    return ap


def is_run_all_ok(bench_records: list[dict[str, Any]]) -> bool:
    """Return True iff at least one benchmark record was produced and all succeeded."""
    return len(bench_records) > 0 and all(
        r.get("status") == "ok" and r.get("verified") is not False
        for r in bench_records
    )


def validate_bench_args(args: argparse.Namespace) -> tuple[list[int], list[int]]:
    """Validate CLI flag combinations up front before provisioning any pod or running locally.

    Returns `(pod_gpu_counts, gpu_counts)` and raises `ValueError` on invalid combinations.
    """
    pod_gpu_counts = (
        [int(x) for x in str(args.pod_gpu_counts).split(",") if x.strip()]
        if getattr(args, "pod_gpu_counts", "")
        else []
    )
    gpu_counts = [int(x) for x in str(args.gpus_per_pod).split(",") if x.strip()]
    if not gpu_counts or any(g <= 0 for g in gpu_counts):
        raise ValueError("--gpus-per-pod must list one or more positive integers")

    if int(args.pods) < 1 and not pod_gpu_counts:
        raise ValueError("--pods must be >= 1")
    if int(args.spare) < 0:
        raise ValueError("--spare must be >= 0")
    if not math.isfinite(float(args.max_cost_hr)) or float(args.max_cost_hr) <= 0:
        raise ValueError("--max-cost-hr must be finite > 0")
    if not math.isfinite(float(args.deadline_min)) or float(args.deadline_min) <= 0:
        raise ValueError("--deadline-min must be finite > 0")
    if int(getattr(args, "min_vram_gb", DEFAULT_MIN_VRAM_GB)) < 0:
        raise ValueError("--min-vram-gb must be >= 0")

    if pod_gpu_counts:
        if len(pod_gpu_counts) < 2 or any(g <= 0 for g in pod_gpu_counts):
            raise ValueError("--pod-gpu-counts must list at least two positive integers")
        if int(args.spare) > 0:
            raise ValueError("--spare cannot be combined with --pod-gpu-counts")
        if getattr(args, "same_dc", False):
            raise ValueError("--same-dc cannot be combined with --pod-gpu-counts")
        if getattr(args, "heterogeneous_only", False) or getattr(args, "allow_heterogeneous", False):
            raise ValueError("--heterogeneous-only/--allow-heterogeneous cannot be combined with --pod-gpu-counts")

    if getattr(args, "same_dc", False) and (
        getattr(args, "heterogeneous_only", False) or getattr(args, "allow_heterogeneous", False)
    ):
        raise ValueError("--same-dc cannot be combined with --heterogeneous-only or --allow-heterogeneous")

    if getattr(args, "local_loopback", False):
        if pod_gpu_counts:
            if any(g > 1 for g in pod_gpu_counts):
                raise ValueError(
                    "--local-loopback does not support --pod-gpu-counts with any count > 1 "
                    "(local multi-process loopback binds 1 partition per OS worker process)"
                )
        elif int(args.pods) > 1 and any(g != 1 for g in gpu_counts):
            raise ValueError(
                "--local-loopback with --pods > 1 requires --gpus-per-pod 1 "
                "(local multi-process loopback binds 1 partition per OS worker process)"
            )

    return pod_gpu_counts, gpu_counts


def _is_valid_overlay_ip(raw_ip: str) -> str | None:
    """Validate raw_ip and return canonical IP string iff it is a valid non-loopback IP."""
    try:
        cleaned = cs.validate_ip_address(raw_ip)
    except ValueError:
        return None
    addr = ipaddress.ip_address(cleaned)
    if addr.is_loopback or addr.is_unspecified:
        return None
    return cleaned


def resolve_cloud_overlay_ips(
    created_ids: list[str],
    pods_info: list[dict[str, Any]],
    created_meta: list[dict[str, Any]],
    *,
    target_pods: int,
    dns_resolver=None,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Resolve and validate overlay IPs for cloud pods.

    Single-pod runs (`len(created_ids) == 1` and `target_pods == 1`) may fall back
    to `"127.0.0.1"`. Multi-pod runs never fall back to loopback: pods lacking a
    valid non-loopback overlay IP are pruned, and fewer than `target_pods` valid
    pods raises `RuntimeError`.
    """
    if len(created_ids) == 1 and target_pods == 1:
        raw_ip = ((pods_info[0].get("globalNetworking") or {}).get("ip")) or ""
        valid_ip = _is_valid_overlay_ip(raw_ip) if raw_ip else None
        return list(created_ids), list(pods_info), list(created_meta), [valid_ip or "127.0.0.1"], []

    kept_ids: list[str] = []
    kept_info: list[dict[str, Any]] = []
    kept_meta: list[dict[str, Any]] = []
    kept_ips: list[str] = []
    dropped_ids: list[str] = []

    for idx, (pid, info, meta) in enumerate(zip(created_ids, pods_info, created_meta)):
        raw_ip = ((info.get("globalNetworking") or {}).get("ip")) or ""
        if not raw_ip and dns_resolver is not None:
            try:
                raw_ip = dns_resolver(idx, pid) or ""
            except Exception:
                raw_ip = ""
        valid_ip = _is_valid_overlay_ip(raw_ip) if raw_ip else None
        if valid_ip is None:
            dropped_ids.append(pid)
            continue
        kept_ids.append(pid)
        kept_info.append(info)
        kept_meta.append(meta)
        kept_ips.append(valid_ip)

    if len(kept_ids) < target_pods:
        raise RuntimeError(
            f"only {len(kept_ids)}/{target_pods} cloud pods have a valid non-loopback overlay IP "
            f"(missing/invalid on {len(dropped_ids)} pod(s))"
        )
    return kept_ids, kept_info, kept_meta, kept_ips, dropped_ids


def rank_cloud_pods_by_median_rtt(
    active: list[int],
    mesh_map: dict[int, dict[str, Any]],
) -> list[int]:
    """Order active cloud pod indices by ascending true median peer RTT (ms)."""
    if not active:
        return []
    frozen = tuple(active)
    size = max(frozen) + 1
    rtt_matrix: dict[int, list[float | None]] = {}
    for i in frozen:
        row: list[float | None] = [None] * size
        peer_map = mesh_map.get(i) or {}
        for j in frozen:
            if j == i:
                continue
            cell = peer_map.get(str(j))
            if isinstance(cell, dict) and cell.get("median_ms") is not None:
                try:
                    row[j] = float(cell["median_ms"])
                except (TypeError, ValueError):
                    continue
        rtt_matrix[i] = row
    return cs.rank_active_by_median_rtt(list(frozen), rtt_matrix)


def _run_local_loopback(args: argparse.Namespace, workloads: tuple[str, ...]) -> int:
    pod_gpu_counts, gpu_counts = validate_bench_args(args)
    t0 = time.monotonic()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    faber_bin = args.faber_bin or shutil.which("faber") or str(pathlib.Path.home() / ".faber" / "bin" / "faber")
    if not pathlib.Path(faber_bin).is_file():
        print(f"ERROR: faber binary not found: {faber_bin}", file=sys.stderr)
        return 1

    proof_root = (
        pathlib.Path(args.proof_root).expanduser().resolve()
        if args.proof_root
        else pathlib.Path(__file__).resolve().parents[3]
    )
    if args.library_home:
        lib_home = pathlib.Path(args.library_home).expanduser().resolve()
    else:
        cand = proof_root.parent
        if not (cand / "gradus").is_dir() and (cand.parent / "gradus").is_dir():
            cand = cand.parent
        lib_home = cand

    if pod_gpu_counts:
        pods = len(pod_gpu_counts)
        gpus_per_pod = 1
    else:
        pods = max(1, int(args.pods))
        gpus_per_pod = gpu_counts[0]
    total_partitions = pods * gpus_per_pod
    topo_label = f"{pods}x{gpus_per_pod}"

    env_info = _probe_local_env(faber_bin)
    local_env_hosts = extract_and_strip_env_hostnames([env_info])
    faber_ver = env_info.get("faber_version") or "faber-local"
    sku_label = f"local-{args.local_device}"
    nodes_meta = [
        {"node": f"pod-{i}", "sku": sku_label, "gpus": gpus_per_pod, "region": "local", "rate_usd_per_hr": 0.0}
        for i in range(pods)
    ]
    pod_envs = [
        {
            **env_info,
            "node": f"pod-{i}",
            "sku": sku_label,
            "gpus": gpus_per_pod,
            "region": "local",
            "rate_usd_per_hr": 0.0,
            "faber_release": faber_ver,
            "faber_tarball_sha256": None,
        }
        for i in range(pods)
    ]

    tier_req = "smoke" if (args.study == "dry-run-smoke" and args.tier == "auto") else args.tier
    min_vram_mib = None
    smi_mems = [g["memory_total_mib"] for g in (env_info.get("nvidia_smi") or []) if g.get("memory_total_mib")]
    if smi_mems:
        min_vram_mib = min(smi_mems)
    resolved_tier = resolve_tier(tier_req, min_vram_mib)

    rf_mib = min(args.roofline_mib, 4) if resolved_tier == "smoke" else args.roofline_mib
    roofline = run_local_loopback_roofline(transfer_mib=rf_mib, probes=args.roofline_probes)

    cases = build_workload_rungs(
        resolved_tier,
        total_partitions,
        study=args.study,
        scaling_mode=args.scaling_mode,
        workloads=workloads,
        reps_override=args.reps,
    )
    transport_stack = "faber_mtls_tcp" if pods > 1 else "faber_local"

    def _exec_local(tag: str, workload_args: list[str]) -> dict[str, Any]:
        return _exec_local_faber_once(
            faber_bin,
            args.local_device,
            pods,
            gpus_per_pod,
            workload_args,
            timeout_s=max(30.0, args.deadline_min * 60.0),
        )

    bench_records, faber_commit = run_benchmark_cases(
        cases,
        _exec_local,
        proof_root=str(proof_root),
        library_home=str(lib_home),
        partitions_fallback=total_partitions,
        backend=args.local_device,
        transport_stack=transport_stack,
        expected_partitions=total_partitions,
    )

    net_regime, topo_class = classify_topology_and_network(
        nodes_meta,
        local_loopback=True,
        network_regime_override=args.network_regime,
        topology_class_override=args.topology_class,
    )
    hw_tier = derive_hardware_tier(nodes_meta, topo_label, local_loopback=True)
    elapsed_s = round(time.monotonic() - t0, 2)

    receipt = {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "date": time.strftime("%Y-%m-%d", time.gmtime()),
        "run_id": run_id,
        "study": args.study,
        "scaling_mode": args.scaling_mode,
        "tier_requested": args.tier,
        "tier_resolved": resolved_tier,
        "network_regime": net_regime,
        "topology_class": topo_class,
        "topology": topo_label,
        "hardware_tier": hw_tier,
        "backend": args.local_device,
        "num_pods": pods,
        "total_partitions": total_partitions,
        "faber": {
            "version": faber_ver,
            "release": faber_ver,
            "commit": faber_commit,
            "tarball_sha256": None,
            "binary_sha256": env_info.get("faber_binary_sha256"),
        },
        "cost": {
            "total_rate_usd_per_hr": 0.0,
            "total_elapsed_s": elapsed_s,
            "estimated_cost_usd": 0.0,
        },
        "nodes": nodes_meta,
        "environments": pod_envs,
        "roofline": roofline,
        "benchmarks": bench_records,
    }

    scrubbed = scrub_receipt(
        receipt,
        hostnames=[socket.gethostname(), platform.node(), *local_env_hosts],
    )
    fname = args.receipt_name or f"{args.study}-{topo_label}-local-{run_id}.json"
    receipt_path = out_dir / fname
    receipt_path.write_text(json.dumps(scrubbed, indent=2) + "\n", encoding="utf-8")
    sums_path = write_sha256sums(out_dir)

    all_ok = is_run_all_ok(bench_records)
    print(
        f"[local-loopback] study={args.study} tier={resolved_tier} topology={topo_label} "
        f"cases={len(bench_records)} all_ok={all_ok} receipt={receipt_path} sums={sums_path}",
        flush=True,
    )
    return 0 if all_ok else 1


def _run_cloud(args: argparse.Namespace, workloads: tuple[str, ...]) -> int:
    if not args.api_base:
        raise SystemExit("ERROR: provide --api-base or set CLUSTER_API_BASE (or pass --local-loopback)")
    if not args.image:
        raise SystemExit("ERROR: provide --image or set CLUSTER_IMAGE (or pass --local-loopback)")
    try:
        pod_gpu_counts, gpu_counts = validate_bench_args(args)
        api_base, api_origin = cs.validate_https_url(args.api_base, label="--api-base")
        faber_url, _ = cs.validate_https_url(args.faber_url, label="--faber-url")
        dns_suffix = cs.validate_dns_suffix(args.dns_suffix)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    tarball_name = faber_url.rsplit("/", 1)[-1]
    faber_sha_url = faber_url + ".sha256"
    faber_release_match = re.search(r"(faber-v[0-9.]+)", tarball_name)
    faber_release = faber_release_match.group(1) if faber_release_match else "faber-edge"

    out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    key = cs.load_key(args.api_key, args.api_key_file)
    t0 = time.monotonic()
    hard_deadline = t0 + args.deadline_min * 60.0

    expected_sha256 = cs.fetch_expected_sha256(faber_sha_url, tarball_name, deadline=hard_deadline)
    print(f"[preflight] pinned release digest for {tarball_name}: {expected_sha256[:16]}...", flush=True)

    existing = cs.list_pods(api_base, api_origin, key, deadline=hard_deadline)
    if existing:
        print(f"ERROR: refusing to start with {len(existing)} existing pod(s)", file=sys.stderr)
        return 2

    target_pods = len(pod_gpu_counts) if pod_gpu_counts else args.pods
    target_alloc = target_pods if pod_gpu_counts else (args.pods + args.spare)
    allow_b = bool(args.prefer_sku and any("B200" in s.upper() or "B300" in s.upper() for s in args.prefer_sku))

    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + secrets.token_hex(3)
    all_created_ids: list[str] = []
    live_pod_rates: dict[str, float] = {}
    uncertain_create_names: set[str] = set()
    created_ids: list[str] = []
    created_meta: list[dict[str, Any]] = []
    ephemeral_tokens: list[str] = [key]
    exit_code = 1

    try:
        excluded = set(args.exclude_dc or [])
        same_dc_mode = args.same_dc or (
            args.study in ("study1-topology", "study2-scaling")
            and not args.heterogeneous_only
            and not args.allow_heterogeneous
            and not pod_gpu_counts
        )

        # 1. Provision pods (asymmetric, homogeneous cost-effective-first, or heterogeneous)
        if pod_gpu_counts:
            used_sku_dc: set[tuple[str, str]] = set()
            for req_g in sorted(pod_gpu_counts, reverse=True):
                cs.remaining_time(hard_deadline)
                raw = cs.discover_live_candidates(
                    api_base, api_origin, key, 1, [req_g], args.max_cost_hr, args.prefer_sku, allow_b, deadline=hard_deadline
                )
                ranked = rank_cost_effective_candidates(
                    raw, prefer_skus=args.prefer_sku, min_vram_gb=args.min_vram_gb, exclude_dcs=excluded, same_dc=True
                )
                allocated = False
                for sku_id, gpu_count, dcs, unit_price in ranked:
                    dc = dcs[0]
                    slot_cost = unit_price * gpu_count
                    if (dc, sku_id) in used_sku_dc or sum(live_pod_rates.values()) + slot_cost > args.max_cost_hr + 1e-6:
                        continue
                    body = {
                        "name": f"faber-p02-asym-{run_id}-n{len(all_created_ids)}-g{gpu_count}",
                        "cloud": "SECURE",
                        "image": args.image,
                        "disk": 30,
                        "globalNetworking": True,
                        "dataCenterIds": [dc],
                        "gpu": {"id": sku_id, "count": gpu_count},
                    }
                    try:
                        pod, actual_cost = cs.create_pod_checked(
                            api_base, api_origin, key, body, slot_cost, args.max_cost_hr, run_id,
                            all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline,
                        )
                        pid = cs.validate_pod_id(pod["id"])
                        created_ids.append(pid)
                        used_sku_dc.add((dc, sku_id))
                        created_meta.append({"id": pid, "sku": sku_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                        allocated = True
                        break
                    except (TimeoutError, cs.FatalProvisioningError):
                        raise
                    except Exception:
                        used_sku_dc.add((dc, sku_id))
                if not allocated:
                    raise RuntimeError(f"unable to allocate {req_g}-GPU pod under ${args.max_cost_hr:.2f}/hr")
        else:
            if not args.heterogeneous_only:
                raw = cs.discover_live_candidates(
                    api_base, api_origin, key, target_alloc, gpu_counts, args.max_cost_hr, args.prefer_sku, allow_b, deadline=hard_deadline
                )
                ranked = rank_cost_effective_candidates(
                    raw, prefer_skus=args.prefer_sku, min_vram_gb=args.min_vram_gb, exclude_dcs=excluded, same_dc=same_dc_mode
                )
                for sku_id, gpu_count, gn_dcs, unit_price in ranked:
                    cs.remaining_time(hard_deadline)
                    unit_pod_cost = unit_price * gpu_count
                    attempt_ids: list[str] = []
                    attempt_meta: list[dict[str, Any]] = []
                    ok = True
                    for _rank in range(target_alloc):
                        cs.remaining_time(hard_deadline)
                        body = {
                            "name": f"faber-p02-hom-{run_id}-n{len(all_created_ids)}",
                            "cloud": "SECURE",
                            "image": args.image,
                            "disk": 30,
                            "globalNetworking": True,
                            "dataCenterIds": gn_dcs,
                            "gpu": {"id": sku_id, "count": gpu_count},
                        }
                        try:
                            pod, actual_cost = cs.create_pod_checked(
                                api_base, api_origin, key, body, unit_pod_cost, args.max_cost_hr, run_id,
                                all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline,
                            )
                            pid = cs.validate_pod_id(pod["id"])
                            attempt_ids.append(pid)
                            attempt_meta.append({"id": pid, "sku": sku_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                            created_ids.append(pid)
                        except (TimeoutError, cs.FatalProvisioningError):
                            raise
                        except Exception:
                            ok = False
                            break
                    if ok and len(attempt_ids) == target_alloc:
                        created_meta = attempt_meta
                        break
                    if attempt_ids:
                        cleaned, rem = cs.teardown_all(api_base, api_origin, key, attempt_ids, live_pod_rates=live_pod_rates)
                        if not cleaned:
                            raise cs.FatalProvisioningError(f"failed to clean failed attempt pods: {rem}")
                        created_ids = [p for p in created_ids if p not in attempt_ids]

            if len(created_ids) < target_alloc and (args.allow_heterogeneous or args.heterogeneous_only):
                target_g = gpu_counts[-1]
                raw = cs.discover_live_candidates(
                    api_base, api_origin, key, 1, [target_g], args.max_cost_hr, args.prefer_sku, allow_b, deadline=hard_deadline
                )
                ranked = rank_cost_effective_candidates(
                    raw, prefer_skus=args.prefer_sku, min_vram_gb=args.min_vram_gb, exclude_dcs=excluded, same_dc=True
                )
                exhausted: set[tuple[str, str]] = set()
                for _pass in range(1, 4):
                    if len(created_ids) >= target_alloc:
                        break
                    for sku_id, gpu_count, dcs, unit_price in ranked:
                        if len(created_ids) >= target_alloc:
                            break
                        dc = dcs[0]
                        slot_cost = unit_price * gpu_count
                        if (dc, sku_id) in exhausted or sum(live_pod_rates.values()) + slot_cost > args.max_cost_hr + 1e-6:
                            continue
                        body = {
                            "name": f"faber-p02-het-{run_id}-n{len(all_created_ids)}",
                            "cloud": "SECURE",
                            "image": args.image,
                            "disk": 30,
                            "globalNetworking": True,
                            "dataCenterIds": [dc],
                            "gpu": {"id": sku_id, "count": gpu_count},
                        }
                        try:
                            pod, actual_cost = cs.create_pod_checked(
                                api_base, api_origin, key, body, slot_cost, args.max_cost_hr, run_id,
                                all_created_ids, live_pod_rates, uncertain_create_names, hard_deadline,
                            )
                            pid = cs.validate_pod_id(pod["id"])
                            created_ids.append(pid)
                            created_meta.append({"id": pid, "sku": sku_id, "gpus": gpu_count, "dc": pod.get("dataCenterId"), "cost": actual_cost})
                            if args.one_per_sku_dc:
                                exhausted.add((dc, sku_id))
                        except (TimeoutError, cs.FatalProvisioningError):
                            raise
                        except Exception:
                            exhausted.add((dc, sku_id))

        if len(created_ids) < target_pods:
            raise RuntimeError(f"unable to allocate {target_pods} pods under ${args.max_cost_hr:.2f}/hr (got {len(created_ids)})")

        # 2. Boot pods in parallel & reconfirm provider rates
        boot_deadline = min(hard_deadline, time.monotonic() + 180.0)

        def _boot_one(idx_pid: tuple[int, str]) -> tuple[int, dict[str, Any] | None]:
            idx, pid = idx_pid
            try:
                info = cs.wait_running(api_base, api_origin, key, pid, boot_deadline)
                cs.wait_exec_ready(api_base, api_origin, key, pid, boot_deadline)
                return idx, info
            except Exception:
                cs.teardown_all(api_base, api_origin, key, [pid], live_pod_rates=live_pod_rates, cleanup_budget_s=30.0)
                return idx, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            boot_results = list(pool.map(_boot_one, enumerate(created_ids)))

        ok_idxs = [i for i, info in boot_results if info is not None]
        if len(ok_idxs) < target_pods:
            raise RuntimeError(f"only {len(ok_idxs)}/{target_pods} pods booted in time")
        created_ids = [created_ids[i] for i in ok_idxs]
        pods_info = [info for _, info in boot_results if info is not None]
        created_meta = [created_meta[i] for i in ok_idxs]

        for pid, info, meta in zip(created_ids, pods_info, created_meta):
            if info.get("cost") is not None:
                confirmed = cs.parse_confirmed_rate(info.get("cost"), label="running pod cost")
                live_pod_rates[pid] = confirmed
                meta["cost"] = confirmed
        if sum(live_pod_rates.values()) > args.max_cost_hr + 1e-6:
            raise cs.FatalProvisioningError("confirmed running pod rates exceed --max-cost-hr")

        # 3. Validate overlay IPs & full-mesh clique selection (when > 1 pod)
        def _dns_lookup(idx: int, pid: str) -> str:
            if not dns_suffix or len(created_ids) <= 1:
                return ""
            probe_peer = created_ids[(idx + 1) % len(created_ids)]
            fqdn = f"{cs.validate_pod_id(pid)}.{dns_suffix}"
            dns_res = cs.exec_short(
                api_base, api_origin, key, probe_peer,
                ["python3", "-c", "import socket,sys; print(socket.gethostbyname(sys.argv[1]))", fqdn],
                timeout_s=15, deadline=hard_deadline, retry=True,
            )
            lines = (dns_res.get("stdout") or "").strip().splitlines()
            return lines[0].strip() if lines else ""

        created_ids, pods_info, created_meta, pod_ips, dropped_ip_ids = resolve_cloud_overlay_ips(
            created_ids,
            pods_info,
            created_meta,
            target_pods=target_pods,
            dns_resolver=_dns_lookup if dns_suffix else None,
        )
        if dropped_ip_ids:
            cleaned, rem = cs.teardown_all(api_base, api_origin, key, dropped_ip_ids, live_pod_rates=live_pod_rates)
            if not cleaned:
                raise cs.FatalProvisioningError(f"failed to delete pods lacking overlay IP: {rem}")

        if len(created_ids) > 1:
            mesh_script = f"#!/bin/sh\nexec python3 -c {shlex.quote(RTT_SERVER_PY)} 29599 25\n"
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
                list(pool.map(lambda pid: cs.start_bg(api_base, api_origin, key, pid, "mesh_srv", mesh_script, deadline=hard_deadline), created_ids))
            cs.bounded_sleep(1.0, hard_deadline)
            targets_json = json.dumps(pod_ips)

            def _mesh_from(idx_pid: tuple[int, str]) -> tuple[int, dict[str, Any]]:
                idx, pid = idx_pid
                res = cs.exec_short(
                    api_base, api_origin, key, pid,
                    ["python3", "-c", RTT_CLIENT_PY, targets_json, str(idx), "29599", "2"],
                    timeout_s=20, deadline=hard_deadline, retry=True,
                )
                try:
                    return idx, json.loads((res.get("stdout") or "{}").strip())
                except Exception:
                    return idx, {}

            mesh_map: dict[int, dict[str, Any]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
                for i, mrow in pool.map(_mesh_from, enumerate(created_ids)):
                    mesh_map[i] = mrow

            def _pair_ok(i: int, j: int) -> bool:
                if i == j:
                    return True
                return (
                    (mesh_map.get(i, {}).get(str(j), {}).get("samples_ok", 0) > 0)
                    and (mesh_map.get(j, {}).get(str(i), {}).get("samples_ok", 0) > 0)
                )

            costs = {i: float(created_meta[i]["cost"]) for i in range(len(created_ids))}
            active = cs.select_full_mesh_clique(list(range(len(created_ids))), _pair_ok, costs, target_pods, deadline=hard_deadline)
            if len(active) < target_pods:
                raise RuntimeError(f"full-mesh clique only has {len(active)}/{target_pods} pods")

            active = rank_cloud_pods_by_median_rtt(active, mesh_map)
            dropped = [created_ids[i] for i in range(len(created_ids)) if i not in active]
            if dropped:
                cleaned, rem = cs.teardown_all(api_base, api_origin, key, dropped, live_pod_rates=live_pod_rates)
                if not cleaned:
                    raise cs.FatalProvisioningError(f"failed to delete pruned pods: {rem}")

            created_ids = [created_ids[i] for i in active]
            pods_info = [pods_info[i] for i in active]
            pod_ips = [pod_ips[i] for i in active]
            created_meta = [created_meta[i] for i in active]

        topo_label = cs.derive_topology_label(created_meta)
        total_partitions = sum(int(m["gpus"]) for m in created_meta)

        # 4. Install verified faber binary & clone proof/gradus on pod-0
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", args.proof_ref) or ".." in args.proof_ref or args.proof_ref.startswith("-"):
            raise ValueError(f"invalid --proof-ref: {args.proof_ref!r}")
        q_url, q_tar, q_sha = shlex.quote(faber_url), shlex.quote(tarball_name), shlex.quote(expected_sha256)
        q_proof_ref = shlex.quote(args.proof_ref)
        install_common = (
            "#!/bin/sh\nset -eu\n"
            "mkdir -p /tmp/faber-bin /tmp/work\n"
            "cd /tmp/faber-bin\n"
            f"curl --proto '=https' --proto-redir '=https' -fsSL {q_url} -o {q_tar}\n"
            f"printf '%s  %s\\n' {q_sha} {q_tar} | sha256sum -c -\n"
            f"tar -xzf {q_tar}\n"
            'FABER_BIN=$(find /tmp/faber-bin -maxdepth 3 -type f -name faber | head -n 1)\n'
            'ln -sf "$FABER_BIN" /usr/local/bin/faber\n'
            "faber --version\n"
        )
        install_pod0 = install_common + (
            "cd /tmp/work\n"
            f"git clone --depth 1 --branch {q_proof_ref} https://github.com/faberlang/proof.git\n"
            "git clone --depth 1 https://github.com/faberlang/gradus.git\n"
        )

        def _setup(idx_pid: tuple[int, str]) -> None:
            idx, pid = idx_pid
            cs.start_bg(api_base, api_origin, key, pid, "setup", install_pod0 if idx == 0 else install_common, deadline=hard_deadline)
            rc, _, err = cs.poll_bg(api_base, api_origin, key, pid, "setup", hard_deadline)
            if rc != 0:
                raise RuntimeError(f"setup failed on pod-{idx}: {err[:400]}")

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(pool.map(_setup, enumerate(created_ids)))

        # 5. Capture full per-pod environment + network roofline calibration
        pod_envs = _cloud_collect_envs(
            api_base, api_origin, key, created_ids, created_meta, faber_release, expected_sha256, hard_deadline
        )
        remote_hostnames = extract_and_strip_env_hostnames(pod_envs)
        tier_req = "smoke" if (args.study == "dry-run-smoke" and args.tier == "auto") else args.tier
        min_vram_mib = verify_discovered_vram_floor(
            pod_envs,
            expected_gpus_per_pod=[int(m["gpus"]) for m in created_meta],
            min_vram_gb=args.min_vram_gb,
            tier_requested=tier_req,
            allow_low_vram=bool(args.allow_low_vram),
        )
        resolved_tier = resolve_tier(tier_req, min_vram_mib)

        rf_mib = min(args.roofline_mib, 4) if resolved_tier == "smoke" else args.roofline_mib
        roofline = _cloud_measure_roofline(
            api_base, api_origin, key, created_ids, pod_ips, created_meta,
            rtt_probes=args.roofline_probes, transfer_mib=rf_mib, deadline=hard_deadline,
        )

        # 6. Distribute ephemeral 256-bit bootstrap token (mode 0600)
        token = secrets.token_hex(32)
        ephemeral_tokens.append(token)
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, len(created_ids))) as pool:
            list(
                pool.map(
                    lambda pid: cs.write_secret_file(api_base, api_origin, key, pid, "/tmp/cluster.token", token + "\n", deadline=hard_deadline),
                    created_ids,
                )
            )
        del token

        # 7. Run Faber benchmark rungs
        cases = build_workload_rungs(
            resolved_tier,
            total_partitions,
            study=args.study,
            scaling_mode=args.scaling_mode,
            workloads=workloads,
            reps_override=args.reps,
        )
        num_nodes = len(created_ids)
        pod0_id = created_ids[0]
        pod0_ip = pod_ips[0]
        port_counter = [29510]

        def _exec_cloud(tag: str, workload_args: list[str]) -> dict[str, Any]:
            cs.remaining_time(hard_deadline)
            port = port_counter[0]
            port_counter[0] += 1
            stats_path = f"/tmp/stats_{tag}.json"
            quoted_args = " ".join(shlex.quote(a) for a in workload_args)
            w_t0 = time.monotonic()
            if num_nodes == 1:
                cmd = f"faber run --device cuda --partitions {total_partitions} --stats-file {shlex.quote(stats_path)} {quoted_args}"
                coord_script = f"#!/bin/sh\nset -eu\nexec {cmd}\n"
                cs.start_bg(api_base, api_origin, key, pod0_id, f"c_{tag}", coord_script, deadline=hard_deadline)
                c_rc, c_out, c_err = cs.poll_bg(api_base, api_origin, key, pod0_id, f"c_{tag}", hard_deadline)
                w_results: list[tuple[int, str, str]] = []
            else:
                cmd = (
                    f"faber run --device cuda --cluster env --token-file /tmp/cluster.token "
                    f"--join-timeout-ms 120000 --stats-file {shlex.quote(stats_path)} {quoted_args}"
                )
                coord_script = (
                    "#!/bin/sh\nset -eu\n"
                    f"export MASTER_ADDR={shlex.quote(pod0_ip)}\n"
                    f"export MASTER_PORT={port}\n"
                    "export NODE_RANK=0\n"
                    f"export NUM_NODES={num_nodes}\n"
                    f"exec {cmd}\n"
                )
                worker_script = (
                    "#!/bin/sh\nset -eu\n"
                    f"exec faber worker --join {shlex.quote(f'{pod0_ip}:{port}')} --device cuda --bind 0.0.0.0:0 "
                    "--token-file /tmp/cluster.token --join-timeout-ms 120000\n"
                )
                cs.start_bg(api_base, api_origin, key, pod0_id, f"c_{tag}", coord_script, deadline=hard_deadline)
                cs.bounded_sleep(1.5, hard_deadline)
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes - 1)) as pool:
                    list(pool.map(lambda pid: cs.start_bg(api_base, api_origin, key, pid, f"w_{tag}", worker_script, deadline=hard_deadline), created_ids[1:]))
                c_rc, c_out, c_err = cs.poll_bg(api_base, api_origin, key, pod0_id, f"c_{tag}", hard_deadline)
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(12, num_nodes - 1)) as pool:
                    w_results = list(pool.map(lambda pid: cs.poll_bg(api_base, api_origin, key, pid, f"w_{tag}", hard_deadline), created_ids[1:]))
            elapsed_s = time.monotonic() - w_t0
            w_rcs = [r[0] for r in w_results]
            w_errs = [r[2] for r in w_results]
            stats_raw = cs.exec_short(
                api_base, api_origin, key, pod0_id,
                ["sh", "-c", f"cat {shlex.quote(stats_path)} 2>/dev/null || true"],
                timeout_s=15, deadline=hard_deadline, retry=True,
            ).get("stdout") or ""
            stats_json = None
            if stats_raw.strip():
                try:
                    stats_json = json.loads(stats_raw)
                except json.JSONDecodeError:
                    stats_json = None
            status = classify_run_status(c_rc, w_rcs, c_out, c_err + "\n" + "\n".join(w_errs))
            return {
                "coord_rc": c_rc,
                "worker_rcs": w_rcs,
                "status": status,
                "eof_noise": count_eof_noise([c_err, *w_errs]),
                "elapsed_s": round(elapsed_s, 3),
                "stdout": c_out,
                "coord_stderr": c_err,
                "stats": stats_json,
            }

        transport_stack = "faber_mtls_tcp" if num_nodes > 1 else "faber_local"
        bench_records: list[dict[str, Any]] = []
        faber_commit: str | None = None
        if args.study != "study4-baselines":
            bench_records, faber_commit = run_benchmark_cases(
                cases,
                _exec_cloud,
                proof_root="/tmp/work/proof",
                library_home="/tmp/work",
                partitions_fallback=total_partitions,
                backend="cuda",
                transport_stack=transport_stack,
                expected_partitions=total_partitions,
            )

        if args.study == "study4-baselines" or args.run_baselines:
            base_records = _cloud_run_pytorch_baselines(
                api_base, api_origin, key, created_ids, pod_ips, created_meta, pod_envs, cases, deadline=hard_deadline, proof_ref=args.proof_ref
            )
            bench_records.extend(base_records)

        # 8. Build, scrub, and persist receipt + SHA256SUMS.txt
        nodes_public = [
            {
                "node": f"pod-{i}",
                "sku": m["sku"],
                "gpus": int(m["gpus"]),
                "region": str(m.get("dc") or "unknown"),
                "rate_usd_per_hr": float(m["cost"]),
            }
            for i, m in enumerate(created_meta)
        ]
        net_regime, topo_class = classify_topology_and_network(
            nodes_public,
            local_loopback=False,
            network_regime_override=args.network_regime,
            topology_class_override=args.topology_class,
        )
        hw_tier = derive_hardware_tier(nodes_public, topo_label, local_loopback=False)
        total_rate = round(sum(float(m["cost"]) for m in created_meta), 4)
        total_elapsed = round(time.monotonic() - t0, 2)

        receipt = {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "date": time.strftime("%Y-%m-%d", time.gmtime()),
            "run_id": run_id,
            "study": args.study,
            "scaling_mode": args.scaling_mode,
            "tier_requested": args.tier,
            "tier_resolved": resolved_tier,
            "network_regime": net_regime,
            "topology_class": topo_class,
            "topology": topo_label,
            "hardware_tier": hw_tier,
            "backend": "cuda",
            "num_pods": num_nodes,
            "total_partitions": total_partitions,
            "faber": {
                "version": pod_envs[0].get("faber_version") if pod_envs else faber_release,
                "release": faber_release,
                "commit": faber_commit,
                "tarball_sha256": expected_sha256,
                "binary_sha256": pod_envs[0].get("faber_binary_sha256") if pod_envs else None,
            },
            "cost": {
                "total_rate_usd_per_hr": total_rate,
                "total_elapsed_s": total_elapsed,
                "estimated_cost_usd": round(total_rate * (total_elapsed / 3600.0), 4),
            },
            "nodes": nodes_public,
            "environments": pod_envs,
            "roofline": roofline,
            "benchmarks": bench_records,
        }

        scrubbed = scrub_receipt(
            receipt,
            pod_ids=all_created_ids,
            ip_addresses=pod_ips,
            tokens=ephemeral_tokens,
            hostnames=[socket.gethostname(), platform.node(), *remote_hostnames],
        )
        fname = args.receipt_name or f"{args.study}-{topo_label}-{run_id}.json"
        receipt_path = out_dir / fname
        receipt_path.write_text(json.dumps(scrubbed, indent=2) + "\n", encoding="utf-8")
        sums_path = write_sha256sums(out_dir)

        all_ok = is_run_all_ok(bench_records)
        print(
            f"[cloud] study={args.study} tier={resolved_tier} topology={topo_label} "
            f"cases={len(bench_records)} all_ok={all_ok} receipt={receipt_path} sums={sums_path}",
            flush=True,
        )
        exit_code = 0 if all_ok else 1

    except Exception as exc:
        print(f"[error] run aborted: {exc}", file=sys.stderr, flush=True)
        exit_code = 1
    finally:
        teardown_ok, rem_ids = cs.teardown_all(
            api_base, api_origin, key, all_created_ids,
            live_pod_rates=live_pod_rates, run_id=run_id, uncertain_create_names=uncertain_create_names,
        )
        if not teardown_ok:
            print(f"[summary] FAIL: unconfirmed teardown; remaining/unconfirmed: {rem_ids}", file=sys.stderr, flush=True)
            exit_code = 3

    return exit_code


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    workloads = tuple(w.strip() for w in args.workloads.split(",") if w.strip())
    invalid = [w for w in workloads if w not in VALID_WORKLOADS]
    if invalid or not workloads:
        raise SystemExit(f"ERROR: invalid --workloads {args.workloads!r}; valid: {', '.join(VALID_WORKLOADS)}")
    try:
        validate_bench_args(args)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    if args.local_loopback:
        return _run_local_loopback(args, workloads)
    return _run_cloud(args, workloads)


if __name__ == "__main__":
    raise SystemExit(main())
