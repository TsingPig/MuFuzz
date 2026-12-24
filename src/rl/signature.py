"""Stable episode signatures for reward and finding dedup."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional

from .actions import EpisodeAction


def episode_signature(result: Any, action: EpisodeAction) -> Dict[str, Any]:
    """Build a compact signature from seed, oracle failures, replay error, and action."""
    failed_oracles = [
        getattr(report, "name", "unknown")
        for report in (getattr(result, "oracle_reports", []) or [])
        if getattr(report, "failed", False)
    ]
    trace = getattr(result, "trace", None)
    abnormal_fields = _trace_abnormal_fields(trace)
    error = getattr(result, "error", None)
    payload = {
        "seed_id": getattr(result, "seed_id", "") or action.seed_id,
        "layer": getattr(result, "layer", "") or action.seed_layer,
        "failed_oracles": sorted(failed_oracles),
        "replay_error_type": _error_type(error),
        "trajectory_kind": action.trajectory_kind,
        "mutator_id": action.mutator_id,
        "intensity": action.intensity,
        "abnormal_fields": abnormal_fields,
    }
    text = repr(tuple(sorted(payload.items())))
    payload["hash"] = hashlib.blake2s(text.encode("utf-8"), digest_size=8).hexdigest()
    return payload


def _error_type(error: Optional[str]) -> Optional[str]:
    if not error:
        return None
    head = str(error).split(":", 1)[0].strip()
    return head or None


def _trace_abnormal_fields(trace: Any) -> List[str]:
    if trace is None:
        return []
    out: List[str] = []
    if not bool(getattr(trace, "finite", True)):
        out.append("nonfinite")
    if float(getattr(trace, "qvel_norm_max", 0.0) or 0.0) > 1e3:
        out.append("qvel_norm_max")
    if float(getattr(trace, "qacc_norm_max", 0.0) or 0.0) > 1e5:
        out.append("qacc_norm_max")
    if int(getattr(trace, "contact_count_max", 0) or 0) > 200:
        out.append("contact_count_proxy")
    if getattr(trace, "sensor_norm_max", None) is not None:
        try:
            if float(trace.sensor_norm_max) > 1e6:
                out.append("sensor_norm_max")
        except Exception:
            pass
    return sorted(set(out))

