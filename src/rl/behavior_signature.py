"""Three-tier episode signatures for policy-quality diagnosis.

Layered semantics (all separate from the legacy
``src.rl.signature.episode_signature`` which remains the *action*-level
hash used by reward dedup and finding triage).

Three tiers
-----------
``action_signature_v1``
    Mirrors the legacy episode signature — seed/oracle/mutator/intensity
    fingerprint. Useful for debugging but inflates "uniqueness" because
    every random mutator/intensity combination appears unique.

``behavior_signature_v1``
    Behaviour-layer fingerprint that buckets continuous trace features and
    drops the action-level mutator id. Two episodes with different
    mutators but identical seed/oracle/trace profile collapse to the same
    behaviour signature.

``buglike_signature_v1``
    Only emitted when at least one oracle reports ``fail`` / ``error``
    *or* the rollout itself failed (``result.ok=False``). All other cases
    return ``None`` (callers should treat as "no buglike signal"). This
    is the metric closest to a candidate-finding family.

These signatures are *not* a confirmed-bug oracle. They feed the
policy-quality diagnosis harness and remain
``candidate finding / oracle signal only``.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from .actions import EpisodeAction


SCHEMA_ACTION = "action_signature_v1"
SCHEMA_BEHAVIOR = "behavior_signature_v1"
SCHEMA_BUGLIKE = "buglike_signature_v1"


# Selector-side errors emitted by ``src/runner/episode.py::_run_mutated_xml``
# when the chosen mutator/intensity is structurally invalid for the seed.
# These represent *selector mistakes*, not bug-like behaviour. Duplicated
# here (rather than imported from ``src.rl.selectors``) so that pure-
# signature consumers (tests, baselines) do not pull in the full selector
# module and its heavy dependencies.
INVALID_MUTATION_ERROR_PREFIXES: Tuple[str, ...] = (
    "mutation_not_applicable",
    "mutation_bad_intensity",
    "mutation_unknown",
)


def is_invalid_mutation_error(error: Optional[str]) -> bool:
    """True iff ``error`` looks like a selector-side invalid-mutation marker.

    Use this to gate out invalid-mutation rollouts from buglike / finding /
    reward signals: they reflect selector quality, not seed pathology, and
    counting them as findings inflates apparent bug-rate and biases the
    policy toward emitting *more* invalid actions.
    """
    if not error:
        return False
    text = str(error)
    return any(text.startswith(prefix) for prefix in INVALID_MUTATION_ERROR_PREFIXES)


def is_reportable_buglike_result(result: Any) -> bool:
    """True when the rollout is a candidate finding (not an invalid-mutation
    selector error). Used by logging / training loops as the canonical
    gate before dumping a Finding JSON or rewarding novelty."""
    if is_invalid_mutation_error(getattr(result, "error", None)):
        return False
    reports = getattr(result, "oracle_reports", []) or []
    for r in reports:
        # Inline status read (avoids forward-ref to _report_status defined below).
        status = getattr(r, "status", None)
        if status is None:
            status = "fail" if bool(getattr(r, "failed", False)) else "pass"
        if status in ("fail", "error"):
            return True
    return not bool(getattr(result, "ok", True))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _report_status(report: Any) -> str:
    if report is None:
        return "skipped"
    s = getattr(report, "status", None)
    if s is None:
        return "fail" if bool(getattr(report, "failed", False)) else "pass"
    return str(s)


# Oracles for which we want a subtype suffix on the family/signature key so
# that one broad symptom (e.g. instability) does not collapse into a single
# giant family. Subtype is read from ``report.evidence['subtype']``.
_SUBTYPED_ORACLES = (
    "instability",
    "mass_inertia",
    "collision_geometry",
    "actuator_semantics",
    "reportable_stability",
)


def _name_with_subtype(report: Any) -> str:
    name = str(getattr(report, "name", "") or "")
    if name not in _SUBTYPED_ORACLES:
        return name
    evidence = getattr(report, "evidence", None) or {}
    subtype = ""
    if isinstance(evidence, dict):
        subtype = str(evidence.get("subtype") or "")
    if not subtype or subtype == "none":
        return name
    return f"{name}:{subtype}"


def _bucket_log(value: Optional[float], thresholds: Tuple[float, ...]) -> str:
    """Bucket ``value`` against an ascending threshold tuple."""
    if value is None:
        return "none"
    try:
        v = float(value)
    except Exception:
        return "none"
    if v != v:  # NaN
        return "nan"
    if v == float("inf") or v == float("-inf"):
        return "inf"
    for i, t in enumerate(thresholds):
        if v < t:
            return f"b{i}"
    return f"b{len(thresholds)}"


def _mutator_family(action: EpisodeAction) -> str:
    mid = getattr(action, "mutator_id", None) or ""
    if not mid:
        return "none"
    head = str(mid).split("/", 1)[0]
    return head or "none"


def _seed_source_bucket(action: EpisodeAction) -> str:
    src = ""
    extra = getattr(action, "extra", None) or {}
    if isinstance(extra, dict):
        src = str(extra.get("seed_source") or "")
    return src or "unknown"


def _hash_payload(payload: Dict[str, Any]) -> str:
    text = repr(tuple(sorted(payload.items())))
    return hashlib.blake2s(text.encode("utf-8"), digest_size=8).hexdigest()


def _trace_buckets(trace: Any) -> Dict[str, Any]:
    if trace is None:
        return {
            "qvel_bucket": "none",
            "qacc_bucket": "none",
            "contact_bucket": "none",
            "finite": True,
            "sensor_bucket": "none",
        }
    return {
        "qvel_bucket": _bucket_log(
            getattr(trace, "qvel_norm_max", None),
            (0.1, 1.0, 10.0, 100.0, 1000.0),
        ),
        "qacc_bucket": _bucket_log(
            getattr(trace, "qacc_norm_max", None),
            (1.0, 100.0, 10_000.0, 1e6, 1e8),
        ),
        "contact_bucket": _bucket_log(
            getattr(trace, "contact_count_max", None),
            (1, 5, 25, 100, 500),
        ),
        "finite": bool(getattr(trace, "finite", True)),
        "sensor_bucket": _bucket_log(
            getattr(trace, "sensor_norm_max", None),
            (1.0, 100.0, 10_000.0, 1e6, 1e8),
        ),
    }


def _error_type(error: Optional[str]) -> Optional[str]:
    if not error:
        return None
    head = str(error).split(":", 1)[0].strip()
    return head or None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------
def compute_signatures(result: Any, action: EpisodeAction
                        ) -> Dict[str, Any]:
    """Compute the three-tier signature bundle for one episode.

    Returns a dict with keys:

    - ``action_signature``: ``{"hash": str, "components": {...}, "schema": str}``
    - ``behavior_signature``: ``{"hash": str, "components": {...}, "schema": str}``
    - ``buglike_signature``: ``{"hash": str|None, "components": {...}, "schema": str, "is_buglike": bool}``
    - ``selected``: convenience facets used by the diagnosis aggregator
      (layer, trajectory_kind, oracle_filter, mutator_id, mutator_family,
      seed_source, intensity, horizon, amplitude).
    """
    reports = list(getattr(result, "oracle_reports", []) or [])
    statuses = {r.name: _report_status(r) for r in reports}
    # Subtype-augmented names; only differs from r.name for oracles in
    # ``_SUBTYPED_ORACLES``. Used for failed/errored tuples so e.g.
    # ``instability:qvel_explosion`` and ``instability:contact_force_spike``
    # become distinct families.
    aug_names = {r.name: _name_with_subtype(r) for r in reports}
    failed = sorted(aug_names[n] for n, s in statuses.items() if s == "fail")
    errored = sorted(aug_names[n] for n, s in statuses.items() if s == "error")
    unsupported = sorted(n for n, s in statuses.items() if s == "unsupported")
    skipped = sorted(n for n, s in statuses.items() if s == "skipped")
    severity_total = float(sum(max(float(getattr(r, "severity", 0.0) or 0.0), 0.0)
                                for r in reports))
    severity_bucket = _bucket_log(severity_total, (0.1, 1.0, 5.0, 20.0, 100.0))

    trace_buckets = _trace_buckets(getattr(result, "trace", None))
    meta = getattr(result, "meta", {}) or {}
    reset_meta = meta.get("reset_repro") or {}
    reset_delta = reset_meta.get("reset_repro_delta", meta.get("reset_repro_delta", 0.0))
    reset_bucket = _bucket_log(reset_delta, (1e-6, 1e-4, 1e-3, 1e-2, 1.0))
    backend_residual = None
    for r in reports:
        if getattr(r, "name", "") == "backend_diff":
            d = getattr(r, "details", None)
            if isinstance(d, dict):
                backend_residual = d.get("residual_norm")
            break
    backend_bucket = _bucket_log(backend_residual, (1e-6, 1e-4, 1e-3, 1e-2, 1.0))
    error_type = _error_type(getattr(result, "error", None))

    seed_layer = str(getattr(result, "layer", "") or action.seed_layer or "")
    trajectory_kind = str(getattr(action, "trajectory_kind", "") or "")
    mutator_id = str(getattr(action, "mutator_id", "") or "")
    mutator_family = _mutator_family(action)
    oracle_filter = list(getattr(action, "oracle_filter", []) or [])
    intensity = getattr(action, "intensity", None)
    horizon = int(getattr(action, "horizon", 0) or 0)
    amplitude = float(getattr(action, "amplitude", 0.0) or 0.0)
    seed_source = _seed_source_bucket(action)

    # ---- 1. action signature (legacy-compatible facet) ----
    action_components = {
        "seed_id": getattr(result, "seed_id", "") or action.seed_id,
        "layer": seed_layer,
        "failed": tuple(failed),
        "errored": tuple(errored),
        "trajectory_kind": trajectory_kind,
        "mutator_id": mutator_id,
        "intensity": intensity,
        "error_type": error_type,
    }
    action_sig = {
        "schema": SCHEMA_ACTION,
        "hash": _hash_payload(action_components),
        "components": action_components,
    }

    # ---- 2. behavior signature ----
    behavior_components = {
        "layer": seed_layer,
        "seed_source": seed_source,
        "trajectory_kind": trajectory_kind,
        "mutator_family": mutator_family,
        "oracle_filter": tuple(sorted(oracle_filter)),
        "status_set": tuple(sorted(statuses.values())),
        "failed": tuple(failed),
        "errored": tuple(errored),
        "trace": tuple(sorted(trace_buckets.items())),
        "reset_bucket": reset_bucket,
        "backend_bucket": backend_bucket,
        "error_type": error_type,
    }
    behavior_sig = {
        "schema": SCHEMA_BEHAVIOR,
        "hash": _hash_payload(behavior_components),
        "components": behavior_components,
    }

    # ---- 3. buglike signature (only when something signal-worthy happened) ----
    # Gate out selector-side invalid-mutation errors: they are *not* findings.
    result_error = getattr(result, "error", None)
    invalid_mutation = is_invalid_mutation_error(result_error)
    is_buglike = bool(
        failed
        or errored
        or ((not bool(getattr(result, "ok", True))) and not invalid_mutation)
    )
    buglike: Dict[str, Any] = {
        "schema": SCHEMA_BUGLIKE,
        "is_buglike": is_buglike,
        "hash": None,
        "components": {},
    }
    if is_buglike:
        buglike_components = {
            "failed": tuple(failed),
            "errored": tuple(errored),
            "severity_bucket": severity_bucket,
            "error_type": error_type,
            "seed_source": seed_source,
            "mutator_family": mutator_family,
            "trajectory_kind": trajectory_kind,
            "trace": tuple(sorted(trace_buckets.items())),
            "reset_bucket": reset_bucket,
            "backend_bucket": backend_bucket,
            "result_ok": bool(getattr(result, "ok", True)),
        }
        buglike["components"] = buglike_components
        buglike["hash"] = _hash_payload(buglike_components)

    selected = {
        "seed_id": getattr(result, "seed_id", "") or action.seed_id,
        "seed_layer": seed_layer,
        "seed_source": seed_source,
        "trajectory_kind": trajectory_kind,
        "mutator_id": mutator_id,
        "mutator_family": mutator_family,
        "oracle_filter": oracle_filter,
        "intensity": intensity,
        "horizon": horizon,
        "amplitude": amplitude,
        "unsupported": unsupported,
        "skipped": skipped,
    }
    return {
        "action_signature": action_sig,
        "behavior_signature": behavior_sig,
        "buglike_signature": buglike,
        "selected": selected,
        "severity_total": severity_total,
        "severity_bucket": severity_bucket,
    }


__all__ = [
    "SCHEMA_ACTION",
    "SCHEMA_BEHAVIOR",
    "SCHEMA_BUGLIKE",
    "INVALID_MUTATION_ERROR_PREFIXES",
    "compute_signatures",
    "is_invalid_mutation_error",
    "is_reportable_buglike_result",
]
