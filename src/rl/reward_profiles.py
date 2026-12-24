"""Reward profile adapter for actor-critic policy-quality diagnosis.

The :class:`~src.rl.reward.RewardCalculator` always produces the *raw*
reward contract. This module wraps that contract and emits a single
``reward_used_for_training`` scalar according to a chosen profile so the
trainer can run reward-ablation experiments without modifying the
underlying calculator.

Profiles
--------
``current``                 → use the raw reward unchanged.
``no_new_signature_bonus``  → drop the ``new_signature_bonus`` and
                              ``oracle_coverage_bonus`` that depend on
                              the legacy action-level signature.
``no_unsupported_penalty``  → drop ``unsupported_oracle_penalty`` only.
``fail_only``               → only keep oracle-fail / oracle-error /
                              severity / replay failure terms.
``severity_only``           → reward = oracle severity total only.
``finding_rate``            → reward = 1.0 when buglike, else 0.0
                              (plus a 0.05 bonus for a successful
                              rollout to keep the gradient signal alive).
``buglike_only``            → severity + fail/error bonuses + replay
                              failure penalty; no diversity terms.
``rule_friendly``           → raw reward minus a heavier unsupported
                              penalty and a stronger fail bonus to push
                              the policy toward rule-style choices.

This is a pilot mechanism. Findings remain
``candidate finding / oracle signal only``.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, Optional

from .contracts import RewardContract


PROFILES = (
    "current",
    "no_new_signature_bonus",
    "no_unsupported_penalty",
    "fail_only",
    "severity_only",
    "finding_rate",
    "buglike_only",
    "rule_friendly",
    "operator_learning",
    "operator_learning_dup_penalty",
    "operator_learning_dup_penalty_v2",
    "beta_main_reward",
)


# Default parameter set for operator_learning_dup_penalty_v2. The trainer
# may override any subset via the ``params`` argument of ``adapt_reward``,
# typically populated from configs/reward_profiles/*.yaml.
_DUP_PENALTY_V2_DEFAULTS: Dict[str, Any] = {
    "oracle_severity_clip": 2.0,
    "generic_buglike_bump": 0.3,
    "new_buglike_family_bonus": 2.0,
    "new_behavior_signature_bonus": 1.0,
    "family_repeat_penalty_scale": 0.25,
    "family_repeat_penalty_cap": 3.0,
    "family_repeat_penalty_mode": "sqrt",   # sqrt | linear
    "recent_combo_penalty_scale": 0.15,
    "recent_combo_penalty_cap": 1.5,
    "unsupported_extra_penalty_scale": 0.10,
    "duplicate_signature_extra_penalty": 0.20,
    # When the buglike episode is driven *only* by the ``instability``
    # oracle (treated as a symptom, not a reportable bug class), scale
    # both ``generic_buglike_bump`` and ``new_buglike_family_bonus`` by
    # this factor. 1.0 = no change (legacy behaviour). YAML configs should
    # set this <1.0 to push the policy away from pure-instability findings.
    "pure_instability_bump_scale": 1.0,
}


def dup_penalty_v2_defaults() -> Dict[str, Any]:
    """Public accessor for the v2 default param dict (deep-copied)."""
    return dict(_DUP_PENALTY_V2_DEFAULTS)


_FAIL_KEYS = (
    "oracle_severity",
    "status_fail_bonus",
    "status_error_bonus",
    "reset_repro_bonus",
    "backend_diff_bonus",
    "trace_instability_bonus",
    "replay_failure_penalty",
)


def _sum(breakdown: Dict[str, float], keys: Iterable[str]) -> float:
    return float(sum(float(breakdown.get(k, 0.0) or 0.0) for k in keys))


def adapt_reward(profile: str, contract: RewardContract, *,
                 is_buglike: bool,
                 extras: Optional[Dict[str, Any]] = None,
                 params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return ``{reward_raw, reward_used_for_training, profile, drops, terms}``.

    The function never mutates the input contract.

    ``extras`` is an optional dict of anti-collapse signals provided by the
    trainer. Recognised keys (all default to 0):

    - ``recent_combo_repeat``: number of times the current
      seed_source+seed_layer+trajectory_kind+mutator_id+intensity+oracle_filter
      combo appeared in the last N episodes (excluding current).
    - ``buglike_family_repeat``: how many earlier buglike episodes already
      shared the same buglike family key (failed/errored set + mutator_family).
    - ``unsupported_now``: number of unsupported/skipped oracles in current
      episode (already counted in raw breakdown but surfaced for
      anti-collapse profiles that want extra weight).
    - ``behavior_signature_repeat``: how many earlier episodes already had
      the same behavior_signature key (0 = first time = "new signature").

    ``params`` carries profile-specific numeric overrides. Only consumed
    by profiles that opt in (currently: operator_learning_dup_penalty_v2).
    Unknown keys are ignored.
    """
    profile = (profile or "current").lower()
    requested_profile = profile
    if profile == "beta_main_reward":
        profile = "operator_learning_dup_penalty_v2"
    breakdown = dict(contract.breakdown or {})
    raw = float(contract.reward)
    drops: Dict[str, float] = {}
    terms: Dict[str, float] = {}
    extras = dict(extras or {})

    if profile == "current":
        used = raw
    elif profile == "no_new_signature_bonus":
        drops = {
            "new_signature_bonus": float(breakdown.get("new_signature_bonus", 0.0)),
            "oracle_coverage_bonus": float(breakdown.get("oracle_coverage_bonus", 0.0)),
            "duplicate_signature_penalty": float(breakdown.get("duplicate_signature_penalty", 0.0)),
        }
        used = raw - sum(drops.values())
    elif profile == "no_unsupported_penalty":
        drops = {"unsupported_oracle_penalty": float(breakdown.get("unsupported_oracle_penalty", 0.0))}
        used = raw - sum(drops.values())
    elif profile == "fail_only":
        used = _sum(breakdown, _FAIL_KEYS)
    elif profile == "severity_only":
        used = float(breakdown.get("oracle_severity", 0.0))
    elif profile == "finding_rate":
        used = 1.0 if is_buglike else 0.0
        # tiny shaping so the value head still sees variance on valid rollouts
        if not is_buglike and float(breakdown.get("replay_failure_penalty", 0.0)) >= 0.0:
            used += 0.05
    elif profile == "buglike_only":
        used = _sum(breakdown, _FAIL_KEYS)
        if is_buglike:
            used += 0.5
    elif profile == "rule_friendly":
        unsupported = float(breakdown.get("unsupported_oracle_penalty", 0.0))
        fail_bonus = float(breakdown.get("status_fail_bonus", 0.0))
        used = raw + 1.5 * fail_bonus + 2.0 * unsupported  # unsupported is already negative
        drops = {"unsupported_extra": -1.0 * unsupported, "fail_extra": -0.5 * fail_bonus}
    elif profile == "operator_learning":
        # Operator-action-space focused profile (added with the 8-head policy).
        # Reward composition:
        #   + oracle severity / fail / error / instability / reset_repro bonuses
        #   + buglike bump (+1.0) when at least one oracle reports fail/error
        #     or the rollout itself failed
        #   + small new_signature_bonus (kept) to incentivise novel behaviour
        #   - 2x unsupported penalty (kept negative; pushes policy away from
        #     backend_diff-only oracle filters)
        # It deliberately drops new_signature_bonus's action-level inflation by
        # halving it, and never rewards pure action novelty.
        unsupported = float(breakdown.get("unsupported_oracle_penalty", 0.0))
        new_sig = float(breakdown.get("new_signature_bonus", 0.0))
        used = (
            float(breakdown.get("oracle_severity", 0.0))
            + float(breakdown.get("status_fail_bonus", 0.0))
            + float(breakdown.get("status_error_bonus", 0.0))
            + float(breakdown.get("trace_instability_bonus", 0.0))
            + float(breakdown.get("reset_repro_bonus", 0.0))
            + float(breakdown.get("backend_diff_bonus", 0.0))
            + 0.5 * new_sig
            + 2.0 * unsupported  # unsupported is already negative
            + float(breakdown.get("replay_failure_penalty", 0.0))
        )
        if is_buglike:
            used += 1.0
        drops = {
            "new_signature_halved": 0.5 * new_sig,
            "unsupported_extra": -1.0 * unsupported,
            "oracle_coverage_dropped": float(
                breakdown.get("oracle_coverage_bonus", 0.0)
            ),
            "duplicate_signature_dropped": float(
                breakdown.get("duplicate_signature_penalty", 0.0)
            ),
        }
    elif profile == "operator_learning_dup_penalty":
        # Anti-collapse variant of operator_learning. Keeps the positive
        # buglike / oracle severity / fail / instability signals but adds
        # explicit penalties so the policy actually feels exploitation
        # collapse during training. All weights are deliberately moderate
        # (capped) so that buglike-finding rate is not crushed.
        unsupported = float(breakdown.get("unsupported_oracle_penalty", 0.0))
        new_sig = float(breakdown.get("new_signature_bonus", 0.0))
        dup_sig = float(breakdown.get("duplicate_signature_penalty", 0.0))
        recent_combo_repeat = float(extras.get("recent_combo_repeat", 0.0) or 0.0)
        family_repeat = float(extras.get("buglike_family_repeat", 0.0) or 0.0)
        unsupported_now = float(extras.get("unsupported_now", 0.0) or 0.0)

        # Anti-collapse penalties (all <= 0).
        # Recent combo repetition penalty: clamp at -0.6 so a
        # frequently picked combo is discouraged but a buglike spike still
        # outweighs it.
        recent_combo_penalty = -min(0.6, 0.10 * recent_combo_repeat)
        # Buglike family repetition penalty: only fires when the current
        # episode is itself buglike. Clamp at -0.8 so the +1.0 buglike
        # bump still leaves a slight positive nudge for new families.
        family_penalty = (-min(0.8, 0.05 * family_repeat)) if is_buglike else 0.0
        # Extra unsupported penalty (on top of the raw breakdown's
        # unsupported_oracle_penalty already kept below).
        extra_unsupported_penalty = -0.10 * unsupported_now
        # Duplicate signature: keep the existing -0.50 (already in raw
        # contract) and add another -0.20 so the policy clearly feels it.
        dup_extra = -0.20 if dup_sig < 0.0 else 0.0

        positive = (
            float(breakdown.get("oracle_severity", 0.0))
            + float(breakdown.get("status_fail_bonus", 0.0))
            + float(breakdown.get("status_error_bonus", 0.0))
            + float(breakdown.get("trace_instability_bonus", 0.0))
            + float(breakdown.get("reset_repro_bonus", 0.0))
            + float(breakdown.get("backend_diff_bonus", 0.0))
            + 0.5 * new_sig
            + float(breakdown.get("replay_failure_penalty", 0.0))
            + 2.0 * unsupported  # already negative
            + dup_sig            # already negative
        )
        buglike_bump = 1.0 if is_buglike else 0.0
        used = (positive + buglike_bump
                + recent_combo_penalty + family_penalty
                + extra_unsupported_penalty + dup_extra)

        terms = {
            "positive_block": float(positive),
            "buglike_bump": float(buglike_bump),
            "recent_combo_penalty": float(recent_combo_penalty),
            "family_penalty": float(family_penalty),
            "extra_unsupported_penalty": float(extra_unsupported_penalty),
            "dup_extra": float(dup_extra),
            "recent_combo_repeat": float(recent_combo_repeat),
            "buglike_family_repeat": float(family_repeat),
            "unsupported_now": float(unsupported_now),
        }
        drops = {
            "oracle_coverage_dropped": float(
                breakdown.get("oracle_coverage_bonus", 0.0)
            ),
        }
    elif profile == "operator_learning_dup_penalty_v2":
        # v2 anti-collapse profile. Same shape as v1 but:
        #   - oracle_severity is clipped (config),
        #   - generic buglike bump is much smaller (default +0.3),
        #   - first-time buglike family gets a large bonus (default +2.0),
        #   - first-time behaviour signature gets a medium bonus (+1.0),
        #   - family repeat penalty uses sqrt scaling and a higher cap (-3.0),
        #   - recent combo penalty is stronger,
        #   - all magic numbers come from `params` (see
        #     configs/reward_profiles/operator_learning_dup_penalty_v2.yaml).
        p: Dict[str, Any] = dict(_DUP_PENALTY_V2_DEFAULTS)
        if params:
            for k, v in (params or {}).items():
                if k in p and v is not None:
                    p[k] = v

        unsupported = float(breakdown.get("unsupported_oracle_penalty", 0.0))
        new_sig = float(breakdown.get("new_signature_bonus", 0.0))
        dup_sig = float(breakdown.get("duplicate_signature_penalty", 0.0))
        recent_combo_repeat = float(extras.get("recent_combo_repeat", 0.0) or 0.0)
        family_repeat = float(extras.get("buglike_family_repeat", 0.0) or 0.0)
        unsupported_now = float(extras.get("unsupported_now", 0.0) or 0.0)
        behavior_repeat = float(extras.get("behavior_signature_repeat", 0.0) or 0.0)

        oracle_severity_raw = float(breakdown.get("oracle_severity", 0.0))
        sev_clip = float(p["oracle_severity_clip"])
        # Symmetric clip: severity is non-negative in practice but be safe.
        clipped_oracle_severity = max(-sev_clip, min(sev_clip, oracle_severity_raw))

        generic_buglike_bump = float(p["generic_buglike_bump"]) if is_buglike else 0.0
        new_buglike_family_bonus = (
            float(p["new_buglike_family_bonus"])
            if is_buglike and family_repeat <= 0.0 else 0.0
        )
        new_behavior_signature_bonus = (
            float(p["new_behavior_signature_bonus"])
            if behavior_repeat <= 0.0 and new_sig > 0.0 else 0.0
        )
        # Note: we still pay attention to the raw "new_signature_bonus"
        # gate so we never reward a behaviour that the calculator itself
        # classified as duplicate.

        # Demote pure-instability findings: instability is treated as a
        # symptom, so when every failed/errored oracle is just
        # ``instability`` (regardless of subtype), shrink both the flat
        # buglike bump and the new-family bonus by ``pure_instability_bump_scale``.
        pure_inst_scale = float(p.get("pure_instability_bump_scale", 1.0) or 0.0)
        # Strong runtime-state stress mutators (large qpos/qvel writes) are
        # symptom-only triggers; treat them the same as pure-instability so
        # they cannot bypass the demotion when they co-trigger non-instability
        # oracles (e.g. mass_inertia:passive_blowup).
        _STRESS_RUNTIME_FAMILIES = {"SET_QPOS_RUNTIME", "SET_QVEL_RUNTIME"}
        _STRESS_HIGH_INTENSITIES = {"large", "huge", "high_500", "near_limit"}
        mutator_family_now = str(extras.get("mutator_family") or "")
        intensity_now = str(extras.get("intensity") or "")
        is_stress_runtime = (
            mutator_family_now in _STRESS_RUNTIME_FAMILIES
            and intensity_now in _STRESS_HIGH_INTENSITIES
        )
        is_pure_instability = bool(
            is_buglike
            and contract.failed_oracles
            and (
                all(str(n) == "instability" for n in contract.failed_oracles)
                or is_stress_runtime
            )
        )
        if is_pure_instability and pure_inst_scale != 1.0:
            generic_buglike_bump *= pure_inst_scale
            new_buglike_family_bonus *= pure_inst_scale

        # Family repeat penalty (only meaningful when episode is buglike).
        if is_buglike and family_repeat > 0.0:
            mode = str(p.get("family_repeat_penalty_mode", "sqrt")).lower()
            scale = float(p["family_repeat_penalty_scale"])
            cap = float(p["family_repeat_penalty_cap"])
            if mode == "linear":
                magnitude = scale * family_repeat
            else:  # sqrt (default)
                magnitude = scale * math.sqrt(family_repeat)
            family_penalty = -min(cap, magnitude)
        else:
            family_penalty = 0.0

        recent_combo_penalty = -min(
            float(p["recent_combo_penalty_cap"]),
            float(p["recent_combo_penalty_scale"]) * recent_combo_repeat,
        )
        extra_unsupported_penalty = (
            -float(p["unsupported_extra_penalty_scale"]) * unsupported_now
        )
        duplicate_signature_extra_penalty = (
            -float(p["duplicate_signature_extra_penalty"]) if dup_sig < 0.0 else 0.0
        )

        positive = (
            clipped_oracle_severity
            + float(breakdown.get("status_fail_bonus", 0.0))
            + float(breakdown.get("status_error_bonus", 0.0))
            + float(breakdown.get("trace_instability_bonus", 0.0))
            + float(breakdown.get("reset_repro_bonus", 0.0))
            + float(breakdown.get("backend_diff_bonus", 0.0))
            + 0.5 * new_sig
            + float(breakdown.get("replay_failure_penalty", 0.0))
            + 2.0 * unsupported     # already negative
            + dup_sig               # already negative
        )

        used = (positive
                + generic_buglike_bump
                + new_buglike_family_bonus
                + new_behavior_signature_bonus
                + family_penalty
                + recent_combo_penalty
                + extra_unsupported_penalty
                + duplicate_signature_extra_penalty)

        terms = {
            "positive_block": float(positive),
            "oracle_severity_raw": float(oracle_severity_raw),
            "clipped_oracle_severity": float(clipped_oracle_severity),
            "generic_buglike_bump": float(generic_buglike_bump),
            "new_buglike_family_bonus": float(new_buglike_family_bonus),
            "new_behavior_signature_bonus": float(new_behavior_signature_bonus),
            "family_penalty": float(family_penalty),
            "recent_combo_penalty": float(recent_combo_penalty),
            "extra_unsupported_penalty": float(extra_unsupported_penalty),
            "duplicate_signature_extra_penalty": float(duplicate_signature_extra_penalty),
            "buglike_family_repeat": float(family_repeat),
            "recent_combo_repeat": float(recent_combo_repeat),
            "unsupported_now": float(unsupported_now),
            "behavior_signature_repeat": float(behavior_repeat),
            "is_pure_instability": bool(is_pure_instability),
            "pure_instability_bump_scale": float(pure_inst_scale),
            "params": {k: p[k] for k in p},
        }
        drops = {
            "oracle_coverage_dropped": float(
                breakdown.get("oracle_coverage_bonus", 0.0)
            ),
            "oracle_severity_clip_delta": float(
                oracle_severity_raw - clipped_oracle_severity
            ),
        }
    else:
        used = raw
        profile = "current"

    return {
        "profile": requested_profile if requested_profile in PROFILES else profile,
        "reward_raw": raw,
        "reward_used_for_training": float(used),
        "drops": drops,
        "terms": terms,
        "is_buglike": bool(is_buglike),
    }


__all__ = ["PROFILES", "adapt_reward", "dup_penalty_v2_defaults"]
