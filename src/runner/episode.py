"""Episode-level execution: load a layered seed, replay its protocol,
evaluate oracles, return a RunResult.
"""
from __future__ import annotations

import os
import random
from typing import Any, Callable, Optional

from ..corpus.schema import (
    ActorSeed, SyntheticSceneSeed, OpenEnvSeed, TrajectorySeed, LayeredSeed,
)
from ..trajectory.protocol import TrajectoryProtocol, ActionSequence
from ..trajectory.protocol import protocol_hash
from ..trajectory.replay import replay_actor, replay_scene, replay_env, replay_xml_text, ReplayResult
from ..mjcf.spec_loader import SafeModel
from ..mutations.registry import get as get_mutator

from .types import RunRequest, RunResult, OracleReport


def _default_protocol() -> TrajectoryProtocol:
    return TrajectoryProtocol(
        action_sequence=ActionSequence(kind="zero_control", horizon=50),
    )


def _resolve_actor_xml(seed: ActorSeed, workspace_root: Optional[str]) -> Optional[str]:
    """Best-effort: return absolute path to actor model.xml."""
    if seed.model_xml:
        if os.path.isabs(seed.model_xml) and os.path.isfile(seed.model_xml):
            return seed.model_xml
        if workspace_root:
            cand = os.path.join(workspace_root, seed.model_xml)
            if os.path.isfile(cand):
                return cand
        if os.path.isfile(seed.model_xml):
            return os.path.abspath(seed.model_xml)
    if seed.local_path:
        cand = os.path.join(seed.local_path, "model.xml")
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def run_seed(req: RunRequest, *, workspace_root: Optional[str] = None,
             parent_lookup=None) -> RunResult:
    """Execute a layered seed and return a RunResult.

    parent_lookup: optional callable(seed_id) -> LayeredSeed used by L3.
    """
    from ..oracles import run_oracles  # late import to avoid cycle

    seed = req.seed
    protocol = req.protocol or _default_protocol()
    # Multi-step variation chain: when an accumulated model XML override is
    # supplied, run the (next) mutation on top of the already-mutated model
    # instead of reloading the original seed XML. The chain always treats the
    # accumulated model as a self-contained actor-style XML.
    if req.model_xml_override:
        ov = req.model_xml_override
        layer_ov = getattr(seed, "layer", "actor") or "actor"
        if req.mutation:
            return _run_mutated_xml(ov, seed.seed_id, layer_ov,
                                    protocol, req.oracles, req.mutation)
        rep = replay_actor(ov, protocol)
        return _wrap(rep, seed.seed_id, layer_ov, req.oracles, protocol=protocol,
                     model_path=ov,
                     reset_repro_runner=lambda: replay_actor(ov, protocol))
    if isinstance(seed, ActorSeed):
        xml_path = _resolve_actor_xml(seed, workspace_root)
        if not xml_path:
            return RunResult(ok=False, seed_id=seed.seed_id, layer="actor",
                             error="actor_xml_unresolved")
        if req.mutation:
            return _run_mutated_xml(xml_path, seed.seed_id, "actor", protocol,
                                    req.oracles, req.mutation)
        rep = replay_actor(xml_path, protocol)
        return _wrap(rep, seed.seed_id, "actor", req.oracles, protocol=protocol,
                 model_path=xml_path, reset_repro_runner=lambda: replay_actor(xml_path, protocol))
    if isinstance(seed, SyntheticSceneSeed):
        xml_path = seed.scene_xml
        if xml_path and not os.path.isabs(xml_path) and workspace_root:
            xml_path = os.path.join(workspace_root, xml_path)
        if not xml_path or not os.path.isfile(xml_path):
            return RunResult(ok=False, seed_id=seed.seed_id, layer="synthetic_scene",
                             error=f"scene_xml_missing: {seed.scene_xml}")
        if req.mutation:
            return _run_mutated_xml(xml_path, seed.seed_id, "synthetic_scene",
                                    protocol, req.oracles, req.mutation)
        rep = replay_scene(xml_path, protocol)
        return _wrap(rep, seed.seed_id, "synthetic_scene", req.oracles, protocol=protocol,
                     model_path=xml_path, reset_repro_runner=lambda: replay_scene(xml_path, protocol))
    if isinstance(seed, OpenEnvSeed):
        rep = replay_env(seed, protocol)
        return _wrap(rep, seed.seed_id, "open_env", req.oracles, protocol=protocol,
                     model_path=f"open_env:{seed.adapter_name}:{seed.env_id}")
    if isinstance(seed, TrajectorySeed):
        # Look up parent and run with its protocol (override with seed-specific
        # solver/backend/initial_state if present).
        if parent_lookup is None:
            return RunResult(ok=False, seed_id=seed.seed_id, layer="trajectory",
                             error="parent_lookup_required_for_trajectory_seed")
        try:
            parent = parent_lookup(seed.parent_seed_id)
        except Exception as exc:
            return RunResult(ok=False, seed_id=seed.seed_id, layer="trajectory",
                             error=f"parent_lookup_failed: {exc}")
        if parent is None:
            return RunResult(ok=False, seed_id=seed.seed_id, layer="trajectory",
                             error=f"parent_not_found: {seed.parent_seed_id}")
        proto = TrajectoryProtocol.from_dict({
            "initial_state": seed.initial_state,
            "action_sequence": seed.action_sequence_spec,
            "reset_protocol": seed.reset_protocol,
            "rollout_profile": seed.rollout_profile,
            "solver_profile": seed.solver_profile,
            "backend_profile": seed.backend_profile,
            "random_seed": seed.random_seed,
        })
        res = run_seed(RunRequest(seed=parent, protocol=proto,
                                  oracles=req.oracles, mutation=req.mutation),
                       workspace_root=workspace_root, parent_lookup=parent_lookup)
        res.meta.setdefault("trajectory_seed", {
            "seed_id": seed.seed_id,
            "parent_seed_id": seed.parent_seed_id,
            "parent_layer": seed.parent_layer,
        })
        res.seed_id = seed.seed_id
        res.layer = "trajectory"
        return res
    return RunResult(ok=False, error=f"unsupported_seed_type: {type(seed).__name__}")


def _run_mutated_xml(xml_path: str, seed_id: str, layer: str,
                     protocol: TrajectoryProtocol, oracle_filter,
                     mutation: dict) -> RunResult:
    meta = {"mutation": {
        "mutator_id": mutation.get("mutator_id"),
        "intensity_mode": mutation.get("intensity_mode"),
        "random_seed": int(mutation.get("random_seed", 0)),
        "requested": True,
        "applied": False,
    }}
    try:
        mut = get_mutator(str(mutation.get("mutator_id")))
    except Exception as exc:
        return RunResult(ok=False, seed_id=seed_id, layer=layer,
                         error=f"mutation_unknown: {mutation.get('mutator_id')}: {exc}",
                         meta=meta)

    mode = mutation.get("intensity_mode")
    if mode is None:
        legal_modes = [m for m in mut.intensity_modes
                       if m not in mut.invalid_parseable_modes]
        mode = legal_modes[0] if legal_modes else mut.intensity_modes[0]
        meta["mutation"]["intensity_mode"] = mode
    if mode not in mut.intensity_modes:
        return RunResult(ok=False, seed_id=seed_id, layer=layer,
                         error=f"mutation_bad_intensity: {mut.id}:{mode}",
                         meta=meta)

    try:
        sm = SafeModel.load(xml_path)
    except Exception as exc:
        return RunResult(ok=False, seed_id=seed_id, layer=layer,
                         error=f"mutation_load_failed: {type(exc).__name__}: {exc}",
                         meta=meta)

    snap = sm.snapshot()
    rng = random.Random(meta["mutation"]["random_seed"])
    try:
        if not mut.applicable(sm):
            return RunResult(ok=False, seed_id=seed_id, layer=layer,
                             error=f"mutation_not_applicable: {mut.id}",
                             meta=meta)
        ar = mut.apply(sm, str(mode), rng)
    except Exception as exc:
        sm.restore(snap)
        return RunResult(ok=False, seed_id=seed_id, layer=layer,
                         error=f"mutation_apply_exception: {type(exc).__name__}: {exc}",
                         meta=meta)

    meta["mutation"].update({
        "mutator_id": mut.id,
        "runtime_only": bool(getattr(mut, "runtime_only", False)),
        "params_used": ar.params_used,
        "runtime_directive": ar.runtime_directive,
        "apply_reason": ar.reason,
    })
    if not ar.ok:
        sm.restore(snap)
        return RunResult(ok=False, seed_id=seed_id, layer=layer,
                         error=f"mutation_apply_failed: {mut.id}:{mode}: {ar.reason}",
                         meta=meta)

    if not getattr(mut, "runtime_only", False):
        co = sm.compile()
        meta["mutation"]["compile"] = {
            "ok": co.ok,
            "error_type": co.error_type,
            "error_msg": co.error_msg,
            "nq": co.nq,
            "nv": co.nv,
            "nu": co.nu,
        }
        if not co.ok:
            sm.restore(snap)
            return RunResult(ok=False, seed_id=seed_id, layer=layer,
                             error=f"mutation_compile_failed: {co.error_type}: {co.error_msg}",
                             meta=meta)

    meta["mutation"]["applied"] = True
    rep = replay_xml_text(sm.serialize(), sm.asset_dir(), protocol,
                          runtime_directive=ar.runtime_directive)
    xml_text = sm.serialize()
    asset_dir = sm.asset_dir()
    # Expose the post-mutation model so a multi-step chain runner can persist
    # a committed (compiled, non-runtime) structural mutation for the next step.
    if not getattr(mut, "runtime_only", False) and meta["mutation"].get("compile", {}).get("ok"):
        meta["mutation"]["serialized_xml"] = xml_text
        meta["mutation"]["serialized_asset_dir"] = asset_dir
    res = _wrap(rep, seed_id, layer, oracle_filter, protocol=protocol,
                model_path=xml_path,
                reset_repro_runner=lambda: replay_xml_text(xml_text, asset_dir, protocol,
                                                           runtime_directive=ar.runtime_directive))
    res.meta.update(meta)
    return res


def _wrap(rep: ReplayResult, seed_id: str, layer: str, oracle_filter,
          *, protocol: Optional[TrajectoryProtocol] = None,
          model_path: Optional[str] = None,
          reset_repro_runner: Optional[Callable[[], ReplayResult]] = None):
    from ..oracles import run_oracles
    protocol = protocol or _default_protocol()
    meta = dict(rep.meta or {})
    executed_backend = meta.get("backend_executed") or meta.get("backend") or protocol.backend_profile.backend
    _annotate_trace(rep.trace, seed_id=seed_id, layer=layer,
                    model_path=model_path, protocol=protocol,
                    executed_backend=executed_backend)
    meta.setdefault("seed_id", seed_id)
    meta.setdefault("layer", layer)
    meta.setdefault("model_path", _display_path(model_path))
    meta.setdefault("backend_requested", protocol.backend_profile.backend)
    meta.setdefault("backend_executed", executed_backend)
    meta.setdefault("backend", executed_backend)
    meta.setdefault("protocol_hash", protocol_hash(protocol))
    meta.setdefault("protocol", protocol.to_dict())
    if _needs_reset_repro(oracle_filter):
        _populate_reset_repro_meta(meta, rep, protocol=protocol, seed_id=seed_id,
                                   layer=layer, model_path=model_path,
                                   reset_repro_runner=reset_repro_runner)
    if not rep.ok:
        reports = run_oracles(rep.trace, oracle_filter=oracle_filter,
                              replay_meta=meta)
        return RunResult(ok=False, seed_id=seed_id, layer=layer,
                         trace=rep.trace, oracle_reports=reports,
                         error=rep.error, meta=meta)
    reports = run_oracles(rep.trace, oracle_filter=oracle_filter, replay_meta=meta)
    return RunResult(ok=True, seed_id=seed_id, layer=layer,
                     trace=rep.trace, oracle_reports=reports, meta=meta)


def _display_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return str(path).replace("\\", "/")


def _needs_reset_repro(oracle_filter) -> bool:
    return oracle_filter is None or "reset_repro" in oracle_filter


def _annotate_trace(trace, *, seed_id: str, layer: str,
                    model_path: Optional[str], protocol: TrajectoryProtocol,
                    executed_backend: Optional[str] = None) -> None:
    if trace is None:
        return
    trace.seed_id = seed_id
    trace.layer = layer
    if model_path:
        trace.model_path = _display_path(model_path)
    h = protocol_hash(protocol)
    trace.protocol_hash = h
    trace.protocol_id = h
    trace.horizon = max(int(protocol.action_sequence.horizon), 1)
    trace.backend = executed_backend or protocol.backend_profile.backend


_RESET_REPRO_FIELDS = (
    "qpos_norm_final",
    "qvel_norm_final",
    "qacc_norm_max",
    "contact_count_final",
    "body_z_final",
    "sensor_norm_final",
    "reward_total",
)


def _populate_reset_repro_meta(meta: dict, initial: ReplayResult, *,
                               protocol: TrajectoryProtocol, seed_id: str,
                               layer: str, model_path: Optional[str],
                               reset_repro_runner: Optional[Callable[[], ReplayResult]]) -> None:
    backend = (protocol.backend_profile.backend or "classic").lower()
    if backend != "classic":
        meta["reset_repro"] = {
            "status": "skipped",
            "reason": f"reset_repro_backend_not_supported:{backend}",
            "runs": [],
        }
        return
    if reset_repro_runner is None:
        meta["reset_repro"] = {
            "status": "skipped",
            "reason": "reset_repro_not_supported_for_smoke_replay",
            "runs": [],
        }
        return
    repeats = max(2, min(3, int(getattr(protocol.reset_protocol, "n_resets", 2) or 2)))
    runs = [_reset_repro_run_record(0, initial, seed_id, layer, model_path, protocol)]
    for idx in range(1, repeats):
        try:
            rep = reset_repro_runner()
            _annotate_trace(rep.trace, seed_id=seed_id, layer=layer,
                            model_path=model_path, protocol=protocol)
        except Exception as exc:  # pragma: no cover - defensive
            meta["reset_repro"] = {
                "status": "error",
                "reason": "reset_repro_replay_exception",
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "runs": runs,
            }
            return
        runs.append(_reset_repro_run_record(idx, rep, seed_id, layer, model_path, protocol))

    errored = [r for r in runs if not r.get("ok")]
    if errored:
        meta["reset_repro"] = {
            "status": "error",
            "reason": "reset_repro_replay_failed",
            "runs": runs,
            "failed_run_count": len(errored),
        }
        return
    summaries = [r.get("trace_summary") for r in runs if r.get("trace_summary")]
    field_deltas, delta = _reset_repro_delta(summaries)
    if not field_deltas:
        meta["reset_repro"] = {
            "status": "skipped",
            "reason": "reset_repro_no_comparable_trace_fields",
            "runs": runs,
        }
        return
    meta["reset_repro"] = {
        "status": "evaluated",
        "reason": "repeated_same_seed_protocol",
        "runs": runs,
        "fields": list(field_deltas.keys()),
        "field_deltas": field_deltas,
        "reset_repro_delta": delta,
    }
    meta["reset_repro_delta"] = delta


def _reset_repro_run_record(index: int, rep: ReplayResult, seed_id: str, layer: str,
                            model_path: Optional[str], protocol: TrajectoryProtocol) -> dict:
    _annotate_trace(rep.trace, seed_id=seed_id, layer=layer,
                    model_path=model_path, protocol=protocol)
    return {
        "index": index,
        "ok": bool(rep.ok),
        "error": rep.error,
        "trace_summary": rep.trace.to_dict() if rep.trace else None,
    }


def _reset_repro_delta(summaries: list[dict]) -> tuple[dict, float]:
    deltas: dict[str, float] = {}
    for field in _RESET_REPRO_FIELDS:
        values = []
        for summary in summaries:
            value = summary.get(field) if summary else None
            if value is None:
                break
            try:
                values.append(float(value))
            except Exception:
                break
        if len(values) == len(summaries) and values:
            deltas[field] = max(values) - min(values)
    delta = max(deltas.values()) if deltas else 0.0
    return deltas, delta
