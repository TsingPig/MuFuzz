"""Behavior-cloning warm-start helpers for the actor-critic policy.

Given a teacher selector (``rule`` or ``weighted``), this module rolls
out ``warm_start_episodes`` teacher actions on the live runner and then
trains the actor-critic policy heads with cross-entropy against the
teacher's discrete choices. The teacher rollouts are *real* runs against
the same oracle stack, so they feed the same reward state and produce
the same logging schema.

Warm-start is a candidate-finding accelerator, not a formal pretraining
stage.

中文版本：
行为克隆热启动助手，用于actor-critic策略。
给定一个教师选择器（“rule”或“weighted”），该模块在实时运行器上滚出“warm_start_episodes”教师动作，然后使用交叉熵训练actor-critic策略头，以匹配教师的离散选择。教师滚动是真实的运行，针对相同的oracle堆栈，因此它们提供相同的奖励状态并产生相同的日志记录模式。
热启动是候选发现加速器，而不是正式的预训练阶段。

这个脚本是用来帮助actor-critic策略进行行为克隆热启动的。它提供了一个接口来收集教师的决策，并将这些决策映射回每个头部的标签，以便使用交叉熵损失进行训练。教师可以是基于规则的选择器或加权选择器，具体取决于传入的名称参数。通过在真实运行器上滚动教师的决策，可以确保生成的数据与实际环境中的数据一致，从而提高行为克隆的效果。

所以如果没有教师，这个模块就不会做任何事情；如果有教师，它会收集教师的决策并使用这些决策来训练actor-critic策略的头部，以便更快地找到候选解决方案。

"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .actions import EpisodeAction
from .actor_critic import HEAD_SPECS
from .behavior_signature import compute_signatures
from .selectors import (
    AMPLITUDE_BUCKETS,
    HORIZON_MULTIPLIERS,
    INTENSITY_BUCKETS,
    LAYER_CHOICES,
    NO_MUTATION_LABEL,
    ORACLE_FILTERS,
    READINESS_MUTATOR_IDS,
    SEED_BUCKETS,
    TRAJECTORY_KINDS,
    RuleSelector,
    WeightedSelector,
    normalize_oracle_mode,
    valid_intensity_modes,
)


def _closest_bucket(value: float, buckets: Tuple[float, ...]) -> int:
    if not buckets:
        return 0
    diffs = [abs(float(value) - float(b)) for b in buckets]
    return int(diffs.index(min(diffs)))


def _oracle_filter_index(filt: Optional[List[str]]) -> int:
    target = tuple(sorted(filt)) if filt else ()
    for i, opt in enumerate(ORACLE_FILTERS):
        if tuple(sorted(opt or [])) == target:
            return i
    return 0  # default = "no filter" position


def encode_teacher_action(action: EpisodeAction, *, horizon: int,
                          oracle_mode: str = "adaptive"
                          ) -> Tuple[Dict[str, int], List[str]]:
    """Map a teacher EpisodeAction back to per-head labels.

    Returns ``(labels_dict, unmapped_heads)``. Unmapped heads are skipped
    by the BC loss instead of crashing.
    """
    unmapped: List[str] = []
    labels: Dict[str, int] = {}
    layer = action.seed_layer
    if layer in LAYER_CHOICES:
        labels["layer"] = LAYER_CHOICES.index(layer)
    else:
        labels["layer"] = 0
        unmapped.append("layer")
    # rule/weighted do not pick a seed_bucket explicitly; we leave it None
    # so the BC loss skips this head.
    labels["seed_bucket"] = -1
    unmapped.append("seed_bucket")
    if action.trajectory_kind in TRAJECTORY_KINDS:
        labels["trajectory_kind"] = TRAJECTORY_KINDS.index(action.trajectory_kind)
    else:
        labels["trajectory_kind"] = 0
        unmapped.append("trajectory_kind")
    base_horizon = max(int(horizon), 1)
    horizon_ratio = max(int(action.horizon), 1) / base_horizon
    labels["horizon_bucket"] = _closest_bucket(horizon_ratio, tuple(HORIZON_MULTIPLIERS))
    labels["amplitude_bucket"] = _closest_bucket(float(action.amplitude or 0.0),
                                                  tuple(AMPLITUDE_BUCKETS))
    if normalize_oracle_mode(oracle_mode) == "all":
        labels["oracle_filter"] = -1
        unmapped.append("oracle_filter")
    else:
        labels["oracle_filter"] = _oracle_filter_index(action.oracle_filter)

    # mutator_id head: index 0 = NO_MUTATION_LABEL; otherwise look up the
    # teacher's mutator in READINESS_MUTATOR_IDS. If the teacher chose a
    # non-readiness mutator, treat as unmapped (BC skips this head row).
    teacher_mut = getattr(action, "mutator_id", None)
    if not teacher_mut:
        labels["mutator_id"] = READINESS_MUTATOR_IDS.index(NO_MUTATION_LABEL)
    elif teacher_mut in READINESS_MUTATOR_IDS:
        labels["mutator_id"] = READINESS_MUTATOR_IDS.index(teacher_mut)
    else:
        labels["mutator_id"] = -1
        unmapped.append("mutator_id")

    # intensity head: map teacher mode index within the chosen mutator's legal
    # modes (modulo INTENSITY_BUCKETS). For NO_MUTATION_LABEL we keep label 0
    # (the head still gets a deterministic target so BC does not crash).
    teacher_intensity = getattr(action, "intensity", None)
    if not teacher_mut or teacher_mut not in READINESS_MUTATOR_IDS:
        labels["intensity"] = 0
        if "mutator_id" in unmapped:
            unmapped.append("intensity")
    else:
        modes = valid_intensity_modes(teacher_mut)
        if teacher_intensity in modes:
            labels["intensity"] = modes.index(teacher_intensity) % INTENSITY_BUCKETS
        else:
            labels["intensity"] = 0
    return labels, unmapped


def make_teacher(name: str, *, rng: random.Random, horizon: int,
                 mutation_enabled: bool, oracle_mode: str = "adaptive"):
    name = (name or "").lower()
    if name == "rule":
        return RuleSelector(rng=rng, horizon=horizon,
                            mutation_enabled=mutation_enabled,
                            oracle_mode=oracle_mode)
    if name == "weighted":
        return WeightedSelector(rng=rng, horizon=horizon,
                                 mutation_enabled=mutation_enabled,
                                 oracle_mode=oracle_mode)
    raise ValueError(f"unsupported warm-start teacher: {name}")


def collect_teacher_rollouts(
    *,
    teacher,
    corpus,
    horizon: int,
    episodes: int,
    rng: random.Random,
    runner_callback,
    oracle_mode: str = "adaptive",
) -> List[Dict[str, Any]]:
    """Roll out ``episodes`` teacher decisions through the real runner.

    ``runner_callback(seed, action)`` must execute the rollout and return
    the runner ``result`` object.
    """
    samples: List[Dict[str, Any]] = []
    state_proxy = _RewardStateProxy()
    for idx in range(int(episodes)):
        seed, action = teacher.select(idx, corpus, state_proxy)
        result = runner_callback(seed, action)
        sigs = compute_signatures(result, action)
        labels, unmapped = encode_teacher_action(
            action, horizon=horizon, oracle_mode=oracle_mode
        )
        samples.append({
            "index": idx,
            "labels": labels,
            "unmapped": unmapped,
            "is_buglike": bool(sigs["buglike_signature"]["is_buglike"]),
            "selected": sigs["selected"],
            "ok": bool(getattr(result, "ok", True)),
            "any_failed": bool(getattr(result, "any_failed", False)),
            "behavior_hash": sigs["behavior_signature"]["hash"],
            "action_hash": sigs["action_signature"]["hash"],
            "buglike_hash": sigs["buglike_signature"]["hash"],
        })
    return samples


def behavior_clone(agent, samples: List[Dict[str, Any]], *,
                   epochs: int, lr: float, feature_builder
                   ) -> Dict[str, Any]:
    """Run cross-entropy BC on the agent heads using teacher labels.

    ``feature_builder(index)`` must return the SELECTOR_FEATURE_DIM list
    that would have been observed when the teacher acted at step ``index``.
    """
    if not samples:
        return {"epochs": 0, "loss_history": [], "per_head_accuracy": {}}
    torch = agent.torch
    device = agent.device
    obs = torch.tensor([feature_builder(s["index"]) for s in samples],
                       dtype=torch.float32, device=device)
    label_tensors: Dict[str, Any] = {}
    valid_mask: Dict[str, Any] = {}
    for name, _ in HEAD_SPECS:
        col = [int(s["labels"].get(name, -1)) for s in samples]
        label_tensors[name] = torch.tensor(col, dtype=torch.long, device=device)
        valid_mask[name] = torch.tensor([1.0 if c >= 0 else 0.0 for c in col],
                                         dtype=torch.float32, device=device)
    bc_optim = torch.optim.Adam(agent.model.parameters(), lr=float(lr))
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    loss_history: List[float] = []
    per_head_acc: Dict[str, float] = {}
    initial_logits = None
    for epoch in range(int(epochs)):
        logits, _ = agent.model(obs)
        if initial_logits is None:
            initial_logits = {n: logits[n].detach().clone() for n, _ in HEAD_SPECS}
        total_loss = torch.zeros((), device=device)
        for name, _ in HEAD_SPECS:
            mask = valid_mask[name]
            if float(mask.sum().item()) <= 0:
                continue
            labels = label_tensors[name].clamp(min=0)
            per = loss_fn(logits[name], labels)
            head_loss = (per * mask).sum() / (mask.sum() + 1e-6)
            total_loss = total_loss + head_loss
        bc_optim.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.model.parameters(),
                                        getattr(agent, "max_grad_norm", 1.0))
        bc_optim.step()
        loss_history.append(float(total_loss.detach().cpu().item()))
    # final accuracy
    with torch.no_grad():
        logits, _ = agent.model(obs)
        for name, _ in HEAD_SPECS:
            mask = valid_mask[name]
            if float(mask.sum().item()) <= 0:
                per_head_acc[name] = float("nan")
                continue
            preds = logits[name].argmax(dim=-1)
            labels = label_tensors[name]
            correct = ((preds == labels).float() * mask).sum().item()
            denom = float(mask.sum().item())
            per_head_acc[name] = float(correct / denom) if denom else float("nan")
    teacher_dist = _action_dist_from_samples(samples)
    return {
        "epochs": int(epochs),
        "loss_initial": loss_history[0] if loss_history else None,
        "loss_final": loss_history[-1] if loss_history else None,
        "loss_history": loss_history,
        "per_head_accuracy": per_head_acc,
        "skipped_heads": [
            name for name, mask in valid_mask.items()
            if float(mask.sum().item()) <= 0
        ],
        "teacher_action_distribution": teacher_dist,
        "samples": len(samples),
    }


def _action_dist_from_samples(samples: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for s in samples:
        sel = s.get("selected") or {}
        for k in ("seed_layer", "seed_source", "trajectory_kind",
                  "mutator_family", "oracle_filter"):
            v = sel.get(k)
            if isinstance(v, list):
                v = ",".join(sorted(str(x) for x in v))
            elif v is None:
                v = "none"
            out.setdefault(k, {})
            out[k][str(v)] = out[k].get(str(v), 0) + 1
    return out


class _RewardStateProxy:
    """Minimal stand-in so RuleSelector / WeightedSelector accept a state."""

    seen_signatures: set = set()
    seen_oracles: set = set()
    seen_seed_ids: set = set()
    seen_layers: set = set()
    seen_sources: set = set()
    seen_protocol_hashes: set = set()
    runs: int = 0
    replay_failures: int = 0
    total_reward: float = 0.0
    last_reward: float = 0.0
    last_observation = None

    def to_features(self, *, budget: int, corpus_size: int):
        return []

    def observe(self, **_kwargs):
        pass


__all__ = [
    "behavior_clone",
    "collect_teacher_rollouts",
    "encode_teacher_action",
    "make_teacher",
]
