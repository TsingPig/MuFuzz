"""Selector implementations for unified episode fuzzing."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..baselines.corpus import (
    CorpusSelection,
    model_seed_id,
    model_seed_path,
    seed_type,
    source_from_seed,
    trajectory_subtype,
)
from ..corpus import ActorSeed, OpenEnvSeed, SyntheticSceneSeed, TrajectorySeed
from ..mutations.registry import MUTATOR_IDS, all_mutators, get as get_mutator
from ..trajectory.protocol import ACTION_KINDS
from .actions import EpisodeAction
from .contracts import SELECTOR_FEATURE_DIM
from .reward import RewardState


# ── 策略网络动作头（离散动作空间） ────────────────────────────────────────────
# 下面这些元组就是 RL 策略网络的"控制面板"——每个元组对应网络的一个输出头，
# 策略每次选一个动作，就是从每个头里各挑一个值组合起来。
# 比如一次动作可以是：actor 层 + 第2桶 + 正弦波 + 1x 时长 + 0.5 振幅 + 全 oracle。
#
# ┌────────────────┬───────────────┬────────────────────────────────────────┐
# │ 动作头          │ 候选值        │ 控制什么                               │
# ├────────────────┼───────────────┼────────────────────────────────────────┤
# │ LAYER_CHOICES  │ actor/scene…  │ 从哪层 seed 里选测试用例               │
# │ SEED_BUCKETS   │ 4 个桶        │ 把 seed 分成几组，轮流选                │
# │ TRAJECTORY_KINDS│ zero/random… │ 用哪种动作模式驱动机器人                │
# │ HORIZON_MULTI… │ 0.5/1/2 倍   │ 跑多少步（时长缩放）                    │
# │ AMPLITUDE_BUCKETS│ 0/0.2/0.5… │ 电机输出幅度（越大越剧烈）               │
# │ FREQUENCY_BUCKETS│ 0.5/1/2 Hz  │ 正弦波频率（仅 sinusoidal 用）          │
# │ ORACLE_FILTERS │ None/有限制   │ 跑完后检查哪些异常信号                  │
# └────────────────┴───────────────┴────────────────────────────────────────┘
TRAJECTORY_KINDS = tuple(k for k in ACTION_KINDS if k != "reset_replay")
LAYER_CHOICES = ("actor", "synthetic_scene", "trajectory", "open_env")
SEED_BUCKETS = 4
AMPLITUDE_BUCKETS = (0.0, 0.2, 0.5, 0.9) 
FREQUENCY_BUCKETS = (0.5, 1.0, 2.0)
HORIZON_MULTIPLIERS = (0.5, 1.0, 2.0)
ORACLE_FILTERS: tuple[Optional[List[str]], ...] = (
    None,                                    # 全开：跑所有 oracle 检查
    ["finite_state", "instability"],         # 只跑崩溃和不稳定性检查
    ["contact_force"],                       # 只跑碰撞力检查
    ["sensor_reward"],                       # 只跑传感器/奖励异常检查
    ["reset_repro"],                         # 只跑重置可复现性检查
    ["backend_diff"],                        # 只跑 CPU/GPU 后端差异检查
)
ORACLE_MODES = ("all", "adaptive")
RULE_TYPES = (
    "high_contact_stress",
    "solver_option_stress",
    "control_magnitude_stress",
    "reset_replay_stress",
    "layer_aware_stress",
)
STRATEGY_RULE_TYPE = {
    "high-contact": "high_contact_stress",
    "solver-option": "solver_option_stress",
    "control-magnitude": "control_magnitude_stress",
    "reset-replay": "reset_replay_stress",
    "layer-aware": "layer_aware_stress",
}
READINESS_MUTATORS = {
    "MUTATE_TIMESTEP",
    "MUTATE_INTEGRATOR",
    "MUTATE_SOLVER_ITER",
    "SET_QPOS_RUNTIME",
    "SET_QVEL_RUNTIME",
    "SET_CTRL_RUNTIME",
}

# Physical-mode whitelist: per-mutator intensity modes to EXCLUDE because the
# numeric setting is not physically meaningful for fuzzing (e.g. timestep=0.5s
# would never appear in real MuJoCo simulations and only consumes the policy's
# action budget). Intensity selection is filtered through this set in addition
# to each mutator's own ``invalid_parseable_modes``. The exclusion list is
# intentionally conservative and limited to modes whose magnitudes lie outside
# the realistic robotics simulation range; "extreme" / "huge" buckets that
# stress numerical solvers but stay in plausible ranges are kept.
PHYSICAL_MODE_WHITELIST: Dict[str, frozenset] = {
    "MUTATE_TIMESTEP":         frozenset({"huge"}),          # 0.5 s timestep
    "MUTATE_CONTACT_MARGIN":   frozenset({"huge"}),          # 1.0 m margin
    "ACTUATOR_MUTATE_RANGE":   frozenset({"extreme"}),       # +/- 1e6 ctrl
    "MUTATE_INERTIAL":         frozenset({"huge_mass"}),     # 1e3 kg body
    "MUTATE_GEOM_SIZE":        frozenset({"huge"}),          # 5 m geom
    "MUTATE_DAMPING_FRICTION": frozenset({"extreme"}),       # damping=1e4
    "MUTATE_FRICTION":         frozenset({"extreme"}),       # mu=1e3
    "MUTATE_SOLVER_ITER":      frozenset({"min_1"}),         # 1 solver iter
    "EQUALITY_ADD":            frozenset({"over_constrain_pair"}),
    "SET_CTRL_RUNTIME":        frozenset({"over_clip"}),
}

# Canonical full action space for the actor_critic mutator_id head. Index 0
# is reserved for "no_mutation"; subsequent indices follow registry order
# (single source of truth in ``src.mutations.registry.MUTATOR_IDS``). All
# selectors (actor_critic / rule / random / weighted) share the same physical
# action space; rule retains per-rule-type curated priors via duplication
# inside ``_rule_mutation_choices`` so its heuristic bias survives the
# expansion to 23 mutators.
NO_MUTATION_LABEL = "no_mutation"
ALL_MUTATOR_IDS: Tuple[str, ...] = (NO_MUTATION_LABEL,) + tuple(MUTATOR_IDS)
# Back-compat alias: pre-v4 callers (warmstart, actor_critic, episode logger)
# all import READINESS_MUTATOR_IDS; the name is preserved but now references
# the full registry-derived action space.
READINESS_MUTATOR_IDS: Tuple[str, ...] = ALL_MUTATOR_IDS


# Error-string prefixes emitted by ``src/runner/episode.py::_run_mutated_xml``
# when the selector picked a mutator/intensity that is structurally invalid
# for the current seed. These are *selector errors*, not oracle findings;
# downstream signature / logging / reward code must gate them out so they
# don't inflate buglike rate, candidate findings, or new-signature bonuses.
INVALID_MUTATION_ERROR_PREFIXES: Tuple[str, ...] = (
    "mutation_not_applicable",
    "mutation_bad_intensity",
    "mutation_unknown",
)


# ---- workspace root for per-seed applicability mask (set by entrypoints) ----
_WORKSPACE_ROOT: Optional[str] = None


def set_workspace_root(path: Optional[str]) -> None:
    """Entrypoints (``tools/train/train_rl.py``, ``tools/fuzz/run_selector_fuzz.py``)
    call this once so :func:`applicable_mutator_ids` can resolve workspace-
    relative ``seed.model_xml`` / ``seed.scene_xml`` paths."""
    global _WORKSPACE_ROOT
    _WORKSPACE_ROOT = str(path) if path else None


# Per-seed applicability cache: ``seed.seed_id -> frozenset[mutator_id]``.
# A value of ``None`` means we could not resolve / load the seed XML; callers
# must treat that as "unknown, allow all" to preserve current behaviour.
_APPLICABILITY_CACHE: Dict[str, Optional[frozenset]] = {}


def _resolve_seed_xml(seed: Any) -> Optional[str]:
    """Best-effort resolution of an MJCF path for ``seed`` (None if absent)."""
    import os as _os
    candidates: List[str] = []
    model_xml = getattr(seed, "model_xml", None)
    if model_xml:
        candidates.append(str(model_xml))
    scene_xml = getattr(seed, "scene_xml", None)
    if scene_xml:
        candidates.append(str(scene_xml))
    local_path = getattr(seed, "local_path", None)
    if local_path:
        candidates.append(_os.path.join(str(local_path), "model.xml"))
    for cand in candidates:
        if _os.path.isabs(cand) and _os.path.isfile(cand):
            return cand
        if _WORKSPACE_ROOT:
            joined = _os.path.join(_WORKSPACE_ROOT, cand)
            if _os.path.isfile(joined):
                return joined
        if _os.path.isfile(cand):
            return _os.path.abspath(cand)
    return None


def applicable_mutator_ids(seed: Any) -> Optional[frozenset]:
    """Return the set of registry mutator ids that report ``applicable()``
    on this seed's compiled MJCF model. Returns ``None`` when the seed has
    no XML (e.g. ``OpenEnvSeed``) or the XML cannot be loaded — callers
    should then permit all mutators (fail-open) to preserve prior behaviour.

    Cached by ``seed.seed_id``. Loading and compiling the model is non-
    trivial, so this avoids repeating work across episodes that reuse the
    same seed.
    """
    if isinstance(seed, OpenEnvSeed):
        return None
    sid = str(getattr(seed, "seed_id", "") or "")
    if sid and sid in _APPLICABILITY_CACHE:
        return _APPLICABILITY_CACHE[sid]
    xml_path = _resolve_seed_xml(seed)
    if not xml_path:
        if sid:
            _APPLICABILITY_CACHE[sid] = None
        return None
    try:
        from ..mjcf.spec_loader import SafeModel
        sm = SafeModel.load(xml_path)
    except Exception:
        if sid:
            _APPLICABILITY_CACHE[sid] = None
        return None
    applicable: set = set()
    for mut in all_mutators():
        try:
            if mut.applicable(sm):
                applicable.add(mut.id)
        except Exception:
            # A buggy applicability check should not crash the selector loop;
            # treat as not applicable.
            continue
    result = frozenset(applicable)
    if sid:
        _APPLICABILITY_CACHE[sid] = result
    return result


def normalize_oracle_mode(mode: str) -> str:
    mode = str(mode or "adaptive").lower()
    if mode not in ORACLE_MODES:
        raise ValueError(f"unknown oracle_mode: {mode}")
    return mode


def valid_intensity_modes(mutator_id: str) -> List[str]:
    """Return legal intensity modes for ``mutator_id`` after applying both
    each mutator's own ``invalid_parseable_modes`` and the global
    :data:`PHYSICAL_MODE_WHITELIST` exclusion list. Used by every selector
    (actor_critic / rule / random / weighted) so all methods share the same
    physical action space."""
    if not mutator_id or mutator_id == NO_MUTATION_LABEL:
        return []
    try:
        mut = get_mutator(mutator_id)
    except Exception:
        return []
    invalid = set(getattr(mut, "invalid_parseable_modes", ()) or ())
    excluded = set(PHYSICAL_MODE_WHITELIST.get(mutator_id, frozenset()))
    return [m for m in mut.intensity_modes if m not in invalid and m not in excluded]


# Unified intensity-bucket head size. Computed dynamically from the largest
# per-mutator legal-mode list AFTER the physical whitelist is applied so the
# policy can always reach every legal mode of every mutator. The policy
# emits an index in [0, INTENSITY_BUCKETS) which is mapped via modulo into
# the selected mutator's legal mode list (Scheme A).
def _compute_intensity_buckets() -> int:
    largest = 1
    for mid in MUTATOR_IDS:
        n = len(valid_intensity_modes(mid))
        if n > largest:
            largest = n
    return largest


INTENSITY_BUCKETS: int = _compute_intensity_buckets()


def seed_supports_mutation(seed: Any) -> bool:
    """Return whether ``seed`` can accept any readiness mutator.

    OpenEnvSeed is currently the only RL-eligible source that cannot host
    XML / runtime mutators in the smoke pipeline.
    """
    return not isinstance(seed, OpenEnvSeed)


class BaseSelector:
    name = "base"

    def __init__(self, *, rng: random.Random, horizon: int,
                 mutation_enabled: bool = True, oracle_mode: str = "adaptive",
                 **_: Any):
        self.rng = rng
        self.horizon = int(horizon)
        self.mutation_enabled = bool(mutation_enabled)
        self.oracle_mode = normalize_oracle_mode(oracle_mode)
        self.model_seed_use_counts: Counter[str] = Counter()
        self.layer_use_counts: Counter[str] = Counter()
        self.source_use_counts: Counter[str] = Counter()

    @property
    def available(self) -> bool:
        return True

    @property
    def unavailable_reason(self) -> str:
        return ""

    def select(self, index: int, corpus: CorpusSelection,
               state: RewardState) -> tuple[Any, EpisodeAction]:
        raise NotImplementedError

    def observe(self, action: EpisodeAction, result: Any,
                reward_info: Dict[str, Any]) -> None:
        pass

    def state_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mutation_enabled": self.mutation_enabled,
            "oracle_mode": self.oracle_mode,
            "model_seed_use_counts": dict(sorted(self.model_seed_use_counts.items())),
            "layer_use_counts": dict(sorted(self.layer_use_counts.items())),
            "source_use_counts": dict(sorted(self.source_use_counts.items())),
        }

    def _select_seed(self, index: int, corpus: CorpusSelection, *,
                     preferred_layer: Optional[str] = None,
                     seed_bucket: Optional[int] = None) -> Any:
        return _choose_seed(
            corpus,
            self.rng,
            layer=preferred_layer,
            seed_bucket=seed_bucket,
            usage_counts=self.model_seed_use_counts,
            layer_use_counts=self.layer_use_counts,
            source_use_counts=self.source_use_counts,
            index=index,
        )

    def _finalize_action_seed(self, seed: Any, action: EpisodeAction,
                              corpus: CorpusSelection) -> tuple[Any, EpisodeAction]:
        mid = model_seed_id(seed, corpus.parents)
        layer = getattr(seed, "layer", action.seed_layer)
        src = source_from_seed(seed, corpus.parents)
        if mid:
            self.model_seed_use_counts[mid] += 1
        self.layer_use_counts[layer] += 1
        self.source_use_counts[src] += 1
        if self.oracle_mode == "all":
            action.oracle_filter = None
        action.extra.setdefault("selector_strategy", self.name)
        action.extra.setdefault("seed_source", src)
        action.extra.setdefault("oracle_mode", self.oracle_mode)
        action.extra.update({
            "model_seed_id": mid,
            "model_seed_path": model_seed_path(seed, corpus.parents),
            "model_seed_use_count": int(self.model_seed_use_counts.get(mid, 0)),
            "seed_type": seed_type(seed),
            "trajectory_subtype": trajectory_subtype(seed),
            "candidate_set_hash": corpus.policy_summary.get("candidate_set_hash"),
        })
        return seed, action

    def close(self, out_dir: Path) -> None:
        pass


class RandomSelector(BaseSelector):
    name = "random"

    def select(self, index: int, corpus: CorpusSelection,
               state: RewardState) -> tuple[Any, EpisodeAction]:
        seed = self._select_seed(index, corpus)
        kind = self.rng.choice(TRAJECTORY_KINDS)
        action = EpisodeAction(
            seed_id=seed.seed_id,
            seed_layer=seed.layer,
            trajectory_kind=kind,
            horizon=self.horizon,
            amplitude=self.rng.uniform(0.1, 0.8),
            frequency=self.rng.uniform(0.5, 3.0),
            actuator_index=self.rng.randrange(0, 4),
            random_seed=self.rng.randrange(1_000_000),
            oracle_filter=None,
            extra={"selector": self.name},
        )
        _maybe_attach_mutation(action, seed, self.rng, enabled=self.mutation_enabled)
        return self._finalize_action_seed(seed, action, corpus)


class RuleSelector(BaseSelector):
    name = "rule"

    def __init__(self, *, strategy: str = "heuristic", **kwargs: Any):
        super().__init__(**kwargs)
        self.strategy = strategy

    def select(self, index: int, corpus: CorpusSelection,
               state: RewardState) -> tuple[Any, EpisodeAction]:
        seed = self._select_seed(index, corpus)
        rule_type = STRATEGY_RULE_TYPE.get(self.strategy)
        if rule_type is None:
            rule_type = RULE_TYPES[index % len(RULE_TYPES)] if self.strategy in {"heuristic", "stress"} else "layer_aware_stress"
        action = _rule_action_for_type(
            rule_type,
            seed,
            self.rng,
            horizon=self.horizon,
            strategy=self.strategy,
            seed_source=source_from_seed(seed, corpus.parents),
        )
        if self.mutation_enabled:
            mut_id, intensity = _rule_mutation_choice(seed, self.strategy, self.rng,
                                                      rule_type=rule_type)
            # mut_id == NO_MUTATION_LABEL means the heuristic's preferred
            # mutator was fully whitelisted out; leave the action without a
            # mutation directive rather than emitting an unrunnable one.
            if mut_id != NO_MUTATION_LABEL:
                action.mutator_id = mut_id
                action.intensity = intensity
        return self._finalize_action_seed(seed, action, corpus)

    def state_dict(self) -> Dict[str, Any]:
        d = super().state_dict()
        d["strategy"] = self.strategy
        return d


class WeightedSelector(BaseSelector):
    name = "weighted"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.layer_weights = {layer: 1.0 for layer in LAYER_CHOICES}
        self.kind_weights = {kind: 1.0 for kind in TRAJECTORY_KINDS}
        self.observations = 0

    def select(self, index: int, corpus: CorpusSelection,
               state: RewardState) -> tuple[Any, EpisodeAction]:
        layer = _weighted_choice(self.rng, _available_layers(corpus), self.layer_weights)
        seed = self._select_seed(index, corpus, preferred_layer=layer)
        kind = _weighted_choice(self.rng, TRAJECTORY_KINDS, self.kind_weights)
        action = EpisodeAction(
            seed_id=seed.seed_id,
            seed_layer=seed.layer,
            trajectory_kind=kind,
            horizon=self.horizon,
            amplitude=self.rng.choice(AMPLITUDE_BUCKETS[1:]),
            frequency=self.rng.choice(FREQUENCY_BUCKETS),
            actuator_index=self.rng.randrange(0, 4),
            random_seed=self.rng.randrange(1_000_000),
            oracle_filter=None,
            extra={
                "selector": self.name,
                "sampled_layer": layer,
                "seed_source": source_from_seed(seed, corpus.parents),
            },
        )
        _maybe_attach_mutation(action, seed, self.rng, enabled=self.mutation_enabled)
        return self._finalize_action_seed(seed, action, corpus)

    def observe(self, action: EpisodeAction, result: Any,
                reward_info: Dict[str, Any]) -> None:
        reward = max(float(reward_info.get("reward", 0.0)), -1.0)
        lift = 0.05 * max(reward, 0.0)
        self.layer_weights[action.seed_layer] = min(
            self.layer_weights.get(action.seed_layer, 1.0) + lift, 10.0
        )
        self.kind_weights[action.trajectory_kind] = min(
            self.kind_weights.get(action.trajectory_kind, 1.0) + lift, 10.0
        )
        if reward < 0:
            self.layer_weights[action.seed_layer] = max(
                self.layer_weights.get(action.seed_layer, 1.0) * 0.98, 0.1
            )
            self.kind_weights[action.trajectory_kind] = max(
                self.kind_weights.get(action.trajectory_kind, 1.0) * 0.98, 0.1
            )
        self.observations += 1

    def state_dict(self) -> Dict[str, Any]:
        d = super().state_dict()
        d.update({
            "observations": self.observations,
            "layer_weights": dict(sorted(self.layer_weights.items())),
            "kind_weights": dict(sorted(self.kind_weights.items())),
        })
        return d


class MinimalRLSelector(BaseSelector):
    """【早期原型，非正式训练方法】极简 REINFORCE 策略，仅用于快速冒烟测试。

    状态：已由 ActorCriticAgent / PPOAgent 取代，但保留用于 GUI 一键测试。
    入口：tools/fuzz/run_selector_fuzz.py --selector minimal_rl

    ── 与正式 RL 方法（A2C / PPO）的关键差异 ──
    ┌──────────────────┬─────────────────────┬─────────────────────────────┐
    │ 方面               │ MinimalRLSelector   │ ActorCriticAgent / PPOAgent │
    ├──────────────────┼─────────────────────┼─────────────────────────────┤
    │ 网络               │ _PolicyNet（32维躯干）│ build_actor_critic（64维） │
    │ 动作头              │ 6 个（无 mutator_id  │ 8 个（含 mutator_id +      │
    │                    │  / intensity）       │  intensity 头）             │
    │ 训练算法            │ 纯 REINFORCE         │ A2C 或 PPO（带 critic）     │
    │                    │ loss = -log_prob * r │ loss = 策略损失 + 价值损失   │
    │ value baseline     │ 无                   │ 有（带独立 value 头）        │
    │ anti-collapse      │ 无                   │ 有（EMA 惩罚 + 多样性奖励）  │
    │ 变异器支持           │ 仅随机附加           │ 策略直接学习选 mutator       │
    │ 正式训练管线使用     │ ❌ 否                │ ✅ 是（train_rl.py --algo） │
    └──────────────────┴─────────────────────┴─────────────────────────────┘

    它不是一个"base"，而是最早的 RL 原型。后面 A2C 和 PPO 是完全重写的，
    网络结构、动作空间、训练算法都不同。保留它只是为了能快速跑 --budget 20
    冒烟验证训练管线没坏。
    """
    name = "minimal_rl"

    def __init__(self, *, budget: int, train: bool = False, device: str = "cpu",
                 checkpoint: Optional[str] = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.budget = int(budget)
        self.train = bool(train)
        self.device_name = device
        self.checkpoint = checkpoint
        self.episodes_trained = 0
        self.last_train_info: Dict[str, Any] = {}
        self._available = False
        self._unavailable_reason = ""
        self._pending_log_prob = None
        self._torch = None
        self._categorical = None
        self._model = None
        self._optimizer = None
        self._init_torch()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def unavailable_reason(self) -> str:
        return self._unavailable_reason

    def _init_torch(self) -> None:
        try:
            import torch
            from torch.distributions import Categorical
        except Exception as exc:
            self._unavailable_reason = f"torch missing: {exc}"
            return
        self._torch = torch
        self._categorical = Categorical
        try:
            self.device = torch.device(self.device_name)
            self._model = _PolicyNet(input_dim=SELECTOR_FEATURE_DIM)
            self._model.to(self.device)
            self._optimizer = torch.optim.Adam(self._model.parameters(), lr=3e-3)
            if self.checkpoint:
                ckpt = torch.load(self.checkpoint, map_location=self.device)
                self._model.load_state_dict(ckpt["model_state"])
            self._available = True
        except Exception as exc:
            self._unavailable_reason = f"minimal_rl init failed: {exc}"

    def select(self, index: int, corpus: CorpusSelection,
               state: RewardState) -> tuple[Any, EpisodeAction]:
        """⚠️ 早期原型：只用 6 个动作头（无 mutator_id / intensity），纯 REINFORCE 训练。
        正式训练请用 ActorCriticAgent（--algo actor_critic）或 PPOAgent（--algo ppo）。"""
        if not self.available:
            raise RuntimeError(self.unavailable_reason)
        torch = self._torch


        features = torch.tensor(
            state.to_features(budget=self.budget, corpus_size=len(corpus.seeds)),
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)


        heads = self._model(features)
        layer_idx, lp_layer = _sample_head(heads["layer"], self._categorical)
        bucket_idx, lp_bucket = _sample_head(heads["seed_bucket"], self._categorical)
        kind_idx, lp_kind = _sample_head(heads["kind"], self._categorical)
        horizon_idx, lp_horizon = _sample_head(heads["horizon"], self._categorical)
        amplitude_idx, lp_amp = _sample_head(heads["amplitude"], self._categorical)
        oracle_idx, lp_oracle = _sample_head(heads["oracle"], self._categorical)
        self._pending_log_prob = lp_layer + lp_bucket + lp_kind + lp_horizon + lp_amp + lp_oracle

        layer = LAYER_CHOICES[layer_idx % len(LAYER_CHOICES)]
        seed = self._select_seed(index, corpus, preferred_layer=layer,
                     seed_bucket=bucket_idx)
        horizon = max(int(self.horizon * HORIZON_MULTIPLIERS[horizon_idx]), 1)
        action = EpisodeAction(
            seed_id=seed.seed_id,
            seed_layer=seed.layer,
            trajectory_kind=TRAJECTORY_KINDS[kind_idx % len(TRAJECTORY_KINDS)],
            horizon=horizon,
            amplitude=AMPLITUDE_BUCKETS[amplitude_idx % len(AMPLITUDE_BUCKETS)],
            frequency=self.rng.choice(FREQUENCY_BUCKETS),
            actuator_index=self.rng.randrange(0, 4),
            random_seed=self.rng.randrange(1_000_000),
            oracle_filter=ORACLE_FILTERS[oracle_idx % len(ORACLE_FILTERS)],
            extra={
                "selector": self.name,
                "layer_action": layer,
                "seed_bucket": bucket_idx,
                "seed_source": source_from_seed(seed, corpus.parents),
            },
        )
        _maybe_attach_mutation(action, seed, self.rng, enabled=self.mutation_enabled)
        return self._finalize_action_seed(seed, action, corpus)

    def observe(self, action: EpisodeAction, result: Any,
                reward_info: Dict[str, Any]) -> None:
        self.last_train_info = {"reward": float(reward_info.get("reward", 0.0))}
        if not self.train or self._pending_log_prob is None:
            return
        torch = self._torch
        reward = torch.tensor(float(reward_info.get("reward", 0.0)),
                              dtype=torch.float32, device=self.device)
        loss = -(self._pending_log_prob * reward)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()
        self.episodes_trained += 1
        self.last_train_info = {
            "reward": float(reward.item()),
            "loss": float(loss.detach().cpu().item()),
            "episodes_trained": self.episodes_trained,
        }
        self._pending_log_prob = None

    def close(self, out_dir: Path) -> None:
        if not self.available:
            return
        out_dir.mkdir(parents=True, exist_ok=True)
        torch = self._torch
        if torch is None:
            return
        path = out_dir / "policy.pt"
        torch.save({
            "model_state": self._model.state_dict(),
            "episodes_trained": self.episodes_trained,
            "selector_state": self.state_dict(),
        }, path)
        state = self.state_dict()
        state["saved_checkpoint"] = str(path)
        (out_dir / "policy.json").write_text(
            json.dumps(state, indent=2),
            encoding="utf-8",
        )

    def state_dict(self) -> Dict[str, Any]:
        d = super().state_dict()
        d.update({
            "available": self.available,
            "train": self.train,
            "device": self.device_name,
            "episodes_trained": self.episodes_trained,
            "checkpoint": self.checkpoint,
            "last_train_info": dict(self.last_train_info),
        })
        if not self.available:
            d["unavailable_reason"] = self.unavailable_reason
        return d


def make_selector(name: str, **kwargs: Any) -> BaseSelector:
    if name == "random":
        return RandomSelector(**kwargs)
    if name == "rule":
        return RuleSelector(**kwargs)
    if name == "weighted":
        return WeightedSelector(**kwargs)
    if name == "minimal_rl":
        return MinimalRLSelector(**kwargs)
    raise ValueError(f"unknown selector: {name}")


def _available_layers(corpus: CorpusSelection) -> List[str]:
    layers = sorted({seed.layer for seed in corpus.seeds})
    return layers or ["actor"]



def _choose_seed(corpus: CorpusSelection, rng: random.Random, *,
                 layer: Optional[str], seed_bucket: Optional[int] = None,
                 usage_counts: Optional[Counter[str]] = None,
                 layer_use_counts: Optional[Counter[str]] = None,
                 source_use_counts: Optional[Counter[str]] = None,
                 index: Optional[int] = None) -> Any:
    """按“先筛候选、再加权抽样”的流程选出一个 seed。

    这个函数做的事情可以分成四步：
    1. 先决定本轮优先从哪一层里选 seed；
    2. 再按 seed_bucket 缩小候选范围；
    3. 尽量避开已经被重复使用太多次的 seed；
    4. 在剩下的候选里做一次带权随机抽样，返回最终 seed。

    """
    usage_counts = usage_counts or Counter()
    layer_use_counts = layer_use_counts or Counter()
    source_use_counts = source_use_counts or Counter()
    # 先确定本轮优先使用的 layer；如果外部给了偏好，会优先参考这个偏好。
    selected_layer = _policy_layer_choice(
        corpus,
        rng,
        preferred_layer=layer,
        layer_use_counts=layer_use_counts,
        index=index,
    )
    # 第一轮筛选：只保留目标 layer 里的 seed。
    # 如果这一层没有可用 seed，就退回到整个 corpus，避免直接选空。
    candidates = [s for s in corpus.seeds if s.layer == selected_layer]
    if not candidates:
        candidates = list(corpus.seeds)

    if seed_bucket is not None and candidates:
        # 第二轮筛选：只保留落在指定 bucket 里的 seed。
        # _stable_bucket(seed_id) 会把同一个 seed_id 稳定映射到固定桶中，
        # 这样每次传入同样的 seed_bucket，都能筛出同一组 seed。
        bucketed = [
            seed for seed in candidates
            if _stable_bucket(seed.seed_id) == seed_bucket % SEED_BUCKETS
        ]
        # 只有筛完之后确实还有候选，才真正缩小范围；
        # 否则保留原 candidates，避免 bucket 过严导致无 seed 可选。
        if bucketed:
            candidates = bucketed
    # 第三轮筛选：尽量少用已经重复过多次的 seed。
    candidates = _reuse_limited_candidates(corpus, candidates, usage_counts)
    # 最后一步不是“取第一个”，而是在候选里按权重随机抽一个。
    # 权重会综合考虑 seed 的复用次数和 source 的重复程度。
    return _weighted_seed_candidate(corpus, rng, candidates, usage_counts,
                                    source_use_counts)


def _policy_layer_choice(corpus: CorpusSelection, rng: random.Random, *,
                         preferred_layer: Optional[str],
                         layer_use_counts: Counter[str],
                         index: Optional[int]) -> str:
    available = _available_layers(corpus)
    if preferred_layer in available and not _layer_balance_enabled(corpus):
        return str(preferred_layer)
    ratios = _layer_ratios(corpus)
    if not ratios:
        if preferred_layer in available:
            return str(preferred_layer)
        return rng.choice(available)
    ratios = {layer: ratio for layer, ratio in ratios.items() if layer in available}
    if not ratios:
        if preferred_layer in available:
            return str(preferred_layer)
        return rng.choice(available)
    total_seen = int(sum(layer_use_counts.values()))
    if index is not None:
        total_seen = max(total_seen, int(index))
    target_total = total_seen + 1
    deficits = {
        layer: max(float(ratio) * target_total - layer_use_counts.get(layer, 0), 0.0)
        for layer, ratio in ratios.items()
    }
    if preferred_layer in ratios and deficits.get(str(preferred_layer), 0.0) > 0:
        return str(preferred_layer)
    positive = {layer: val for layer, val in deficits.items() if val > 0}
    if positive:
        return _weighted_choice(rng, list(positive.keys()), positive)
    if preferred_layer in available:
        return str(preferred_layer)
    return _weighted_choice(rng, list(ratios.keys()), ratios)


def _layer_ratios(corpus: CorpusSelection) -> Dict[str, float]:
    raw = (corpus.policy_summary or {}).get("layer_budget_ratios") or {}
    if not isinstance(raw, dict):
        return {}
    out: Dict[str, float] = {}
    for layer, value in raw.items():
        try:
            fval = float(value)
        except Exception:
            continue
        if fval > 0:
            out[str(layer)] = fval
    total = sum(out.values())
    if total > 0:
        out = {key: val / total for key, val in out.items()}
    return out


def _layer_balance_enabled(corpus: CorpusSelection) -> bool:
    summary = corpus.policy_summary or {}
    return bool(summary.get("layer_balance") or summary.get("layer_budget_ratios"))


def _reuse_limited_candidates(corpus: CorpusSelection, candidates: List[Any],
                              usage_counts: Counter[str]) -> List[Any]:
    summary = corpus.policy_summary or {}
    max_reuse = int(summary.get("max_reuse_per_model_seed") or 0)
    if summary.get("prefer_unseen_seed_within_layer"):
        unseen = [
            seed for seed in candidates
            if usage_counts.get(model_seed_id(seed, corpus.parents), 0) == 0
        ]
        if unseen:
            return unseen
    if max_reuse > 0:
        under_cap = [
            seed for seed in candidates
            if usage_counts.get(model_seed_id(seed, corpus.parents), 0) < max_reuse
        ]
        if under_cap:
            return under_cap
    return candidates


def _weighted_seed_candidate(corpus: CorpusSelection, rng: random.Random,
                             candidates: List[Any],
                             usage_counts: Counter[str],
                             source_use_counts: Counter[str]) -> Any:
    if not candidates:
        raise ValueError("no candidate seeds available")
    summary = corpus.policy_summary or {}
    penalty = float(summary.get("per_seed_reuse_penalty") or 0.0)
    duplicate_source_downweight = bool(
        summary.get("duplicate_source_downweight") or summary.get("source_balance")
    )
    sentinel_sources = set(summary.get("sentinel_sources") or [])
    weights: Dict[str, float] = {}
    for idx, seed in enumerate(candidates):
        mid = model_seed_id(seed, corpus.parents)
        src = source_from_seed(seed, corpus.parents)
        weight = 1.0
        if penalty > 0:
            weight /= (1.0 + penalty * usage_counts.get(mid, 0))
        if duplicate_source_downweight:
            weight /= (1.0 + 0.05 * source_use_counts.get(src, 0))
        if src in sentinel_sources:
            weight *= 0.35
        weights[str(idx)] = max(weight, 0.001)
    choice_idx = int(_weighted_choice(rng, list(weights.keys()), weights))
    return candidates[choice_idx]


def _stable_bucket(seed_id: str) -> int:
    digest = hashlib.blake2s(seed_id.encode("utf-8"), digest_size=2).hexdigest()
    return int(digest, 16) % SEED_BUCKETS


def _weighted_choice(rng: random.Random, choices: Sequence[str],
                     weights: Dict[str, float]) -> str:
    total = sum(max(float(weights.get(choice, 1.0)), 0.001) for choice in choices)
    pick = rng.uniform(0.0, total)
    acc = 0.0
    for choice in choices:
        acc += max(float(weights.get(choice, 1.0)), 0.001)
        if pick <= acc:
            return choice
    return choices[-1]


def _sample_head(logits: Any, categorical_cls: Any) -> Tuple[int, Any]:
    dist = categorical_cls(logits=logits.squeeze(0))
    sample = dist.sample()
    return int(sample.item()), dist.log_prob(sample)


def _maybe_attach_mutation(action: EpisodeAction, seed: Any, rng: random.Random,
                           *, enabled: bool) -> None:
    if not enabled or isinstance(seed, OpenEnvSeed):
        return
    # Use the full registry so random/weighted baselines share the same action
    # space as actor_critic. Each candidate is filtered through
    # ``valid_intensity_modes`` (registry + physical whitelist); mutators with
    # no legal modes after filtering are skipped from the pool. We also
    # consult the per-seed applicability mask so we don't waste budget on
    # mutators that the current model structurally cannot accept (e.g.
    # ``TENDON_ADD`` on a model with no hinge joints).
    mask = applicable_mutator_ids(seed)
    candidates = []
    for mut in all_mutators():
        if mask is not None and mut.id not in mask:
            continue
        modes = valid_intensity_modes(mut.id)
        if modes:
            candidates.append((mut, modes))
    if not candidates:
        return
    mut, modes = rng.choice(candidates)
    action.mutator_id = mut.id
    action.intensity = rng.choice(modes)


def _rule_kinds(seed: Any, strategy: str) -> List[str]:
    if strategy == "conservative":
        if isinstance(seed, TrajectorySeed):
            return [seed.action_sequence_spec.get("kind", "zero_control")]
        return ["zero_control", "single_actuator_sweep"]
    if strategy == "stress":
        return ["random_control", "sinusoidal_control", "push_like"]
    if isinstance(seed, ActorSeed):
        sid = seed.seed_id.lower()
        if any(k in sid for k in ("ant", "humanoid", "cheetah", "walker", "dog", "quadruped")):
            return ["sinusoidal_control", "single_actuator_sweep"]
        if any(k in sid for k in ("arm", "panda", "iiwa", "ur5", "franka", "robot", "hand")):
            return ["single_actuator_sweep", "grasp_lift_like"]
        return ["random_control"]
    if isinstance(seed, SyntheticSceneSeed):
        nprops = len(seed.placement_config.get("props", []) if seed.placement_config else [])
        tmpl = (seed.template_name or "").lower()
        if "clutter" in tmpl or nprops >= 2:
            return ["push_like", "random_control"]
        if "ramp" in tmpl or "obstacle" in tmpl:
            return ["sinusoidal_control"]
        return ["random_control"]
    if isinstance(seed, OpenEnvSeed):
        return ["random_control"]
    if isinstance(seed, TrajectorySeed):
        return [seed.action_sequence_spec.get("kind", "random_control")]
    return ["random_control"]


def _rule_action_for_type(rule_type: str, seed: Any, rng: random.Random, *,
                          horizon: int, strategy: str, seed_source: str) -> EpisodeAction:
    base = {
        "seed_id": seed.seed_id,
        "seed_layer": seed.layer,
        "actuator_index": rng.randrange(0, 4),
        "random_seed": rng.randrange(1_000_000),
        "extra": {
            "selector": "rule",
            "strategy": strategy,
            "rule_type": rule_type,
            "seed_source": seed_source,
        },
    }
    if rule_type == "high_contact_stress":
        return EpisodeAction(
            **base,
            trajectory_kind="push_like" if not isinstance(seed, TrajectorySeed) else "random_control",
            horizon=max(int(horizon * 2), 2),
            amplitude=1.0,
            frequency=rng.uniform(0.5, 2.0),
            oracle_filter=["finite_state", "instability", "contact_force"],
        )
    if rule_type == "solver_option_stress":
        return EpisodeAction(
            **base,
            trajectory_kind="random_control",
            horizon=max(int(horizon), 1),
            amplitude=0.6,
            frequency=rng.uniform(0.5, 2.0),
            solver_profile={"timestep": 0.004, "integrator": "RK4", "iterations": 5},
            oracle_filter=["finite_state", "instability", "sensor_reward"],
        )
    if rule_type == "control_magnitude_stress":
        return EpisodeAction(
            **base,
            trajectory_kind="sinusoidal_control",
            horizon=max(int(horizon), 1),
            amplitude=1.0,
            frequency=3.0,
            oracle_filter=["finite_state", "instability", "sensor_reward"],
        )
    if rule_type == "reset_replay_stress":
        return EpisodeAction(
            **base,
            trajectory_kind="reset_replay",
            horizon=max(int(horizon), 1),
            amplitude=0.0,
            frequency=1.0,
            reset_repeats=3,
            oracle_filter=["finite_state", "reset_repro"],
        )
    kind = _rule_kinds(seed, strategy)[0]
    if isinstance(seed, TrajectorySeed):
        kind = seed.action_sequence_spec.get("kind", kind)
    return EpisodeAction(
        **base,
        trajectory_kind=kind,
        horizon=max(int(horizon), 1),
        amplitude=_rule_amplitude(strategy, rng),
        frequency=rng.uniform(0.5, 2.0),
        solver_profile=_layer_aware_solver(seed),
        oracle_filter=None,
    )


def _rule_mutation_choice(seed: Any, strategy: str, rng: random.Random,
                          *, rule_type: str = "layer_aware_stress") -> Tuple[str, str]:
    choices = _rule_mutation_choices(seed, strategy, rule_type=rule_type)
    # Apply per-seed applicability mask so rule baselines no longer waste
    # budget on structurally inapplicable mutators (e.g. TENDON_ADD on a
    # tendon-free model). The mask is None when the seed has no resolvable
    # XML, in which case we permit all mutators (fail-open).
    mask = applicable_mutator_ids(seed)
    if mask is not None:
        filtered = [(mid, mode) for (mid, mode) in choices if mid in mask]
        if filtered:
            choices = filtered
    mut_id, fallback_mode = rng.choice(choices)
    # Apply the same physical-mode whitelist used by every other selector so
    # rule baselines share the same legal action space. If the heuristic's
    # preferred mode is whitelisted away, fall back to the first legal mode.
    modes = valid_intensity_modes(mut_id)
    if not modes:
        # Mutator was fully whitelisted out; fall back to NO_MUTATION rather
        # than emitting an unrunnable directive.
        return NO_MUTATION_LABEL, ""
    mode = fallback_mode if fallback_mode in modes else modes[0]
    return mut_id, mode


# Curated primary candidates per rule_type. Each tuple stays as the rule
# baseline's heuristic bias; the full 23-mutator registry tail is appended
# (with low weight) so rule and actor_critic/random/weighted share the same
# physical action space (coverage 23/23).
_RULE_PRIMARY_CHOICES: Dict[str, List[Tuple[str, str]]] = {
    "high_contact_stress": [
        ("MUTATE_CONTACT_MARGIN", "small"),
        ("MUTATE_FRICTION", "low"),
        ("MUTATE_SOLREF_SOLIMP", "stiff"),
        ("MUTATE_GEOM_SIZE", "large"),
        ("MUTATE_TIMESTEP", "large"),
        ("MUTATE_SOLVER_ITER", "low_5"),
    ],
    "solver_option_stress": [
        ("MUTATE_TIMESTEP", "large"),
        ("MUTATE_SOLVER_ITER", "low_5"),
        ("MUTATE_INTEGRATOR", "RK4"),
    ],
    "control_magnitude_stress": [
        ("SET_CTRL_RUNTIME", "over_clip"),
        ("SET_QVEL_RUNTIME", "large"),
        ("ACTUATOR_MUTATE_RANGE", "narrow"),
    ],
    "reset_replay_stress": [
        ("SET_QPOS_RUNTIME", "small"),
        ("SET_QVEL_RUNTIME", "small"),
        ("MUTATE_SOLVER_ITER", "low_5"),
        ("MUTATE_TIMESTEP", "small"),
    ],
    "layer_aware_stress": [],
}
# Weight multiplier for primary curated entries vs the registry tail. Each
# primary entry is duplicated ``_RULE_PRIMARY_WEIGHT`` times in the choice
# pool, so the heuristic bias dominates while every other mutator still
# gets sampled occasionally (driving coverage to 23/23 like RL/random).
_RULE_PRIMARY_WEIGHT = 4


def _rule_mutation_choices(seed: Any, strategy: str,
                           *, rule_type: str = "layer_aware_stress") -> List[Tuple[str, str]]:
    if isinstance(seed, OpenEnvSeed):
        return [("SET_CTRL_RUNTIME", "mid"), ("SET_QVEL_RUNTIME", "small")]
    primary = list(_RULE_PRIMARY_CHOICES.get(rule_type, ()))
    # Seed-id heuristic priors for the default ``layer_aware_stress`` rule,
    # preserved from the pre-expansion baseline so legacy expectations hold.
    if rule_type == "layer_aware_stress":
        if strategy == "conservative":
            primary = [("MUTATE_SOLVER_ITER", "default"), ("MUTATE_INTEGRATOR", "RK4")]
        elif strategy == "stress":
            primary = [
                ("MUTATE_TIMESTEP", "small"),
                ("MUTATE_TIMESTEP", "large"),
                ("SET_QVEL_RUNTIME", "large"),
                ("SET_CTRL_RUNTIME", "over_clip"),
            ]
        else:
            sid = str(getattr(seed, "seed_id", "")).lower()
            if any(k in sid for k in ("humanoid", "cheetah", "walker", "dog", "quadruped", "ant")):
                primary = [("MUTATE_TIMESTEP", "large"), ("SET_QVEL_RUNTIME", "large")]
            elif any(k in sid for k in ("arm", "panda", "iiwa", "ur5", "franka", "robot", "hand")):
                primary = [("MUTATE_SOLVER_ITER", "low_5"), ("SET_CTRL_RUNTIME", "over_clip")]
            else:
                primary = [("MUTATE_TIMESTEP", "small"), ("MUTATE_INTEGRATOR", "RK4")]
    # Full-registry tail (one default-legal mode per mutator) so the rule
    # baseline shares the same 23-mutator action space as the RL methods.
    tail: List[Tuple[str, str]] = []
    for mid in MUTATOR_IDS:
        modes = valid_intensity_modes(mid)
        if modes:
            tail.append((mid, modes[0]))
    return list(primary) * _RULE_PRIMARY_WEIGHT + tail


def _layer_aware_solver(seed: Any) -> Dict[str, Any]:
    if isinstance(seed, SyntheticSceneSeed):
        return {"iterations": 8}
    if isinstance(seed, TrajectorySeed):
        return {"integrator": "RK4"}
    if isinstance(seed, ActorSeed):
        return {"timestep": 0.002}
    return {}


def _rule_amplitude(strategy: str, rng: random.Random) -> float:
    if strategy == "conservative":
        return rng.uniform(0.05, 0.3)
    if strategy == "stress":
        return rng.uniform(0.5, 1.0)
    return rng.uniform(0.3, 0.9)


class _PolicyNet:  # replaced by a torch module at runtime
    def __new__(cls, input_dim: int):
        import torch
        import torch.nn as nn

        class PolicyNet(nn.Module):
            def __init__(self, in_dim: int):
                super().__init__()
                self.trunk = nn.Sequential(
                    nn.Linear(in_dim, 32),
                    nn.Tanh(),
                    nn.Linear(32, 32),
                    nn.Tanh(),
                )
                self.layer = nn.Linear(32, len(LAYER_CHOICES))
                self.seed_bucket = nn.Linear(32, SEED_BUCKETS)
                self.kind = nn.Linear(32, len(TRAJECTORY_KINDS))
                self.horizon = nn.Linear(32, len(HORIZON_MULTIPLIERS))
                self.amplitude = nn.Linear(32, len(AMPLITUDE_BUCKETS))
                self.oracle = nn.Linear(32, len(ORACLE_FILTERS))

            def forward(self, x):
                z = self.trunk(x)
                return {
                    "layer": self.layer(z),
                    "seed_bucket": self.seed_bucket(z),
                    "kind": self.kind(z),
                    "horizon": self.horizon(z),
                    "amplitude": self.amplitude(z),
                    "oracle": self.oracle(z),
                }

        return PolicyNet(input_dim)
