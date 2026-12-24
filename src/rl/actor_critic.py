"""Basic shared-trunk actor-critic policy for selector-loop RL smoke training.

The policy reuses the same multi-head action layout as ``MinimalRLSelector``
(layer / seed_bucket / trajectory_kind / horizon_bucket / amplitude_bucket /
oracle_filter) and is wired through the existing :class:`RewardCalculator`,
:class:`RewardState`, :class:`SelectorObservation`, :class:`EpisodeAction`,
:class:`EpisodeLogger`, and :func:`episode_signature` contracts. It does not
introduce a parallel runner, reward, or logging schema.

This module is intentionally a small **A2C / actor-critic smoke** trainer:
it operates with single-step rollout buffers (one selector decision per
runner episode) and is suitable for short budgets (~50-200 episodes) on
either CPU or a single CUDA device. It is not a formal PPO implementation
and must not be advertised as such.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional, Tuple

from .contracts import SELECTOR_FEATURE_DIM
from .selectors import (
    AMPLITUDE_BUCKETS,
    FREQUENCY_BUCKETS,
    HORIZON_MULTIPLIERS,
    INTENSITY_BUCKETS,
    LAYER_CHOICES,
    NO_MUTATION_LABEL,
    ORACLE_FILTERS,
    READINESS_MUTATOR_IDS,
    SEED_BUCKETS,
    TRAJECTORY_KINDS,
    _choose_seed,
    applicable_mutator_ids,
    normalize_oracle_mode,
    seed_supports_mutation,
    valid_intensity_modes,
)
from .actions import EpisodeAction
from ..baselines.corpus import (
    model_seed_id,
    model_seed_path,
    seed_type,
    source_from_seed,
    trajectory_subtype,
)


# ── 策略网络的动作空间布局 ──────────────────────────────────────────────────
# 这是整个 actor-critic 策略的核心定义：把上层的离散动作常量包装成 8 个"头"，
# 每个头对应神经网络的一个输出层。训练时，8 个头共享同一个特征提取器（trunk），
# 每个头独立地从 64 维隐层输出 logits，再通过 Categorical 分布采样。
#
# 8 个头的含义（按顺序）：
# ┌──────────────────┬──────────┬────────────────────────────────────────┐
# │ 头名              │ 输出维度 │ 控制什么                               │
# ├──────────────────┼──────────┼────────────────────────────────────────┤
# │ layer            │ 4        │ 从哪层 seed 里选测试用例（L0-L3）      │
# │ seed_bucket      │ 4        │ 把 seed 分桶，轮流选                   │
# │ trajectory_kind  │ 6        │ 用哪种动作模式（零/随机/正弦/单电机等） │
# │ horizon_bucket   │ 3        │ 跑多少步（0.5x / 1x / 2x 时长）       │
# │ amplitude_bucket │ 4        │ 电机输出幅度（0 / 0.2 / 0.5 / 0.9）    │
# │ oracle_filter    │ 6        │ 跑完后检查哪些异常（全开/只崩溃/只碰撞…）│
# │ mutator_id       │ 24       │ 选哪个变异算子（0=不变异，其余23个可选） │
# │ intensity        │ 动态     │ 变异强度档次（根据 whitelist 自适应）    │
# └──────────────────┴──────────┴────────────────────────────────────────┘
#
# 注意：当 oracle_mode="all" 时，oracle_filter 头会被跳过（active_head_specs 排除它）。
# 这是为避免 RL 在"全开"模式下还要浪费一个头去选 oracle 子集。
HEAD_SPECS: Tuple[Tuple[str, int], ...] = (
    ("layer", len(LAYER_CHOICES)),
    ("seed_bucket", SEED_BUCKETS),
    ("trajectory_kind", len(TRAJECTORY_KINDS)),
    ("horizon_bucket", len(HORIZON_MULTIPLIERS)),
    ("amplitude_bucket", len(AMPLITUDE_BUCKETS)),
    ("oracle_filter", len(ORACLE_FILTERS)),
    ("mutator_id", len(READINESS_MUTATOR_IDS)),
    ("intensity", INTENSITY_BUCKETS),
)
POLICY_SCHEMA = "actor_critic_operator_v5"  # bumped 2026-05-31: SELECTOR_FEATURE_DIM 18->24 (non-stationarity awareness features)
_TORCH_THREAD_LIMIT_APPLIED = False


def _apply_torch_thread_limit(torch_module: Any) -> None:
    global _TORCH_THREAD_LIMIT_APPLIED
    if _TORCH_THREAD_LIMIT_APPLIED:
        return
    raw = (
        os.environ.get("MUFUZZ_WORKER_THREAD_LIMIT")
        or os.environ.get("TORCH_NUM_THREADS")
    )
    try:
        limit = int(raw) if raw is not None else 0
    except ValueError:
        limit = 0
    if limit <= 0:
        _TORCH_THREAD_LIMIT_APPLIED = True
        return
    try:
        torch_module.set_num_threads(limit)
    except Exception:
        pass
    try:
        torch_module.set_num_interop_threads(limit)
    except Exception:
        pass
    _TORCH_THREAD_LIMIT_APPLIED = True


def active_head_specs(oracle_mode: str) -> Tuple[Tuple[str, int], ...]:
    mode = normalize_oracle_mode(oracle_mode)
    if mode == "all":
        return tuple(item for item in HEAD_SPECS if item[0] != "oracle_filter")
    return HEAD_SPECS


def resolve_device(requested: str) -> Tuple[str, str]:
    """Return ``(requested, used)`` device strings, honoring ``auto``.

    MuJoCo rollout always runs on CPU; only the policy/value network is
    placed on the resolved device.
    """
    import torch
    _apply_torch_thread_limit(torch)

    req = (requested or "auto").lower()
    if req == "auto":
        used = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        used = req
        if used.startswith("cuda") and not torch.cuda.is_available():
            used = "cpu"
    return req, used


def build_actor_critic(input_dim: int = SELECTOR_FEATURE_DIM) -> Any:
    """构建 Actor-Critic 神经网络。

    网络结构（中文版）：
    ┌──────────────────────────────────────────────────┐
    │ 输入：state 特征向量 (input_dim 维，默认 24)      │
    │   ↓                                              │
    │ 共享躯干（trunk）：Linear(24→64) → Tanh           │
    │                  → Linear(64→64) → Tanh          │
    │   ↓                    ↓                         │
    │  actor 分支            critic 分支                │
    │  8 个头各输出          Linear(64→1)               │
    │  logits（维度 =        → 输出 value 预测值         │
    │  HEAD_SPECS 中          （用于计算 advantage）     │
    │  定义的各头大小）                                 │
    └──────────────────────────────────────────────────┘

    actor 和 critic 共享同一个 trunk（躯干），这样特征学习是共享的。
    - actor: 输出 8 组 logits，分别对应 8 个动作头，每个头从 Categorical 分布采样
    - critic: 输出一个标量 value，估计当前状态的"好坏"（预期未来回报）
    """
    import torch
    import torch.nn as nn
    _apply_torch_thread_limit(torch)

    class ActorCriticNet(nn.Module):
        def __init__(self, in_dim: int):
            super().__init__()
            # ── 共享躯干：两层全连接 + Tanh 激活 ──
            # 类似一个"通用观察器"：把原始特征提纯为 64 维隐空间表示。
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
            )
            # ── 8 个 actor 头：ModuleDict 让每个头独立定义 ──
            # ModuleDict 的好处是可以用 name 来索引，比如 self.heads["layer"]。
            self.heads = nn.ModuleDict({
                name: nn.Linear(64, dim) for name, dim in HEAD_SPECS
            })
            # ── 1 个 critic 头：输出标量 value ──
            self.value = nn.Linear(64, 1)

        def forward(self, x):
            z = self.trunk(x)                                      # 共享特征
            logits = {name: self.heads[name](z) for name, _ in HEAD_SPECS}  # 8 组 logits
            value = self.value(z).squeeze(-1)                      # 标量 value
            return logits, value

    return ActorCriticNet(int(input_dim))


@dataclass
class RolloutSample:
    obs: List[float]
    actions: Dict[str, int]
    log_prob: float
    value: float
    reward: float
    entropy: float
    fallback: bool = False


@dataclass
class RolloutBuffer:
    samples: List[RolloutSample] = field(default_factory=list)

    def add(self, sample: RolloutSample) -> None:
        self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def clear(self) -> None:
        self.samples.clear()


class ActorCriticAgent:
    """Smoke A2C trainer with multi-head policy and a value baseline."""

    def __init__(
        self,
        *,
        device: str = "auto",
        lr: float = 3e-3,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 1.0,
        update_interval: int = 8,
        checkpoint: Optional[str] = None,
        normalize_reward: bool = False,
        reward_norm_momentum: float = 0.99,
        reward_clip: float = 10.0,
        entropy_min: float = 0.0,
        entropy_anneal: float = 0.0,
        deterministic_seed: Optional[int] = None,
        oracle_mode: str = "adaptive",
        # ---- anti-collapse (A2) ----
        # EMA-based per-mutator frequency tracking. When the EMA selection
        # frequency for a mutator exceeds ``mutator_freq_threshold``, subtract
        # ``mutator_freq_penalty * (ema - threshold)`` from that mutator's
        # logit at sampling time. Set ``mutator_freq_penalty=0`` to disable
        # (default off, preserves prior behaviour).
        mutator_freq_ema_momentum: float = 0.995,
        mutator_freq_threshold: float = 0.18,
        mutator_freq_penalty: float = 0.0,
        # Per-batch diversity bonus on the mutator_id head: maximise entropy
        # of the mean policy distribution across the batch (Shannon entropy
        # of column-averaged probs). 0 disables.
        mutator_diversity_coef: float = 0.0,
    ) -> None:
        import torch
        from torch.distributions import Categorical

        if deterministic_seed is not None:
            torch.manual_seed(int(deterministic_seed))
            try:
                torch.cuda.manual_seed_all(int(deterministic_seed))
            except Exception:
                pass
        self.device_requested, self.device_used = resolve_device(device)
        self.torch = torch
        self.Categorical = Categorical
        self.device = torch.device(self.device_used)
        self.lr = float(lr)
        self.value_coef = float(value_coef)
        self.entropy_coef = float(entropy_coef)
        self.entropy_min = float(entropy_min)
        self.entropy_anneal = float(entropy_anneal)
        self.max_grad_norm = float(max_grad_norm)
        self.update_interval = max(int(update_interval), 1)
        self.normalize_reward = bool(normalize_reward)
        self.oracle_mode = normalize_oracle_mode(oracle_mode)
        self._active_head_specs = active_head_specs(self.oracle_mode)
        self.reward_norm_momentum = float(reward_norm_momentum)
        self.reward_clip = float(reward_clip)
        self._reward_running_mean = 0.0
        self._reward_running_var = 1.0
        self._reward_running_count = 0
        # Anti-collapse knobs.
        self.mutator_freq_ema_momentum = float(mutator_freq_ema_momentum)
        self.mutator_freq_threshold = float(mutator_freq_threshold)
        self.mutator_freq_penalty = float(mutator_freq_penalty)
        self.mutator_diversity_coef = float(mutator_diversity_coef)
        self._mutator_id_ema = None  # lazily created torch tensor of len 24

        self.model = build_actor_critic(SELECTOR_FEATURE_DIM).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.buffer = RolloutBuffer()
        self.episodes_trained = 0
        self.episodes_selected = 0
        self.model_seed_use_counts: Counter[str] = Counter()
        self.layer_use_counts: Counter[str] = Counter()
        self.source_use_counts: Counter[str] = Counter()
        self.last_train_info: Dict[str, Any] = {}
        self.checkpoint_loaded_from: Optional[str] = None
        self.deterministic_seed = deterministic_seed
        # A1: per-episode raw-policy vs guard-demoted vs no-mutation accounting.
        # Keys:
        #   policy_raw_kept              : policy sampled a real mutator and it survived all guards
        #   policy_chose_no_mutation     : policy itself picked NO_MUTATION_LABEL
        #   guard_disabled_by_caller     : caller passed mutation_enabled=False
        #   guard_seed_no_support        : seed_supports_mutation()=False
        #   guard_not_applicable_for_seed: registry mask excluded the chosen mutator
        #   guard_no_legal_intensity     : registry returned empty intensity mode list
        self.selection_stats: Counter[str] = Counter()
        if checkpoint:
            self.load_checkpoint(checkpoint)

    # ------------------------------------------------------------------
    # 动作采样（select_action）—— 策略如何做出一次决策
    # ------------------------------------------------------------------
    def select_action(self, features: List[float], rng, corpus, horizon: int,
                      *, mutation_enabled: bool = True
                      ) -> Tuple[Any, EpisodeAction, Dict[str, Any]]:
        """策略的核心：观察当前状态，输出一个完整的 fuzz 测试配置。

        整个流程分 5 步，可以这样理解：

        第一步【前向传播】：把状态特征喂给神经网络
          state → trunk → 8 组 logits + value

        第二步【采样 8 个离散动作】：
          对每个头，把 logits 转为概率（Categorical 分布），随机采样一个索引。
          - log_prob：log(π(a|s))，用于后续训练更新梯度
          - entropy：熵，用于鼓励探索（越大越随机）
          - 同时可选地对 mutator_id 头施加 EMA 频率惩罚，防止过拟合某几个 mutator

        第三步【把索引解码为具体参数】：
          layer 索引 → LAYER_CHOICES["actor"|"synthetic_scene"|...]
          kind 索引  → TRAJECTORY_KINDS["zero_control"|"sinusoidal_control"|...]
          amplitude 索引 → AMPLITUDE_BUCKETS[0|0.2|0.5|0.9]
          等等...

        第四步【选 seed + 组装 EpisodeAction】：
          - 用 _choose_seed() 从语料库中挑出一个测试用例
          - 把采样出的参数组合成 EpisodeAction（一个完整的测试任务单）

        第五步【变异守卫（guard）】：
          策略可能选了一个合法的 mutator，但当前 seed 可能不支持它
          （比如 "TENDON_ADD" 对没有 tendon 的模型无效）。
          守卫会检查并降级到 no_mutation，避免产生无效动作。

        返回值： (seed, EpisodeAction, pending)
          - seed: 选中的测试用例
          - EpisodeAction: 完整的 fuzz 测试配置
          - pending: 包含 log_prob/value/entropy，后续训练用
        """
        torch = self.torch
        # ── 第一步：前向传播 ──
        # 把 Python list 转成 torch tensor，加 batch 维度，喂给网络。
        feature_tensor = torch.tensor(
            features, dtype=torch.float32, device=self.device
        ).unsqueeze(0)                                       # shape: (1, input_dim)
        logits, value = self.model(feature_tensor)           # logits: 8 组未归一化的分数
                                                             # value: 一个标量（状态估值）

        # ── 可选的 anti-collapse 惩罚 ──
        # 如果某个 mutator 被使用得太频繁（EMA 频率超过阈值），
        # 就在它的 logits 上减去惩罚分，降低被再次选中的概率。
        if (
            self.mutator_freq_penalty > 0.0
            and self._mutator_id_ema is not None
        ):
            excess = (self._mutator_id_ema - self.mutator_freq_threshold).clamp(min=0.0)
            mut_logits = logits["mutator_id"].squeeze(0)
            mut_logits = mut_logits - self.mutator_freq_penalty * excess
            logits["mutator_id"] = mut_logits.unsqueeze(0)

        # ── 第二步：对每个活跃的动作头做 Categorical 采样 ──
        # Categorical 的作用：logits → softmax 概率 → 随机采样一个索引。
        # 比如 layer 头输出 [0.1, 2.0, 0.5, 0.3] → 概率 [0.12, 0.62, 0.16, 0.10] → 采样可能得到 1（synthetic_scene）。
        # log_prob 和 entropy 是累加所有头的值，用于后续梯度更新和探索诊断。
        action_indices: Dict[str, int] = {}
        log_prob = torch.zeros((), device=self.device)       # 累积 log 概率
        entropy = torch.zeros((), device=self.device)        # 累积熵
        for name, _ in self._active_head_specs:
            dist = self.Categorical(logits=logits[name].squeeze(0))  # logits → 概率分布
            sample = dist.sample()                                    # 随机采样一个索引
            log_prob = log_prob + dist.log_prob(sample)               # 累加 log π(a)
            entropy = entropy + dist.entropy()                        # 累加 H(π)
            action_indices[name] = int(sample.item())
        # 如果 oracle_mode 是 "all"（不按子集过滤），直接固定为索引 0（全开）。
        if self.oracle_mode == "all":
            action_indices["oracle_filter"] = 0

        # ── 第三步：把采样索引解码为人类可读的参数 ──
        layer = LAYER_CHOICES[action_indices["layer"] % len(LAYER_CHOICES)]
        seed_bucket = action_indices["seed_bucket"] % SEED_BUCKETS
        kind = TRAJECTORY_KINDS[action_indices["trajectory_kind"] % len(TRAJECTORY_KINDS)]
        horizon_mult = HORIZON_MULTIPLIERS[action_indices["horizon_bucket"] % len(HORIZON_MULTIPLIERS)]
        amplitude = AMPLITUDE_BUCKETS[action_indices["amplitude_bucket"] % len(AMPLITUDE_BUCKETS)]
        oracle_filter = None
        if self.oracle_mode == "adaptive":
            oracle_filter = ORACLE_FILTERS[action_indices["oracle_filter"] % len(ORACLE_FILTERS)]

        # ── 第四步：选 seed ──
        # 根据 layer 偏好和 seed_bucket 从语料库中加权抽样一个测试用例。
        seed = _choose_seed(
            corpus,
            rng,
            layer=layer,
            seed_bucket=seed_bucket,
            usage_counts=self.model_seed_use_counts,
            layer_use_counts=self.layer_use_counts,
            source_use_counts=self.source_use_counts,
            index=self.episodes_selected,
        )
        mid = model_seed_id(seed, corpus.parents)
        src = source_from_seed(seed, corpus.parents)
        if mid:
            self.model_seed_use_counts[mid] += 1
        self.layer_use_counts[getattr(seed, "layer", layer)] += 1
        self.source_use_counts[src] += 1
        self.episodes_selected += 1
        episode_horizon = max(int(horizon * horizon_mult), 1)

        # ── 第五步：变异器选择 + 守卫检查 ──
        # 策略选了 mutator_id 和 intensity 索引 → 解码 → 检查合法性。
        raw_mut_idx = int(action_indices["mutator_id"]) % len(READINESS_MUTATOR_IDS)
        raw_intensity_idx = int(action_indices["intensity"]) % max(INTENSITY_BUCKETS, 1)
        chosen_mut_label = READINESS_MUTATOR_IDS[raw_mut_idx]
        mutation_valid = True
        mutation_mask_reason = ""
        chosen_intensity: Optional[str] = None

        # ── 更新 mutator 使用频率的 EMA（指数移动平均） ──
        # 这是一个"使用计数器"，记录每个 mutator 被选中的频率。
        # EMA 公式: ema = momentum * ema + (1-momentum) * onehot
        # 如果某个 mutator 被用得太多，下次采样时会被 logits 惩罚（见第二步之前）。
        if self.mutator_freq_penalty > 0.0 or self.mutator_diversity_coef > 0.0:
            if self._mutator_id_ema is None:
                self._mutator_id_ema = torch.zeros(
                    len(READINESS_MUTATOR_IDS), device=self.device,
                )
            m = self.mutator_freq_ema_momentum
            onehot = torch.zeros(len(READINESS_MUTATOR_IDS), device=self.device)
            onehot[raw_mut_idx] = 1.0
            self._mutator_id_ema = m * self._mutator_id_ema + (1.0 - m) * onehot

        # ── 守卫链：检查策略选出的变异器是否真的能用 ──
        # 逐层过滤，任何一层不通过就降级为 no_mutation：
        #   ① 调用方关了 mutation → 不需要变异
        #   ② seed 不支持变异（如 OpenEnvSeed） → 不能变异
        #   ③ 策略自己选了 no_mutation → 就是不想变异
        #   ④ mutator 对当前 seed 不适用（如给没有 tendon 的模型加 TENDON_ADD）
        #   ⑤ mutator 的所有强度档都被 whitelist 过滤掉了 → 没有合法强度可用
        # 只有通过全部 5 层守卫，才真正应用变异。

        if not mutation_enabled:
            chosen_mut_label = NO_MUTATION_LABEL
            mutation_mask_reason = "mutation_disabled_by_caller"
            mutation_valid = False
            self.selection_stats["guard_disabled_by_caller"] += 1
        elif not seed_supports_mutation(seed):
            chosen_mut_label = NO_MUTATION_LABEL
            mutation_mask_reason = "seed_does_not_support_mutation"
            mutation_valid = False
            self.selection_stats["guard_seed_no_support"] += 1
        elif chosen_mut_label == NO_MUTATION_LABEL:
            # Policy itself picked no_mutation (index 0) -- not a guard demotion.
            self.selection_stats["policy_chose_no_mutation"] += 1
        elif chosen_mut_label != NO_MUTATION_LABEL:
            # Per-seed applicability mask: if the registry mutator declares it
            # cannot be applied to this MJCF (e.g. TENDON_ADD on a model with
            # no hinge joints), demote to NO_MUTATION rather than emit an
            # ``mutation_not_applicable`` error that would pollute reward /
            # finding signal. ``None`` means the mask is unavailable (seed has
            # no XML or load failed) → fail-open.
            seed_mask = applicable_mutator_ids(seed)
            if seed_mask is not None and chosen_mut_label not in seed_mask:
                chosen_mut_label = NO_MUTATION_LABEL
                mutation_mask_reason = "mutator_not_applicable_for_seed"
                mutation_valid = False
                self.selection_stats["guard_not_applicable_for_seed"] += 1
            else:
                modes = valid_intensity_modes(chosen_mut_label)
                if not modes:
                    # Fallback: registry returned nothing legal for this mutator.
                    chosen_mut_label = NO_MUTATION_LABEL
                    mutation_mask_reason = "no_legal_intensity_modes"
                    mutation_valid = False
                    self.selection_stats["guard_no_legal_intensity"] += 1
                else:
                    chosen_intensity = modes[raw_intensity_idx % len(modes)]
                    self.selection_stats["policy_raw_kept"] += 1

        action = EpisodeAction(
            seed_id=seed.seed_id,
            seed_layer=seed.layer,
            trajectory_kind=kind,
            horizon=episode_horizon,
            amplitude=float(amplitude),
            frequency=rng.choice(FREQUENCY_BUCKETS),
            actuator_index=rng.randrange(0, 4),
            mutator_id=None if chosen_mut_label == NO_MUTATION_LABEL else chosen_mut_label,
            intensity=chosen_intensity,
            random_seed=rng.randrange(1_000_000),
            oracle_filter=list(oracle_filter) if oracle_filter else None,
            extra={
                "selector": "actor_critic",
                "layer_action": layer,
                "seed_bucket": seed_bucket,
                "horizon_mult": float(horizon_mult),
                "seed_source": source_from_seed(seed, corpus.parents),
                "selected_mutator_id": chosen_mut_label,
                "selected_intensity": chosen_intensity if chosen_intensity is not None else "none",
                "mutation_valid": bool(mutation_valid and chosen_mut_label != NO_MUTATION_LABEL),
                "mutation_mask_reason": mutation_mask_reason,
                "oracle_mode": self.oracle_mode,
                "oracle_filter_valid": self.oracle_mode == "adaptive",
                "oracle_mask_reason": "oracle_mode_all" if self.oracle_mode == "all" else "",
                "raw_mutator_index": raw_mut_idx,
                "raw_intensity_index": raw_intensity_idx,
                "selector_strategy": "actor_critic",
                "model_seed_id": mid,
                "model_seed_path": model_seed_path(seed, corpus.parents),
                "model_seed_use_count": int(self.model_seed_use_counts.get(mid, 0)),
                "seed_type": seed_type(seed),
                "trajectory_subtype": trajectory_subtype(seed),
                "candidate_set_hash": (corpus.policy_summary or {}).get("candidate_set_hash"),
            },
        )

        pending = {
            "log_prob": log_prob.detach().cpu().item(),
            "value": float(value.detach().cpu().item()),
            "entropy": float(entropy.detach().cpu().item()),
            "actions": action_indices,
            "obs": list(features),
            # keep the live tensors so update() can re-sample log probs
            "_obs_tensor": feature_tensor.detach().squeeze(0).cpu().tolist(),
        }
        return seed, action, pending

    # ------------------------------------------------------------------
    # rollout 缓冲 & A2C 更新
    # ------------------------------------------------------------------
    def record(self, pending: Dict[str, Any], reward: float,
               *, fallback: bool = False) -> None:
        """把一次 select_action 的结果存入缓冲区，等待 update() 消费。

        pending 包含了一步决策的 (state, action, log_prob, value, entropy)。
        reward 来自 oracle + 新颖性信号（见 reward.py）。
        """
        normalized = self._normalize_reward(float(reward))
        self.buffer.add(RolloutSample(
            obs=list(pending["_obs_tensor"]),
            actions=dict(pending["actions"]),
            log_prob=float(pending["log_prob"]),
            value=float(pending["value"]),
            reward=float(normalized),
            entropy=float(pending["entropy"]),
            fallback=bool(fallback),
        ))

    def _normalize_reward(self, reward: float) -> float:
        if not self.normalize_reward:
            return float(reward)
        m = self.reward_norm_momentum
        self._reward_running_count += 1
        if self._reward_running_count == 1:
            self._reward_running_mean = float(reward)
            self._reward_running_var = 1.0
        else:
            self._reward_running_mean = m * self._reward_running_mean + (1 - m) * float(reward)
            diff = float(reward) - self._reward_running_mean
            self._reward_running_var = m * self._reward_running_var + (1 - m) * diff * diff
        std = max(self._reward_running_var ** 0.5, 1e-3)
        normed = (float(reward) - self._reward_running_mean) / std
        clip = max(self.reward_clip, 0.5)
        if normed > clip:
            normed = clip
        if normed < -clip:
            normed = -clip
        return float(normed)

    def maybe_update(self, *, force: bool = False) -> Optional[Dict[str, Any]]:
        if not self.buffer.samples:
            return None
        if not force and len(self.buffer.samples) < self.update_interval:
            return None
        return self.update()

    def update(self) -> Dict[str, Any]:
        """A2C（Advantage Actor-Critic）参数更新。

        这是训练的核心，分 5 步：

        第一步【算 advantage】：A_t = r_t - V(s_t)
          advantage = 实际奖励 - critic 的估值。
          如果 advantage > 0，说明"比预期好"→ 增加这个动作的概率。
          如果 advantage < 0，说明"比预期差"→ 减少这个动作的概率。
          *注：这里 horizon=1（每个 selector 决策就是一个完整 episode），
          所以 returns = rewards，不需要 GAE 多步累加。*

        第二步【重新前向传播】：用当前策略重新算 log_prob 和 value。
          对比旧的 log_prob（存在 buffer 里）得到梯度方向。

        第三步【算三个损失】：
          - policy_loss = -mean(log_prob * advantage)：让好动作更可能、坏动作更不可能
          - value_loss  = MSE(values, returns)：让 critic 更准地预测回报
          - entropy_bonus = mean(entropy)：熵奖励，防止策略过早确定（collapse）

        第四步【可选的 anti-collapse】：
          - mutator_freq_penalty：惩罚太常用的 mutator（EMA 频率 > 阈值时减 logits）
          - mutator_diversity_coef：奖励 mutator 头在同一 batch 内均匀分布

        第五步【反向传播】：loss.backward() → clip_grad → optimizer.step()

        第六步【诊断输出】：记录 loss、entropy、collapse 信号等供外部日志使用。
        """
        if not self.buffer.samples:
            return {}
        # Skip fallback (off-policy) samples for the actor update by default;
        # they still count toward episodes_trained accounting outside.
        learn_samples = [s for s in self.buffer.samples if not s.fallback]
        fallback_samples = [s for s in self.buffer.samples if s.fallback]
        if not learn_samples:
            self.buffer.clear()
            return {
                "batch_size": 0,
                "fallback_skipped": int(len(fallback_samples)),
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
            }
        obs = torch.tensor(
            [s.obs for s in learn_samples],
            dtype=torch.float32, device=self.device,
        )
        rewards = torch.tensor(
            [s.reward for s in learn_samples],
            dtype=torch.float32, device=self.device,
        )
        # ── Smoke A2C: returns == reward ──
        # 单步 horizon（每个 selector 决策就是一个完整 episode），不需要多步 bootstrapping。
        # 这意味着：advantage = r - V(s)，即用奖励减去 critic 估值。
        returns = rewards
        # ── 重新前向传播（用最新参数）──
        logits, values = self.model(obs)
        # ── 重新计算每个头的 log_prob 和 entropy ──
        log_prob_total = torch.zeros(len(learn_samples), device=self.device)
        entropy_total = torch.zeros(len(learn_samples), device=self.device)
        per_head_entropy: Dict[str, float] = {}
        per_head_max_prob: Dict[str, float] = {}
        per_head_top1_label: Dict[str, int] = {}
        for name, _ in self._active_head_specs:
            dist = self.Categorical(logits=logits[name])
            taken = torch.tensor(
                [s.actions[name] for s in learn_samples],
                dtype=torch.long, device=self.device,
            )
            log_prob_total = log_prob_total + dist.log_prob(taken)
            ent = dist.entropy()
            entropy_total = entropy_total + ent
            per_head_entropy[name] = float(ent.mean().detach().cpu().item())
            per_head_max_prob[name] = float(
                dist.probs.max(dim=-1).values.mean().detach().cpu().item()
            )
            # Most likely action under the mean policy: argmax of mean probs.
            mean_probs = dist.probs.mean(dim=0)
            per_head_top1_label[name] = int(mean_probs.argmax().detach().cpu().item())
        # ── advantage = r - V(s)，然后标准化 ──
        advantages_pre = (returns - values).detach()
        adv_mean_pre = float(advantages_pre.mean().item())
        adv_std_pre = float(advantages_pre.std().item()) if advantages_pre.numel() > 1 else 0.0
        advantages = advantages_pre
        if advantages.numel() > 1 and adv_std_pre > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)
        # ── 熵系数可选的线性退火 ──
        # 训练初期熵高（鼓励探索），后期逐步降低（收敛）。
        entropy_coef = float(self.entropy_coef)
        if self.entropy_anneal > 0.0 and self.episodes_trained > 0:
            ratio = min(1.0, self.episodes_trained / max(1.0, self.entropy_anneal))
            entropy_coef = self.entropy_coef + ratio * (self.entropy_min - self.entropy_coef)
        # ── 三个核心损失 ──
        # policy_loss: 负的 log_prob * advantage，鼓励高 advantage 动作、惩罚低 advantage 动作
        policy_loss = -(log_prob_total * advantages).mean()
        # value_loss: critic 估值与实际回报的 MSE 差距
        value_loss = torch.nn.functional.mse_loss(values, returns)
        # entropy_bonus: 熵越大 → 探索越随机 → 防止策略过早确定（collapse）
        entropy_bonus = entropy_total.mean()
        # ── 可选的 anti-collapse: mutator 多样性奖励 ──
        # 计算 batch 内 mutator 头的 Shannon 熵，奖励均匀分布避免只选少数几个 mutator。
        diversity_bonus = torch.zeros((), device=self.device)
        if self.mutator_diversity_coef > 0.0:
            mut_dist = self.Categorical(logits=logits["mutator_id"])
            mean_probs = mut_dist.probs.mean(dim=0).clamp_min(1e-8)
            diversity_bonus = -(mean_probs * mean_probs.log()).sum()
        # ── 总损失 = policy_loss + 0.5 * value_loss - 熵 * entropy_coef - 多样性 * diversity_coef ──
        # 注意：policy_loss 最小化（梯度下降），熵和多样性是最大化（前面加负号）。
        loss = (
            policy_loss
            + self.value_coef * value_loss
            - entropy_coef * entropy_bonus
            - self.mutator_diversity_coef * diversity_bonus
        )

        # ── 反向传播：梯度裁剪 + 更新参数 ──
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm_raw = float(
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            ).item()
        )
        self.optimizer.step()

        with torch.no_grad():
            var_returns = float(returns.var().item()) if returns.numel() > 1 else 0.0
            explained_var = (
                1.0 - float((returns - values).var().item()) / max(var_returns, 1e-6)
                if returns.numel() > 1 else 0.0
            )
        info = {
            "batch_size": len(learn_samples),
            "fallback_skipped": int(len(fallback_samples)),
            "loss": float(loss.detach().cpu().item()),
            "policy_loss": float(policy_loss.detach().cpu().item()),
            "value_loss": float(value_loss.detach().cpu().item()),
            "entropy": float(entropy_bonus.detach().cpu().item()),
            "entropy_coef": float(entropy_coef),
            "value_coef": float(self.value_coef),
            "lr": float(self.lr),
            "grad_norm": grad_norm_raw,
            "max_grad_norm": float(self.max_grad_norm),
            "reward_mean": float(rewards.mean().detach().cpu().item()),
            "reward_std": float(rewards.std().detach().cpu().item()) if rewards.numel() > 1 else 0.0,
            "return_mean": float(returns.mean().detach().cpu().item()),
            "return_std": float(returns.std().detach().cpu().item()) if returns.numel() > 1 else 0.0,
            "advantage_mean": adv_mean_pre,
            "advantage_std": adv_std_pre,
            "value_pred_mean": float(values.mean().detach().cpu().item()),
            "value_pred_std": float(values.std().detach().cpu().item()) if values.numel() > 1 else 0.0,
            "explained_variance": float(explained_var),
            "per_head_entropy": per_head_entropy,
            "per_head_max_prob": per_head_max_prob,
            "per_head_top1_label": per_head_top1_label,
            "number_of_collapsed_heads": int(
                sum(1 for p in per_head_max_prob.values() if p > 0.85)
            ),
            "policy_collapse_warning": bool(
                float(entropy_bonus.detach().cpu().item()) < 0.5
                and any(p > 0.85 for p in per_head_max_prob.values())
            ),
            "policy_collapse_warning_v2": bool(
                # Stricter: at least 3 heads with peak prob > 0.85, or
                # any head with min entropy < 0.3 (very confident).
                sum(1 for p in per_head_max_prob.values() if p > 0.85) >= 3
                or any(e < 0.30 for e in per_head_entropy.values())
            ),
            "reward_normalize_active": bool(self.normalize_reward),
            "reward_running_mean": float(self._reward_running_mean),
            "reward_running_var": float(self._reward_running_var),
            "reward_running_count": int(self._reward_running_count),
            # A2 anti-collapse diagnostics.
            "mutator_diversity_bonus": float(diversity_bonus.detach().cpu().item()),
            "mutator_diversity_coef": float(self.mutator_diversity_coef),
            "mutator_freq_penalty": float(self.mutator_freq_penalty),
            "mutator_freq_threshold": float(self.mutator_freq_threshold),
            "mutator_freq_ema_top1": (
                float(self._mutator_id_ema.max().item())
                if self._mutator_id_ema is not None else 0.0
            ),
            "mutator_freq_ema_top1_label": (
                READINESS_MUTATOR_IDS[int(self._mutator_id_ema.argmax().item())]
                if self._mutator_id_ema is not None else ""
            ),
        }
        self.episodes_trained += len(learn_samples)
        self.last_train_info = info
        self.buffer.clear()
        return info

    # ------------------------------------------------------------------
    # checkpointing
    # ------------------------------------------------------------------
    def save_checkpoint(self, path: str) -> None:
        torch = self.torch
        from pathlib import Path

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "schema": POLICY_SCHEMA,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "episodes_trained": self.episodes_trained,
            "device_used": self.device_used,
            "head_specs": list(HEAD_SPECS),
            "active_head_specs": list(self._active_head_specs),
            "oracle_mode": self.oracle_mode,
            "hyperparams": {
                "lr": float(self.lr),
                "value_coef": float(self.value_coef),
                "entropy_coef": float(self.entropy_coef),
                "max_grad_norm": float(self.max_grad_norm),
                "update_interval": int(self.update_interval),
                "normalize_reward": bool(self.normalize_reward),
                "reward_norm_momentum": float(self.reward_norm_momentum),
                "reward_clip": float(self.reward_clip),
                "entropy_min": float(self.entropy_min),
                "entropy_anneal": float(self.entropy_anneal),
                "deterministic_seed": self.deterministic_seed,
                "mutator_freq_ema_momentum": float(self.mutator_freq_ema_momentum),
                "mutator_freq_threshold": float(self.mutator_freq_threshold),
                "mutator_freq_penalty": float(self.mutator_freq_penalty),
                "mutator_diversity_coef": float(self.mutator_diversity_coef),
            },
            "reward_normalizer": {
                "running_mean": float(self._reward_running_mean),
                "running_var": float(self._reward_running_var),
                "running_count": int(self._reward_running_count),
            },
            "seed_selection_state": {
                "episodes_selected": int(self.episodes_selected),
                "model_seed_use_counts": dict(sorted(self.model_seed_use_counts.items())),
                "layer_use_counts": dict(sorted(self.layer_use_counts.items())),
                "source_use_counts": dict(sorted(self.source_use_counts.items())),
            },
        }, str(out))

    def load_checkpoint(self, path: str) -> None:
        torch = self.torch
        try:
            ckpt = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:  # older torch versions do not expose weights_only
            ckpt = torch.load(path, map_location=self.device)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(f"checkpoint missing model_state: {path}")
        schema = ckpt.get("schema")
        if schema != POLICY_SCHEMA:
            raise ValueError(
                f"incompatible checkpoint schema {schema!r}; expected {POLICY_SCHEMA!r}"
            )
        ckpt_oracle_mode = ckpt.get("oracle_mode", "adaptive")
        if normalize_oracle_mode(ckpt_oracle_mode) != self.oracle_mode:
            raise ValueError(
                f"checkpoint oracle_mode {ckpt_oracle_mode!r} does not match "
                f"requested {self.oracle_mode!r}"
            )
        self.model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state"])
            except Exception:
                # Optimizer state can be incompatible across torch versions; the
                # trainer still works without it.
                pass
        self.episodes_trained = int(ckpt.get("episodes_trained", 0))
        self.checkpoint_loaded_from = str(path)
        norm = ckpt.get("reward_normalizer") or {}
        if isinstance(norm, dict):
            self._reward_running_mean = float(norm.get("running_mean", 0.0))
            self._reward_running_var = float(norm.get("running_var", 1.0))
            self._reward_running_count = int(norm.get("running_count", 0))
        seed_state = ckpt.get("seed_selection_state") or {}
        if isinstance(seed_state, dict):
            self.episodes_selected = int(seed_state.get("episodes_selected", 0) or 0)
            self.model_seed_use_counts = Counter(seed_state.get("model_seed_use_counts") or {})
            self.layer_use_counts = Counter(seed_state.get("layer_use_counts") or {})
            self.source_use_counts = Counter(seed_state.get("source_use_counts") or {})


__all__ = [
    "ActorCriticAgent",
    "HEAD_SPECS",
    "POLICY_SCHEMA",
    "RolloutBuffer",
    "RolloutSample",
    "active_head_specs",
    "build_actor_critic",
    "resolve_device",
]
