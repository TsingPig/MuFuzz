"""Formal PPO trainer for the MuFuzz selector loop (5th method).

This module implements a proper Proximal Policy Optimization (PPO) agent that
shares the multi-head action layout and reward contract with
:class:`ActorCriticAgent` but trains via PPO's clipped surrogate objective.

Design choice (single-step bandit treatment)
--------------------------------------------
In MuFuzz, every selector decision IS a full "episode" (one action -> one
environment rollout -> one reward).  There is no within-episode temporal
sequence in the standard RL sense, so generalised advantage estimation (GAE)
with discount factor ``gamma`` and trace ``lambda`` collapses to::

    A_t = r_t - V(s_t)

i.e. exactly the same one-step advantage used by the A2C smoke trainer.  We
keep ``gamma`` / ``gae_lambda`` / ``rollout_steps`` knobs in the CLI for
parity with conventional PPO, but they have no effect on the advantage
formula in single-step mode (they are still reported in train.jsonl for
auditability).

What PPO actually adds on top of A2C in this implementation:

* On-policy rollout buffer of size ``rollout_steps`` (default 64).
* ``ppo_epochs`` (default 4) of minibatch updates on the collected rollout.
* Clipped surrogate objective with importance ratio ``r_t = pi_new / pi_old``
  and clip range ``clip_coef`` (default 0.2).
* Value-function clipping with range ``value_clip_coef`` (default 0.2).
* Adaptive early-stopping when approximate KL exceeds ``target_kl``
  (default 0.03).
* Same entropy bonus + A2-anti-collapse machinery (EMA logit penalty and
  Shannon diversity bonus) as the A2C agent.

Checkpoints use schema ``ppo_operator_v1`` and are intentionally NOT
interchangeable with A2C ``actor_critic_operator_v4`` checkpoints.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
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
from .actor_critic import (
    HEAD_SPECS,
    active_head_specs,
    build_actor_critic,
    resolve_device,
)
from ..baselines.corpus import (
    model_seed_id,
    model_seed_path,
    seed_type,
    source_from_seed,
    trajectory_subtype,
)


POLICY_SCHEMA = "ppo_operator_v2"  # bumped 2026-05-31: SELECTOR_FEATURE_DIM 18->24 (non-stationarity awareness features)
SELECTOR_NAME = "ppo"


@dataclass
class PPORolloutSample:
    obs: List[float]
    actions: Dict[str, int]
    log_prob: float
    value: float
    reward: float
    entropy: float
    fallback: bool = False
    # Multi-step variation-chain support. ``done`` marks the final step of a
    # mutation chain (True for every sample in the single-step bandit setting,
    # so GAE collapses to A_t = r_t - V(s_t), byte-identical to horizon=1).
    done: bool = True


@dataclass
class PPORolloutBuffer:
    samples: List[PPORolloutSample] = field(default_factory=list)

    def add(self, sample: PPORolloutSample) -> None:
        self.samples.append(sample)

    def __len__(self) -> int:
        return len(self.samples)

    def clear(self) -> None:
        self.samples.clear()


class PPOAgent:
    """Single-step bandit-style PPO trainer with multi-head policy."""

    def __init__(
        self,
        *,
        device: str = "auto",
        lr: float = 3e-4,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        update_interval: int = 64,  # PPO rollout length
        checkpoint: Optional[str] = None,
        normalize_reward: bool = False,
        reward_norm_momentum: float = 0.99,
        reward_clip: float = 10.0,
        entropy_min: float = 0.0,
        entropy_anneal: float = 0.0,
        deterministic_seed: Optional[int] = None,
        oracle_mode: str = "adaptive",
        # ---- PPO-specific ----
        ppo_epochs: int = 4,
        minibatch_size: int = 64,
        clip_coef: float = 0.2,
        value_clip_coef: float = 0.2,
        target_kl: float = 0.03,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        # ---- anti-collapse (shared with A2C) ----
        mutator_freq_ema_momentum: float = 0.995,
        mutator_freq_threshold: float = 0.18,
        mutator_freq_penalty: float = 0.0,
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
        # PPO hyperparams.
        self.ppo_epochs = max(int(ppo_epochs), 1)
        self.minibatch_size = max(int(minibatch_size), 1)
        self.clip_coef = float(clip_coef)
        self.value_clip_coef = float(value_clip_coef)
        self.target_kl = float(target_kl)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        # Anti-collapse.
        self.mutator_freq_ema_momentum = float(mutator_freq_ema_momentum)
        self.mutator_freq_threshold = float(mutator_freq_threshold)
        self.mutator_freq_penalty = float(mutator_freq_penalty)
        self.mutator_diversity_coef = float(mutator_diversity_coef)
        self._mutator_id_ema = None

        self.model = build_actor_critic(SELECTOR_FEATURE_DIM).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.buffer = PPORolloutBuffer()
        self.episodes_trained = 0
        self.episodes_selected = 0
        self.model_seed_use_counts: Counter[str] = Counter()
        self.layer_use_counts: Counter[str] = Counter()
        self.source_use_counts: Counter[str] = Counter()
        self.last_train_info: Dict[str, Any] = {}
        self.checkpoint_loaded_from: Optional[str] = None
        self.deterministic_seed = deterministic_seed
        self.selection_stats: Counter[str] = Counter()
        if checkpoint:
            self.load_checkpoint(checkpoint)

    # ── 动作采样：和 ActorCriticAgent 完全相同的 5 步流程 ──
    # （详见 actor_critic.py 中 select_action 的中文注释）
    # PPO 只在训练更新（update）上不同于 A2C，采样阶段逻辑一致。
    # 唯一差异：extra 里 tag selector="ppo" 而非 "actor_critic"。
    def select_action(self, features: List[float], rng, corpus, horizon: int,
                      *, mutation_enabled: bool = True, seed_override: Any = None
                      ) -> Tuple[Any, EpisodeAction, Dict[str, Any]]:
        torch = self.torch
        feature_tensor = torch.tensor(
            features, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        logits, value = self.model(feature_tensor)

        if (
            self.mutator_freq_penalty > 0.0
            and self._mutator_id_ema is not None
        ):
            excess = (self._mutator_id_ema - self.mutator_freq_threshold).clamp(min=0.0)
            mut_logits = logits["mutator_id"].squeeze(0)
            mut_logits = mut_logits - self.mutator_freq_penalty * excess
            logits["mutator_id"] = mut_logits.unsqueeze(0)

        action_indices: Dict[str, int] = {}
        log_prob = torch.zeros((), device=self.device)
        entropy = torch.zeros((), device=self.device)
        for name, _ in self._active_head_specs:
            dist = self.Categorical(logits=logits[name].squeeze(0))
            sample = dist.sample()
            log_prob = log_prob + dist.log_prob(sample)
            entropy = entropy + dist.entropy()
            action_indices[name] = int(sample.item())
        if self.oracle_mode == "all":
            action_indices["oracle_filter"] = 0

        layer = LAYER_CHOICES[action_indices["layer"] % len(LAYER_CHOICES)]
        seed_bucket = action_indices["seed_bucket"] % SEED_BUCKETS
        kind = TRAJECTORY_KINDS[action_indices["trajectory_kind"] % len(TRAJECTORY_KINDS)]
        horizon_mult = HORIZON_MULTIPLIERS[action_indices["horizon_bucket"] % len(HORIZON_MULTIPLIERS)]
        amplitude = AMPLITUDE_BUCKETS[action_indices["amplitude_bucket"] % len(AMPLITUDE_BUCKETS)]
        oracle_filter = None
        if self.oracle_mode == "adaptive":
            oracle_filter = ORACLE_FILTERS[action_indices["oracle_filter"] % len(ORACLE_FILTERS)]

        seed = _choose_seed(
            corpus, rng,
            layer=layer, seed_bucket=seed_bucket,
            usage_counts=self.model_seed_use_counts,
            layer_use_counts=self.layer_use_counts,
            source_use_counts=self.source_use_counts,
            index=self.episodes_selected,
        )
        if seed_override is not None:
            # Multi-step chain: keep mutating the same model across the chain.
            seed = seed_override
            layer = getattr(seed, "layer", layer)
        mid = model_seed_id(seed, corpus.parents)
        src = source_from_seed(seed, corpus.parents)
        if mid:
            self.model_seed_use_counts[mid] += 1
        self.layer_use_counts[getattr(seed, "layer", layer)] += 1
        self.source_use_counts[src] += 1
        self.episodes_selected += 1
        episode_horizon = max(int(horizon * horizon_mult), 1)

        raw_mut_idx = int(action_indices["mutator_id"]) % len(READINESS_MUTATOR_IDS)
        raw_intensity_idx = int(action_indices["intensity"]) % max(INTENSITY_BUCKETS, 1)
        chosen_mut_label = READINESS_MUTATOR_IDS[raw_mut_idx]
        mutation_valid = True
        mutation_mask_reason = ""
        chosen_intensity: Optional[str] = None

        if self.mutator_freq_penalty > 0.0 or self.mutator_diversity_coef > 0.0:
            if self._mutator_id_ema is None:
                self._mutator_id_ema = torch.zeros(
                    len(READINESS_MUTATOR_IDS), device=self.device,
                )
            m = self.mutator_freq_ema_momentum
            onehot = torch.zeros(len(READINESS_MUTATOR_IDS), device=self.device)
            onehot[raw_mut_idx] = 1.0
            self._mutator_id_ema = m * self._mutator_id_ema + (1.0 - m) * onehot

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
            self.selection_stats["policy_chose_no_mutation"] += 1
        elif chosen_mut_label != NO_MUTATION_LABEL:
            seed_mask = applicable_mutator_ids(seed)
            if seed_mask is not None and chosen_mut_label not in seed_mask:
                chosen_mut_label = NO_MUTATION_LABEL
                mutation_mask_reason = "mutator_not_applicable_for_seed"
                mutation_valid = False
                self.selection_stats["guard_not_applicable_for_seed"] += 1
            else:
                modes = valid_intensity_modes(chosen_mut_label)
                if not modes:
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
                "selector": SELECTOR_NAME,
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
                "selector_strategy": SELECTOR_NAME,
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
            "_obs_tensor": feature_tensor.detach().squeeze(0).cpu().tolist(),
        }
        return seed, action, pending

    # ------------------------------------------------------------------
    # rollout buffering and PPO update
    # ------------------------------------------------------------------
    def record(self, pending: Dict[str, Any], reward: float,
               *, fallback: bool = False, done: bool = True) -> None:
        reward_val = float(reward)
        obs = list(pending["_obs_tensor"])
        # Guard against NaN/Inf propagating from unstable MuJoCo simulations
        # (e.g. "fatal: Memory allocation failure" + NaN QACC warnings).
        # Such samples are marked as fallback so they are excluded from the
        # PPO gradient update, preventing CUDA errors downstream.
        if not fallback:
            if not math.isfinite(reward_val) or any(not math.isfinite(x) for x in obs):
                fallback = True
        if not math.isfinite(reward_val):
            reward_val = 0.0
        normalized = self._normalize_reward(reward_val)
        self.buffer.add(PPORolloutSample(
            obs=obs,
            actions=dict(pending["actions"]),
            log_prob=float(pending["log_prob"]),
            value=float(pending["value"]),
            reward=float(normalized),
            entropy=float(pending["entropy"]),
            fallback=bool(fallback),
            done=bool(done),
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
        """PPO（Proximal Policy Optimization）更新 —— 比 A2C 多了 3 个关键改进。

        PPO 和 A2C 的 select_action 完全一样（共享采样逻辑），区别只在训练循环：

        改进①【GAE 多步 advantage】：
          虽然单步 bandit 设置下 GAE 退化到 A_t = r_t - V(s_t)（和 A2C 一样），
          但代码保留完整 GAE 循环，支持未来引入 mutation chain（一连串变异步骤）。

        改进②【Clipped Surrogate 目标】：
          ratio = π_new / π_old（新旧策略的概率比）
          surr1 = ratio * advantage（标准 policy gradient）
          surr2 = clip(ratio, 1-ε, 1+ε) * advantage（裁剪版）
          policy_loss = -min(surr1, surr2)
          核心思想：如果新旧策略差太多（ratio 超过 [0.8, 1.2]），就截断，
          防止一次更新步子迈太大导致训练崩溃。

        改进③【多 epoch + KL 早停】：
          同一批 rollout 数据重复训练 ppo_epochs 次（默认 4），
          但如果新旧策略的 KL 散度超过 target_kl（默认 0.03）就提前停止，
          保证策略不会离开旧策略太远。

        除此之外，entropy 奖励、anti-collapse（EMA 频率惩罚 + 多样性奖励）、
        reward 标准化等机制和 A2C 完全一致。
        """
        torch = self.torch
        if not self.buffer.samples:
            return {}
        # Also discard any sample whose stored tensors contain NaN/Inf — this
        # can happen when MuJoCo's memory allocation fails mid-simulation and
        # the episode still completes with corrupted floating-point values.
        learn_samples = [
            s for s in self.buffer.samples
            if not s.fallback
            and math.isfinite(s.reward)
            and math.isfinite(s.log_prob)
            and math.isfinite(s.value)
            and all(math.isfinite(x) for x in s.obs)
        ]
        fallback_samples = [s for s in self.buffer.samples if s.fallback]
        if not learn_samples:
            self.buffer.clear()
            return {
                "batch_size": 0,
                "fallback_skipped": int(len(fallback_samples)),
                "loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0,
                "entropy": 0.0, "approx_kl": 0.0, "clip_fraction": 0.0,
                "ppo_epochs_ran": 0, "early_stop_epoch": -1,
            }

        # Generalised Advantage Estimation (GAE) over the ordered rollout.
        # ``done`` flags delimit variation chains; the bootstrap value is
        # masked at chain boundaries.  In the single-step bandit setting every
        # sample has done=True, so the recursion collapses to
        #   A_t = r_t - V(s_t),  returns_t = r_t
        # which is byte-identical to the previous horizon=1 implementation.
        obs = torch.tensor([s.obs for s in learn_samples],
                           dtype=torch.float32, device=self.device)
        rewards = torch.tensor([s.reward for s in learn_samples],
                               dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor([s.log_prob for s in learn_samples],
                                     dtype=torch.float32, device=self.device)
        old_values = torch.tensor([s.value for s in learn_samples],
                                  dtype=torch.float32, device=self.device)
        dones = [bool(s.done) for s in learn_samples]
        rew_list = [float(s.reward) for s in learn_samples]
        val_list = [float(s.value) for s in learn_samples]
        # ── 改进①：GAE（Generalised Advantage Estimation）──
        # 从后往前递推计算 advantage 和 return。
        # 公式：A_t = δ_t + γ*λ*(1-done) * A_{t+1}，其中 δ_t = r_t + γ*V(s_{t+1})*(1-done) - V(s_t)
        # 单步 bandit 下 done=True → 1-done=0 → A_t = δ_t = r_t - V(s_t)，退化为和 A2C 完全一样。
        n_samples = len(learn_samples)
        adv_list = [0.0] * n_samples
        gae = 0.0
        for t in range(n_samples - 1, -1, -1):
            nonterminal = 0.0 if dones[t] else 1.0
            next_v = 0.0 if t == n_samples - 1 else val_list[t + 1]
            delta = rew_list[t] + self.gamma * next_v * nonterminal - val_list[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            adv_list[t] = gae
        advantages_raw = torch.tensor(adv_list, dtype=torch.float32,
                                      device=self.device).detach()
        returns = advantages_raw + old_values
        adv_mean_pre = float(advantages_raw.mean().item())
        adv_std_pre = float(advantages_raw.std().item()) if advantages_raw.numel() > 1 else 0.0
        advantages = advantages_raw
        if advantages.numel() > 1 and adv_std_pre > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

        # Cache per-head action tensors for the inner loop.
        action_tensors: Dict[str, Any] = {}
        for name, _ in self._active_head_specs:
            action_tensors[name] = torch.tensor(
                [s.actions[name] for s in learn_samples],
                dtype=torch.long, device=self.device,
            )

        # Entropy coefficient annealing (matches A2C behaviour).
        entropy_coef = float(self.entropy_coef)
        if self.entropy_anneal > 0.0 and self.episodes_trained > 0:
            ratio = min(1.0, self.episodes_trained / max(1.0, self.entropy_anneal))
            entropy_coef = self.entropy_coef + ratio * (self.entropy_min - self.entropy_coef)

        n = len(learn_samples)
        indices = torch.arange(n, device=self.device)

        # Running diagnostics across epochs.
        last_policy_loss = 0.0
        last_value_loss = 0.0
        last_entropy = 0.0
        last_loss = 0.0
        last_grad_norm = 0.0
        last_approx_kl = 0.0
        last_clip_fraction = 0.0
        last_diversity = 0.0
        per_head_entropy: Dict[str, float] = {}
        per_head_max_prob: Dict[str, float] = {}
        per_head_top1_label: Dict[str, int] = {}
        ppo_epochs_ran = 0
        early_stop_epoch = -1

        # ── 改进③：多 epoch 训练 + KL 早停 ──
        # 同一批 rollout 数据可以反复学 ppo_epochs 次（on-policy 方法的常见做法）。
        # 每个 epoch 内按 minibatch 分段更新，每段都打乱顺序。
        for epoch in range(self.ppo_epochs):
            ppo_epochs_ran += 1
            # Shuffle every epoch.
            perm = indices[torch.randperm(n, device=self.device)]
            epoch_kls: List[float] = []
            for start in range(0, n, self.minibatch_size):
                mb_idx = perm[start:start + self.minibatch_size]
                if mb_idx.numel() == 0:
                    continue
                mb_obs = obs[mb_idx]
                mb_old_lp = old_log_probs[mb_idx]
                mb_old_val = old_values[mb_idx]
                mb_returns = returns[mb_idx]
                mb_adv = advantages[mb_idx]

                logits, values = self.model(mb_obs)

                new_log_prob = torch.zeros(mb_idx.numel(), device=self.device)
                entropy_total = torch.zeros(mb_idx.numel(), device=self.device)
                for name, _ in self._active_head_specs:
                    dist = self.Categorical(logits=logits[name])
                    taken = action_tensors[name][mb_idx]
                    new_log_prob = new_log_prob + dist.log_prob(taken)
                    ent = dist.entropy()
                    entropy_total = entropy_total + ent
                    # Last-epoch per-head diagnostics on full-batch pass below.

                # ── 改进②：Clipped Surrogate 目标 ──
                # ratio = π_new(a|s) / π_old(a|s)，衡量策略更新幅度。
                # surr1 = ratio * adv（标准 policy gradient：无约束）
                # surr2 = clip(ratio, 1-ε, 1+ε) * adv（裁剪版：限制更新幅度在 [0.8, 1.2]）
                # policy_loss = -min(surr1, surr2)（取更保守的那个）
                # 通俗理解：如果 ratio 太大（策略变太多），就用 surr2 截断，防止一步"学过头"。
                log_ratio = new_log_prob - mb_old_lp
                ratio = torch.exp(log_ratio)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                # ── Value 损失（也带裁剪）──
                # 同样限制 value 更新幅度，防止 critic 预测剧烈震荡。
                v_clipped = mb_old_val + torch.clamp(
                    values - mb_old_val, -self.value_clip_coef, self.value_clip_coef,
                )
                v_loss_unclipped = (values - mb_returns) ** 2
                v_loss_clipped = (v_clipped - mb_returns) ** 2
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                entropy_bonus = entropy_total.mean()

                # A2 diversity bonus on mutator_id head (per-minibatch).
                diversity_bonus = torch.zeros((), device=self.device)
                if self.mutator_diversity_coef > 0.0:
                    mut_dist = self.Categorical(logits=logits["mutator_id"])
                    mean_probs = mut_dist.probs.mean(dim=0).clamp_min(1e-8)
                    diversity_bonus = -(mean_probs * mean_probs.log()).sum()

                # ── PPO 总损失：同 A2C 的公式结构，但 policy_loss 用的是 clipped surrogate ──
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - entropy_coef * entropy_bonus
                    - self.mutator_diversity_coef * diversity_bonus
                )

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    ).item()
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())
                    clip_fraction = float(
                        ((ratio - 1.0).abs() > self.clip_coef).float().mean().item()
                    )
                last_policy_loss = float(policy_loss.detach().cpu().item())
                last_value_loss = float(value_loss.detach().cpu().item())
                last_entropy = float(entropy_bonus.detach().cpu().item())
                last_loss = float(loss.detach().cpu().item())
                last_grad_norm = grad_norm
                last_approx_kl = approx_kl
                last_clip_fraction = clip_fraction
                last_diversity = float(diversity_bonus.detach().cpu().item())
                epoch_kls.append(approx_kl)

            # KL early stop on per-epoch mean.
            if epoch_kls and self.target_kl > 0.0:
                mean_kl = sum(epoch_kls) / len(epoch_kls)
                if mean_kl > 1.5 * self.target_kl:
                    early_stop_epoch = epoch
                    break

        # Final full-batch diagnostics for collapse detection and head reports.
        with torch.no_grad():
            logits_full, values_full = self.model(obs)
            for name, _ in self._active_head_specs:
                dist = self.Categorical(logits=logits_full[name])
                ent = dist.entropy()
                per_head_entropy[name] = float(ent.mean().item())
                per_head_max_prob[name] = float(dist.probs.max(dim=-1).values.mean().item())
                mean_probs = dist.probs.mean(dim=0)
                per_head_top1_label[name] = int(mean_probs.argmax().item())
            var_returns = float(returns.var().item()) if returns.numel() > 1 else 0.0
            explained_var = (
                1.0 - float((returns - values_full).var().item()) / max(var_returns, 1e-6)
                if returns.numel() > 1 else 0.0
            )

        info = {
            "batch_size": n,
            "fallback_skipped": int(len(fallback_samples)),
            "loss": last_loss,
            "policy_loss": last_policy_loss,
            "value_loss": last_value_loss,
            "entropy": last_entropy,
            "entropy_coef": float(entropy_coef),
            "value_coef": float(self.value_coef),
            "lr": float(self.lr),
            "grad_norm": last_grad_norm,
            "max_grad_norm": float(self.max_grad_norm),
            "approx_kl": last_approx_kl,
            "clip_fraction": last_clip_fraction,
            "clip_coef": float(self.clip_coef),
            "value_clip_coef": float(self.value_clip_coef),
            "ppo_epochs": int(self.ppo_epochs),
            "ppo_epochs_ran": int(ppo_epochs_ran),
            "early_stop_epoch": int(early_stop_epoch),
            "target_kl": float(self.target_kl),
            "gamma": float(self.gamma),
            "gae_lambda": float(self.gae_lambda),
            "rollout_steps": int(self.update_interval),
            "minibatch_size": int(self.minibatch_size),
            "reward_mean": float(rewards.mean().item()),
            "reward_std": float(rewards.std().item()) if rewards.numel() > 1 else 0.0,
            "return_mean": float(returns.mean().item()),
            "return_std": float(returns.std().item()) if returns.numel() > 1 else 0.0,
            "advantage_mean": adv_mean_pre,
            "advantage_std": adv_std_pre,
            "value_pred_mean": float(values_full.mean().item()),
            "value_pred_std": float(values_full.std().item()) if values_full.numel() > 1 else 0.0,
            "explained_variance": float(explained_var),
            "per_head_entropy": per_head_entropy,
            "per_head_max_prob": per_head_max_prob,
            "per_head_top1_label": per_head_top1_label,
            "number_of_collapsed_heads": int(
                sum(1 for p in per_head_max_prob.values() if p > 0.85)
            ),
            "policy_collapse_warning": bool(
                last_entropy < 0.5 and any(p > 0.85 for p in per_head_max_prob.values())
            ),
            "policy_collapse_warning_v2": bool(
                sum(1 for p in per_head_max_prob.values() if p > 0.85) >= 3
                or any(e < 0.30 for e in per_head_entropy.values())
            ),
            "reward_normalize_active": bool(self.normalize_reward),
            "reward_running_mean": float(self._reward_running_mean),
            "reward_running_var": float(self._reward_running_var),
            "reward_running_count": int(self._reward_running_count),
            "mutator_diversity_bonus": last_diversity,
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
        self.episodes_trained += n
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
                "ppo_epochs": int(self.ppo_epochs),
                "minibatch_size": int(self.minibatch_size),
                "clip_coef": float(self.clip_coef),
                "value_clip_coef": float(self.value_clip_coef),
                "target_kl": float(self.target_kl),
                "gamma": float(self.gamma),
                "gae_lambda": float(self.gae_lambda),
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
        except TypeError:
            ckpt = torch.load(path, map_location=self.device)
        if not isinstance(ckpt, dict) or "model_state" not in ckpt:
            raise ValueError(f"checkpoint missing model_state: {path}")
        schema = ckpt.get("schema")
        if schema != POLICY_SCHEMA:
            raise ValueError(
                f"incompatible PPO checkpoint schema {schema!r}; expected {POLICY_SCHEMA!r}"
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
    "PPOAgent",
    "POLICY_SCHEMA",
    "PPORolloutBuffer",
    "PPORolloutSample",
    "SELECTOR_NAME",
]
