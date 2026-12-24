"""Reward calculation for unified selector episodes."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Optional

from ..runner.types import ORACLE_STATUSES
from .actions import EpisodeAction
from .contracts import OBSERVATION_FEATURE_DIM, RewardContract, SelectorObservation


# Window length used by RewardState to track recent reward_used_for_training
# statistics. Matches the default ppo_rollout_steps so the policy sees one
# rollout's worth of past reward distribution.
_RECENT_REWARD_WINDOW = 64


@dataclass
class RewardState:
    seen_signatures: set[str] = field(default_factory=set)
    seen_oracles: set[str] = field(default_factory=set)
    seen_seed_ids: set[str] = field(default_factory=set)
    seen_layers: set[str] = field(default_factory=set)
    seen_sources: set[str] = field(default_factory=set)
    seen_protocol_hashes: set[str] = field(default_factory=set)
    runs: int = 0
    replay_failures: int = 0
    total_reward: float = 0.0
    last_reward: float = 0.0
    last_observation: Optional[SelectorObservation] = None

    # Non-stationarity-awareness fields (see SELECTOR_FEATURE_DIM bump
    # 2026-05-31). All of these are updated via observe_episode_context()
    # after each episode's family/behavior/combo bookkeeping is computed.
    unique_family_keys: set[str] = field(default_factory=set)
    last_family_repeat: int = 0
    last_behavior_repeat: int = 0
    last_recent_combo_repeat: int = 0
    recent_reward_used: Deque[float] = field(
        default_factory=lambda: deque(maxlen=_RECENT_REWARD_WINDOW)
    )

    @property
    def average_reward(self) -> float:
        return self.total_reward / self.runs if self.runs else 0.0

    def to_features(self, *, budget: int, corpus_size: int) -> list[float]:
        """构建 24 维状态特征向量，喂给 RL 策略网络（A2C / PPO / MinimalRL 共用）。

        这 24 个数字就是策略的"全部感知"——它不看原始数据，只看这个向量。

        24 维分为 3 段拼起来：

        ┌──────────┬──────┬──────────────────────────────────────────────────┐
        │ 维度范围  │ 数量 │ 含义                                             │
        ├──────────┼──────┼──────────────────────────────────────────────────┤
        │ [0:8]    │  8   │ 全局训练状态（进度、奖励、覆盖率等）               │
        │ [8:17]   │  9   │ 单步观察（上一次 rollout 的 oracle + 物理信号）   │
        │ [17:24]  │  7   │ 非平稳感知（重复度、近期奖励分布）                 │
        └──────────┴──────┴──────────────────────────────────────────────────┘

        ── 第一段：全局训练状态 [0:8] ──
        ┌────┬───────────────────────┬─────────────────────────────────────┐
        │ 维 │ 值                     │ 作用                                │
        ├────┼───────────────────────┼─────────────────────────────────────┤
        │ 0  │ runs / budget         │ 训练进度 = 已跑步数 / 总额度        │
        │ 1  │ last_reward / 10      │ 最近一次奖励（归一化到 ≈[-1,1]）    │
        │ 2  │ average_reward / 10   │ 历史平均奖励                         │
        │ 3  │ |seen_signatures|/runs│ 新颖性密度：发现的新签名越多越好     │
        │ 4  │ replay_failures / runs│ 崩溃率：MuJoCo 直接挂掉的占比        │
        │ 5  │ |seen_seeds|/corpus   │ 种子覆盖率：是否轮遍了所有测试用例   │
        │ 6  │ |seen_layers| / 4     │ 层级覆盖率：是否覆盖了 L0-L3 四层    │
        │ 7  │ |seen_hashes| / runs  │ 协议多样性：测试配置的种类够不够多    │
        └────┴───────────────────────┴─────────────────────────────────────┘

        ── 第二段：单步观察 [8:17] ──



        来自 SelectorObservation.feature_vector() 的 9 维：
        ┌─────┬─────────────────────┬──────────────────────────────────────────┐
        │ 维度 │ 含义                 │ 为什么这样设计                           │
        ├─────┼─────────────────────┼──────────────────────────────────────────┤
        │  8  │ fail/error 比例      │ oracle 失败的密度，越高越有问题           │
        │  9  │ unsupported 比例     │ 有多少 oracle 不支持当前配置（技术信号）  │
        │  10 │ skipped 比例         │ 有多少 oracle 被跳过（通常 0）            │
        │  11 │ reset 差异缩放       │ 重复重置后轨迹偏离了多少（可复现性）       │
        │  12 │ 后端差异缩放         │ CPU/GPU 之间物理量差了多少                 │
        │  13 │ 速度范数 log          │ 机器人动了多快（0=静止，1=极快）          │
        │  14 │ 加速度范数 log        │ 运动剧烈程度（大加速度=可能不稳定）        │
        │  15 │ 碰撞数缩放           │ 碰撞越密集越可能有穿透/接触力问题          │
        │  16 │ 有限性标志            │ NaN/Inf 是否出现（0=正常，1=数值异常）     │
        └─────┴─────────────────────┴──────────────────────────────────────────┘

        ── 第三段：非平稳感知 [17:24] ──
        这是 2026-05-31 新增的 6+1 维，让 critic 能感知"奖励是否随时间变弱"。
        │ 17 │ |family_keys|/runs    │ buglike 家族多样性（不同 bug 类型数）│
        │ 18 │ log1p(family_repeat)/5│ 同一家族最近重复了多少次              │
        │ 19 │ log1p(behav_repeat)/5 │ 同样行为签名最近重复了多少次          │
        │ 20 │ log1p(combo_repeat)/5 │ 同样 (seed+mutator+kind) 组合重复次数│
        │ 21 │ recent_mean / 10      │ 最近 64 步奖励的滑动平均              │
        │ 22 │ recent_std / 10       │ 最近 64 步奖励的滑动标准差            │
        │ 23 │ 1.0                   │ bias 常数（让网络有常数偏置可用）     │
        └────┴───────────────────────┴─────────────────────────────────────┘

        设计原理：
        - 所有维度都归一化到 [0,1] 附近，避免数值尺度不一致导致训练不稳定。
        - 前 17 维告诉策略"现在的情况怎样"，后 7 维告诉策略"情况在变好还是变坏"。
        - bias 常数（维 23）让线性层能学习一个与输入无关的 baseline 偏移。
        """
        denom = max(int(budget), 1)
        observation_features = (
            self.last_observation.feature_vector()
            if self.last_observation is not None
            else [0.0] * OBSERVATION_FEATURE_DIM
        )
        # Non-stationarity features (see contracts.SELECTOR_FEATURE_DIM).
        recent = self.recent_reward_used
        n_recent = len(recent)
        if n_recent > 0:
            recent_mean = sum(recent) / n_recent
            recent_var = sum((x - recent_mean) ** 2 for x in recent) / n_recent
            recent_std = math.sqrt(max(recent_var, 0.0))
        else:
            recent_mean = 0.0
            recent_std = 0.0
        return [
            self.runs / denom,
            self.last_reward / 10.0,
            self.average_reward / 10.0,
            len(self.seen_signatures) / max(self.runs, 1),
            self.replay_failures / max(self.runs, 1),
            len(self.seen_seed_ids) / max(int(corpus_size), 1),
            len(self.seen_layers) / 4.0,
            len(self.seen_protocol_hashes) / max(self.runs, 1),
            *observation_features,
            len(self.unique_family_keys) / max(self.runs, 1),
            math.log1p(self.last_family_repeat) / 5.0,
            math.log1p(self.last_behavior_repeat) / 5.0,
            math.log1p(self.last_recent_combo_repeat) / 5.0,
            recent_mean / 10.0,
            recent_std / 10.0,
            1.0,
        ]

    def observe_episode_context(self, *, family_key: Optional[str],
                                 family_repeat: int,
                                 behavior_repeat: int,
                                 recent_combo_repeat: int,
                                 reward_used: float) -> None:
        """Record per-episode history signals consumed by to_features().

        Called from the training loop AFTER reward computation but BEFORE
        the next episode's to_features() call, so the policy/critic see
        the just-updated non-stationarity context as part of state.
        """
        if family_key:
            self.unique_family_keys.add(family_key)
        self.last_family_repeat = int(max(family_repeat, 0))
        self.last_behavior_repeat = int(max(behavior_repeat, 0))
        self.last_recent_combo_repeat = int(max(recent_combo_repeat, 0))
        try:
            r = float(reward_used)
        except Exception:
            r = 0.0
        if not math.isfinite(r):
            r = 0.0
        self.recent_reward_used.append(r)


    def observe(self, *, signature_hash: str, action: EpisodeAction,
                reward: float, replay_failed: bool, failed_oracles: list[str],
                observation: Optional[SelectorObservation] = None,
                source: str = "", protocol_hash: Optional[str] = None) -> None:
        self.runs += 1
        # Sanitize reward: NaN / ±Inf upstream would corrupt total / average
        # reward and silently poison logging dashboards. Clamp to 0.0 with a
        # bounded magnitude so a single bad calculator step cannot blow up
        # the running total.
        try:
            r = float(reward)
        except Exception:
            r = 0.0
        if not math.isfinite(r):
            r = 0.0
        # Hard clamp to a sane range; individual reward terms are designed to
        # stay within a few units, so |r| > 100 indicates a calculator bug.
        if r > 100.0:
            r = 100.0
        elif r < -100.0:
            r = -100.0
        self.total_reward += r
        self.last_reward = r
        self.seen_signatures.add(signature_hash)
        self.seen_seed_ids.add(action.seed_id)
        self.seen_layers.add(action.seed_layer)
        if source:
            self.seen_sources.add(source)
        if protocol_hash:
            self.seen_protocol_hashes.add(protocol_hash)
        self.replay_failures += int(replay_failed)
        self.seen_oracles.update(failed_oracles)
        if observation is not None:
            self.last_observation = observation


class RewardCalculator:
    """Composable reward with explicit debug breakdown."""

    def calculate(self, result: Any, signature_info: Dict[str, Any],
                  action: EpisodeAction, state: RewardState) -> RewardContract:
        signature_hash = str(signature_info["hash"])
        reports = list(getattr(result, "oracle_reports", []) or [])
        failed_oracles = [r.name for r in reports if _report_status(r) in {"fail", "error"}]
        # Selector-side invalid mutation errors (e.g. ``mutation_not_applicable``)
        # are NOT bug findings; they reflect the selector picking an impossible
        # action. Treating them as ``interesting`` would inflate finding signal
        # and reward the policy for emitting more invalid actions. We isolate
        # them with a small fixed penalty instead.
        result_error = str(getattr(result, "error", "") or "")
        invalid_mutation = any(
            result_error.startswith(p)
            for p in ("mutation_not_applicable", "mutation_bad_intensity", "mutation_unknown")
        )
        replay_failed_real = (not bool(getattr(result, "ok", False))) and not invalid_mutation
        interesting = replay_failed_real or bool(failed_oracles)
        new_signature = interesting and signature_hash not in state.seen_signatures

        status_counts = {status: 0 for status in ORACLE_STATUSES}
        notes: Dict[str, Any] = {"reward_contract_version": "v1"}
        severity = 0.0
        backend_report = None
        reset_report = None
        for report in reports:
            status = _report_status(report)
            status_counts[status] = status_counts.get(status, 0) + 1
            if report.name == "contact_force":
                notes["contact_force_signal"] = "contact_count_proxy"
            if report.name == "backend_diff":
                backend_report = report
            if report.name == "reset_repro":
                reset_report = report
            severity += max(float(getattr(report, "severity", 0.0) or 0.0), 0.0)

        meta = getattr(result, "meta", {}) or {}
        source = str(action.extra.get("seed_source") or meta.get("source") or "")
        protocol_hash = str(meta.get("protocol_hash") or "") or None
        trace = getattr(result, "trace", None)
        reset_meta = meta.get("reset_repro") or {}
        reset_delta = _float_or_none(
            reset_meta.get("reset_repro_delta", meta.get("reset_repro_delta", 0.0))
        ) or 0.0
        backend_residual = _backend_diff_residual(backend_report, meta)
        trace_features = _trace_features(trace)

        observation = SelectorObservation(
            seed_id=str(getattr(result, "seed_id", "") or action.seed_id),
            layer=str(getattr(result, "layer", "") or action.seed_layer),
            source=source,
            protocol_hash=protocol_hash,
            action_kind=action.trajectory_kind,
            mutator_id=action.mutator_id,
            status_counts=status_counts,
            failed_oracles=[report.name for report in reports if _report_status(report) == "fail"],
            unsupported_oracles=[report.name for report in reports if _report_status(report) == "unsupported"],
            skipped_oracles=[report.name for report in reports if _report_status(report) == "skipped"],
            error_oracles=[report.name for report in reports if _report_status(report) == "error"],
            reset_repro_status=_report_status(reset_report),
            reset_repro_delta=reset_delta,
            backend_diff_status=_report_status(backend_report),
            backend_diff_residual=backend_residual,
            trace_features=trace_features,
            diversity_features={
                "seed_seen_before": action.seed_id in state.seen_seed_ids,
                "layer_seen_before": action.seed_layer in state.seen_layers,
                "source_seen_before": source in state.seen_sources if source else False,
                "protocol_seen_before": protocol_hash in state.seen_protocol_hashes if protocol_hash else False,
                "oracle_coverage_ratio": len(state.seen_oracles) / 6.0,
            },
            reward_context={
                "interesting": interesting,
                "signature_hash": signature_hash,
                "replay_ok": bool(getattr(result, "ok", False)),
            },
        )

        new_oracles = [name for name in failed_oracles if name not in state.seen_oracles]
        reset_repro_bonus = 0.0
        if observation.reset_repro_status in {"fail", "error"}:
            reset_repro_bonus = 0.20 * min(reset_delta / 1e-3, 5.0)
        elif reset_delta > 0.0:
            reset_repro_bonus = 0.02 * min(reset_delta / 1e-3, 1.0)

        backend_diff_bonus = 0.0
        if observation.backend_diff_status == "fail" and backend_residual is not None:
            backend_diff_bonus = 0.20 * min(backend_residual / 1e-3, 5.0)
        elif observation.backend_diff_status == "error":
            backend_diff_bonus = 0.30

        trace_instability_bonus = 0.25 * max(
            _scaled_log(trace_features.get("qvel_norm_max"), denom=10.0),
            _scaled_log(trace_features.get("qacc_norm_max"), denom=12.0),
        )

        unsupported_penalty = -0.05 * (status_counts.get("unsupported", 0) + status_counts.get("skipped", 0))
        breakdown = {
            "oracle_severity": severity,
            "status_fail_bonus": 0.30 * status_counts.get("fail", 0),
            "status_error_bonus": 0.50 * status_counts.get("error", 0),
            "reset_repro_bonus": reset_repro_bonus,
            "backend_diff_bonus": backend_diff_bonus,
            "trace_instability_bonus": trace_instability_bonus,
            "new_signature_bonus": 1.0 if new_signature else 0.0,
            "oracle_coverage_bonus": 0.25 * len(new_oracles),
            "seed_diversity_bonus": 0.10 if action.seed_id not in state.seen_seed_ids else 0.0,
            "layer_diversity_bonus": 0.20 if action.seed_layer not in state.seen_layers else 0.0,
            "source_diversity_bonus": 0.10 if source and source not in state.seen_sources else 0.0,
            "protocol_diversity_bonus": 0.15 if protocol_hash and protocol_hash not in state.seen_protocol_hashes else 0.0,
            "replay_failure_penalty": -1.0 if replay_failed_real else 0.0,
            "invalid_mutation_penalty": -0.10 if invalid_mutation else 0.0,
            "duplicate_signature_penalty": -0.50 if interesting and not new_signature else 0.0,
            "unsupported_oracle_penalty": unsupported_penalty,
        }
        total = float(sum(breakdown.values()))
        notes["reset_repro_status"] = observation.reset_repro_status
        notes["backend_diff_status"] = observation.backend_diff_status
        return RewardContract(
            reward=total,
            breakdown=breakdown,
            new_signature=new_signature,
            failed_oracles=failed_oracles,
            coverage_gains={
                "new_signature": new_signature,
                "new_oracle": bool(new_oracles),
                "new_seed": action.seed_id not in state.seen_seed_ids,
                "new_layer": action.seed_layer not in state.seen_layers,
                "new_source": bool(source and source not in state.seen_sources),
                "new_protocol": bool(protocol_hash and protocol_hash not in state.seen_protocol_hashes),
            },
            notes=notes,
            observation=observation,
        )


def _report_status(report: Any) -> str:
    if report is None:
        return "skipped"
    status = getattr(report, "status", None)
    if status in ORACLE_STATUSES:
        return status
    return "fail" if getattr(report, "failed", False) else "pass"


def _float_or_none(value: Any) -> Optional[float]:
    try:
        numeric = float(value)
    except Exception:
        return None
    if not math.isfinite(numeric):
        # NaN / ±Inf upstream (e.g. blown-up trace stats from an unstable
        # simulation) must not propagate into reward terms or observation
        # features, where they would silently corrupt every downstream value.
        return None
    return numeric


def _backend_diff_residual(report: Any, meta: Dict[str, Any]) -> Optional[float]:
    if report is not None:
        evidence = getattr(report, "evidence", {}) or {}
        for candidate in (getattr(report, "signal_value", None), evidence.get("residual")):
            numeric = _float_or_none(candidate)
            if numeric is not None:
                return numeric
    return _float_or_none(meta.get("backend_diff_residual"))


def _trace_features(trace: Any) -> Dict[str, Any]:
    if trace is None:
        return {
            "qpos_norm_final": 0.0,
            "qvel_norm_max": 0.0,
            "qacc_norm_max": 0.0,
            "contact_count_max": 0.0,
            "sensor_norm_max": 0.0,
            "reward_total": 0.0,
            "finite_flag": 0.0,
        }
    return {
        "qpos_norm_final": _float_or_none(getattr(trace, "qpos_norm_final", 0.0)) or 0.0,
        "qvel_norm_max": _float_or_none(getattr(trace, "qvel_norm_max", 0.0)) or 0.0,
        "qacc_norm_max": _float_or_none(getattr(trace, "qacc_norm_max", 0.0)) or 0.0,
        "contact_count_max": _float_or_none(getattr(trace, "contact_count_max", 0.0)) or 0.0,
        "sensor_norm_max": _float_or_none(getattr(trace, "sensor_norm_max", 0.0)) or 0.0,
        "reward_total": _float_or_none(getattr(trace, "reward_total", 0.0)) or 0.0,
        "finite_flag": 1.0 if bool(getattr(trace, "finite", False)) else 0.0,
    }


def _scaled_log(value: Any, *, denom: float) -> float:
    try:
        numeric = abs(float(value or 0.0))
    except Exception:
        return 0.0
    if not math.isfinite(numeric) or numeric <= 0.0:
        return 0.0
    return min(math.log1p(numeric) / max(denom, 1e-6), 1.0)

