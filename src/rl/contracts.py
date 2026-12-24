"""Stable observation and reward contracts for selector-loop experiments."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


# ── 策略网络输入：状态特征向量（24 维）────────────────────────────────────────
# 这是喂给 RL 策略网络的"眼睛"——A2C / PPO / MinimalRL 三个方法共用同一个输入维度。
# 策略通过这个向量感知当前的 fuzzing 状态。
# 24 维由三部分拼接而成：
#
#   [0:8]   全局状态（RewardState.to_features()，reward.py）
#   [8:17]  单步观察（SelectorObservation.feature_vector()，本文件）
#   [17:24] 非平稳感知（RewardState.to_features() 尾段，reward.py）
#
# 为什么是 24 维？
#   - 9 个单步观察维度是设计初始就固定的（见 feature_vector 注释）
#   - 2026-05-31 从 18 升到 24，新增了 6 个"非平稳感知"维度（17-23），
#     让 critic 能感知奖励分布随时间漂移的现象（见 _docs/devlog 的 EV~0 诊断）
#
# 设计原则：
#   所有维度都压缩到 [0,1] 区间（或接近），避免数值尺度差异导致训练不稳定。
#   使用 log1p/比率/缩放等归一化手段，而不是原始物理量。
OBSERVATION_SCHEMA_VERSION = "v1"
REWARD_CONTRACT_VERSION = "v1"
OBSERVATION_FEATURE_DIM = 9  # SelectorObservation.feature_vector 的维度
SELECTOR_FEATURE_DIM = 24     # 策略网络输入维度：A2C / PPO / MinimalRL 共用


def _scaled_log(value: Any, *, denom: float = 10.0) -> float:
    try:
        numeric = abs(float(value or 0.0))
    except Exception:
        return 0.0
    if numeric <= 0.0:
        return 0.0
    return min(math.log1p(numeric) / max(denom, 1e-6), 1.0)


def _scaled_ratio(value: Any, *, max_value: float) -> float:
    try:
        numeric = abs(float(value or 0.0))
    except Exception:
        return 0.0
    if max_value <= 0.0:
        return 0.0
    return min(numeric / max_value, 1.0)


@dataclass
class SelectorObservation:
    """Status-aware observation passed through the selector loop."""

    schema_version: str = OBSERVATION_SCHEMA_VERSION
    seed_id: str = ""
    layer: str = ""
    source: str = ""
    protocol_hash: Optional[str] = None
    action_kind: str = ""
    mutator_id: Optional[str] = None
    status_counts: Dict[str, int] = field(default_factory=dict)
    failed_oracles: List[str] = field(default_factory=list)
    unsupported_oracles: List[str] = field(default_factory=list)
    skipped_oracles: List[str] = field(default_factory=list)
    error_oracles: List[str] = field(default_factory=list)
    reset_repro_status: str = ""
    reset_repro_delta: float = 0.0
    backend_diff_status: str = ""
    backend_diff_residual: Optional[float] = None
    trace_features: Dict[str, Any] = field(default_factory=dict)
    diversity_features: Dict[str, Any] = field(default_factory=dict)
    reward_context: Dict[str, Any] = field(default_factory=dict)

    def feature_vector(self) -> List[float]:
        """单步观察的 9 维特征向量。

        这 9 个维度描述了"上一次 fuzz 测试发生了什么"。
        设计思路：从 oracle 结果、物理信号两个角度摘要每次测试。

        ┌─────┬─────────────────────┬──────────────────────────────────────────┐
        │ 维度 │ 含义                 │ 为什么这样设计                           │
        ├─────┼─────────────────────┼──────────────────────────────────────────┤
        │  0  │ fail/error 比例      │ oracle 失败的密度，越高越有问题           │
        │  1  │ unsupported 比例     │ 有多少 oracle 不支持当前配置（技术信号）  │
        │  2  │ skipped 比例         │ 有多少 oracle 被跳过（通常 0）            │
        │  3  │ reset 差异缩放       │ 重复重置后轨迹偏离了多少（可复现性）       │
        │  4  │ 后端差异缩放         │ CPU/GPU 之间物理量差了多少                 │
        │  5  │ 速度范数 log          │ 机器人动了多快（0=静止，1=极快）          │
        │  6  │ 加速度范数 log        │ 运动剧烈程度（大加速度=可能不稳定）        │
        │  7  │ 碰撞数缩放           │ 碰撞越密集越可能有穿透/接触力问题          │
        │  8  │ 有限性标志            │ NaN/Inf 是否出现（0=正常，1=数值异常）     │
        └─────┴─────────────────────┴──────────────────────────────────────────┘

        所有值 ∈ [0, 1]，通过 _scaled_ratio 或 _scaled_log 归一化。
        """
        status = self.status_counts or {}
        trace = self.trace_features or {}
        return [
            _scaled_ratio(status.get("fail", 0) + status.get("error", 0), max_value=6.0),
            _scaled_ratio(status.get("unsupported", 0), max_value=6.0),
            _scaled_ratio(status.get("skipped", 0), max_value=6.0),
            _scaled_ratio(self.reset_repro_delta, max_value=1e-3),
            _scaled_ratio(self.backend_diff_residual, max_value=1e-3),
            _scaled_log(trace.get("qvel_norm_max"), denom=10.0),
            _scaled_log(trace.get("qacc_norm_max"), denom=12.0),
            _scaled_ratio(trace.get("contact_count_max"), max_value=200.0),
            max(float(trace.get("finite_flag", 1.0) or 0.0), 0.0),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RewardContract:
    """Serializable reward contract for selector and GUI inspection."""

    schema_version: str = REWARD_CONTRACT_VERSION
    reward: float = 0.0
    breakdown: Dict[str, float] = field(default_factory=dict)
    new_signature: bool = False
    failed_oracles: List[str] = field(default_factory=list)
    coverage_gains: Dict[str, bool] = field(default_factory=dict)
    notes: Dict[str, Any] = field(default_factory=dict)
    observation: SelectorObservation = field(default_factory=SelectorObservation)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["observation"] = self.observation.to_dict()
        return data


def observation_schema() -> Dict[str, Any]:
    return {
        "schema_version": OBSERVATION_SCHEMA_VERSION,
        "feature_dim": OBSERVATION_FEATURE_DIM,
        "fields": [
            "status_counts",
            "failed_oracles",
            "unsupported_oracles",
            "skipped_oracles",
            "error_oracles",
            "reset_repro_status",
            "reset_repro_delta",
            "backend_diff_status",
            "backend_diff_residual",
            "trace_features",
            "diversity_features",
            "reward_context",
        ],
        "feature_vector": [
            "fail_or_error_ratio",
            "unsupported_ratio",
            "skipped_ratio",
            "reset_repro_delta_scaled",
            "backend_diff_residual_scaled",
            "qvel_norm_max_log",
            "qacc_norm_max_log",
            "contact_count_scaled",
            "finite_flag",
        ],
    }


def reward_contract_schema() -> Dict[str, Any]:
    return {
        "schema_version": REWARD_CONTRACT_VERSION,
        "breakdown_keys": [
            "oracle_severity",
            "status_fail_bonus",
            "status_error_bonus",
            "reset_repro_bonus",
            "backend_diff_bonus",
            "trace_instability_bonus",
            "new_signature_bonus",
            "oracle_coverage_bonus",
            "seed_diversity_bonus",
            "layer_diversity_bonus",
            "source_diversity_bonus",
            "protocol_diversity_bonus",
            "replay_failure_penalty",
            "duplicate_signature_penalty",
            "unsupported_oracle_penalty",
        ],
    }