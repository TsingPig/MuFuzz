"""Trajectory protocol dataclasses — 轨迹协议的数据类定义。

================================================================================
什么是 Trajectory（轨迹）？
================================================================================
MuJoCo 是一个物理模拟器（类似游戏引擎）。你在里面放一个机器人，给它发指令让它动。
"轨迹"就是机器人在一段时间内的"运动录像"——每一帧的位置、速度、关节角度等。

TrajectoryProtocol 不是录像本身，而是"拍摄录像的说明书"：
  ❌ 不存视频文件（太大、浪费）
  ✅ 存一份菜谱："从第3个关键帧开始，用正弦波控制左手电机，振幅0.3，跑100步"

这份说明书包含 6 个部分（对应下面 6 个子 dataclass）：
┌──────────────────┬──────────┬────────────────────────────────────┐
│ 部分              │ 中文     │ 干什么                             │
├──────────────────┼──────────┼────────────────────────────────────┤
│ InitialState     │ 初始姿势 │ 机器人一开始站哪儿、关节什么角度    │
│ ActionSequence   │ 动作序列 │ 怎么控制电机（零/随机/正弦/单电机） │
│ ResetProtocol    │ 重置方式 │ 跑多少次、每次动作一不一样          │
│ SolverProfile    │ 求解器   │ 物理计算的精度和时间步长            │
│ BackendProfile   │ 后端     │ 用 CPU 还是 GPU 跑                  │
│ RolloutProfile   │ 记录设置 │ 要不要记录传感器、碰撞信息          │
└──────────────────┴──────────┴────────────────────────────────────┘

================================================================================
这个文件在项目中的角色：中枢数据格式
================================================================================
TrajectoryProtocol 被约 20 个模块 import，是 MuFuzz 系统的"测试任务单"格式。
RL 智能体生成它 → replay 引擎执行它 → oracle（判定器）检查执行结果有没有异常。

主要使用方分三大类：
  1. 核心执行引擎：src/trajectory/replay.py（重放引擎）、src/runner/episode.py（单次实验）
  2. RL 强化学习系统：src/rl/actions.py、src/rl/interface.py、src/rl/selectors.py
  3. 种子生成 & 工具：tools/composer/build_trajectory_seeds.py、tools/triage/、tools/viz/

设计理念：A trajectory protocol is a *replayable specification*; we never persist
raw mjData binaries.（轨迹协议是可重放规格书，绝不存原始二进制数据。）
================================================================================
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

# ── 动作类型枚举 ──────────────────────────────────────────────────────────────
# RL 智能体或规则基线可以从中选择一种动作模式，含义如下：
#   zero_control          — 什么都不做，电机输出恒为 0（空白对照组）
#   random_control        — 每步随机采样电机指令
#   sinusoidal_control    — 用正弦波驱动电机（周期性摆动）
#   single_actuator_sweep — 只控制某一个电机，从小到大扫一遍（找到最弱关节）
#   push_like             — 模拟"推一把"的外力扰动
#   grasp_lift_like       — 模拟抓取、抬起的复合动作
#   reset_replay          — 重置后原样重放之前录好的动作
ACTION_KINDS = (
    "zero_control",
    "random_control",
    "sinusoidal_control", 
    "single_actuator_sweep",
    "push_like",
    "grasp_lift_like",
    "reset_replay",
)


@dataclass
class InitialState:
    """初始状态：机器人仿真开始时的姿势和速度。

    相当于说"开机时机器人摆成什么造型"。
    """
    qpos: Optional[List[float]] = None      # 关节位置（角度），None 表示用默认值
    qvel: Optional[List[float]] = None      # 关节速度，None 表示静止
    use_keyframe: Optional[str] = None      # 用 MJCF 里预定义的某个关键帧姿势
    perturb_scale: float = 0.0              # 在上面加多少高斯噪声（0=不扰动，越大越抖）

    def to_dict(self): return asdict(self)


@dataclass
class ActionSequence:
    """动作序列：告诉模拟器"在接下来的时间里怎么控制电机"。

    这是 protocol 最核心的字段——决定机器人实际上怎么动。
    """
    kind: str = "zero_control"              # 动作类型，必须是 ACTION_KINDS 之一
    horizon: int = 100                      # 跑多少步（每步 = 一个物理时间步）
    amplitude: float = 0.0                  # 动作幅度（电机输出缩放因子）
    frequency: float = 1.0                  # 正弦波频率（仅 sinusoidal_control 用）
    actuator_index: Optional[int] = None    # 目标电机编号（仅 single_actuator_sweep 用）
    extra: Dict[str, Any] = field(default_factory=dict)  # 扩展字段，留给未来新动作类型

    def to_dict(self): return asdict(self)


@dataclass
class ResetProtocol:
    """重置协议：跑完一轮后是否重置、重置几次。

    多次重置 + 相同动作 → 检测"重置后行为是否一致"（可复现性 oracle）。
    """
    n_resets: int = 1                       # 总共跑几轮（每轮从初始状态重新开始）
    same_action_each: bool = True           # 每轮用一模一样的动作，还是每轮重新随机

    def to_dict(self): return asdict(self)


@dataclass
class SolverProfile:
    """求解器配置：控制物理计算的精度和速度。

    不同求解器对同一场景可能算出不同结果——这是"后端差异 oracle"的基础。
    - EULER:  最快但最粗糙
    - RK4:    精度高但慢（四阶龙格-库塔法）
    - IMPLICIT: 隐式积分，对刚性系统更稳定
    """
    timestep: Optional[float] = None        # 物理时间步长（秒），None=用模型默认值
    integrator: Optional[str] = None        # 积分器类型："EULER" / "RK4" / "IMPLICIT"
    iterations: Optional[int] = None        # 每步迭代次数，越多越精确但越慢

    def to_dict(self): return asdict(self)


@dataclass
class BackendProfile:
    """后端配置：用 CPU 还是 GPU 跑模拟。

    - classic: MuJoCo 原生 CPU 后端
    - mjx:     MuJoCo XLA（JAX/GPU 加速），目前 replay 尚未实现
    """
    backend: str = "classic"                # classic | mjx
    device: str = "cpu"                     # cpu | gpu

    def to_dict(self): return asdict(self)


@dataclass
class RolloutProfile:
    """记录配置：控制 rollout 过程中采集哪些数据。

    传感器数据（关节力矩、触觉等）和碰撞数据是很多 oracle 的输入。
    """
    record_every: int = 1                   # 每隔几步记录一次（1=每步都记）
    capture_sensors: bool = True            # 是否记录传感器数据
    capture_contacts: bool = True           # 是否记录碰撞/接触数据

    def to_dict(self): return asdict(self)


@dataclass
class TrajectoryProtocol:
    """轨迹协议：一份完整的"测试任务单"。

    把上面 6 个部分组合在一起，就构成了一次 fuzz 测试的完整规格。
    RL 智能体生成它 → replay 引擎执行它 → oracle 判定结果。
    """
    initial_state: InitialState = field(default_factory=InitialState)
    action_sequence: ActionSequence = field(default_factory=ActionSequence)
    reset_protocol: ResetProtocol = field(default_factory=ResetProtocol)
    rollout_profile: RolloutProfile = field(default_factory=RolloutProfile)
    solver_profile: SolverProfile = field(default_factory=SolverProfile)
    backend_profile: BackendProfile = field(default_factory=BackendProfile)
    random_seed: int = 0                    # 随机种子，保证可复现

    def to_dict(self) -> Dict[str, Any]:
        """把整个 protocol 序列化成字典（用于存 JSON 或传参）。"""
        return {
            "initial_state": self.initial_state.to_dict(),
            "action_sequence": self.action_sequence.to_dict(),
            "reset_protocol": self.reset_protocol.to_dict(),
            "rollout_profile": self.rollout_profile.to_dict(),
            "solver_profile": self.solver_profile.to_dict(),
            "backend_profile": self.backend_profile.to_dict(),
            "random_seed": self.random_seed,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrajectoryProtocol":
        """从字典反序列化回 TrajectoryProtocol（从 JSON 恢复任务单）。"""
        d = d or {}
        return cls(
            initial_state=InitialState(**(d.get("initial_state") or {})),
            action_sequence=ActionSequence(**(d.get("action_sequence") or {})),
            reset_protocol=ResetProtocol(**(d.get("reset_protocol") or {})),
            rollout_profile=RolloutProfile(**(d.get("rollout_profile") or {})),
            solver_profile=SolverProfile(**(d.get("solver_profile") or {})),
            backend_profile=BackendProfile(**(d.get("backend_profile") or {})),
            random_seed=int(d.get("random_seed", 0)),
        )


def protocol_hash(protocol: TrajectoryProtocol | Dict[str, Any]) -> str:
    """给一份 protocol 生成稳定的短哈希（8 字节 BLAKE2s）。

    用途：同一个 protocol 永远算出同一个哈希 → 可以用来去重、索引、比对。
    """
    payload = protocol.to_dict() if isinstance(protocol, TrajectoryProtocol) else dict(protocol or {})
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.blake2s(text.encode("utf-8"), digest_size=8).hexdigest()
