"""Actuator-semantics anomaly oracle.

Catches actuator-side violations: control outputs that ignore ctrlrange,
gear/transmission settings producing absurd torques, or unbounded growth
of the command signal across an episode.

Subtypes:
    ctrl_overflow      ctrl_norm_max above hard limit
    ctrl_runaway       ctrl_norm_final >> ctrl_norm_initial (unbounded growth)
    action_explosion   action_norm_max >> action_norm_initial with no ctrl bound
中文：
执行器语义异常预言器。
捕捉执行器侧的违规行为：控制输出忽略ctrlrange，齿轮/传动设置产生荒谬的扭矩，或者命令信号在剧集中的无界增长。
子类型：
    ctrl_overflow      ctrl_norm_max超过硬限制
    ctrl_runaway       ctrl_norm_final远大于ctrl_norm_initial（无界增长）
    action_explosion   action_norm_max远大于action_norm_initial且没有ctrl限制
    
"""
from __future__ import annotations

from ..runner.types import OracleReport


class ActuatorSemanticsOracle:
    name = "actuator_semantics"

    CTRL_OVERFLOW_THRESHOLD = 1.0e3
    CTRL_RUNAWAY_RATIO = 50.0       # final / initial
    ACTION_EXPLOSION_RATIO = 100.0  # max / initial
    MIN_INITIAL = 1.0e-3            # avoid divide-by-zero on zero-action seeds

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")

        ctrl_max = float(getattr(trace, "ctrl_norm_max", 0.0) or 0.0)
        ctrl_final = float(getattr(trace, "ctrl_norm_final", 0.0) or 0.0)
        act_max = float(getattr(trace, "action_norm_max", 0.0) or 0.0)
        act_initial = float(getattr(trace, "action_norm_initial", 0.0) or 0.0)

        evidence = {
            "ctrl_norm_max": ctrl_max,
            "ctrl_norm_final": ctrl_final,
            "action_norm_max": act_max,
            "action_norm_initial": act_initial,
        }
        threshold = {
            "ctrl_overflow_threshold": self.CTRL_OVERFLOW_THRESHOLD,
            "ctrl_runaway_ratio": self.CTRL_RUNAWAY_RATIO,
            "action_explosion_ratio": self.ACTION_EXPLOSION_RATIO,
        }

        subtype = "none"
        severity = 0.0
        signal: float = ctrl_max

        if ctrl_max > self.CTRL_OVERFLOW_THRESHOLD:
            subtype = "ctrl_overflow"
            severity = min(5.0, ctrl_max / self.CTRL_OVERFLOW_THRESHOLD)
            signal = ctrl_max
        else:
            init_for_ctrl = max(act_initial, self.MIN_INITIAL)
            runaway_ratio = ctrl_final / init_for_ctrl
            explosion_ratio = act_max / init_for_ctrl
            evidence["ctrl_runaway_ratio_observed"] = runaway_ratio
            evidence["action_explosion_ratio_observed"] = explosion_ratio
            if runaway_ratio > self.CTRL_RUNAWAY_RATIO and ctrl_final > 1.0:
                subtype = "ctrl_runaway"
                severity = min(5.0, runaway_ratio / self.CTRL_RUNAWAY_RATIO)
                signal = ctrl_final
            elif explosion_ratio > self.ACTION_EXPLOSION_RATIO and act_max > 1.0:
                subtype = "action_explosion"
                severity = min(5.0, explosion_ratio / self.ACTION_EXPLOSION_RATIO)
                signal = act_max

        evidence["subtype"] = subtype
        if subtype == "none":
            return OracleReport(name=self.name, status="pass", severity=0.0,
                                signal_value=signal, threshold=threshold,
                                evidence=evidence)
        return OracleReport(name=self.name, status="fail", severity=severity,
                            signal_value=signal, threshold=threshold,
                            reason=f"actuator_semantics_violation:{subtype}",
                            evidence=evidence)
