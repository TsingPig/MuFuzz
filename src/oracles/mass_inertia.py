"""Mass / inertia anomaly oracle.

Detects episodes whose physical response is inconsistent with the applied
control magnitude, which is a strong indicator that a mass/inertia
property was mutated into a degenerate regime (e.g. near-zero mass,
non-positive-definite inertia tensor causing exploding accelerations
from tiny torques).

Heuristic (trace-only, cheap):

    qacc_norm_max / max(ctrl_norm_max, eps) > QACC_PER_CTRL_RATIO

i.e. tiny actuator output produces unreasonably large accelerations.
Excludes the trivial case where the actuator itself blew up
(``ctrl_norm_max`` already huge -- that belongs to ``actuator_semantics``).

中文：
质量/惯性异常预言器。
当物理响应与施加的控制幅度不一致时检测剧集，这强烈表明质量/惯性属性被突变到一个退化的状态（例如，近零质量，非正定惯性张量导致从微小扭矩产生爆炸性加速度）。
启发式（仅跟踪，廉价）：
    qacc_norm_max / max(ctrl_norm_max, eps) > QACC_PER_CTRL_RATIO
即微小的执行器输出产生不合理的大加速度。排除执行器本身爆炸的简单情况（ctrl_norm_max已经很大 - 这属于actuator_semantics）。

这个oracle对于fuzzing和发现真实bug的意义是，当一个环境的质量或惯性属性被突变到一个退化的状态时，可能会导致物理响应与施加的控制幅度不一致。这种情况可能会导致剧集中的加速度异常大，而控制信号却很小。这个oracle通过检测这种不一致来标记潜在的质量/惯性异常，从而帮助我们发现和调试环境中的问题。
"""
from __future__ import annotations

from ..runner.types import OracleReport


class MassInertiaOracle:
    name = "mass_inertia"

    # If qacc/ctrl ratio exceeds this, classify as inertia-driven blowup.
    QACC_PER_CTRL_RATIO = 1.0e4
    # Minimum absolute qacc to bother flagging (filters noise on tiny models).
    QACC_FLOOR = 1.0e3
    # Upper bound on ctrl_norm_max before we defer to actuator_semantics.
    CTRL_DEFER_THRESHOLD = 1.0e3

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")

        a_max = float(getattr(trace, "qacc_norm_max", 0.0) or 0.0)
        ctrl_max = float(getattr(trace, "ctrl_norm_max", 0.0) or 0.0)
        eps = 1.0  # protect against zero-ctrl episodes (passive replay)
        ratio = a_max / max(ctrl_max, eps)

        evidence = {
            "qacc_norm_max": a_max,
            "ctrl_norm_max": ctrl_max,
            "qacc_per_ctrl_ratio": ratio,
        }
        threshold = {
            "qacc_per_ctrl_ratio": self.QACC_PER_CTRL_RATIO,
            "qacc_floor": self.QACC_FLOOR,
            "ctrl_defer_threshold": self.CTRL_DEFER_THRESHOLD,
        }

        # Only flag when the ratio is anomalous AND qacc is meaningfully
        # large AND the ctrl signal itself is not the source of blowup.
        is_anomalous = (
            ratio > self.QACC_PER_CTRL_RATIO
            and a_max > self.QACC_FLOOR
            and ctrl_max < self.CTRL_DEFER_THRESHOLD
        )

        if not is_anomalous:
            evidence["subtype"] = "none"
            return OracleReport(name=self.name, status="pass", severity=0.0,
                                signal_value=ratio, threshold=threshold,
                                evidence=evidence)

        # Subtype: distinguish "passive" (ctrl ~ 0) from "low-ctrl" inertia
        # anomaly.
        if ctrl_max < 1.0:
            subtype = "passive_blowup"
        else:
            subtype = "low_ctrl_high_accel"
        evidence["subtype"] = subtype

        severity = min(5.0, ratio / self.QACC_PER_CTRL_RATIO)
        return OracleReport(name=self.name, status="fail", severity=severity,
                            signal_value=ratio, threshold=threshold,
                            reason=f"mass_inertia_ratio_exceeded:{subtype}",
                            evidence=evidence)
