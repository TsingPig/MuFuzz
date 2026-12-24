"""Reportable-stability oracle.

While ``instability`` is treated as a *symptom* (numeric blowup, often
trivially reproducible by stuffing qvel at runtime), this oracle flags
behaviour-level stability failures that a human reviewer would actually
file as a bug:

    fall_after_motion   body fell below floor *after* a finite, well-formed
                        simulation (robot lost balance / toppled).
    slow_divergence     qvel kept growing across the episode without ever
                        crossing the hard instability threshold, indicating
                        a slow numeric / control drift.
    energy_collapse     body_z dropped sharply between max and final while
                        the trace was otherwise finite (collapse / fold).

The oracle is intentionally *gated off* whenever the trace shows the
non-finite / hard-instability signatures already owned by
``finite_state`` and ``instability``, so it never double-fires.

中文：
报告稳定性预言器。
虽然``instability``被视为一个*症状*（数值爆炸，通常通过在运行时填充qvel来简单地重现），但这个预言器标记了人类审阅者实际上会将其归类为错误的行为级稳定性失败：
    fall_after_motion   机器人在有限、良好形成的模拟之后跌倒了（机器人失去平衡/倾倒）。
    slow_divergence     qvel在整个剧集中持续增长，但从未超过硬不稳定性阈值，表明数值/控制漂移缓慢。
    energy_collapse     body_z在max和final之间急剧下降，而轨迹的    
其他部分是有限的（崩溃/折叠）。
"""
from __future__ import annotations

from ..runner.types import OracleReport


class ReportableStabilityOracle:
    name = "reportable_stability"

    # Gates: defer to instability/finite_state when these hold.
    INSTABILITY_QVEL_THRESHOLD = 1.0e3
    INSTABILITY_QACC_THRESHOLD = 1.0e5

    # Detection thresholds.
    FALL_BODY_Z = -0.02              # final body z below this with finite trace
    SLOW_DIVERGENCE_RATIO = 3.0      # qvel_final / max(qvel_initial, eps)
    SLOW_DIVERGENCE_FLOOR = 10.0     # need qvel_final at least this large
    ENERGY_COLLAPSE_DROP = 0.3       # body_z_max - body_z_final

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")

        finite = bool(getattr(trace, "finite", True))
        v_max = float(getattr(trace, "qvel_norm_max", 0.0) or 0.0)
        a_max = float(getattr(trace, "qacc_norm_max", 0.0) or 0.0)

        # Gate: hard instability owns that case.
        if (not finite) or v_max > self.INSTABILITY_QVEL_THRESHOLD \
                or a_max > self.INSTABILITY_QACC_THRESHOLD:
            return OracleReport(name=self.name, status="pass", severity=0.0,
                                evidence={"subtype": "none", "gated_by_instability": True})

        v_init = float(getattr(trace, "qvel_norm_initial", 0.0) or 0.0)
        v_final = float(getattr(trace, "qvel_norm_final", 0.0) or 0.0)
        bz_max = getattr(trace, "body_z_max", None)
        bz_final = getattr(trace, "body_z_final", None)

        evidence = {
            "qvel_norm_initial": v_init,
            "qvel_norm_final": v_final,
            "body_z_max": bz_max,
            "body_z_final": bz_final,
        }
        threshold = {
            "fall_body_z": self.FALL_BODY_Z,
            "slow_divergence_ratio": self.SLOW_DIVERGENCE_RATIO,
            "slow_divergence_floor": self.SLOW_DIVERGENCE_FLOOR,
            "energy_collapse_drop": self.ENERGY_COLLAPSE_DROP,
        }

        subtype = "none"
        severity = 0.0
        signal: float = 0.0

        if bz_final is not None and float(bz_final) < self.FALL_BODY_Z:
            subtype = "fall_after_motion"
            severity = min(3.0, abs(float(bz_final) / self.FALL_BODY_Z))
            signal = float(bz_final)
        elif (bz_max is not None and bz_final is not None
              and (float(bz_max) - float(bz_final)) > self.ENERGY_COLLAPSE_DROP
              and float(bz_final) < float(bz_max)):
            drop = float(bz_max) - float(bz_final)
            subtype = "energy_collapse"
            severity = min(3.0, drop / self.ENERGY_COLLAPSE_DROP)
            signal = drop
        else:
            init_for_div = max(v_init, 1.0e-3)
            div_ratio = v_final / init_for_div
            evidence["qvel_divergence_ratio"] = div_ratio
            if div_ratio > self.SLOW_DIVERGENCE_RATIO and v_final > self.SLOW_DIVERGENCE_FLOOR:
                subtype = "slow_divergence"
                severity = min(3.0, div_ratio / self.SLOW_DIVERGENCE_RATIO)
                signal = v_final

        evidence["subtype"] = subtype
        if subtype == "none":
            return OracleReport(name=self.name, status="pass", severity=0.0,
                                signal_value=signal, threshold=threshold,
                                evidence=evidence)
        return OracleReport(name=self.name, status="fail", severity=severity,
                            signal_value=signal, threshold=threshold,
                            reason=f"reportable_stability:{subtype}",
                            evidence=evidence)
