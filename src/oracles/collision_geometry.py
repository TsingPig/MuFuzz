"""Collision / geometry anomaly oracle.

Catches symptoms of broken collision geometry: floor penetration,
unexpected geom overlap bursts, or sudden contact-count spikes that look
qualitatively different from the slow build-up that ``contact_force``
flags. This is a complement to ``contact_force`` -- the latter only
gates on a single count threshold.

Subtypes:
    floor_penetration   body_z dipped well below 0 with finite trace
    contact_burst       contact_count_max far above contact_count_min
    geom_overlap        very large peak contact count even at start

中文：
这个oracle的目的是检测与碰撞几何相关的异常情况，这些异常可能表明环境中的碰撞几何存在问题，
例如机器人穿过地面、出现意外的几何重叠或突然的接触计数激增。这些情况通常是由于环境中的碰撞几何被破坏或配置错误引起的。
这个oracle通过分析轨迹中的相关指标（如最小身体高度、接触计数的最大值和最小值）
来识别这些异常情况，并将它们分类为不同的子类型，以帮助我们更好地理解和调试环境中的碰撞几何问题。
与``contact_force`` oracle不同，``collision_geometry`` oracle不仅关注接触计数的绝对值，还关注接触计数的变化模式（例如突然的激增）以及身体高度的异常下降。
这使得它能够捕捉到一些可能被``contact_force``遗漏的碰撞几何异常情况，从而提供更全面的环境质量评估。

我的一个问题是，我L1本身合成场景里的一些穿模问题会被oracle报告吗？


"""
from __future__ import annotations

from ..runner.types import OracleReport


class CollisionGeometryOracle:
    name = "collision_geometry"

    BODY_Z_PENETRATION = -0.05      # robot dropped through the floor
    CONTACT_BURST_DELTA = 200       # max - min contact count
    CONTACT_OVERLAP_PEAK = 800      # absolute peak count flagged as overlap

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")

        c_max = int(getattr(trace, "contact_count_max", 0) or 0)
        c_min = int(getattr(trace, "contact_count_min", 0) or 0)
        bz_min = getattr(trace, "body_z_min", None)
        finite = bool(getattr(trace, "finite", True))

        evidence = {
            "contact_count_min": c_min,
            "contact_count_max": c_max,
            "contact_burst_delta": c_max - c_min,
            "body_z_min": bz_min,
            "finite": finite,
        }
        threshold = {
            "body_z_penetration": self.BODY_Z_PENETRATION,
            "contact_burst_delta": self.CONTACT_BURST_DELTA,
            "contact_overlap_peak": self.CONTACT_OVERLAP_PEAK,
        }

        # Pre-filter: non-finite traces are already covered by finite_state /
        # instability oracles. Do not double-count here.
        if not finite:
            evidence["subtype"] = "none"
            return OracleReport(name=self.name, status="pass", severity=0.0,
                                signal_value=c_max, threshold=threshold,
                                evidence=evidence)

        subtype = "none"
        severity = 0.0
        if bz_min is not None and float(bz_min) < self.BODY_Z_PENETRATION:
            subtype = "floor_penetration"
            severity = min(5.0, abs(float(bz_min) / self.BODY_Z_PENETRATION))
        elif c_max >= self.CONTACT_OVERLAP_PEAK:
            subtype = "geom_overlap"
            severity = min(5.0, c_max / self.CONTACT_OVERLAP_PEAK)
        elif (c_max - c_min) >= self.CONTACT_BURST_DELTA:
            subtype = "contact_burst"
            severity = min(5.0, (c_max - c_min) / self.CONTACT_BURST_DELTA)

        evidence["subtype"] = subtype
        if subtype == "none":
            return OracleReport(name=self.name, status="pass", severity=0.0,
                                signal_value=c_max, threshold=threshold,
                                evidence=evidence)
        return OracleReport(name=self.name, status="fail", severity=severity,
                            signal_value=c_max, threshold=threshold,
                            reason=f"collision_geometry_anomaly:{subtype}",
                            evidence=evidence)
