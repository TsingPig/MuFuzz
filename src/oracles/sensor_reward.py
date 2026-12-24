"""Sensor / observation / reward consistency oracle.

First-stage check: flag non-finite or excessively large sensor norms.
"""
from __future__ import annotations

from ..runner.types import OracleReport


class SensorRewardOracle:
    name = "sensor_reward"

    SENSOR_NORM_THRESHOLD = 1e6

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")
        evidence = {}
        sev = 0.0
        signal = 0.0
        sn = trace.sensor_norm_max
        if sn is not None:
            evidence["sensor_norm_max"] = sn
            signal = max(signal, float(sn))
            if sn > self.SENSOR_NORM_THRESHOLD:
                sev += min(5.0, sn / self.SENSOR_NORM_THRESHOLD)
        # reward NaN check
        rt = trace.reward_total
        if rt is not None:
            evidence["reward_total"] = rt
            try:
                import math
                if not math.isfinite(rt):
                    sev += 5.0
                    evidence["reward_nonfinite"] = True
            except Exception:
                pass
        status = "fail" if sev > 0.5 else "pass"
        return OracleReport(name=self.name, status=status, severity=sev,
                            signal_value=signal, threshold=self.SENSOR_NORM_THRESHOLD,
                            reason="sensor_or_reward_threshold_exceeded" if status == "fail" else None,
                            evidence=evidence)
