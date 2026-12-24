"""Finite-state oracle: flags non-finite values in qpos/qvel/qacc."""
from __future__ import annotations

from ..runner.types import OracleReport


class FiniteStateOracle:
    name = "finite_state"

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", severity=0.0,
                                reason="no_trace")
        if not trace.finite:
            return OracleReport(name=self.name, status="fail", severity=10.0,
                                signal_value=0.0, threshold=1.0,
                                reason="non_finite_state",
                                evidence={
                                    "nan_detected": bool(getattr(trace, "nan_detected", False)),
                                    "inf_detected": bool(getattr(trace, "inf_detected", False)),
                                })
        return OracleReport(name=self.name, status="pass", severity=0.0,
                            signal_value=1.0, threshold=1.0)
