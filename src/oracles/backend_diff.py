"""Backend differential oracle (interface only in v2.0-β).

The interface accepts replay_meta with `backend_diff_residual` to support
future MJX-vs-classic comparisons. By default it reports unsupported.
"""
from __future__ import annotations

from ..runner.types import OracleReport


class BackendDiffOracle:
    name = "backend_diff"

    RESIDUAL_THRESHOLD = 1e-3

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        meta = replay_meta or {}
        residual = meta.get("backend_diff_residual")
        probe = meta.get("backend_probe") or {}
        if residual is None:
            return OracleReport(name=self.name, status="unsupported", severity=0.0,
                                threshold=self.RESIDUAL_THRESHOLD,
                                reason=(probe.get("reason") or "classic_only_backend_diff_not_available"),
                                evidence={
                                    "backend": meta.get("backend", "classic"),
                                    "requested_backend": meta.get("backend_requested", meta.get("backend", "classic")),
                                    "executed_backend": meta.get("backend_executed"),
                                    "available_backends": probe.get("available_backends", ["classic"]),
                                    "probe_status": probe.get("status", "unsupported"),
                                })
        try:
            r = float(residual)
        except Exception:
            return OracleReport(name=self.name, status="error", severity=1.0,
                                threshold=self.RESIDUAL_THRESHOLD,
                                reason="invalid_backend_diff_residual",
                                evidence={"backend_diff_residual": residual})
        if r > self.RESIDUAL_THRESHOLD:
            return OracleReport(name=self.name, status="fail",
                                severity=min(5.0, r / self.RESIDUAL_THRESHOLD),
                                signal_value=r, threshold=self.RESIDUAL_THRESHOLD,
                                reason="backend_residual_threshold_exceeded",
                                evidence={"residual": r})
        return OracleReport(name=self.name, status="pass", severity=0.0,
                            signal_value=r, threshold=self.RESIDUAL_THRESHOLD,
                            evidence={"residual": r})
