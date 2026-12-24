"""Reset-reproducibility oracle over runner-generated repeated replays."""
from __future__ import annotations

from ..runner.types import OracleReport


class ResetReproOracle:
    name = "reset_repro"
    DELTA_THRESHOLD = 1e-3

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        meta = replay_meta or {}
        repro = meta.get("reset_repro") or {}
        status = repro.get("status")
        if status in {"skipped", "unsupported"}:
            return OracleReport(name=self.name, status=status, severity=0.0,
                                threshold=self.DELTA_THRESHOLD,
                                reason=repro.get("reason") or "reset_repro_not_evaluated",
                                evidence=repro)
        if status == "error":
            return OracleReport(name=self.name, status="error", severity=1.0,
                                threshold=self.DELTA_THRESHOLD,
                                reason=repro.get("reason") or "reset_repro_error",
                                evidence=repro)
        delta = repro.get("reset_repro_delta", meta.get("reset_repro_delta"))
        if delta is None:
            return OracleReport(name=self.name, status="skipped", severity=0.0,
                                threshold=self.DELTA_THRESHOLD,
                                reason="reset_repro_replay_metadata_missing")
        try:
            d = float(delta)
        except Exception:
            return OracleReport(name=self.name, status="error", severity=1.0,
                                threshold=self.DELTA_THRESHOLD,
                                reason="reset_repro_delta_invalid",
                                evidence={"reset_repro_delta": delta})
        if d > self.DELTA_THRESHOLD:
            return OracleReport(name=self.name, status="fail", severity=min(5.0, d * 10),
                                signal_value=d, threshold=self.DELTA_THRESHOLD,
                                reason="reset_repro_delta_threshold_exceeded",
                                evidence=repro)
        return OracleReport(name=self.name, status="pass", severity=0.0,
                            signal_value=d, threshold=self.DELTA_THRESHOLD,
                            evidence=repro)
