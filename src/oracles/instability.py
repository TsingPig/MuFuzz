"""Instability oracle: flags qvel/qacc magnitude blowups.

Note: ``instability`` is treated as a *symptom* tag, not a reportable bug
class on its own. To prevent the policy from collapsing onto one giant
``instability`` family, every fail-status report carries a coarse
``subtype`` (e.g. ``qvel_explosion``, ``startup_burst``,
``contact_force_spike``). Downstream signature/family keys append this
subtype so different physical manifestations become different families.
"""
from __future__ import annotations

from ..runner.types import OracleReport


class InstabilityOracle:
    name = "instability"

    # Empirical thresholds; tuned conservatively. Refined later via calibration.
    QVEL_MAX_THRESHOLD = 1e3
    QACC_MAX_THRESHOLD = 1e5

    # Subtype heuristics
    STARTUP_BURST_STEP_FRAC = 0.1   # blowup within first 10% of horizon
    INITIAL_BURST_RATIO = 0.5       # initial-norm vs max-norm ratio threshold
    CONTACT_SPIKE_THRESHOLD = 50    # contact_count_max above this => contact-driven

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")
        v = trace.qvel_norm_max
        a = trace.qacc_norm_max
        sev = 0.0
        evidence = {"qvel_norm_max": v, "qacc_norm_max": a}
        if v > self.QVEL_MAX_THRESHOLD:
            sev += min(5.0, v / self.QVEL_MAX_THRESHOLD)
        if a > self.QACC_MAX_THRESHOLD:
            sev += min(5.0, a / self.QACC_MAX_THRESHOLD)
        signal = max(
            v / self.QVEL_MAX_THRESHOLD if self.QVEL_MAX_THRESHOLD else 0.0,
            a / self.QACC_MAX_THRESHOLD if self.QACC_MAX_THRESHOLD else 0.0,
        )
        status = "fail" if sev > 0.5 else "pass"
        subtype = self._classify_subtype(trace, status=status)
        evidence["subtype"] = subtype
        return OracleReport(name=self.name, status=status, severity=sev,
                            signal_value=signal,
                            threshold={
                                "qvel_norm_max": self.QVEL_MAX_THRESHOLD,
                                "qacc_norm_max": self.QACC_MAX_THRESHOLD,
                            },
                            reason=(f"instability_threshold_exceeded:{subtype}"
                                    if status == "fail" else None),
                            evidence=evidence)

    def _classify_subtype(self, trace, *, status: str) -> str:
        """Return a coarse subtype tag. ``"none"`` when status is pass."""
        if status != "fail":
            return "none"
        # 1. Non-finite values dominate any other classification.
        if bool(getattr(trace, "nan_detected", False)):
            return "nan_detected"
        if bool(getattr(trace, "inf_detected", False)):
            return "inf_detected"
        v_max = float(getattr(trace, "qvel_norm_max", 0.0) or 0.0)
        a_max = float(getattr(trace, "qacc_norm_max", 0.0) or 0.0)
        v_init = float(getattr(trace, "qvel_norm_initial", 0.0) or 0.0)
        a_init = float(getattr(trace, "qacc_norm_initial", 0.0) or 0.0)
        contact_max = int(getattr(trace, "contact_count_max", 0) or 0)
        # 2. Already blown up at t=0 (or very close to it).
        if v_max > 0.0 and v_init / max(v_max, 1e-9) >= self.INITIAL_BURST_RATIO \
                and v_init > self.QVEL_MAX_THRESHOLD:
            return "startup_burst"
        if a_max > 0.0 and a_init / max(a_max, 1e-9) >= self.INITIAL_BURST_RATIO \
                and a_init > self.QACC_MAX_THRESHOLD:
            return "startup_burst"
        # 3. High contact count combined with qacc explosion -> contact-driven.
        if contact_max >= self.CONTACT_SPIKE_THRESHOLD and a_max > self.QACC_MAX_THRESHOLD:
            return "contact_force_spike"
        # 4. Which axis dominates the failure.
        v_ratio = v_max / self.QVEL_MAX_THRESHOLD if self.QVEL_MAX_THRESHOLD else 0.0
        a_ratio = a_max / self.QACC_MAX_THRESHOLD if self.QACC_MAX_THRESHOLD else 0.0
        if a_ratio > v_ratio and a_max > self.QACC_MAX_THRESHOLD:
            return "qacc_explosion"
        if v_max > self.QVEL_MAX_THRESHOLD:
            return "qvel_explosion"
        return "unknown"
