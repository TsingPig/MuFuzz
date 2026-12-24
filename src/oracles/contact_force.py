"""Contact-force / contact-count anomaly oracle.

This first-stage oracle uses the trace summary's contact_count as a proxy
for "many contacts". A real contact-force magnitude oracle requires
sampling efc_force during replay; that hook will be added together with
the backend differential oracle.
"""
from __future__ import annotations

from ..runner.types import OracleReport


class ContactForceOracle:
    name = "contact_force"

    CONTACT_COUNT_THRESHOLD = 200

    def evaluate(self, trace, *, replay_meta=None) -> OracleReport:
        if trace is None:
            return OracleReport(name=self.name, status="skipped", reason="no_trace")
        c = trace.contact_count_max
        if c > self.CONTACT_COUNT_THRESHOLD:
            sev = min(3.0, c / self.CONTACT_COUNT_THRESHOLD)
            return OracleReport(name=self.name, status="fail", severity=sev,
                                signal_value=c, threshold=self.CONTACT_COUNT_THRESHOLD,
                                reason="contact_count_proxy_threshold_exceeded",
                                evidence={
                                    "contact_count_max": c,
                                    "signal_semantics": "contact_count_proxy_not_force_magnitude",
                                })
        return OracleReport(name=self.name, status="pass", severity=0.0,
                            signal_value=c, threshold=self.CONTACT_COUNT_THRESHOLD,
                            evidence={
                                "contact_count_max": c,
                                "signal_semantics": "contact_count_proxy_not_force_magnitude",
                            })
