"""Runner request/result types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from ..trajectory.recorder import TraceSummary


ORACLE_STATUSES = ("pass", "fail", "skipped", "unsupported", "error")


@dataclass
class OracleReport:
    name: str
    status: str = "pass"               # pass | fail | skipped | unsupported | error
    severity: float = 0.0          # 0.0 = pass, >0 = anomalous
    failed: bool = False
    signal_value: Optional[Any] = None
    threshold: Optional[Any] = None
    reason: Optional[str] = None
    evidence: Dict[str, Any] = field(default_factory=dict)
    notes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        status = str(self.status or "pass").lower()
        if status not in ORACLE_STATUSES:
            self.reason = self.reason or f"invalid_oracle_status:{self.status}"
            status = "error"
        if self.failed and status == "pass":
            status = "fail"
        self.status = status
        self.failed = status in {"fail", "error"}
        if status == "error" and float(self.severity or 0.0) <= 0.0:
            self.severity = 1.0
        self.notes.setdefault("status", self.status)
        if self.reason is not None:
            self.notes.setdefault("reason", self.reason)
        if self.signal_value is not None:
            self.notes.setdefault("signal_value", self.signal_value)
        if self.threshold is not None:
            self.notes.setdefault("threshold", self.threshold)
        if self.evidence:
            self.notes.setdefault("evidence", self.evidence)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunRequest:
    seed: Any                       # an ActorSeed | SyntheticSceneSeed | OpenEnvSeed | TrajectorySeed
    protocol: Optional[Any] = None  # TrajectoryProtocol; if None, defaults from seed
    oracles: Optional[List[str]] = None  # subset of registered oracles
    mutation: Optional[Dict[str, Any]] = None  # {mutator_id, intensity_mode, random_seed}
    model_xml_override: Optional[str] = None  # multi-step chain: accumulated model XML path


@dataclass
class RunResult:
    ok: bool
    seed_id: str = ""
    layer: str = ""
    trace: Optional[TraceSummary] = None
    oracle_reports: List[OracleReport] = field(default_factory=list)
    error: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def severity(self) -> float:
        return sum(r.severity for r in self.oracle_reports)

    @property
    def any_failed(self) -> bool:
        return any(r.failed for r in self.oracle_reports)
