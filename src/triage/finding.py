"""Finding record dumped to disk after an interesting RunResult."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class Finding:
    finding_id: str
    seed_id: str
    layer: str
    signature: str
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    source: str = ""
    model_path: Optional[str] = None
    oracle_signals: List[Dict[str, Any]] = field(default_factory=list)
    oracle_reports: List[Dict[str, Any]] = field(default_factory=list)
    failed_oracles: List[str] = field(default_factory=list)
    skipped_oracles: List[str] = field(default_factory=list)
    unsupported_oracles: List[str] = field(default_factory=list)
    trace_summary: Dict[str, Any] = field(default_factory=dict)
    action_history: List[Dict[str, Any]] = field(default_factory=list)
    protocol: Dict[str, Any] = field(default_factory=dict)
    protocol_hash: Optional[str] = None
    random_seed: Optional[int] = None
    runner_config: Dict[str, Any] = field(default_factory=dict)
    backend: str = "classic"
    replay_meta: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    reproduction_command: str = ""
    mutation: Optional[Dict[str, Any]] = None
    reproducible: Optional[bool] = None
    notes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if not data.get("oracle_reports"):
            data["oracle_reports"] = list(data.get("oracle_signals") or [])
        if not data.get("oracle_signals"):
            data["oracle_signals"] = list(data.get("oracle_reports") or [])
        return data

    def dump(self, dirpath: str) -> str:
        os.makedirs(dirpath, exist_ok=True)
        path = os.path.join(dirpath, f"{self.finding_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        return path
