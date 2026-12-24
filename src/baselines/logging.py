"""Shared JSONL, summary, signature, and finding logging for baselines."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from ..runner import RunResult
from ..runner.types import ORACLE_STATUSES
from ..trajectory.protocol import TrajectoryProtocol, protocol_hash
from ..triage.finding import Finding
from ..triage.signature import signature_from_run_result


def reports_to_dict(reports) -> list:
    out = []
    for report in reports:
        if hasattr(report, "to_dict"):
            out.append(report.to_dict())
        else:
            out.append({
                "name": getattr(report, "name", "unknown"),
                "status": getattr(report, "status", "fail" if getattr(report, "failed", False) else "pass"),
                "severity": getattr(report, "severity", 0.0),
                "failed": getattr(report, "failed", False),
                "signal_value": getattr(report, "signal_value", None),
                "threshold": getattr(report, "threshold", None),
                "reason": getattr(report, "reason", None),
                "evidence": getattr(report, "evidence", {}),
                "notes": getattr(report, "notes", {}),
            })
    return out


def _status_counts_template() -> dict:
    return {status: 0 for status in ORACLE_STATUSES}


def _report_status(report) -> str:
    status = getattr(report, "status", None)
    if status in ORACLE_STATUSES:
        return status
    return "fail" if getattr(report, "failed", False) else "pass"


def _oracle_names_by_status(reports, status: str) -> list[str]:
    return [getattr(report, "name", "unknown") for report in reports if _report_status(report) == status]


def _bump_oracle_summary(summary: dict, reports) -> None:
    status_counts = summary.setdefault("oracle_status_counts", _status_counts_template())
    by_name = summary.setdefault("oracle_status_by_name", {})
    triggers = summary.setdefault("oracle_trigger_counts", {})
    failures = summary.setdefault("oracle_failures", {})
    for report in reports:
        name = getattr(report, "name", "unknown")
        status = _report_status(report)
        status_counts[status] = status_counts.get(status, 0) + 1
        per = by_name.setdefault(name, _status_counts_template())
        per[status] = per.get(status, 0) + 1
        if status in {"fail", "error"}:
            triggers[name] = triggers.get(name, 0) + 1
            failures[name] = failures.get(name, 0) + 1


def _rel(repo: Path, path: Path) -> str:
    try:
        return str(path.relative_to(repo)).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


class BaselineRunLogger:
    """Writes the baseline contract shared by random/rule/future selectors."""

    def __init__(self, repo: Path | str, out_dir: Path | str, *,
                 baseline: str, config: dict, corpus_summary: dict):
        self.repo = Path(repo)
        self.out_dir = (self.repo / out_dir).resolve()
        self.baseline = baseline
        self.config = dict(config)
        self.corpus_summary = dict(corpus_summary)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.run_log_path = self.out_dir / "run_log.jsonl"
        self._log_f = None
        self._seen_signatures: set[str] = set()
        self._sampled_seed_ids: list[str] = []
        self._finding_count = 0
        # Reportability gate: only L0 (actor) layer counts as reportable
        # candidate findings. L1/L2/L3 signals are augmentation-only.
        self._augmentation_signal_count = 0
        self._augmentation_layer_counts: dict[str, int] = {}
        self._t0 = time.time()
        self.summary = {
            "baseline": baseline,
            "runs": 0,
            "ok": 0,
            "replay_failed": 0,
            "finding_count": 0,
            "findings": 0,
            "mutation_requested": 0,
            "mutation_applied": 0,
            "mutation_failed": 0,
            "unique_signature_count": 0,
            "unique_signatures": 0,
            "duplicate_signatures": 0,
            "oracle_failures": {},
            "oracle_trigger_counts": {},
            "oracle_status_counts": _status_counts_template(),
            "oracle_status_by_name": {},
            "sampled_seed_ids": [],
            "config": self.config,
            **self.corpus_summary,
        }

    def __enter__(self):
        self._log_f = self.run_log_path.open("w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def record(self, index: int, result: RunResult,
               protocol: TrajectoryProtocol,
               mutation: Optional[dict],
               elapsed_sec: float,
               action_label: str = "") -> dict:
        sig = signature_from_run_result(result)
        run_id = f"{self.baseline}_{index:05d}_{sig.sig_hash}"
        record = {
            "run_id": run_id,
            "baseline": self.baseline,
            "seed_id": result.seed_id,
            "layer": result.layer,
            "ok": result.ok,
            "error": result.error,
            "severity": result.severity,
            "any_failed": result.any_failed,
            "signature": sig.sig_hash,
            "signature_kind": sig.failure_kind,
            "strategy_action": action_label,
            "mutation": mutation,
            "protocol": protocol.to_dict(),
            "oracle_reports": reports_to_dict(result.oracle_reports),
            "trace_summary": result.trace.to_dict() if result.trace else {},
            "meta": result.meta,
            "elapsed_sec": elapsed_sec,
        }
        if self._log_f is None:
            raise RuntimeError("BaselineRunLogger must be used as a context manager")
        self._log_f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._sampled_seed_ids.append(result.seed_id)
        self.summary["runs"] += 1
        self.summary["ok"] += int(result.ok)
        self.summary["replay_failed"] += int(not result.ok)
        if mutation is not None:
            self.summary["mutation_requested"] += 1
        mut_meta = (result.meta or {}).get("mutation", {})
        if mut_meta.get("applied"):
            self.summary["mutation_applied"] += 1
        elif mutation is not None:
            self.summary["mutation_failed"] += 1
        _bump_oracle_summary(self.summary, result.oracle_reports)

        failed_reports = [r for r in result.oracle_reports if r.failed]
        # Invalid-mutation rollouts (selector picked an action the seed
        # cannot accept) must not be promoted to candidate findings. They
        # reflect selector quality, not seed bugs.
        from ..rl.behavior_signature import is_invalid_mutation_error
        if is_invalid_mutation_error(result.error):
            self.summary["invalid_mutation_count"] = int(
                self.summary.get("invalid_mutation_count", 0)
            ) + 1
            return record
        if (not result.ok) or failed_reports:
            if sig.sig_hash in self._seen_signatures:
                self.summary["duplicate_signatures"] += 1
            self._seen_signatures.add(sig.sig_hash)
            # Reportability gate: L1/L2/L3 oracle signals are recorded as
            # augmentation signals only (no Finding dump, no candidate-
            # findings count). Only L0 (actor) seeds yield reportable
            # candidate findings.
            if str(record["layer"]) != "actor":
                self._augmentation_signal_count += 1
                layer_key = str(record["layer"] or "unknown")
                self._augmentation_layer_counts[layer_key] = (
                    self._augmentation_layer_counts.get(layer_key, 0) + 1
                )
                return record
            self._finding_count += 1
            finding_path = self.out_dir / f"{run_id}.json"
            rel_path = _rel(self.repo, finding_path)
            reports = reports_to_dict(result.oracle_reports)
            finding = Finding(
                finding_id=run_id,
                seed_id=result.seed_id,
                layer=result.layer,
                signature=sig.sig_hash,
                source=(result.meta or {}).get("source") or "",
                model_path=(result.meta or {}).get("model_path"),
                oracle_signals=reports,
                oracle_reports=reports,
                failed_oracles=_oracle_names_by_status(result.oracle_reports, "fail") + _oracle_names_by_status(result.oracle_reports, "error"),
                skipped_oracles=_oracle_names_by_status(result.oracle_reports, "skipped"),
                unsupported_oracles=_oracle_names_by_status(result.oracle_reports, "unsupported"),
                trace_summary=result.trace.to_dict() if result.trace else {},
                action_history=[
                    {"stage": "mutation", **(mutation or {})},
                    {"stage": "trajectory_action",
                     **protocol.action_sequence.to_dict()},
                ],
                protocol=protocol.to_dict(),
                protocol_hash=protocol_hash(protocol),
                random_seed=int(protocol.random_seed),
                runner_config=self.config,
                backend=protocol.backend_profile.backend,
                replay_meta=result.meta,
                error=result.error,
                reproduction_command=f"python tools/triage/repro.py {rel_path}",
                mutation=mutation,
                notes={
                    "replay_error": result.error,
                    "signature_kind": sig.failure_kind,
                    "strategy_action": action_label,
                    "baseline": self.baseline,
                    "claim_status": "candidate finding / oracle signal only; not a confirmed MuJoCo bug",
                },
            )
            finding.dump(str(self.out_dir))
        return record

    def close(self) -> None:
        if self._log_f is not None:
            self._log_f.close()
            self._log_f = None
        self.summary["finding_count"] = self._finding_count
        self.summary["findings"] = self._finding_count
        # Reportability gate exposure.
        self.summary["candidate_findings_layer_policy"] = "L0_only"
        self.summary["augmentation_signal_count"] = int(self._augmentation_signal_count)
        self.summary["augmentation_signal_count_by_layer"] = dict(
            sorted(self._augmentation_layer_counts.items())
        )
        self.summary["unique_signature_count"] = len(self._seen_signatures)
        self.summary["unique_signatures"] = len(self._seen_signatures)
        self.summary["sampled_seed_ids"] = list(self._sampled_seed_ids)
        self.summary["elapsed_sec"] = time.time() - self._t0
        self.summary["run_log"] = str(self.run_log_path.relative_to(self.repo)).replace("\\", "/")
        (self.out_dir / "summary.json").write_text(
            json.dumps(self.summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
