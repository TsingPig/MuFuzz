"""Episode logging shared by random, rule, weighted, and minimal RL selectors."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict

from ..baselines.logging import (
    _bump_oracle_summary,
    _oracle_names_by_status,
    _rel,
    _report_status,
    _status_counts_template,
    reports_to_dict,
)
from ..trajectory.protocol import protocol_hash
from ..triage.finding import Finding
from .actions import EpisodeAction
from .behavior_signature import (
    _mutator_family,
    _name_with_subtype,
    is_invalid_mutation_error,
)


class EpisodeLogger:
    """Write episode JSONL, summary JSON, and anomalous signal findings."""

    def __init__(self, repo: Path | str, out_dir: Path | str, *,
                 selector_name: str, config: dict, corpus_summary: dict):
        self.repo = Path(repo)
        self.out_dir = (self.repo / out_dir).resolve()
        self.selector_name = selector_name
        self.config = dict(config)
        self.corpus_summary = dict(corpus_summary)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.out_dir / "episodes.jsonl"
        self._log_f = None
        self._t0 = time.time()
        self._seen_signatures: set[str] = set()
        self._signature_counts: Dict[str, int] = {}
        self._model_seed_counts: Counter[str] = Counter()
        self._finding_count = 0
        # Family-level dedup for candidate findings: only the FIRST L0 episode
        # that exhibits a given buglike family key produces a Finding JSON.
        # Repeats are counted in _raw_signal_count.
        self._seen_buglike_families: set[str] = set()
        self._raw_signal_count = 0
        # Selector-side invalid-mutation rollouts (``mutation_not_applicable``
        # / ``mutation_bad_intensity`` / ``mutation_unknown``) are counted
        # separately and excluded from candidate findings and oracle-signal
        # totals. They reflect selector quality, not seed bugs.
        self._invalid_mutation_count = 0
        # Reportability gate: only L0 (actor) layer counts as reportable
        # candidate findings. L1/L2/L3 oracle signals are kept as RL/data
        # augmentation signals only (see _docs/contracts/baseline_contract.md).
        self._augmentation_signal_count = 0
        self._augmentation_layer_counts: Dict[str, int] = {}
        self._oracle_trigger_counts: Dict[str, int] = {}
        self._reward_breakdown_totals: Dict[str, float] = {}
        self.summary: Dict[str, Any] = {
            "selector": selector_name,
            "oracle_mode": self.config.get("oracle_mode", "adaptive"),
            "runs": 0,
            "ok_runs": 0,
            "replay_failures": 0,
            "findings": 0,
            "unique_signatures": 0,
            "duplicate_signatures": 0,
            "top_duplicate_signatures": [],
            "total_reward": 0.0,
            "average_reward": 0.0,
            "reward_breakdown_totals": {},
            "reward_breakdown_averages": {},
            "reward_breakdown_last": {},
            "oracle_trigger_counts": {},
            "oracle_status_counts": _status_counts_template(),
            "oracle_status_by_name": {},
            "selector_state": {},
            "elapsed_sec": 0.0,
            "config": self.config,
            **self.corpus_summary,
        }

    def __enter__(self) -> "EpisodeLogger":
        self._log_f = self.episodes_path.open("w", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def record(self, index: int, *, action: EpisodeAction, result: Any,
               signature_info: Dict[str, Any], reward_info: Dict[str, Any],
               elapsed_sec: float, selector_state: Dict[str, Any]) -> Dict[str, Any]:
        signature_hash = str(signature_info["hash"])
        episode_id = f"{self.selector_name}_{index:05d}_{signature_hash}"
        protocol = action.to_protocol()
        action_extra = dict(action.extra or {})
        model_seed = str(action_extra.get("model_seed_id") or action.seed_id)
        model_path = action_extra.get("model_seed_path")
        if model_seed:
            self._model_seed_counts[model_seed] += 1
        use_count = int(action_extra.get("model_seed_use_count")
                        or self._model_seed_counts.get(model_seed, 0))
        record = {
            "episode_id": episode_id,
            "selector": self.selector_name,
            "index": index,
            "trial_seed": self.config.get("random_seed", self.config.get("seed")),
            "oracle_mode": self.config.get("oracle_mode", "adaptive"),
            "seed_id": getattr(result, "seed_id", action.seed_id),
            "model_seed_id": model_seed,
            "model_seed_path": model_path,
            "layer": getattr(result, "layer", action.seed_layer),
            "source": action_extra.get("seed_source", ""),
            "seed_type": action_extra.get("seed_type", action.seed_layer),
            "trajectory_subtype": action_extra.get("trajectory_subtype", ""),
            "selector_strategy": action_extra.get("selector_strategy", self.selector_name),
            "model_seed_use_count": use_count,
            "trajectory_kind": action.trajectory_kind,
            "mutator_id": action.mutator_id,
            "intensity": action.intensity,
            "ok": bool(getattr(result, "ok", False)),
            "error": getattr(result, "error", None),
            "severity": float(getattr(result, "severity", 0.0) or 0.0),
            "any_failed": bool(getattr(result, "any_failed", False)),
            "signature": signature_hash,
            "signature_components": signature_info,
            "action": action.to_dict(),
            "protocol": protocol.to_dict(),
            "mutation": action.to_mutation(),
            "oracle_reports": reports_to_dict(getattr(result, "oracle_reports", []) or []),
            "trace_summary": result.trace.to_dict() if getattr(result, "trace", None) else {},
            "reward": reward_info,
            "observation": dict(reward_info.get("observation") or {}),
            "meta": getattr(result, "meta", {}) or {},
            "elapsed_sec": elapsed_sec,
        }
        if self._log_f is None:
            raise RuntimeError("EpisodeLogger must be used as a context manager")
        self._log_f.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.summary["runs"] += 1
        self.summary["ok_runs"] += int(record["ok"])
        self.summary["replay_failures"] += int(not record["ok"])
        # NaN/Inf guard: a single corrupted reward must not silently poison
        # ``total_reward`` (which downstream dashboards average over runs).
        import math as _math
        try:
            _rv = float(reward_info["reward"])
        except Exception:
            _rv = 0.0
        if not _math.isfinite(_rv):
            _rv = 0.0
        self.summary["total_reward"] += _rv
        breakdown = reward_info.get("breakdown") or {}
        if isinstance(breakdown, dict):
            numeric_breakdown = {
                str(key): float(value)
                for key, value in breakdown.items()
                if isinstance(key, str) and isinstance(value, (int, float))
            }
            for key, value in numeric_breakdown.items():
                self._reward_breakdown_totals[key] = self._reward_breakdown_totals.get(key, 0.0) + value
            self.summary["reward_breakdown_last"] = dict(sorted(numeric_breakdown.items()))
        self._signature_counts[signature_hash] = self._signature_counts.get(signature_hash, 0) + 1
        self._seen_signatures.add(signature_hash)
        reports_obj = getattr(result, "oracle_reports", []) or []
        _bump_oracle_summary(self.summary, reports_obj)
        for report in reports_obj:
            if getattr(report, "failed", False):
                self._oracle_trigger_counts[report.name] = self._oracle_trigger_counts.get(report.name, 0) + 1

        if (not record["ok"]) or record["any_failed"]:
            # Gate: invalid-mutation rollouts are *not* findings. They reflect
            # the selector picking an action the seed cannot accept; counting
            # them as candidate findings inflates bug-rate and rewards the
            # policy for emitting more invalid actions. We track them
            # separately and short-circuit the L0 finding-dump block below.
            if is_invalid_mutation_error(record.get("error")):
                self._invalid_mutation_count += 1
            else:
                self._raw_signal_count += 1
                # Reportability gate: only L0 (actor layer) signals are dumped
                # as candidate findings. Non-L0 signals are tracked separately
                # as augmentation_signal_count for RL / data-augmentation use.
                if str(record["layer"]) != "actor":
                    self._augmentation_signal_count += 1
                    layer_key = str(record["layer"] or "unknown")
                    self._augmentation_layer_counts[layer_key] = (
                        self._augmentation_layer_counts.get(layer_key, 0) + 1
                    )
                else:
                    # Family-level dedup, key consistent with train_rl.py's
                    # family_counter: subtype-augmented failed + errored names + mutator_family.
                    # Must use _name_with_subtype to match compute_signatures()'s
                    # buglike_components["failed"] / ["errored"] tuples.
                    _failed_aug = sorted(_name_with_subtype(r) for r in reports_obj
                                         if _report_status(r) == "fail")
                    _errored_aug = sorted(_name_with_subtype(r) for r in reports_obj
                                         if _report_status(r) == "error")
                    family_key = "|".join([
                        ",".join(_failed_aug),
                        ",".join(_errored_aug),
                        _mutator_family(action),
                    ])
                    if family_key in self._seen_buglike_families:
                        pass
                    else:
                        self._seen_buglike_families.add(family_key)
                        self._finding_count += 1
                        finding_path = self.out_dir / f"{episode_id}.json"
                        rel_path = _rel(self.repo, finding_path)
                        Finding(
                            finding_id=episode_id,
                            seed_id=record["seed_id"],
                            layer=record["layer"],
                            signature=signature_hash,
                            source=action.extra.get("seed_source", ""),
                            model_path=(record["meta"] or {}).get("model_path"),
                            oracle_signals=record["oracle_reports"],
                            oracle_reports=record["oracle_reports"],
                            failed_oracles=_oracle_names_by_status(reports_obj, "fail") + _oracle_names_by_status(reports_obj, "error"),
                            skipped_oracles=_oracle_names_by_status(reports_obj, "skipped"),
                            unsupported_oracles=_oracle_names_by_status(reports_obj, "unsupported"),
                            trace_summary=record["trace_summary"],
                            action_history=[action.to_dict()],
                            protocol=record["protocol"],
                            protocol_hash=protocol_hash(protocol),
                            random_seed=int(protocol.random_seed),
                            runner_config=self.config,
                            backend=(record["meta"] or {}).get("backend_executed") or protocol.backend_profile.backend,
                            replay_meta=record["meta"],
                            error=record["error"],
                            reproduction_command=f"python tools/triage/repro.py {rel_path}",
                            mutation=record["mutation"],
                            notes={
                                "claim_status": "candidate finding / oracle signal only; not a confirmed MuJoCo bug",
                                "replay_error": record["error"],
                                "selector": self.selector_name,
                                "reward_breakdown": reward_info["breakdown"],
                                "reward_contract_version": reward_info.get("schema_version"),
                                "shrink_command": f"python tools/triage/shrink.py {rel_path}",
                                "buglike_family_key": family_key,
                            },
                        ).dump(str(self.out_dir))

        self.summary["selector_state"] = dict(selector_state)
        return record

    def close(self) -> None:
        if self._log_f is not None:
            self._log_f.close()
            self._log_f = None
        runs = int(self.summary["runs"])
        self.summary["findings"] = self._finding_count
        self.summary["raw_signal_count"] = int(self._raw_signal_count)
        self.summary["invalid_mutation_count"] = int(self._invalid_mutation_count)
        self.summary["dedup_candidate_families"] = len(self._seen_buglike_families)
        # Reportability gate exposure (see record() above).
        self.summary["candidate_findings_layer_policy"] = "L0_only"
        self.summary["augmentation_signal_count"] = int(self._augmentation_signal_count)
        self.summary["augmentation_signal_count_by_layer"] = dict(
            sorted(self._augmentation_layer_counts.items())
        )
        self.summary["unique_signatures"] = len(self._seen_signatures)
        duplicates = [
            {"signature": signature, "count": count}
            for signature, count in sorted(self._signature_counts.items(), key=lambda item: (-item[1], item[0]))
            if count > 1
        ]
        self.summary["duplicate_signatures"] = sum(item["count"] - 1 for item in duplicates)
        self.summary["top_duplicate_signatures"] = duplicates[:10]
        self.summary["average_reward"] = self.summary["total_reward"] / runs if runs else 0.0
        self.summary["reward_breakdown_totals"] = dict(sorted(self._reward_breakdown_totals.items()))
        self.summary["reward_breakdown_averages"] = {
            key: value / runs
            for key, value in sorted(self._reward_breakdown_totals.items())
        } if runs else {}
        # oracle_trigger_counts is already maintained by _bump_oracle_summary
        # (counts both fail and error); do NOT overwrite it with the
        # fail-only self._oracle_trigger_counts.
        self.summary.setdefault("oracle_trigger_counts", dict(sorted(self._oracle_trigger_counts.items())))
        self.summary["trial_seed"] = self.config.get("random_seed", self.config.get("seed"))
        self.summary["used_model_seed_count"] = len(self._model_seed_counts)
        self.summary["model_seed_use_counts"] = dict(sorted(self._model_seed_counts.items()))
        self.summary["oracle_status_counts"] = dict(sorted(self.summary.get("oracle_status_counts", {}).items()))
        self.summary["oracle_status_by_name"] = dict(sorted(self.summary.get("oracle_status_by_name", {}).items()))
        self.summary["elapsed_sec"] = time.time() - self._t0
        self.summary["episodes_log"] = str(self.episodes_path.relative_to(self.repo)).replace("\\", "/")
        (self.out_dir / "summary.json").write_text(
            json.dumps(self.summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def write_unavailable_summary(repo: Path | str, out_dir: Path | str, *,
                              selector_name: str, reason: str,
                              config: dict, corpus_summary: dict) -> None:
    repo = Path(repo)
    out_path = (repo / out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "episodes.jsonl").write_text("", encoding="utf-8")
    summary = {
        "selector": selector_name,
        "oracle_mode": config.get("oracle_mode", "adaptive"),
        "runs": 0,
        "ok_runs": 0,
        "replay_failures": 0,
        "findings": 0,
        "unique_signatures": 0,
        "duplicate_signatures": 0,
        "top_duplicate_signatures": [],
        "total_reward": 0.0,
        "average_reward": 0.0,
        "reward_breakdown_totals": {},
        "reward_breakdown_averages": {},
        "reward_breakdown_last": {},
        "oracle_trigger_counts": {},
        "oracle_status_counts": _status_counts_template(),
        "oracle_status_by_name": {},
        "selector_state": {
            "available": False,
            "unavailable_reason": reason,
            "oracle_mode": config.get("oracle_mode", "adaptive"),
        },
        "elapsed_sec": 0.0,
        "config": dict(config),
        **dict(corpus_summary),
    }
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
