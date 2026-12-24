"""Minimal gamma-stage selector interface.

This module is an integration point for future selector and reward-shaping
work. It intentionally contains no deep-learning dependency, PPO, or training
loop.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

from ..trajectory.protocol import TrajectoryProtocol
from .contracts import observation_schema, reward_contract_schema


class TestcaseSelector:
    """Interface for future gamma-stage seed/protocol selectors."""

    stage = "gamma_selector_interface_only"

    def select_seed(self, corpus: Iterable[Any]) -> Any:
        raise NotImplementedError

    def select_protocol(self, seed: Any) -> TrajectoryProtocol:
        raise NotImplementedError

    def observe_result(self, seed: Any, protocol: TrajectoryProtocol, result: Any,
                       reward: Optional[float] = None) -> None:
        raise NotImplementedError


def reward_from_result(result: Any) -> float:
    """Small deterministic reward substrate for later shaping experiments."""
    reports = list(getattr(result, "oracle_reports", []) or [])
    reward = 0.0
    if not bool(getattr(result, "ok", False)):
        reward -= 1.0
    for report in reports:
        status = getattr(report, "status", "pass")
        if status in {"fail", "error"}:
            reward += max(float(getattr(report, "severity", 0.0) or 0.0), 0.0)
        elif status in {"skipped", "unsupported"}:
            reward -= 0.05
    return reward


__all__ = [
    "TestcaseSelector",
    "observation_schema",
    "reward_contract_schema",
    "reward_from_result",
]