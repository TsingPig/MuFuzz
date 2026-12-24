"""Unified runner over layered seeds."""
from __future__ import annotations

from .types import RunRequest, RunResult, OracleReport

__all__ = ["RunRequest", "RunResult", "OracleReport", "run_seed"]


def __getattr__(name: str):
    if name == "run_seed":
        from .episode import run_seed

        globals()[name] = run_seed
        return run_seed
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
