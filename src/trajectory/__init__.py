"""Trajectory protocols (L3) and replay substrate."""
from __future__ import annotations

from .protocol import (
    InitialState,
    ActionSequence,
    ResetProtocol,
    RolloutProfile,
    SolverProfile,
    BackendProfile,
    TrajectoryProtocol,
    ACTION_KINDS,
    protocol_hash,
)
from .recorder import TraceRecorder, TraceSummary

_REPLAY_EXPORTS = {"replay_actor", "replay_scene", "replay_env", "ReplayResult"}

__all__ = [
    "InitialState",
    "ActionSequence",
    "ResetProtocol",
    "RolloutProfile",
    "SolverProfile",
    "BackendProfile",
    "TrajectoryProtocol",
    "ACTION_KINDS",
    "protocol_hash",
    "TraceRecorder",
    "TraceSummary",
    "replay_actor",
    "replay_scene",
    "replay_env",
    "ReplayResult",
]


def __getattr__(name: str):
    if name in _REPLAY_EXPORTS:
        from . import replay as _replay

        value = getattr(_replay, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
