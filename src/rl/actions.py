"""Unified episode action representation for baselines and RL selectors."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from ..trajectory.protocol import ActionSequence, ResetProtocol, SolverProfile, TrajectoryProtocol


@dataclass
class EpisodeAction:
    """Selector output for one runner episode.

    Mutator fields are part of the action history even when a caller disables
    mutation or the selected seed cannot accept mutation.
    """

    seed_id: str
    seed_layer: str
    trajectory_kind: str
    horizon: int
    amplitude: float = 0.0
    frequency: float = 1.0
    actuator_index: Optional[int] = None
    mutator_id: Optional[str] = None
    intensity: Optional[str] = None
    solver_profile: Dict[str, Any] = field(default_factory=dict)
    oracle_filter: Optional[List[str]] = None
    random_seed: int = 0
    reset_repeats: int = 2
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_protocol(self) -> TrajectoryProtocol:
        return TrajectoryProtocol(
            action_sequence=ActionSequence(
                kind=self.trajectory_kind,
                horizon=max(int(self.horizon), 1),
                amplitude=float(self.amplitude),
                frequency=float(self.frequency),
                actuator_index=self.actuator_index,
                extra=dict(self.extra.get("trajectory_extra", {})),
            ),
            solver_profile=SolverProfile(**(self.solver_profile or {})),
            reset_protocol=ResetProtocol(n_resets=max(int(self.reset_repeats or 1), 1)),
            random_seed=int(self.random_seed),
        )

    def to_mutation(self) -> Optional[Dict[str, Any]]:
        if not self.mutator_id:
            return None
        return {
            "mutator_id": self.mutator_id,
            "intensity_mode": self.intensity,
            "random_seed": int(self.random_seed),
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

