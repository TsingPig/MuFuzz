"""Minimal RL-facing episode loop components."""
from __future__ import annotations

from .actions import EpisodeAction
from .contracts import RewardContract, SelectorObservation, observation_schema, reward_contract_schema
from .corpus import load_training_corpus
from .interface import TestcaseSelector, reward_from_result
from .logging import EpisodeLogger, write_unavailable_summary
from .reward import RewardCalculator, RewardState
from .selectors import make_selector
from .signature import episode_signature

# Optional actor-critic trainer (requires torch).
try:  # pragma: no cover - import guard
    from .actor_critic import ActorCriticAgent, HEAD_SPECS, resolve_device
    _ACTOR_CRITIC_EXPORTS = ["ActorCriticAgent", "HEAD_SPECS", "resolve_device"]
except Exception:  # pragma: no cover - torch may be missing on some hosts
    _ACTOR_CRITIC_EXPORTS = []

# Optional formal PPO trainer (requires torch). Shares the multi-head policy
# architecture with ActorCriticAgent but uses PPO's clipped surrogate update.
try:  # pragma: no cover - import guard
    from .ppo import PPOAgent
    _PPO_EXPORTS = ["PPOAgent"]
except Exception:  # pragma: no cover
    _PPO_EXPORTS = []

__all__ = [
    "EpisodeAction",
    "EpisodeLogger",
    "RewardContract",
    "TestcaseSelector",
    "RewardCalculator",
    "RewardState",
    "SelectorObservation",
    "episode_signature",
    "load_training_corpus",
    "make_selector",
    "observation_schema",
    "reward_from_result",
    "reward_contract_schema",
    "write_unavailable_summary",
    *_ACTOR_CRITIC_EXPORTS,
    *_PPO_EXPORTS,
]

