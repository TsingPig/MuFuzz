"""Shared corpus loading and filtering for fuzzing baselines."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..corpus import (
    ActorSeed,
    SyntheticSceneSeed,
    OpenEnvSeed,
    TrajectorySeed,
    LayeredSeed,
    iter_manifest,
)
from ..scene.templates import is_main_pool_l1_seed


LAYER_CHOICES = ("actor", "synthetic_scene", "open_env", "trajectory", "all")
SOURCE_CHOICES = (
    "menagerie",
    "robosuite",
    "dm_control",
    "gym_robotics",
    "mujoco_mpc",
    "mujoco_playground",
    "mujoco",
    "mjx",
    "myosuite",
    "safety_gymnasium",
    "robocasa",
    "libero",
    "mimicgen",
    "robot_descriptions",
    "composed",
    "unknown",
    "all",
)

DEFAULT_REALMODEL_SOURCES = (
    "menagerie",
    "dm_control",
    "robosuite",
    "gym_robotics",
    "mujoco_mpc",
    "safety_gymnasium",
    "myosuite",
    "mujoco_playground",
    "robot_descriptions",
)
DEFAULT_SENTINEL_SOURCES = ("mujoco",)
DEFAULT_STRESS_LAYERS = ("synthetic_scene", "trajectory")
DEFAULT_TRAJECTORY_SUBTYPES = ("L3-a", "L3-b")


@dataclass
class CorpusSelection:
    seeds: List[LayeredSeed]
    parents: Dict[str, LayeredSeed]
    eligible_seed_ids: List[str]
    layer: str
    source: str
    seed_id: Optional[str]
    include_envs: bool
    seed_policy: str = "legacy"
    policy_summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def eligible_seed_count(self) -> int:
        return len(self.seeds)

    def parent_lookup(self, seed_id: str):
        return self.parents.get(seed_id)

    def to_summary(self) -> dict:
        model_ids = sorted({
            mid for mid in (model_seed_id(s, self.parents) for s in self.seeds)
            if mid
        })
        summary = {
            "eligible_seed_count": self.eligible_seed_count,
            "eligible_seed_ids": list(self.eligible_seed_ids),
            "layer": self.layer,
            "source": self.source,
            "seed_id": self.seed_id,
            "include_envs": self.include_envs,
            "seed_policy": self.seed_policy,
            "model_seed_count": len(model_ids),
            "model_seed_ids": model_ids,
            "layer_counts": _layer_counts(self.seeds),
            "source_counts": _source_counts(self.seeds, self.parents),
            "trajectory_subtype_counts": _trajectory_subtype_counts(self.seeds),
            "candidate_set_hash": candidate_set_hash(self.seeds),
        }
        for key, value in self.policy_summary.items():
            summary.setdefault(key, value)
        summary["policy_summary"] = dict(self.policy_summary)
        return summary


def source_from_seed(seed: LayeredSeed,
                     parents: Optional[Dict[str, LayeredSeed]] = None) -> str:
    parents = parents or {}
    if isinstance(seed, ActorSeed):
        return _source_from_actor_id(seed.seed_id)
    if isinstance(seed, SyntheticSceneSeed):
        if seed.source and seed.source != "generated":
            return seed.source
        return _source_from_actor_id(seed.actor_seed_id or seed.seed_id)
    if isinstance(seed, OpenEnvSeed):
        return seed.adapter_name or seed.adapter or _source_from_actor_id(seed.seed_id)
    if isinstance(seed, TrajectorySeed):
        if getattr(seed, "source", None) and seed.source != "generated":
            return str(seed.source)
        parent = parents.get(seed.parent_seed_id or "")
        if parent is not None:
            return source_from_seed(parent, parents)
        return _source_from_actor_id(seed.parent_seed_id or seed.seed_id)
    return "unknown"


def seed_type(seed: LayeredSeed) -> str:
    return getattr(seed, "layer", "unknown") or "unknown"


def trajectory_subtype(seed: LayeredSeed) -> str:
    if not isinstance(seed, TrajectorySeed):
        return ""
    subtype = getattr(seed, "trajectory_subtype", None)
    if subtype and subtype != "unknown":
        return str(subtype)
    return "unknown"


def model_seed_id(seed: LayeredSeed,
                  parents: Optional[Dict[str, LayeredSeed]] = None) -> str:
    parents = parents or {}
    if isinstance(seed, ActorSeed):
        return seed.seed_id
    if isinstance(seed, SyntheticSceneSeed):
        return seed.actor_seed_id or seed.seed_id
    if isinstance(seed, OpenEnvSeed):
        return seed.seed_id
    if isinstance(seed, TrajectorySeed):
        if getattr(seed, "source_model_id", None):
            return str(seed.source_model_id)
        if seed.parent_layer == "open_env" and seed.source_env_id:
            return seed.source_env_id
        parent = parents.get(seed.parent_seed_id or "")
        if parent is not None:
            return model_seed_id(parent, parents)
        return seed.parent_seed_id or seed.seed_id
    return getattr(seed, "seed_id", "")


def model_seed_path(seed: LayeredSeed,
                    parents: Optional[Dict[str, LayeredSeed]] = None) -> str:
    parents = parents or {}
    if isinstance(seed, ActorSeed):
        return seed.model_xml or seed.local_path or ""
    if isinstance(seed, SyntheticSceneSeed):
        parent = parents.get(seed.actor_seed_id or "")
        if parent is not None:
            return model_seed_path(parent, parents)
        return seed.scene_xml or ""
    if isinstance(seed, OpenEnvSeed):
        adapter = seed.adapter_name or seed.adapter or "open_env"
        return f"open_env:{adapter}:{seed.env_id or seed.seed_id}"
    if isinstance(seed, TrajectorySeed):
        parent = parents.get(seed.parent_seed_id or "")
        if parent is not None:
            return model_seed_path(parent, parents)
        if seed.source_env_id:
            return f"open_env:{seed.source_env_id}"
        return seed.parent_seed_id or ""
    return ""


def candidate_set_hash(seeds: List[LayeredSeed]) -> str:
    payload = [getattr(seed, "seed_id", "") for seed in seeds]
    text = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return hashlib.blake2s(text.encode("utf-8"), digest_size=8).hexdigest()


def load_corpus(repo: Path | str, *,
                layer: str = "all",
                source: str = "all",
                seed_id: Optional[str] = None,
                include_envs: bool = False,
                seed_policy: str = "legacy",
                prefer_real_models: bool = False,
                allowed_sources: Any = None,
                sentinel_sources: Any = None,
                stress_layers: Any = None,
                trajectory_subtypes: Any = None,
                l2_in_main_pool: bool = False,
                l0_budget_ratio: Optional[float] = None,
                l1_budget_ratio: Optional[float] = None,
                l2_budget_ratio: Optional[float] = None,
                l3_budget_ratio: Optional[float] = None,
                source_balance: bool = False,
                layer_balance: bool = False,
                duplicate_source_downweight: bool = False,
                max_reuse_per_model_seed: int = 0,
                per_seed_reuse_penalty: float = 0.0,
                prefer_unseen_seed_within_layer: bool = False,
                min_unique_seed_coverage: float = 0.0) -> CorpusSelection:
    """Load layered seeds, then apply explicit seed-pool filters."""
    repo = Path(repo)
    if layer not in LAYER_CHOICES:
        raise ValueError(f"bad layer: {layer!r}")
    if source not in SOURCE_CHOICES:
        raise ValueError(f"bad source: {source!r}")

    parents: Dict[str, LayeredSeed] = {}
    seeds: List[LayeredSeed] = []

    actors = _load_actors(repo)
    for seed in actors:
        parents[seed.seed_id] = seed

    scenes = _load_scenes(repo)
    for seed in scenes:
        parents[seed.seed_id] = seed

    envs = _load_envs(repo)
    for seed in envs:
        parents[seed.seed_id] = seed

    trajectories = _load_trajectories(repo)

    policy_name = str(seed_policy or "legacy")
    policy_controls_l2 = policy_name in {"realmodel_stressmix", "openenv_eval", "l2_only"}
    want_open_env = layer == "open_env" or (
        include_envs and (not policy_controls_l2 or bool(l2_in_main_pool))
    ) or (
        seed_id is not None and any(s.seed_id == seed_id for s in envs)
    )
    candidates: List[LayeredSeed] = []
    candidates.extend(actors)
    candidates.extend(scenes)
    if want_open_env:
        candidates.extend(envs)
    candidates.extend(trajectories)

    for seed in candidates:
        if layer != "all" and getattr(seed, "layer", None) != layer:
            continue
        if seed_id and seed.seed_id != seed_id:
            continue
        if source != "all" and source_from_seed(seed, parents) != source:
            continue
        seeds.append(seed)

    seeds = _apply_seed_policy(
        seeds,
        parents,
        seed_policy=policy_name,
        prefer_real_models=prefer_real_models,
        allowed_sources=allowed_sources,
        sentinel_sources=sentinel_sources,
        stress_layers=stress_layers,
        trajectory_subtypes=trajectory_subtypes,
        l2_in_main_pool=l2_in_main_pool,
    )
    policy_summary = _build_policy_summary(
        seeds,
        parents,
        seed_policy=policy_name,
        prefer_real_models=prefer_real_models,
        allowed_sources=allowed_sources,
        sentinel_sources=sentinel_sources,
        stress_layers=stress_layers,
        trajectory_subtypes=trajectory_subtypes,
        l2_in_main_pool=l2_in_main_pool,
        l0_budget_ratio=l0_budget_ratio,
        l1_budget_ratio=l1_budget_ratio,
        l2_budget_ratio=l2_budget_ratio,
        l3_budget_ratio=l3_budget_ratio,
        source_balance=source_balance,
        layer_balance=layer_balance,
        duplicate_source_downweight=duplicate_source_downweight,
        max_reuse_per_model_seed=max_reuse_per_model_seed,
        per_seed_reuse_penalty=per_seed_reuse_penalty,
        prefer_unseen_seed_within_layer=prefer_unseen_seed_within_layer,
        min_unique_seed_coverage=min_unique_seed_coverage,
    )

    return CorpusSelection(
        seeds=seeds,
        parents=parents,
        eligible_seed_ids=[s.seed_id for s in seeds],
        layer=layer,
        source=source,
        seed_id=seed_id,
        include_envs=include_envs,
        seed_policy=policy_name,
        policy_summary=policy_summary,
    )


def _csv_list(value: Any, default: tuple[str, ...] = ()) -> List[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(part).strip() for part in value if str(part).strip()]
    return list(default)


def _apply_seed_policy(seeds: List[LayeredSeed],
                       parents: Dict[str, LayeredSeed], *,
                       seed_policy: str,
                       prefer_real_models: bool,
                       allowed_sources: Any,
                       sentinel_sources: Any,
                       stress_layers: Any,
                       trajectory_subtypes: Any,
                       l2_in_main_pool: bool) -> List[LayeredSeed]:
    policy = str(seed_policy or "legacy")
    if policy in {"openenv_eval", "l2_only"}:
        return [seed for seed in seeds if isinstance(seed, OpenEnvSeed)]

    subtype_filter = set(_csv_list(trajectory_subtypes, ()))
    if policy not in {"realmodel_stressmix"} and not prefer_real_models:
        if not subtype_filter:
            return list(seeds)
        return [
            seed for seed in seeds
            if not isinstance(seed, TrajectorySeed)
            or trajectory_subtype(seed) in subtype_filter
        ]

    allowed = set(_csv_list(allowed_sources, DEFAULT_REALMODEL_SOURCES))
    sentinel = set(_csv_list(sentinel_sources, DEFAULT_SENTINEL_SOURCES))
    stress = set(_csv_list(stress_layers, DEFAULT_STRESS_LAYERS))
    if not subtype_filter:
        subtype_filter = set(DEFAULT_TRAJECTORY_SUBTYPES)

    out: List[LayeredSeed] = []
    for seed in seeds:
        if isinstance(seed, OpenEnvSeed):
            if l2_in_main_pool:
                out.append(seed)
            continue
        src = source_from_seed(seed, parents)
        source_allowed = "all" in allowed or src in allowed or src in sentinel
        if not source_allowed:
            continue
        if isinstance(seed, ActorSeed):
            out.append(seed)
            continue
        if isinstance(seed, SyntheticSceneSeed):
            if "synthetic_scene" not in stress:
                continue
            if not is_main_pool_l1_seed(seed):
                continue
            out.append(seed)
            continue
        if isinstance(seed, TrajectorySeed):
            if "trajectory" not in stress:
                continue
            if trajectory_subtype(seed) not in subtype_filter:
                continue
            out.append(seed)
            continue
    return out


def _ratio_dict(l0: Optional[float], l1: Optional[float],
                l2: Optional[float], l3: Optional[float]) -> Dict[str, float]:
    ratios: Dict[str, float] = {}
    for layer_name, value in (
        ("actor", l0),
        ("synthetic_scene", l1),
        ("open_env", l2),
        ("trajectory", l3),
    ):
        if value is None:
            continue
        try:
            fval = max(float(value), 0.0)
        except Exception:
            continue
        if fval > 0:
            ratios[layer_name] = fval
    total = sum(ratios.values())
    if total > 0:
        ratios = {key: val / total for key, val in ratios.items()}
    return ratios


def _build_policy_summary(seeds: List[LayeredSeed],
                          parents: Dict[str, LayeredSeed], *,
                          seed_policy: str,
                          prefer_real_models: bool,
                          allowed_sources: Any,
                          sentinel_sources: Any,
                          stress_layers: Any,
                          trajectory_subtypes: Any,
                          l2_in_main_pool: bool,
                          l0_budget_ratio: Optional[float],
                          l1_budget_ratio: Optional[float],
                          l2_budget_ratio: Optional[float],
                          l3_budget_ratio: Optional[float],
                          source_balance: bool,
                          layer_balance: bool,
                          duplicate_source_downweight: bool,
                          max_reuse_per_model_seed: int,
                          per_seed_reuse_penalty: float,
                          prefer_unseen_seed_within_layer: bool,
                          min_unique_seed_coverage: float) -> Dict[str, Any]:
    ratios = _ratio_dict(l0_budget_ratio, l1_budget_ratio, l2_budget_ratio, l3_budget_ratio)
    if not ratios and seed_policy == "realmodel_stressmix":
        ratios = {"actor": 0.68, "synthetic_scene": 0.12, "trajectory": 0.20}
    model_ids = sorted({
        mid for mid in (model_seed_id(seed, parents) for seed in seeds)
        if mid
    })
    return {
        "seed_policy": seed_policy,
        "prefer_real_models": bool(prefer_real_models),
        "l2_in_main_pool": bool(l2_in_main_pool),
        "allowed_sources": _csv_list(allowed_sources, DEFAULT_REALMODEL_SOURCES),
        "sentinel_sources": _csv_list(sentinel_sources, DEFAULT_SENTINEL_SOURCES),
        "stress_layers": _csv_list(stress_layers, DEFAULT_STRESS_LAYERS),
        "trajectory_subtypes": _csv_list(trajectory_subtypes, DEFAULT_TRAJECTORY_SUBTYPES),
        "layer_budget_ratios": ratios,
        "source_balance": bool(source_balance),
        "layer_balance": bool(layer_balance),
        "duplicate_source_downweight": bool(duplicate_source_downweight),
        "max_reuse_per_model_seed": int(max_reuse_per_model_seed or 0),
        "per_seed_reuse_penalty": float(per_seed_reuse_penalty or 0.0),
        "prefer_unseen_seed_within_layer": bool(prefer_unseen_seed_within_layer),
        "min_unique_seed_coverage": float(min_unique_seed_coverage or 0.0),
        "model_seed_count": len(model_ids),
        "model_seed_ids": model_ids,
        "candidate_set_hash": candidate_set_hash(seeds),
    }


def _layer_counts(seeds: List[LayeredSeed]) -> Dict[str, int]:
    return dict(sorted(Counter(getattr(seed, "layer", "unknown") for seed in seeds).items()))


def _source_counts(seeds: List[LayeredSeed],
                   parents: Dict[str, LayeredSeed]) -> Dict[str, int]:
    return dict(sorted(Counter(source_from_seed(seed, parents) for seed in seeds).items()))


def _trajectory_subtype_counts(seeds: List[LayeredSeed]) -> Dict[str, int]:
    return dict(sorted(Counter(
        trajectory_subtype(seed) for seed in seeds if isinstance(seed, TrajectorySeed)
    ).items()))


def _load_actors(repo: Path) -> List[ActorSeed]:
    out: List[ActorSeed] = []
    curated = repo / "seeds" / "curated"
    if not curated.exists():
        return out
    for sub in sorted(curated.iterdir()):
        model_xml = sub / "model.xml"
        if not sub.is_dir() or not model_xml.is_file():
            continue
        rel_dir = str(sub.relative_to(repo)).replace("\\", "/")
        out.append(ActorSeed(
            seed_id=sub.name,
            source_repo=None,
            source_path=None,
            local_path=rel_dir,
            asset_dir=rel_dir,
            model_xml=str(model_xml.relative_to(repo)).replace("\\", "/"),
            tags=[],
            compile_status="unknown",
        ))
    return out


def _load_scenes(repo: Path) -> List[SyntheticSceneSeed]:
    manifest = repo / "seeds" / "synthetic_scenes" / "manifest.jsonl"
    if not manifest.exists():
        return []
    return [
        s for s in iter_manifest(str(manifest))
        if isinstance(s, SyntheticSceneSeed) and s.compile_status == "ok"
    ]


def _load_envs(repo: Path) -> List[OpenEnvSeed]:
    manifest = repo / "seeds" / "open_envs" / "manifest.jsonl"
    if not manifest.exists():
        return []
    return [
        s for s in iter_manifest(str(manifest))
        if isinstance(s, OpenEnvSeed)
    ]


def _load_trajectories(repo: Path) -> List[TrajectorySeed]:
    manifest = repo / "seeds" / "trajectory_seeds" / "manifest.jsonl"
    if not manifest.exists():
        return []
    return [
        s for s in iter_manifest(str(manifest))
        if isinstance(s, TrajectorySeed) and s.replay_status == "ok"
    ]


def _source_from_actor_id(seed_id: str) -> str:
    if not seed_id:
        return "unknown"
    if seed_id.startswith("composed_"):
        return "composed"
    prefix = seed_id.split("__", 1)[0]
    return prefix or "unknown"
