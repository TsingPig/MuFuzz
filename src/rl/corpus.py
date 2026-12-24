"""Training corpus loading for unified selector runs."""
from __future__ import annotations

import json
from pathlib import Path

from ..baselines.corpus import CorpusSelection, load_corpus
from ..corpus import OpenEnvSeed

_CURATED_REQUIRED_LAYERS = {"all", "actor", "synthetic_scene", "trajectory"}


def load_training_corpus(repo: Path | str, *,
                         layer: str = "all",
                         source: str = "all",
                         seed_id: str | None = None,
                         include_envs: bool = False,
                         allow_incomplete_curated: bool = False,
                         seed_policy: str = "legacy",
                         prefer_real_models: bool = False,
                         allowed_sources=None,
                         sentinel_sources=None,
                         stress_layers=None,
                         trajectory_subtypes=None,
                         l2_in_main_pool: bool = False,
                         l0_budget_ratio: float | None = None,
                         l1_budget_ratio: float | None = None,
                         l2_budget_ratio: float | None = None,
                         l3_budget_ratio: float | None = None,
                         source_balance: bool = False,
                         layer_balance: bool = False,
                         duplicate_source_downweight: bool = False,
                         max_reuse_per_model_seed: int = 0,
                         per_seed_reuse_penalty: float = 0.0,
                         prefer_unseen_seed_within_layer: bool = False,
                         min_unique_seed_coverage: float = 0.0) -> CorpusSelection:
    """Load L0/L1/L3 by default and include only runnable L2 envs on request."""
    repo = Path(repo)
    if not allow_incomplete_curated:
        ensure_training_corpus_ready(
            repo,
            layer=layer,
            source=source,
            seed_id=seed_id,
        )
    selection = load_corpus(
        repo,
        layer=layer,
        source=source,
        seed_id=seed_id,
        include_envs=include_envs,
        seed_policy=seed_policy,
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
    filtered = []
    for seed in selection.seeds:
        if isinstance(seed, OpenEnvSeed):
            if include_envs and _runnable_open_env(seed):
                filtered.append(seed)
            continue
        filtered.append(seed)
    return CorpusSelection(
        seeds=filtered,
        parents=selection.parents,
        eligible_seed_ids=[s.seed_id for s in filtered],
        layer=selection.layer,
        source=selection.source,
        seed_id=selection.seed_id,
        include_envs=include_envs,
        seed_policy=selection.seed_policy,
        policy_summary=dict(selection.policy_summary),
    )


def ensure_training_corpus_ready(repo: Path | str, *,
                                 layer: str = "all",
                                 source: str = "all",
                                 seed_id: str | None = None) -> None:
    repo = Path(repo)
    if layer not in _CURATED_REQUIRED_LAYERS:
        return
    actual = _local_curated_actor_ids(repo)
    expected = _expected_curated_actor_ids(repo, source=source, seed_id=seed_id)
    if expected:
        missing = sorted(expected - actual)
        if missing:
            raise RuntimeError(_format_curated_corpus_error(
                repo,
                layer=layer,
                source=source,
                seed_id=seed_id,
                actual_count=len(actual),
                expected_count=len(expected),
                missing=missing,
            ))
        return
    if not actual and source == "all":
        raise RuntimeError(_format_curated_corpus_error(
            repo,
            layer=layer,
            source=source,
            seed_id=seed_id,
            actual_count=0,
            expected_count=0,
            missing=[],
        ))


def _local_curated_actor_ids(repo: Path) -> set[str]:
    curated = repo / "seeds" / "curated"
    if not curated.is_dir():
        return set()
    out: set[str] = set()
    for sub in curated.iterdir():
        if sub.is_dir() and (sub / "model.xml").is_file():
            out.add(sub.name)
    return out


def _expected_curated_actor_ids(repo: Path, *,
                                source: str = "all",
                                seed_id: str | None = None) -> set[str]:
    manifest = repo / "seeds2" / "MANIFEST.json"
    if not manifest.is_file():
        return set()
    try:
        payload = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return set()
    out: set[str] = set()
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        if entry.get("tier") != "curated":
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            continue
        if source != "all" and not name.startswith(f"{source}__"):
            continue
        out.add(name)
    if seed_id and seed_id in out:
        return {seed_id}
    return out


def _format_curated_corpus_error(repo: Path, *,
                                 layer: str,
                                 source: str,
                                 seed_id: str | None,
                                 actual_count: int,
                                 expected_count: int,
                                 missing: list[str]) -> str:
    curated_dir = repo / "seeds" / "curated"
    scope = [f"layer={layer}"]
    if source != "all":
        scope.append(f"source={source}")
    if seed_id:
        scope.append(f"seed_id={seed_id}")
    sample = ", ".join(missing[:8]) if missing else "(no local curated actor seeds found)"
    target = f"{actual_count}/{expected_count}" if expected_count else str(actual_count)
    return (
        f"curated actor corpus incomplete for {', '.join(scope)}: "
        f"found {target} required seeds under {curated_dir}.\n"
        f"Missing examples: {sample}\n"
        "The checked-in corpus indexes still reference "
        "`seeds/curated/<seed>/model.xml`, but that large actor corpus is gitignored "
        "and must be rebuilt on a fresh clone.\n"
        "Run:\n"
        "  python tools/fetch/fetch_seeds.py --workdir .cache/repos --out seeds/curated\n"
        "  python tools/validate/validate_layered_corpus.py --exit-on-empty\n"
        "If you intentionally want to run with a partial local corpus, pass "
        "`--allow-incomplete-curated`."
    )


def _runnable_open_env(seed: OpenEnvSeed) -> bool:
    dep_ok = getattr(seed, "dependency_status", "") == "ok"
    runnable = getattr(seed, "runnable_status", "") in {"runnable", "reset_only"}
    metadata_only = getattr(seed, "model_access_method", "") == "metadata_only"
    return dep_ok and runnable and not metadata_only
