"""Run random/rule/weighted/minimal_rl selectors through one episode loop."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.baselines.corpus import LAYER_CHOICES, SOURCE_CHOICES, CorpusSelection, model_seed_id
from src.corpus import OpenEnvSeed
from src.rl import (
    EpisodeLogger,
    RewardCalculator,
    RewardState,
    episode_signature,
    load_training_corpus,
    make_selector,
    write_unavailable_summary,
)
from src.runner import RunRequest, run_seed


SELECTORS = ("random", "rule", "weighted", "minimal_rl")
STRATEGIES = (
    "heuristic",
    "conservative",
    "stress",
    "high-contact",
    "solver-option",
    "control-magnitude",
    "reset-replay",
    "layer-aware",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selector", choices=SELECTORS, required=True)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--horizon", type=int, default=50)
    parser.add_argument("--include-envs", action="store_true", default=False)
    parser.add_argument("--allow-incomplete-curated", action="store_true", default=False,
                        help="Bypass the curated-corpus completeness preflight.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--seed", "--random-seed", dest="random_seed", type=int, default=2026)
    parser.add_argument("--train", action="store_true", default=False)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layer", choices=LAYER_CHOICES, default="all")
    parser.add_argument("--source", choices=SOURCE_CHOICES, default="all")
    parser.add_argument("--seed-id", default=None)
    parser.add_argument("--seed-policy", default="legacy")
    parser.add_argument("--prefer-real-models", action="store_true", default=False)
    parser.add_argument("--allowed-sources", default=None)
    parser.add_argument("--sentinel-sources", default=None)
    parser.add_argument("--stress-layers", default=None)
    parser.add_argument("--trajectory-subtypes", default=None)
    parser.add_argument("--l2-in-main-pool", action="store_true", default=False)
    parser.add_argument("--l0-budget-ratio", type=float, default=None)
    parser.add_argument("--l1-budget-ratio", type=float, default=None)
    parser.add_argument("--l2-budget-ratio", type=float, default=None)
    parser.add_argument("--l3-budget-ratio", type=float, default=None)
    parser.add_argument("--source-balance", action="store_true", default=False)
    parser.add_argument("--layer-balance", action="store_true", default=False)
    parser.add_argument("--duplicate-source-downweight", action="store_true", default=False)
    parser.add_argument("--max-reuse-per-model-seed", type=int, default=0)
    parser.add_argument("--per-seed-reuse-penalty", type=float, default=0.0)
    parser.add_argument("--prefer-unseen-seed-within-layer", action="store_true", default=False)
    parser.add_argument("--min-unique-seed-coverage", type=float, default=0.0)
    parser.add_argument("--strategy", choices=STRATEGIES, default="heuristic")
    parser.add_argument("--no-mutation", action="store_true", default=False)
    parser.add_argument("--oracle-mode", choices=("all", "adaptive"),
                        default="adaptive",
                        help="all runs every oracle; adaptive lets selectors choose oracle_filter.")
    parser.add_argument("--exclude-seed-ids", default=None,
                        help="Comma-separated model seed IDs to exclude from the corpus "
                             "(e.g. quarantined native-crash seeds). Excludes actor seeds "
                             "with matching seed_id and any trajectory/scene derived from them.")
    return parser


def _seed_policy_kwargs(args: argparse.Namespace) -> dict:
    return {
        "seed_policy": args.seed_policy,
        "prefer_real_models": bool(args.prefer_real_models),
        "allowed_sources": args.allowed_sources,
        "sentinel_sources": args.sentinel_sources,
        "stress_layers": args.stress_layers,
        "trajectory_subtypes": args.trajectory_subtypes,
        "l2_in_main_pool": bool(args.l2_in_main_pool),
        "l0_budget_ratio": args.l0_budget_ratio,
        "l1_budget_ratio": args.l1_budget_ratio,
        "l2_budget_ratio": args.l2_budget_ratio,
        "l3_budget_ratio": args.l3_budget_ratio,
        "source_balance": bool(args.source_balance),
        "layer_balance": bool(args.layer_balance),
        "duplicate_source_downweight": bool(args.duplicate_source_downweight),
        "max_reuse_per_model_seed": int(args.max_reuse_per_model_seed or 0),
        "per_seed_reuse_penalty": float(args.per_seed_reuse_penalty or 0.0),
        "prefer_unseen_seed_within_layer": bool(args.prefer_unseen_seed_within_layer),
        "min_unique_seed_coverage": float(args.min_unique_seed_coverage or 0.0),
    }


def main(argv: Optional[list[str]] = None) -> int:
    # Register workspace root so selectors can resolve per-seed XML for the
    # applicability mask.
    from src.rl.selectors import set_workspace_root as _set_selector_workspace_root
    _set_selector_workspace_root(str(REPO))
    from src.rl.behavior_signature import is_invalid_mutation_error as _is_inv_mut
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir or f"findings/{args.selector}"
    config = {
        "selector": args.selector,
        "budget": args.budget,
        "horizon": args.horizon,
        "include_envs": args.include_envs,
        "out_dir": out_dir,
        "random_seed": args.random_seed,
        "train": args.train,
        "checkpoint": args.checkpoint,
        "device": args.device,
        "layer": args.layer,
        "source": args.source,
        "seed_id": args.seed_id,
        **_seed_policy_kwargs(args),
        "strategy": args.strategy,
        "mutation_enabled": not args.no_mutation,
        "oracle_mode": args.oracle_mode,
        "allow_incomplete_curated": bool(args.allow_incomplete_curated),
    }
    empty_corpus_summary = {
        "eligible_seed_count": 0,
        "eligible_seed_ids": [],
        "layer": args.layer,
        "source": args.source,
        "seed_id": args.seed_id,
        "include_envs": args.include_envs,
        "seed_policy": args.seed_policy,
    }
    try:
        selection = load_training_corpus(
            REPO,
            layer=args.layer,
            source=args.source,
            seed_id=args.seed_id,
            include_envs=args.include_envs,
            allow_incomplete_curated=args.allow_incomplete_curated,
            **_seed_policy_kwargs(args),
        )
    except RuntimeError as exc:
        reason = str(exc)
        print(f"[run_selector_fuzz] {reason}")
        write_unavailable_summary(
            REPO,
            out_dir,
            selector_name=args.selector,
            reason=reason,
            config=config,
            corpus_summary=empty_corpus_summary,
        )
        return 1
    # Apply quarantine / exclusion list.
    if getattr(args, "exclude_seed_ids", None):
        quarantined = {s.strip() for s in args.exclude_seed_ids.split(",") if s.strip()}
        if quarantined:
            before = len(selection.seeds)
            kept = [
                s for s in selection.seeds
                if model_seed_id(s, selection.parents) not in quarantined
                and s.seed_id not in quarantined
            ]
            removed = before - len(kept)
            if removed:
                print(f"[run_selector_fuzz] quarantine: excluded {removed} seed(s) "
                      f"matching {sorted(quarantined)}")
            selection = CorpusSelection(
                seeds=kept,
                parents=selection.parents,
                eligible_seed_ids=[s.seed_id for s in kept],
                layer=selection.layer,
                source=selection.source,
                seed_id=selection.seed_id,
                include_envs=selection.include_envs,
                seed_policy=selection.seed_policy,
                policy_summary=dict(selection.policy_summary),
            )
    if not selection.seeds:
        print("[run_selector_fuzz] no eligible seeds for configured filters")
        write_unavailable_summary(
            REPO,
            out_dir,
            selector_name=args.selector,
            reason="no eligible seeds",
            config=config,
            corpus_summary=empty_corpus_summary,
        )
        print(json.dumps(selection.to_summary(), indent=2, ensure_ascii=False))
        return 1

    rng = random.Random(args.random_seed)
    selector = make_selector(
        args.selector,
        rng=rng,
        horizon=args.horizon,
        mutation_enabled=not args.no_mutation,
        strategy=args.strategy,
        budget=args.budget,
        train=args.train,
        device=args.device,
        checkpoint=args.checkpoint,
        oracle_mode=args.oracle_mode,
    )
    if not selector.available:
        reason = f"{args.selector} unavailable: {selector.unavailable_reason}"
        print(f"[run_selector_fuzz] {reason}")
        write_unavailable_summary(
            REPO,
            out_dir,
            selector_name=args.selector,
            reason=reason,
            config=config,
            corpus_summary=selection.to_summary(),
        )
        return 0

    reward_state = RewardState()
    reward_calc = RewardCalculator()
    rewards_f = None
    out_path = (REPO / out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    sigs_f = (out_path / "sigs.jsonl").open("w", encoding="utf-8")
    if args.selector == "minimal_rl" and args.train:
        rewards_f = (out_path / "rewards.jsonl").open("w", encoding="utf-8")

    finding_count = 0
    # Reportability gate: local console counter also split by layer, consistent
    # with EpisodeLogger (which is the authoritative source for summary.json).
    augmentation_signal_count = 0
    t0 = time.time()
    try:
        with EpisodeLogger(
            REPO,
            out_dir,
            selector_name=args.selector,
            config=config,
            corpus_summary=selection.to_summary(),
        ) as logger:
            for index in range(args.budget):
                seed, action = selector.select(index, selection, reward_state)
                protocol = action.to_protocol()
                mutation = action.to_mutation()
                if args.no_mutation or isinstance(seed, OpenEnvSeed):
                    mutation = None
                run_t0 = time.time()
                result = run_seed(
                    RunRequest(
                        seed=seed,
                        protocol=protocol,
                        oracles=action.oracle_filter,
                        mutation=mutation,
                    ),
                    workspace_root=str(REPO),
                    parent_lookup=selection.parent_lookup,
                )
                result.meta.setdefault("source", action.extra.get("seed_source"))
                signature_info = episode_signature(result, action)
                reward_contract = reward_calc.calculate(result, signature_info, action, reward_state)
                reward_info = reward_contract.to_dict()
                selector.observe(action, result, reward_info)
                reward_state.observe(
                    signature_hash=str(signature_info["hash"]),
                    action=action,
                    reward=float(reward_contract.reward),
                    replay_failed=(not bool(result.ok)) and not _is_inv_mut(getattr(result, "error", None)),
                    failed_oracles=list(reward_contract.failed_oracles),
                    observation=reward_contract.observation,
                    source=str(action.extra.get("seed_source") or ""),
                    protocol_hash=reward_contract.observation.protocol_hash,
                )
                logger.record(
                    index,
                    action=action,
                    result=result,
                    signature_info=signature_info,
                    reward_info=reward_info,
                    elapsed_sec=time.time() - run_t0,
                    selector_state=selector.state_dict(),
                )
                action_extra = dict(action.extra or {})
                if rewards_f is not None:
                    rewards_f.write(json.dumps({
                        "episode": index,
                        "trial_seed": args.random_seed,
                        "oracle_mode": args.oracle_mode,
                        "model_seed_id": action_extra.get("model_seed_id"),
                        "model_seed_path": action_extra.get("model_seed_path"),
                        "model_seed_use_count": action_extra.get("model_seed_use_count"),
                        "layer": getattr(result, "layer", action.seed_layer),
                        "source": action_extra.get("seed_source"),
                        "seed_type": action_extra.get("seed_type"),
                        "trajectory_subtype": action_extra.get("trajectory_subtype"),
                        "selector_strategy": action_extra.get("selector_strategy", args.selector),
                        "reward": reward_info["reward"],
                        "breakdown": reward_info["breakdown"],
                        "train": selector.state_dict().get("last_train_info", {}),
                    }, ensure_ascii=False) + "\n")
                # Always emit sigs.jsonl for uniform aggregation across selectors.
                try:
                    from src.rl.behavior_signature import compute_signatures as _compute_sigs
                    _bundle = _compute_sigs(result, action)
                    _sel = _bundle["selected"]
                    _of = _sel.get("oracle_filter") or []
                    if isinstance(_of, list):
                        _of_str = ",".join(sorted(str(x) for x in _of))
                    else:
                        _of_str = str(_of)
                    _combo_key = "|".join([
                        str(_sel.get("seed_source") or ""),
                        str(_sel.get("seed_layer") or ""),
                        str(_sel.get("trajectory_kind") or ""),
                        str(_sel.get("mutator_id") or ""),
                        str(_sel.get("intensity") or ""),
                        _of_str,
                    ])
                    _is_buglike = bool(_bundle["buglike_signature"]["is_buglike"])
                    if _is_buglike:
                        _comp = (_bundle["buglike_signature"].get("components") or {})
                        _failed_tup = _comp.get("failed") or ()
                        _errored_tup = _comp.get("errored") or ()
                        _family_key = "|".join([
                            ",".join(_failed_tup),
                            ",".join(_errored_tup),
                            str(_sel.get("mutator_family") or ""),
                        ])
                    else:
                        _family_key = None
                    sigs_f.write(json.dumps({
                        "episode": index,
                        "trial_seed": args.random_seed,
                        "oracle_mode": args.oracle_mode,
                        "model_seed_id": action_extra.get("model_seed_id"),
                        "model_seed_path": action_extra.get("model_seed_path"),
                        "model_seed_use_count": action_extra.get("model_seed_use_count"),
                        "layer": getattr(result, "layer", action.seed_layer),
                        "source": action_extra.get("seed_source"),
                        "seed_type": action_extra.get("seed_type"),
                        "trajectory_subtype": action_extra.get("trajectory_subtype"),
                        "selector_strategy": action_extra.get("selector_strategy", args.selector),
                        "action_hash": _bundle["action_signature"]["hash"],
                        "behavior_hash": _bundle["behavior_signature"]["hash"],
                        "buglike_hash": _bundle["buglike_signature"]["hash"],
                        "is_buglike": _is_buglike,
                        "ok": bool(result.ok),
                        "any_failed": bool(getattr(result, "any_failed", False)),
                        "reward": reward_info["reward"],
                        "selected": _sel,
                        "severity_total": _bundle.get("severity_total", 0.0),
                        "severity_bucket": _bundle.get("severity_bucket"),
                        "combo_key": _combo_key,
                        "buglike_family_key": _family_key,
                    }, ensure_ascii=False) + "\n")
                except Exception:  # pragma: no cover - never block selector runs
                    pass
                if (not result.ok) or result.any_failed:
                    # Gate: invalid-mutation rollouts are not findings.
                    if _is_inv_mut(getattr(result, "error", None)):
                        pass
                    else:
                        _result_layer = str(getattr(result, "layer", action.seed_layer) or "")
                        if _result_layer != "actor":
                            augmentation_signal_count += 1
                            print(
                                f"[SIGNAL] selector={args.selector} episode={index} "
                                f"seed={result.seed_id} layer={_result_layer} reward={reward_info['reward']:.3f} "
                                "claim=augmentation_signal"
                            )
                        else:
                            finding_count += 1
                            print(
                                f"[SIGNAL] selector={args.selector} episode={index} "
                                f"seed={result.seed_id} layer={_result_layer} reward={reward_info['reward']:.3f} "
                                "claim=oracle_severity_signal"
                            )
        selector.close(out_path)
    finally:
        if rewards_f is not None:
            rewards_f.close()
        try:
            sigs_f.close()
        except Exception:
            pass

    print(
        "[run_selector_fuzz] "
        f"selector={args.selector} eligible_seed_count={selection.eligible_seed_count} "
        f"runs={args.budget} candidate_findings_l0={finding_count} augmentation_signals_l13={augmentation_signal_count} "
        f"total_reward={reward_state.total_reward:.3f} "
        f"avg_reward={reward_state.average_reward:.3f} "
        f"elapsed={time.time() - t0:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
