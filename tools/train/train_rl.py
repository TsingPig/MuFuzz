"""Basic RL smoke training entry point.

This trainer wires the existing MuFuzz selector / reward / logging stack into
an actor-critic policy. It is intentionally a small smoke harness — not a
formal PPO experiment. All findings are still recorded as candidate
findings / oracle signals only.

Examples
--------
    python tools/train/train_rl.py --algo actor_critic --budget 50 --horizon 10 \
        --device auto --out-dir findings/rl_smoke/latest

    python tools/train/train_rl.py --algo actor_critic --budget 10 --horizon 10 \
        --device auto --checkpoint findings/rl_smoke/latest/policy.pt \
        --out-dir findings/rl_smoke/resume_check
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.baselines.corpus import LAYER_CHOICES, SOURCE_CHOICES
from src.config import (
    REWARD_PROFILES_DIR,
    apply_config_to_args,
    dump_resolved_config,
    explicit_dests_from_argv,
    load_experiment_config,
    load_yaml,
)
from src.baselines.corpus import CorpusSelection, model_seed_id
from src.baselines.corpus import CorpusSelection, model_seed_id
from src.corpus import OpenEnvSeed
from src.rl import (
    EpisodeLogger,
    RewardCalculator,
    RewardState,
    episode_signature,
    load_training_corpus,
    write_unavailable_summary,
)
from src.rl.behavior_signature import compute_signatures, is_invalid_mutation_error
from src.rl.reward_profiles import PROFILES, adapt_reward
from src.rl.selectors import make_selector, set_workspace_root as _set_selector_workspace_root
from src.rl.warmstart import (
    behavior_clone as bc_train,
    collect_teacher_rollouts,
    make_teacher,
)
from src.runner import RunRequest, run_seed


ALGO_CHOICES = ("actor_critic", "ppo")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", choices=ALGO_CHOICES, default="actor_critic")
    parser.add_argument("--budget", type=int, default=50)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--device", default="auto",
                        help="auto | cpu | cuda | cuda:N (auto picks cuda when available)")
    parser.add_argument("--out-dir", default="findings/rl_smoke/latest")
    parser.add_argument("--checkpoint", default=None,
                        help="Optional policy.pt to warm-start from")
    parser.add_argument("--include-envs", action="store_true", default=False)
    parser.add_argument("--allow-incomplete-curated", action="store_true", default=False,
                        help="Bypass the curated-corpus completeness preflight.")
    parser.add_argument("--seed", "--random-seed", dest="random_seed",
                        type=int, default=2026)
    parser.add_argument("--layer", choices=LAYER_CHOICES, default="all")
    parser.add_argument("--source", choices=SOURCE_CHOICES, default="all")
    parser.add_argument("--seed-id", default=None)
    parser.add_argument("--seed-policy", default="legacy")
    parser.add_argument("--prefer-real-models", action="store_true", default=False)
    parser.add_argument("--allowed-sources", default=None,
                        help="Comma-separated source allow-list for realmodel_stressmix.")
    parser.add_argument("--sentinel-sources", default=None,
                        help="Comma-separated low-budget sentinel sources.")
    parser.add_argument("--stress-layers", default=None,
                        help="Comma-separated stress layers, e.g. synthetic_scene,trajectory.")
    parser.add_argument("--trajectory-subtypes", default=None,
                        help="Comma-separated L3 subtype filter, e.g. L3-a,L3-b.")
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
    parser.add_argument("--no-mutation", action="store_true", default=False)
    parser.add_argument("--oracle-mode", choices=("all", "adaptive"),
                        default="adaptive",
                        help="all runs every oracle and skips oracle_filter policy/BC; "
                             "adaptive keeps selector-chosen oracle_filter behavior.")
    parser.add_argument("--exclude-seed-ids", default=None,
                        help="Comma-separated model seed IDs to exclude from the corpus "
                             "(quarantined native-crash seeds).")
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--update-interval", type=int, default=8,
                        help="Update policy every N episodes")
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--entropy-min", type=float, default=0.0)
    parser.add_argument("--entropy-anneal", type=float, default=0.0,
                        help="Episodes over which entropy_coef linearly anneals toward entropy_min (0 disables).")
    # A2 anti-collapse: per-mutator EMA frequency penalty + diversity bonus.
    parser.add_argument("--mutator-freq-ema-momentum", type=float, default=0.995,
                        help="EMA momentum for per-mutator selection frequency tracking.")
    parser.add_argument("--mutator-freq-threshold", type=float, default=0.18,
                        help="EMA frequency above which a mutator's logit is penalised.")
    parser.add_argument("--mutator-freq-penalty", type=float, default=0.0,
                        help="Logit penalty coefficient applied per (ema - threshold) excess. 0 disables.")
    parser.add_argument("--mutator-diversity-coef", type=float, default=0.0,
                        help="Weight of mean-policy Shannon entropy bonus on mutator_id head. 0 disables.")
    # ---- PPO-specific (only honoured when --algo ppo) ----
    parser.add_argument("--ppo-epochs", type=int, default=4,
                        help="Number of optimisation epochs over each PPO rollout.")
    parser.add_argument("--ppo-minibatch-size", type=int, default=64,
                        help="Minibatch size for PPO inner-loop updates.")
    parser.add_argument("--ppo-clip", type=float, default=0.2,
                        help="PPO policy ratio clipping coefficient (epsilon).")
    parser.add_argument("--ppo-value-clip", type=float, default=0.2,
                        help="PPO value-function clipping range.")
    parser.add_argument("--ppo-gamma", type=float, default=0.99,
                        help="Discount factor (single-step bandit setting; reported for auditability).")
    parser.add_argument("--ppo-gae-lambda", type=float, default=0.95,
                        help="GAE trace coefficient (single-step bandit setting; reported for auditability).")
    parser.add_argument("--ppo-target-kl", type=float, default=0.03,
                        help="Early-stop PPO update if mean approx KL exceeds 1.5x this target. 0 disables.")
    parser.add_argument("--episode-steps", type=int, default=1,
                        help="Multi-step variation-chain length T. T=1 (default) is the "
                             "single-step bandit (byte-identical to legacy). T>1 applies T "
                             "successive mutations to the same accumulated model and trains "
                             "PPO with true GAE over the chain. Only honoured for --algo ppo.")
    parser.add_argument("--ppo-k-history", type=int, default=3,
                        help="Number of recent variation-chain steps summarised into the "
                             "non-stationarity state context (multi-step PPO).")
    parser.add_argument("--ppo-lr", type=float, default=None,
                        help="PPO-only learning rate override. When set (algo=ppo), overrides the "
                             "global --lr for the PPO optimizer; actor_critic keeps using --lr.")
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lr-scheduler", choices=("none", "linear", "cosine"), default="none")
    parser.add_argument("--normalize-reward", action="store_true", default=False)
    parser.add_argument("--reward-norm-momentum", type=float, default=0.99)
    parser.add_argument("--reward-clip", type=float, default=10.0)
    parser.add_argument("--rl-reward-windowed-norm", action="store_true", default=False,
                        help="Normalize reward_used_for_training by a sliding window of recent "
                             "rewards before passing to agent.record(). Reduces non-stationarity "
                             "from first-time-family bonuses. Window size = RewardState._RECENT_REWARD_WINDOW.")
    parser.add_argument("--reward-profile", default="current",
                        help="Reward shaping profile, see src.rl.reward_profiles.PROFILES.")
    parser.add_argument("--warm-start", choices=("none", "rule", "weighted"), default="none")
    parser.add_argument("--warm-start-episodes", type=int, default=0)
    parser.add_argument("--bc-epochs", type=int, default=5)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--exploration-mix", type=float, default=0.0,
                        help="Probability of falling back to --fallback-selector each episode.")
    parser.add_argument("--fallback-selector", choices=("random", "rule", "weighted"), default="rule")
    parser.add_argument("--mix-schedule", choices=("constant", "linear_decay"), default="constant")
    parser.add_argument("--train-on-fallback", action="store_true", default=False)
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Snapshot policy + latest_summary every N episodes (0 disables).")
    parser.add_argument("--no-plots", action="store_true", default=False)
    # Layered YAML config (opt-in; preserves CLI defaults when omitted).
    parser.add_argument("--config", default=None,
                        help="Path to experiment YAML (configs/experiments/*.yaml). "
                             "When provided, default.yaml + reward-profile yaml + "
                             "this file are merged into args (CLI flags still win).")
    parser.add_argument("--reward-params-file", default=None,
                        help="Optional JSON file holding the reward.params dict "
                             "forwarded to src.rl.reward_profiles.adapt_reward. "
                             "Written by tools/train/run_rl_experiment.py for parameterised profiles.")
    return parser


def _seed_policy_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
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


def _try_import_agent(device: str, lr: float, value_coef: float,
                      entropy_coef: float, update_interval: int,
                      checkpoint: Optional[str], *,
                      algo: str = "actor_critic",
                      max_grad_norm: float = 1.0,
                      normalize_reward: bool = False,
                      reward_norm_momentum: float = 0.99,
                      reward_clip: float = 10.0,
                      entropy_min: float = 0.0,
                      entropy_anneal: float = 0.0,
                      deterministic_seed: Optional[int] = None,
                      oracle_mode: str = "adaptive",
                      mutator_freq_ema_momentum: float = 0.995,
                      mutator_freq_threshold: float = 0.18,
                      mutator_freq_penalty: float = 0.0,
                      mutator_diversity_coef: float = 0.0,
                      # PPO-only
                      ppo_epochs: int = 4,
                      ppo_minibatch_size: int = 64,
                      ppo_clip: float = 0.2,
                      ppo_value_clip: float = 0.2,
                      ppo_gamma: float = 0.99,
                      ppo_gae_lambda: float = 0.95,
                      ppo_target_kl: float = 0.03,
                      ppo_lr: Optional[float] = None):
    common_kwargs = dict(
        device=device, lr=lr, value_coef=value_coef, entropy_coef=entropy_coef,
        max_grad_norm=max_grad_norm, update_interval=update_interval,
        checkpoint=checkpoint, normalize_reward=normalize_reward,
        reward_norm_momentum=reward_norm_momentum, reward_clip=reward_clip,
        entropy_min=entropy_min, entropy_anneal=entropy_anneal,
        deterministic_seed=deterministic_seed, oracle_mode=oracle_mode,
        mutator_freq_ema_momentum=mutator_freq_ema_momentum,
        mutator_freq_threshold=mutator_freq_threshold,
        mutator_freq_penalty=mutator_freq_penalty,
        mutator_diversity_coef=mutator_diversity_coef,
    )
    if algo == "ppo":
        try:
            from src.rl.ppo import PPOAgent
        except Exception as exc:  # pragma: no cover
            return None, f"torch import failed: {exc}"
        ppo_kwargs = dict(common_kwargs)
        if ppo_lr is not None:
            ppo_kwargs["lr"] = float(ppo_lr)
        try:
            agent = PPOAgent(
                **ppo_kwargs,
                ppo_epochs=ppo_epochs,
                minibatch_size=ppo_minibatch_size,
                clip_coef=ppo_clip,
                value_clip_coef=ppo_value_clip,
                gamma=ppo_gamma,
                gae_lambda=ppo_gae_lambda,
                target_kl=ppo_target_kl,
            )
            return agent, None
        except Exception as exc:
            return None, f"ppo init failed: {exc}"
    try:
        from src.rl.actor_critic import ActorCriticAgent
    except Exception as exc:  # pragma: no cover - torch missing
        return None, f"torch import failed: {exc}"
    try:
        agent = ActorCriticAgent(**common_kwargs)
        return agent, None
    except Exception as exc:
        return None, f"actor_critic init failed: {exc}"


def _save_plot(fig_path: Path, x: List[float], y: List[float], *,
               xlabel: str, ylabel: str, title: str) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - matplotlib missing
        return f"matplotlib unavailable: {exc}"
    try:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=120)
        if x and y:
            ax.plot(x, y, color="#3a7bd5", linewidth=1.4)
            ax.scatter(x, y, color="#3a7bd5", s=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.4)
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)
        return None
    except Exception as exc:  # pragma: no cover
        return f"plot failed: {exc}"


def _save_bar(fig_path: Path, labels: List[str], values: List[float], *,
              title: str, ylabel: str) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        return f"matplotlib unavailable: {exc}"
    try:
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=120)
        if labels:
            ax.bar(labels, values, color="#5cb85c")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
        fig.tight_layout()
        fig.savefig(fig_path)
        plt.close(fig)
        return None
    except Exception as exc:  # pragma: no cover
        return f"plot failed: {exc}"


def _format_out_dir_template(template: str) -> str:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return (str(template)
            .replace("{stamp}", stamp)
            .replace("{STAMP}", stamp)
            .replace("{timestamp}", stamp)
            .replace("{TIMESTAMP}", stamp)
            .replace("<timestamp>", stamp)
            .replace("<STAMP>", stamp))


def _reward_params_for_profile(profile: Optional[str]) -> Dict[str, Any]:
    if not profile:
        return {}
    cfg = load_yaml(REWARD_PROFILES_DIR / f"{str(profile).lower()}.yaml")
    reward_block = cfg.get("reward") or {}
    if not isinstance(reward_block, dict):
        return {}
    params = reward_block.get("params") or {}
    return dict(params) if isinstance(params, dict) else {}


def main(argv: Optional[List[str]] = None) -> int:
    # Register workspace root so selectors can resolve per-seed XML for the
    # applicability mask (rule/random/weighted/actor_critic all consult it).
    _set_selector_workspace_root(str(REPO))
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    args = parser.parse_args(raw_argv)
    explicit = explicit_dests_from_argv(parser, raw_argv)

    # --- layered YAML config ---------------------------------------------
    resolved_cfg: Dict[str, Any] = {}
    config_applied: List[str] = []
    if args.config:
        resolved_cfg = load_experiment_config(Path(args.config))
        config_applied = apply_config_to_args(
            args, resolved_cfg, explicit_dests=explicit, parser=parser,
        )
        # Single-seed train_rl historically calls the run length "budget",
        # while run_rl_experiment.yaml uses "episodes". Honour both.
        experiment_block = resolved_cfg.get("experiment") or {}
        if isinstance(experiment_block, dict):
            if "budget" not in explicit and experiment_block.get("budget") is not None:
                args.budget = int(experiment_block["budget"])
            elif "budget" not in explicit and experiment_block.get("episodes") is not None:
                args.budget = int(experiment_block["episodes"])
            if ("random_seed" not in explicit
                    and experiment_block.get("seed_base") is not None):
                args.random_seed = int(experiment_block["seed_base"])
        if args.out_dir:
            args.out_dir = _format_out_dir_template(str(args.out_dir))
    # Load reward params either from --reward-params-file or from the
    # resolved YAML's reward.params block.
    reward_params: Dict[str, Any] = {}
    if args.reward_params_file:
        try:
            reward_params = json.loads(
                Path(args.reward_params_file).read_text(encoding="utf-8")
            )
            if not isinstance(reward_params, dict):
                raise TypeError("reward-params-file must contain a JSON object")
        except Exception as exc:
            print(f"[train_rl] failed to read --reward-params-file: {exc}")
            reward_params = {}
    elif resolved_cfg:
        reward_block = resolved_cfg.get("reward") or {}
        if isinstance(reward_block, dict):
            params_block = reward_block.get("params") or {}
            if isinstance(params_block, dict):
                reward_params = dict(params_block)
            # Also honour reward.profile from YAML when CLI didn't set it.
            yaml_profile = reward_block.get("profile")
            if (yaml_profile
                    and "--reward-profile" not in raw_argv
                    and not any(a.startswith("--reward-profile=") for a in raw_argv)):
                args.reward_profile = str(yaml_profile)
            elif "reward_profile" in explicit:
                reward_params = _reward_params_for_profile(args.reward_profile)
    elif args.reward_profile:
        reward_params = _reward_params_for_profile(args.reward_profile)

    out_dir_rel = args.out_dir
    selector_name = args.algo  # "actor_critic" or "ppo"
    config = {
        "selector": selector_name,
        "algo": args.algo,
        "budget": args.budget,
        "horizon": args.horizon,
        "device_requested": args.device,
        "out_dir": out_dir_rel,
        "random_seed": args.random_seed,
        "checkpoint": args.checkpoint,
        "allow_incomplete_curated": bool(args.allow_incomplete_curated),
        "layer": args.layer,
        "source": args.source,
        "seed_id": args.seed_id,
        **_seed_policy_kwargs(args),
        "mutation_enabled": not args.no_mutation,
        "oracle_mode": args.oracle_mode,
        "lr": args.lr,
        "ppo_lr": (float(args.ppo_lr) if (args.algo == "ppo" and args.ppo_lr is not None) else None),
        "update_interval": args.update_interval,
        "entropy_coef": args.entropy_coef,
        "value_coef": args.value_coef,
        "claim_status": "candidate finding / oracle signal only; not a confirmed MuJoCo bug",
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
        print(f"[train_rl] {reason}")
        write_unavailable_summary(
            REPO, out_dir_rel,
            selector_name=selector_name,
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
                print(f"[train_rl] quarantine: excluded {removed} seed(s) "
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
        print("[train_rl] no eligible seeds for configured filters")
        write_unavailable_summary(
            REPO, out_dir_rel,
            selector_name=selector_name,
            reason="no eligible seeds",
            config=config,
            corpus_summary=empty_corpus_summary,
        )
        return 1

    agent, agent_error = _try_import_agent(
        device=args.device,
        lr=args.lr,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        update_interval=args.update_interval,
        checkpoint=args.checkpoint,
        algo=args.algo,
        max_grad_norm=args.max_grad_norm,
        normalize_reward=args.normalize_reward,
        reward_norm_momentum=args.reward_norm_momentum,
        reward_clip=args.reward_clip,
        entropy_min=args.entropy_min,
        entropy_anneal=args.entropy_anneal,
        deterministic_seed=args.random_seed,
        oracle_mode=args.oracle_mode,
        mutator_freq_ema_momentum=args.mutator_freq_ema_momentum,
        mutator_freq_threshold=args.mutator_freq_threshold,
        mutator_freq_penalty=args.mutator_freq_penalty,
        mutator_diversity_coef=args.mutator_diversity_coef,
        ppo_epochs=args.ppo_epochs,
        ppo_minibatch_size=args.ppo_minibatch_size,
        ppo_clip=args.ppo_clip,
        ppo_value_clip=args.ppo_value_clip,
        ppo_gamma=args.ppo_gamma,
        ppo_gae_lambda=args.ppo_gae_lambda,
        ppo_target_kl=args.ppo_target_kl,
        ppo_lr=args.ppo_lr,
    )
    if agent is None:
        print(f"[train_rl] {args.algo} agent unavailable: {agent_error}")
        write_unavailable_summary(
            REPO, out_dir_rel,
            selector_name=selector_name,
            reason=str(agent_error),
            config=config,
            corpus_summary=selection.to_summary(),
        )
        return 1 if args.checkpoint else 0

    config["device_used"] = agent.device_used
    print(f"[train_rl] device requested={agent.device_requested} used={agent.device_used} "
          f"oracle_mode={args.oracle_mode} "
          f"checkpoint={'yes' if agent.checkpoint_loaded_from else 'no'}")

    rng = random.Random(args.random_seed)
    reward_state = RewardState()
    reward_calc = RewardCalculator()

    out_path = (REPO / out_dir_rel).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    # Persist resolved config (best-effort; never blocks training).
    if resolved_cfg or reward_params or args.config:
        try:
            cfg_to_dump = dict(resolved_cfg or {})
            experiment_block = dict(cfg_to_dump.get("experiment") or {})
            experiment_block["out_dir"] = str(args.out_dir)
            experiment_block["budget"] = int(args.budget)
            experiment_block["seed"] = int(args.random_seed)
            cfg_to_dump["experiment"] = experiment_block
            reward_block = dict(cfg_to_dump.get("reward") or {})
            reward_block["profile"] = args.reward_profile
            params_to_dump = reward_params
            if (not params_to_dump
                    and "reward_profile" not in explicit
                    and not args.reward_params_file):
                params_to_dump = reward_block.get("params") or {}
            reward_block["params"] = dict(params_to_dump or {})
            cfg_to_dump["reward"] = reward_block
            dump_resolved_config(
                out_path, cfg_to_dump,
                args_namespace=args,
                extra_meta={
                    "source_config": args.config,
                    "reward_params_file": args.reward_params_file,
                    "config_applied_dests": config_applied,
                },
            )
        except Exception as exc:
            print(f"[train_rl] failed to dump resolved_config: {exc}")
    train_path = out_path / "train.jsonl"
    rewards_path = out_path / "rewards.jsonl"
    sigs_path = out_path / "sigs.jsonl"
    train_f = train_path.open("w", encoding="utf-8")
    rewards_f = rewards_path.open("w", encoding="utf-8")
    sigs_f = sigs_path.open("w", encoding="utf-8")

    # Validate reward profile.
    if args.reward_profile not in PROFILES:
        print(f"[train_rl] unknown reward profile {args.reward_profile}, falling back to 'current'.")
        args.reward_profile = "current"
    config["reward_profile"] = args.reward_profile
    config["normalize_reward"] = bool(args.normalize_reward)
    config["warm_start"] = args.warm_start
    config["warm_start_episodes"] = int(args.warm_start_episodes)
    config["exploration_mix"] = float(args.exploration_mix)
    config["fallback_selector"] = args.fallback_selector
    config["mix_schedule"] = args.mix_schedule
    config["train_on_fallback"] = bool(args.train_on_fallback)

    warm_start_summary: Optional[Dict[str, Any]] = None
    if args.warm_start != "none" and args.warm_start_episodes > 0:
        teacher_rng = random.Random(args.random_seed + 7919) # 7919是个大质数，确保与主训练rng的轨迹不同
        teacher = make_teacher(args.warm_start, rng=teacher_rng,
                                horizon=args.horizon,
                                mutation_enabled=not args.no_mutation,
                                oracle_mode=args.oracle_mode)
        warm_features: List[List[float]] = []

        def _runner_cb(seed, action):
            protocol = action.to_protocol()
            mutation = action.to_mutation()
            if args.no_mutation or isinstance(seed, OpenEnvSeed):
                mutation = None

            features_now = reward_state.to_features(
                budget=args.budget, corpus_size=len(selection.seeds)
            )

            warm_features.append(list(features_now))
            res = run_seed(
                RunRequest(seed=seed, protocol=protocol,
                            oracles=action.oracle_filter, mutation=mutation),
                workspace_root=str(REPO),
                parent_lookup=selection.parent_lookup,
            )
            res.meta.setdefault("source", action.extra.get("seed_source"))
            sig_info_local = episode_signature(res, action)
            rc = reward_calc.calculate(res, sig_info_local, action, reward_state)
            reward_state.observe(
                signature_hash=str(sig_info_local["hash"]),
                action=action,
                reward=float(rc.reward),
                replay_failed=(not bool(res.ok)) and not is_invalid_mutation_error(getattr(res, "error", None)),
                failed_oracles=list(rc.failed_oracles),
                observation=rc.observation,
                source=str(action.extra.get("seed_source") or ""),
                protocol_hash=rc.observation.protocol_hash,
            )
            return res

        warm_samples = collect_teacher_rollouts(
            teacher=teacher,
            corpus=selection,
            horizon=args.horizon,
            episodes=int(args.warm_start_episodes),
            rng=teacher_rng,
            runner_callback=_runner_cb,
            oracle_mode=args.oracle_mode,
        )
        warm_start_summary = bc_train(
            agent, warm_samples,
            epochs=int(args.bc_epochs),
            lr=float(args.bc_lr),
            feature_builder=lambda i: warm_features[i] if i < len(warm_features) else [0.0] * 16,
        )
        warm_start_summary["teacher"] = args.warm_start
        warm_start_summary["warm_start_episodes"] = int(args.warm_start_episodes)
        warm_start_summary["bc_lr"] = float(args.bc_lr)
        warm_start_summary["oracle_mode"] = args.oracle_mode
        (out_path / "warm_start_summary.json").write_text(
            json.dumps(warm_start_summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        # Reset reward_state stats (warm-start episodes counted separately).
        reward_state = RewardState()
        print(
            f"[train_rl] warm-start teacher={args.warm_start} "
            f"episodes={args.warm_start_episodes} bc_loss_final="
            f"{warm_start_summary.get('loss_final')!s:.10}"
        )

    # Fallback selector for exploration mixing.
    fallback_sel = None
    if args.exploration_mix > 0.0:
        fb_rng = random.Random(args.random_seed + 31337)
        fallback_sel = make_selector(
            args.fallback_selector,
            rng=fb_rng, horizon=args.horizon,
            mutation_enabled=not args.no_mutation,
            oracle_mode=args.oracle_mode,
        )

    policy_episodes = 0
    fallback_episodes = 0
    policy_reward_sum = 0.0
    fallback_reward_sum = 0.0
    policy_findings = 0
    fallback_findings = 0
    buglike_count = 0

    reward_history: List[float] = []
    unique_signature_history: List[int] = []
    finding_count = 0
    # Reportability gate: candidate_findings are L0 (actor) only.
    # L1/L2/L3 oracle failures only count as augmentation signals (for RL
    # reward / signal_count). See _docs/contracts/baseline_contract.md.
    augmentation_signal_count = 0
    train_updates = 0
    # ---- anti-collapse tracking (for operator_learning_dup_penalty etc) ----
    recent_combo_window = 32
    recent_combos: deque = deque(maxlen=recent_combo_window)
    family_counter: Counter = Counter()
    # Family-level dedup for candidate findings (matches EpisodeLogger).
    seen_finding_families: set = set()
    raw_signal_count = 0
    combo_counter: Counter = Counter()
    # Behaviour-signature repeat counter (used by v2 reward profile).
    behavior_counter: Counter = Counter()
    # ---- multi-step variation-chain state (PPO only; T=1 => single-step) ----
    episode_steps = max(int(getattr(args, "episode_steps", 1) or 1), 1)
    use_chain = episode_steps > 1 and args.algo == "ppo"
    ep_runner = None
    if use_chain:
        from src.runner.episode_runner import EpisodeRunner
        ep_runner = EpisodeRunner(episode_steps=episode_steps)
    chain_step = 0
    chain_seed = None
    t0 = time.time()
    try:
        with EpisodeLogger(
            REPO, out_dir_rel,
            selector_name=selector_name,
            config=config,
            corpus_summary=selection.to_summary(),
        ) as logger:
            for index in range(args.budget):
                features = reward_state.to_features(
                    budget=args.budget, corpus_size=len(selection.seeds)
                )
                # Decide policy vs fallback for this episode.
                episode_kind = "policy"
                pending = None
                model_xml_override = None
                if use_chain and chain_step > 0:
                    # Mid-chain: stay on policy and keep mutating the same
                    # accumulated model (no fallback interruption mid-chain).
                    seed, action, pending = agent.select_action(
                        features, rng, selection, args.horizon,
                        mutation_enabled=not args.no_mutation,
                        seed_override=chain_seed,
                    )
                    model_xml_override = ep_runner.step_override()
                else:
                    if fallback_sel is not None:
                        if args.mix_schedule == "linear_decay":
                            cur_eps = max(0.0, args.exploration_mix * (1.0 - index / max(1, args.budget)))
                        else:
                            cur_eps = float(args.exploration_mix)
                        if rng.random() < cur_eps:
                            episode_kind = "fallback"
                    if episode_kind == "fallback":
                        seed, action = fallback_sel.select(index, selection, reward_state)
                    else:
                        seed, action, pending = agent.select_action(
                            features, rng, selection, args.horizon,
                            mutation_enabled=not args.no_mutation,
                        )
                    if use_chain and episode_kind != "fallback":
                        ep_runner.start_chain()
                        chain_seed = seed
                protocol = action.to_protocol()
                mutation = action.to_mutation()
                if args.no_mutation or isinstance(seed, OpenEnvSeed):
                    mutation = None
                run_t0 = time.time()
                import sys as _sys; _sys.stdout.write(f"[train_rl] RUN ep={index} seed={getattr(seed, 'seed_id', '?')} mutator={getattr(mutation, 'mutator_id', None)}\n"); _sys.stdout.flush()
                result = run_seed(
                    RunRequest(
                        seed=seed,
                        protocol=protocol,
                        oracles=action.oracle_filter,
                        mutation=mutation,
                        model_xml_override=model_xml_override,
                    ),
                    workspace_root=str(REPO),
                    parent_lookup=selection.parent_lookup,
                )
                result.meta.setdefault("source", action.extra.get("seed_source"))
                signature_info = episode_signature(result, action)
                reward_contract = reward_calc.calculate(
                    result, signature_info, action, reward_state
                )
                reward_info = reward_contract.to_dict()
                sig_bundle = compute_signatures(result, action)
                is_buglike = bool(sig_bundle["buglike_signature"]["is_buglike"])
                # ---- combo + buglike family bookkeeping (for anti-collapse) ----
                sel = sig_bundle["selected"]
                _of = sel.get("oracle_filter") or []
                if isinstance(_of, list):
                    _of_str = ",".join(sorted(str(x) for x in _of))
                else:
                    _of_str = str(_of)
                combo_key = "|".join([
                    str(sel.get("seed_source") or ""),
                    str(sel.get("seed_layer") or ""),
                    str(sel.get("trajectory_kind") or ""),
                    str(sel.get("mutator_id") or ""),
                    str(sel.get("intensity") or ""),
                    _of_str,
                ])
                recent_combo_repeat = sum(1 for c in recent_combos if c == combo_key)
                buglike_components = (sig_bundle.get("buglike_signature") or {}).get("components") or {}
                if is_buglike:
                    failed_tup = buglike_components.get("failed") or ()
                    errored_tup = buglike_components.get("errored") or ()
                    family_key = "|".join([
                        ",".join(failed_tup),
                        ",".join(errored_tup),
                        str(sel.get("mutator_family") or ""),
                    ])
                else:
                    family_key = None
                family_repeat = family_counter.get(family_key, 0) if family_key else 0
                unsupported_now = len(sel.get("unsupported") or []) + len(sel.get("skipped") or [])
                behavior_hash = sig_bundle["behavior_signature"]["hash"]
                behavior_repeat = behavior_counter.get(behavior_hash, 0)
                profile_info = adapt_reward(
                    args.reward_profile,
                    reward_contract,
                    is_buglike=is_buglike,
                    extras={
                        "recent_combo_repeat": recent_combo_repeat,
                        "buglike_family_repeat": family_repeat,
                        "unsupported_now": unsupported_now,
                        "behavior_signature_repeat": behavior_repeat,
                        "mutator_family": str(sel.get("mutator_family") or ""),
                        "intensity": str(sel.get("intensity") or ""),
                    },
                    params=reward_params,
                )
                # update windows AFTER reading current state
                recent_combos.append(combo_key)
                combo_counter[combo_key] += 1
                if family_key:
                    family_counter[family_key] += 1
                behavior_counter[behavior_hash] += 1
                reward_used = float(profile_info["reward_used_for_training"])
                reward_raw = float(profile_info["reward_raw"])
                # Windowed normalization: replace the absolute reward with
                # z-score relative to recent window before agent sees it.
                # Uses the window BEFORE this episode is appended, so the
                # current reward does not contribute to its own denominator.
                reward_for_agent = reward_used
                if getattr(args, "rl_reward_windowed_norm", False):
                    recent_window = reward_state.recent_reward_used
                    if len(recent_window) >= 16:
                        import math as _math
                        _r_mean = sum(recent_window) / len(recent_window)
                        _r_var = sum((_x - _r_mean) ** 2 for _x in recent_window) / len(recent_window)
                        _r_std = _math.sqrt(max(_r_var, 0.0))
                        # +1.0 soft denominator: keeps scale sane when std is small
                        reward_for_agent = (reward_used - _r_mean) / (_r_std + 1.0)
                chain_done = True
                if use_chain and episode_kind != "fallback":
                    chain_done = ep_runner.is_last_step(chain_step)
                if pending is not None and (episode_kind != "fallback" or args.train_on_fallback):
                    record_kwargs = {"fallback": (episode_kind == "fallback")}
                    if args.algo == "ppo":
                        record_kwargs["done"] = chain_done
                    agent.record(pending, reward_for_agent, **record_kwargs)
                update_info = agent.maybe_update()
                if update_info is not None:
                    train_updates += 1
                    train_f.write(json.dumps({
                        "episode": index,
                        "update_index": train_updates,
                        **update_info,
                    }, ensure_ascii=False) + "\n")
                # ---- advance / reset the variation chain ----
                if use_chain and episode_kind != "fallback":
                    ep_runner.observe(result)
                    if chain_done:
                        chain_step = 0
                        chain_seed = None
                    else:
                        chain_step += 1
                reward_state.observe(
                    signature_hash=str(signature_info["hash"]),
                    action=action,
                    reward=float(reward_contract.reward),
                    replay_failed=(not bool(result.ok)) and not is_invalid_mutation_error(getattr(result, "error", None)),
                    failed_oracles=list(reward_contract.failed_oracles),
                    observation=reward_contract.observation,
                    source=str(action.extra.get("seed_source") or ""),
                    protocol_hash=reward_contract.observation.protocol_hash,
                )
                # Update non-stationarity context exposed via to_features
                # (SELECTOR_FEATURE_DIM=24, see contracts.py for tail layout).
                reward_state.observe_episode_context(
                    family_key=family_key,
                    family_repeat=int(family_repeat),
                    behavior_repeat=int(behavior_repeat),
                    recent_combo_repeat=int(recent_combo_repeat),
                    reward_used=reward_used,
                )
                selector_state = {
                    "name": selector_name,
                    "algo": args.algo,
                    "oracle_mode": args.oracle_mode,
                    "device_requested": agent.device_requested,
                    "device_used": agent.device_used,
                    "episodes_trained": agent.episodes_trained,
                    "checkpoint": args.checkpoint,
                    "last_train_info": dict(agent.last_train_info),
                    "buffer_size": len(agent.buffer),
                    "update_interval": agent.update_interval,
                    "checkpoint_loaded_from": agent.checkpoint_loaded_from,
                    "model_seed_use_counts": dict(sorted(agent.model_seed_use_counts.items())),
                    "layer_use_counts": dict(sorted(agent.layer_use_counts.items())),
                    "source_use_counts": dict(sorted(agent.source_use_counts.items())),
                }
                logger.record(
                    index,
                    action=action,
                    result=result,
                    signature_info=signature_info,
                    reward_info=reward_info,
                    elapsed_sec=time.time() - run_t0,
                    selector_state=selector_state,
                )
                action_extra = dict(action.extra or {})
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
                    "selector_strategy": action_extra.get("selector_strategy", selector_name),
                    "reward": reward_info["reward"],
                    "reward_raw": reward_raw,
                    "reward_used_for_training": reward_used,
                    "reward_for_agent": reward_for_agent,
                    "reward_profile": args.reward_profile,
                    "profile_drops": profile_info.get("drops", []),
                    "profile_terms": profile_info.get("terms", {}),
                    "breakdown": reward_info["breakdown"],
                    "value_estimate": (pending["value"] if pending else None),
                    "log_prob": (pending["log_prob"] if pending else None),
                    "entropy": (pending["entropy"] if pending else None),
                    "signature": signature_info["hash"],
                    "action_signature": sig_bundle["action_signature"]["hash"],
                    "behavior_signature": sig_bundle["behavior_signature"]["hash"],
                    "buglike_signature": sig_bundle["buglike_signature"]["hash"],
                    "is_buglike": is_buglike,
                    "selected_layer": sig_bundle["selected"].get("seed_layer"),
                    "selected_trajectory_kind": sig_bundle["selected"].get("trajectory_kind"),
                    "selected_oracle_filter": sig_bundle["selected"].get("oracle_filter"),
                    "selected_mutator_id": sig_bundle["selected"].get("mutator_id"),
                    "selected_intensity": sig_bundle["selected"].get("intensity"),
                    "combo_key": combo_key,
                    "buglike_family_key": family_key,
                    "recent_combo_repeat": int(recent_combo_repeat),
                    "buglike_family_repeat": int(family_repeat),
                    "behavior_signature_repeat": int(behavior_repeat),
                    "episode_kind": episode_kind,
                    "ok": bool(result.ok),
                    "any_failed": bool(getattr(result, "any_failed", False)),
                }, ensure_ascii=False) + "\n")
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
                    "selector_strategy": action_extra.get("selector_strategy", selector_name),
                    "action_hash": sig_bundle["action_signature"]["hash"],
                    "behavior_hash": sig_bundle["behavior_signature"]["hash"],
                    "buglike_hash": sig_bundle["buglike_signature"]["hash"],
                    "is_buglike": is_buglike,
                    "ok": bool(result.ok),
                    "any_failed": bool(getattr(result, "any_failed", False)),
                    "reward": reward_info["reward"],
                    "reward_raw": reward_raw,
                    "reward_used_for_training": reward_used,
                    "reward_profile": args.reward_profile,
                    "episode_kind": episode_kind,
                    "selected": sig_bundle["selected"],
                    "severity_total": sig_bundle.get("severity_total", 0.0),
                    "severity_bucket": sig_bundle.get("severity_bucket"),
                    "combo_key": combo_key,
                    "buglike_family_key": family_key,
                    "recent_combo_repeat": int(recent_combo_repeat),
                    "buglike_family_repeat": int(family_repeat),
                    "behavior_signature_repeat": int(behavior_repeat),
                    "failed_oracles": [
                        r.name for r in (getattr(result, "oracle_reports", []) or [])
                        if getattr(r, "failed", False)
                    ],
                    "errored_oracles": [
                        r.name for r in (getattr(result, "oracle_reports", []) or [])
                        if str(getattr(r, "status", "")) == "error"
                    ],
                }, ensure_ascii=False) + "\n")
                reward_history.append(float(reward_info["reward"]))
                unique_signature_history.append(len(reward_state.seen_signatures))
                if episode_kind == "fallback":
                    fallback_episodes += 1
                    fallback_reward_sum += float(reward_info["reward"])
                else:
                    policy_episodes += 1
                    policy_reward_sum += float(reward_info["reward"])
                if (not result.ok) or result.any_failed:
                    # Gate: selector-side invalid-mutation rollouts are NOT
                    # findings. They reflect the policy emitting an action
                    # the seed cannot accept and would inflate finding rate.
                    if is_invalid_mutation_error(getattr(result, "error", None)):
                        pass
                    else:
                        raw_signal_count += 1
                        result_layer = str(getattr(result, "layer", action.seed_layer) or "")
                        if result_layer != "actor":
                            # Reportability gate: L1/L2/L3 -> augmentation only.
                            augmentation_signal_count += 1
                        else:
                            if family_key and family_key not in seen_finding_families:
                                seen_finding_families.add(family_key)
                                finding_count += 1
                                if episode_kind == "fallback":
                                    fallback_findings += 1
                                else:
                                    policy_findings += 1
                        print(
                            f"[SIGNAL] selector=actor_critic kind={episode_kind} episode={index} "
                            f"seed={result.seed_id} layer={result_layer} reward={reward_info['reward']:.3f} "
                            "claim=oracle_severity_signal"
                        )
                if is_buglike:
                    buglike_count += 1
                # ---- periodic checkpoint snapshot for crash safety ----
                if args.checkpoint_every and ((index + 1) % args.checkpoint_every == 0):
                    try:
                        train_f.flush()
                        rewards_f.flush()
                        agent.save_checkpoint(str(out_path / "latest_policy.pt"))
                        snapshot = {
                            "episode_completed": index + 1,
                            "timestamp_sec": time.time(),
                            "total_reward": float(reward_state.total_reward),
                            "average_reward": float(reward_state.average_reward),
                            "unique_signatures": len(reward_state.seen_signatures),
                            "candidate_findings": int(finding_count),
                            "device_used": agent.device_used,
                            "resume_from": agent.checkpoint_loaded_from,
                        }
                        (out_path / "latest_summary.json").write_text(
                            json.dumps(snapshot, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    except Exception as snap_exc:  # pragma: no cover
                        print(f"[train_rl] checkpoint snapshot failed: {snap_exc}")
            # Flush any partial buffer.
            final_update = agent.maybe_update(force=True)
            if final_update is not None:
                train_updates += 1
                train_f.write(json.dumps({
                    "episode": args.budget - 1,
                    "update_index": train_updates,
                    "final_flush": True,
                    **final_update,
                }, ensure_ascii=False) + "\n")
    finally:
        train_f.close()
        rewards_f.close()
        sigs_f.close()
        if ep_runner is not None:
            ep_runner.close()

    # Save policy + policy.json + plots + extended summary
    policy_path = out_path / "policy.pt"
    agent.save_checkpoint(str(policy_path))

    policy_meta = {
        "schema": "actor_critic_smoke_v1",
        "algo": args.algo,
        "policy_schema": __import__("src.rl.actor_critic", fromlist=["POLICY_SCHEMA"]).POLICY_SCHEMA,
        "oracle_mode": args.oracle_mode,
        "device_requested": agent.device_requested,
        "device_used": agent.device_used,
        "episodes_trained": agent.episodes_trained,
        "checkpoint_loaded_from": agent.checkpoint_loaded_from,
        "checkpoint_path": str(policy_path.relative_to(REPO)).replace("\\", "/"),
        "head_specs": [{"name": n, "dim": d} for n, d in
                       __import__("src.rl.actor_critic", fromlist=["HEAD_SPECS"]).HEAD_SPECS],
        "feature_dim": len(reward_state.to_features(budget=args.budget,
                                                    corpus_size=len(selection.seeds))),
        "lr": args.lr,
        "update_interval": args.update_interval,
        "value_coef": args.value_coef,
        "entropy_coef": args.entropy_coef,
        "claim_status": "candidate finding / oracle signal only; not a confirmed MuJoCo bug",
    }
    (out_path / "policy.json").write_text(
        json.dumps(policy_meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Patch summary.json with RL-specific fields
    summary_path = out_path / "summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        summary = {}
    oracle_status_counts = summary.get("oracle_status_counts", {})
    reward_breakdown_averages = summary.get("reward_breakdown_averages", {})
    rl_summary = {
        "algo": args.algo,
        "device_requested": agent.device_requested,
        "device_used": agent.device_used,
        "budget": int(args.budget),
        "horizon": int(args.horizon),
        "episodes_trained": int(agent.episodes_trained),
        "train_updates": int(train_updates),
        "total_reward": float(reward_state.total_reward),
        "average_reward": float(reward_state.average_reward),
        "unique_signatures": len(reward_state.seen_signatures),
        "duplicate_signatures": int(summary.get("duplicate_signatures", 0)),
        "oracle_status_counts": dict(oracle_status_counts),
        "reward_breakdown_averages": dict(reward_breakdown_averages),
        "checkpoint_path": policy_meta["checkpoint_path"],
        "resume_from": agent.checkpoint_loaded_from,
        "candidate_findings": int(finding_count),
        "candidate_findings_layer_policy": "L0_only",
        "raw_signal_count": int(raw_signal_count),
        "dedup_candidate_families": int(len(seen_finding_families)),
        "augmentation_signal_count": int(augmentation_signal_count),
        "buglike_signal_count": int(buglike_count),
        "reward_profile": args.reward_profile,
        "normalize_reward": bool(args.normalize_reward),
        "oracle_mode": args.oracle_mode,
        "warm_start": args.warm_start,
        "warm_start_episodes": int(args.warm_start_episodes),
        "warm_start_summary": warm_start_summary,
        "exploration_mix": float(args.exploration_mix),
        "fallback_selector": args.fallback_selector,
        "mix_schedule": args.mix_schedule,
        "train_on_fallback": bool(args.train_on_fallback),
        "policy_episodes": int(policy_episodes),
        "fallback_episodes": int(fallback_episodes),
        "policy_avg_reward": float(policy_reward_sum / policy_episodes) if policy_episodes else 0.0,
        "fallback_avg_reward": float(fallback_reward_sum / fallback_episodes) if fallback_episodes else 0.0,
        "policy_candidate_findings": int(policy_findings),
        "fallback_candidate_findings": int(fallback_findings),
        "training_diagnostics": dict(agent.last_train_info),
        "anti_collapse": {
            "recent_combo_window": int(recent_combo_window),
            "unique_combos": int(len(combo_counter)),
            "top_combo_count": int(max(combo_counter.values()) if combo_counter else 0),
            "top_combo_concentration": (
                float(max(combo_counter.values()) / sum(combo_counter.values()))
                if combo_counter else 0.0
            ),
            "unique_buglike_families": int(len(family_counter)),
            "top_buglike_family_count": int(
                max(family_counter.values()) if family_counter else 0
            ),
            # A2 anti-collapse hyperparams (in effect for this run).
            "mutator_freq_ema_momentum": float(args.mutator_freq_ema_momentum),
            "mutator_freq_threshold": float(args.mutator_freq_threshold),
            "mutator_freq_penalty": float(args.mutator_freq_penalty),
            "mutator_diversity_coef": float(args.mutator_diversity_coef),
        },
        # A1: per-episode raw-policy vs guard-demoted vs no-mutation accounting.
        # Sum of values equals total selector-decision episodes for actor_critic.
        "action_selection_stats": dict(agent.selection_stats),
    }
    summary["rl_training"] = rl_summary
    # Mirror selector_state for GUI parity.
    summary["selector_state"] = {
        "name": selector_name,
        "algo": args.algo,
        "oracle_mode": args.oracle_mode,
        "device_requested": agent.device_requested,
        "device_used": agent.device_used,
        "episodes_trained": int(agent.episodes_trained),
        "checkpoint": agent.checkpoint_loaded_from,
        "checkpoint_path": policy_meta["checkpoint_path"],
        "last_train_info": dict(agent.last_train_info),
        "model_seed_use_counts": dict(sorted(agent.model_seed_use_counts.items())),
        "layer_use_counts": dict(sorted(agent.layer_use_counts.items())),
        "source_use_counts": dict(sorted(agent.source_use_counts.items())),
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Plots
    plot_errors: Dict[str, str] = {}
    if not args.no_plots:
        episodes_axis = list(range(1, len(reward_history) + 1))
        err = _save_plot(
            out_path / "plots" / "reward_curve.png",
            episodes_axis, reward_history,
            xlabel="episode", ylabel="reward",
            title=f"actor_critic reward (budget={args.budget})",
        )
        if err:
            plot_errors["reward_curve"] = err
        err = _save_plot(
            out_path / "plots" / "unique_signatures.png",
            episodes_axis, unique_signature_history,
            xlabel="episode", ylabel="unique signatures",
            title="cumulative unique signatures",
        )
        if err:
            plot_errors["unique_signatures"] = err
        if oracle_status_counts:
            labels = list(oracle_status_counts.keys())
            values = [float(oracle_status_counts.get(k, 0)) for k in labels]
            err = _save_bar(
                out_path / "plots" / "oracle_status_counts.png",
                labels, values,
                title="oracle status counts",
                ylabel="count",
            )
            if err:
                plot_errors["oracle_status_counts"] = err
    if plot_errors:
        rl_summary["plot_errors"] = plot_errors
        summary["rl_training"] = rl_summary
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    print(
        "[train_rl] "
        f"algo={args.algo} device={agent.device_used} "
        f"budget={args.budget} episodes_trained={agent.episodes_trained} "
        f"total_reward={reward_state.total_reward:.3f} "
        f"avg_reward={reward_state.average_reward:.3f} "
        f"unique={len(reward_state.seen_signatures)} "
        f"signals={finding_count} "
        f"elapsed={time.time() - t0:.1f}s "
        f"out={out_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
