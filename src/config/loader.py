"""Lightweight YAML config loader for MuFuzz RL experiments.

Design notes
------------
This module intentionally avoids Hydra / OmegaConf. It only provides:

1. ``load_yaml``        — read a single YAML file (returns ``{}`` if missing).
2. ``deep_merge``       — recursive dict merge (right-hand-side wins).
3. ``load_experiment_config`` — resolve the layered config chain
       argparse defaults
         + configs/default.yaml
         + configs/reward_profiles/<profile>.yaml (auto, if present)
         + <experiment yaml>
       and return a single flat dict.
4. ``apply_config_to_args`` — copy resolved values onto an ``argparse.Namespace``
       only when the user did **not** pass the flag explicitly on the CLI.
       This preserves the rule:
           explicit CLI > experiment config > reward profile > default.yaml
                        > argparse defaults
5. ``dump_resolved_config`` — write the fully resolved config to
       ``out_dir/resolved_config.yaml`` and ``resolved_config.json``.

The flat dict uses argparse ``dest`` names (snake_case) so it can be applied
directly to the parsed ``args`` namespace without further mapping.

The YAML files are organised into three top-level sections:

    experiment:   # high-level run config (episodes, seeds, horizon, ...)
    training:     # actor-critic + reward shaping hyper-parameters
    reward:       # profile name + numeric parameters (passed to adapt_reward)

Any other top-level keys are ignored by the RL pipeline (so the existing
``seeds:`` / ``mutators:`` / ``validity:`` sections in
``configs/default.yaml`` are preserved untouched).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
REWARD_PROFILES_DIR = REPO_ROOT / "configs" / "reward_profiles"


# Sections of the YAML that carry CLI-overridable values. Keys inside each
# section are argparse ``dest`` names. ``reward`` is handled separately
# because it carries a sub-dict of numeric params for the reward profile.
_CLI_SECTIONS = ("experiment", "training")


def load_yaml(path: Path) -> Dict[str, Any]:
    """Read ``path`` and return a dict (empty if file missing/empty)."""
    if not path or not Path(path).is_file():
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config at {path} must be a mapping at top level, "
                         f"got {type(data).__name__}")
    return data


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge. ``override`` wins on conflicts.

    Lists and scalars are replaced (not concatenated).
    """
    out: Dict[str, Any] = dict(base or {})
    for key, value in (override or {}).items():
        if (key in out
                and isinstance(out[key], dict)
                and isinstance(value, dict)):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_experiment_config(experiment_path: Optional[Path],
                           *,
                           default_path: Optional[Path] = DEFAULT_CONFIG_PATH,
                           reward_profiles_dir: Optional[Path] = REWARD_PROFILES_DIR,
                           ) -> Dict[str, Any]:
    """Resolve the layered config chain.

    Order (later overrides earlier):

    1. ``default_path`` (``configs/default.yaml``) — if exists.
    2. ``configs/reward_profiles/<profile>.yaml`` — auto-loaded based on the
       reward profile name resolved from steps 1+2 (experiment overrides
       default). If the file doesn't exist this step is skipped silently.
    3. ``experiment_path`` (the file passed via ``--config``).
    """
    merged: Dict[str, Any] = {}
    if default_path is not None:
        merged = deep_merge(merged, load_yaml(Path(default_path)))

    experiment_cfg: Dict[str, Any] = {}
    if experiment_path is not None:
        experiment_cfg = load_yaml(Path(experiment_path))

    # Determine which reward profile applies BEFORE auto-merging the
    # profile yaml. Experiment overrides default; reward.profile in either
    # place wins over training.reward_profile if present.
    def _pick_profile(cfg: Dict[str, Any]) -> Optional[str]:
        reward = cfg.get("reward") or {}
        if isinstance(reward, dict) and reward.get("profile"):
            return str(reward["profile"])
        training = cfg.get("training") or {}
        if isinstance(training, dict) and training.get("reward_profile"):
            return str(training["reward_profile"])
        return None

    candidate_profile = _pick_profile(experiment_cfg) or _pick_profile(merged)

    if (candidate_profile
            and reward_profiles_dir is not None
            and Path(reward_profiles_dir).is_dir()):
        profile_yaml = Path(reward_profiles_dir) / f"{candidate_profile}.yaml"
        if profile_yaml.is_file():
            merged = deep_merge(merged, load_yaml(profile_yaml))

    if experiment_cfg:
        merged = deep_merge(merged, experiment_cfg)

    return merged


def _collect_action_dests(parser: argparse.ArgumentParser) -> Dict[str, argparse.Action]:
    """Map every ``--flag`` string to its argparse Action / dest."""
    flag_to_action: Dict[str, argparse.Action] = {}
    for action in parser._actions:
        for opt in action.option_strings or ():
            flag_to_action[opt] = action
    return flag_to_action


def explicit_dests_from_argv(parser: argparse.ArgumentParser,
                             argv: Sequence[str]) -> set:
    """Return the set of argparse dest names explicitly present in ``argv``.

    We deliberately walk ``argv`` ourselves because argparse does not expose
    "user supplied vs default" information after parsing.
    """
    flag_to_action = _collect_action_dests(parser)
    explicit: set = set()
    for tok in argv:
        if not isinstance(tok, str):
            continue
        # Normalise --flag=value -> --flag
        flag = tok.split("=", 1)[0]
        if flag in flag_to_action:
            explicit.add(flag_to_action[flag].dest)
    return explicit


def _flatten_cli_sections(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Collect ``experiment:`` and ``training:`` blocks into a flat
    ``{dest: value}`` dict. Skips ``None`` values (treat null as 'unset')."""
    flat: Dict[str, Any] = {}
    for section in _CLI_SECTIONS:
        block = cfg.get(section) or {}
        if not isinstance(block, dict):
            continue
        for k, v in block.items():
            if v is None:
                continue
            flat[k] = v
    return flat


def apply_config_to_args(args: argparse.Namespace,
                         resolved_cfg: Dict[str, Any],
                         *,
                         explicit_dests: Iterable[str],
                         parser: argparse.ArgumentParser,
                         ) -> List[str]:
    """Apply config values onto ``args`` for any dest not explicitly set.

    Returns the list of dests that were overridden by the config.
    """
    flat = _flatten_cli_sections(resolved_cfg)
    explicit_set = set(explicit_dests)
    valid_dests = {a.dest for a in parser._actions}
    applied: List[str] = []
    for dest, value in flat.items():
        if dest not in valid_dests:
            # Silently ignore unknown keys so YAML can carry richer info
            # (e.g. notes, future flags) without breaking older parsers.
            continue
        if dest in explicit_set:
            continue
        setattr(args, dest, value)
        applied.append(dest)
    return applied


def dump_resolved_config(out_dir: Path,
                         resolved_cfg: Dict[str, Any],
                         *,
                         args_namespace: Optional[argparse.Namespace] = None,
                         extra_meta: Optional[Dict[str, Any]] = None) -> None:
    """Persist the final resolved config (YAML + JSON) to ``out_dir``.

    Also includes the effective argparse namespace under
    ``effective_args:`` so the file alone is enough to reproduce a run.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = dict(resolved_cfg or {})
    if args_namespace is not None:
        payload["effective_args"] = {
            k: v for k, v in vars(args_namespace).items() if not k.startswith("_")
        }
    if extra_meta:
        payload["resolved_meta"] = extra_meta

    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    (out_dir / "resolved_config.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
