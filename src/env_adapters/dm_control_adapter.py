"""dm_control / Composer adapter."""
from __future__ import annotations

from typing import Any, Dict, List

from .base import OpenEnvAdapter, _safe_import, EnvViewResult, VIEWER_SUPPORTED, VIEWER_UNSUPPORTED


_DEFAULT_TASKS: List[Dict[str, Any]] = [
    {"env_id": "cartpole/balance"},
    {"env_id": "cartpole/swingup"},
    {"env_id": "cartpole/swingup_sparse"},
    {"env_id": "cheetah/run"},
    {"env_id": "walker/walk"},
    {"env_id": "walker/run"},
    {"env_id": "walker/stand"},
    {"env_id": "hopper/stand"},
    {"env_id": "hopper/hop"},
    {"env_id": "humanoid/stand"},
    {"env_id": "humanoid/walk"},
    {"env_id": "humanoid/run"},
    {"env_id": "fish/swim"},
    {"env_id": "fish/upright"},
    {"env_id": "swimmer/swimmer6"},
    {"env_id": "swimmer/swimmer15"},
    {"env_id": "reacher/easy"},
    {"env_id": "reacher/hard"},
    {"env_id": "manipulator/bring_ball"},
    {"env_id": "manipulator/bring_peg"},
    {"env_id": "manipulator/insert_ball"},
    {"env_id": "manipulator/insert_peg"},
    {"env_id": "ball_in_cup/catch"},
    {"env_id": "finger/spin"},
    {"env_id": "finger/turn_easy"},
    {"env_id": "finger/turn_hard"},
    {"env_id": "pendulum/swingup"},
    {"env_id": "acrobot/swingup"},
    {"env_id": "point_mass/easy"},
    {"env_id": "point_mass/hard"},
    {"env_id": "dog/stand"},
    {"env_id": "dog/walk"},
    {"env_id": "dog/trot"},
    {"env_id": "dog/run"},
    {"env_id": "quadruped/walk"},
    {"env_id": "quadruped/run"},
    {"env_id": "quadruped/escape"},
    {"env_id": "quadruped/fetch"},
]


class _DmcWrapper:
    """Minimal common interface around a dm_control Environment."""
    def __init__(self, env):
        self.env = env

    def reset(self):
        ts = self.env.reset()
        return ts.observation

    def step(self, action):
        ts = self.env.step(action)
        return ts.observation, float(ts.reward) if ts.reward is not None else 0.0, ts.last(), False, {}

    def action_spec(self):
        return self.env.action_spec()

    @property
    def action_space(self):  # gym-compat shim
        spec = self.env.action_spec()
        class _AS:
            shape = spec.shape
            def sample(_self):
                import numpy as np
                lo = getattr(spec, "minimum", None)
                hi = getattr(spec, "maximum", None)
                if lo is not None and hi is not None:
                    return np.random.uniform(lo, hi).astype(float)
                return np.zeros(spec.shape, dtype=float)
        return _AS()

    @property
    def physics(self):
        return getattr(self.env, "physics", None)

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


class DmControlAdapter(OpenEnvAdapter):
    name = "dm_control"
    package = "dm_control"
    source_repo_url = "https://github.com/google-deepmind/dm_control"
    source_doc_url = "https://github.com/google-deepmind/dm_control/tree/main/dm_control/suite"
    license_name = "Apache-2.0"
    viewer_supported = True

    def discover_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        suite = _safe_import("dm_control.suite")
        out: List[Dict[str, Any]] = []
        if suite is not None:
            try:
                tasks = getattr(suite, "ALL_TASKS", None)
                if tasks:
                    for domain, task in sorted(tasks):
                        out.append({"env_id": f"{domain}/{task}", "tags": ["dm_control", domain]})
            except Exception:
                pass
        if not out:
            out = [dict(x, tags=["dm_control", x["env_id"].split("/", 1)[0]]) for x in _DEFAULT_TASKS]
        return out[:max_envs]

    def make_env(self, env_id: str, **kwargs):
        suite = _safe_import("dm_control.suite")
        if suite is None:
            raise ImportError("dm_control not installed")
        domain, task = env_id.split("/", 1)
        env = suite.load(domain_name=domain, task_name=task, **kwargs)
        return _DmcWrapper(env)

    def try_view(self, env_id: str, **kwargs) -> EnvViewResult:
        viewer = _safe_import("dm_control.viewer")
        if viewer is None:
            return EnvViewResult(ok=False, viewer_status=VIEWER_UNSUPPORTED,
                                 error="dm_control.viewer not installed")
        try:
            env = self.make_env(env_id, **kwargs)
            launch = getattr(viewer, "launch", None)
            if not callable(launch):
                return EnvViewResult(ok=False, viewer_status=VIEWER_SUPPORTED,
                                     error="dm_control.viewer.launch unavailable")
            launch(env.env)
            return EnvViewResult(ok=True, viewer_status=VIEWER_SUPPORTED)
        except Exception as exc:
            return EnvViewResult(ok=False, viewer_status=VIEWER_SUPPORTED,
                                 error=f"dm_control viewer failed: {exc}")
