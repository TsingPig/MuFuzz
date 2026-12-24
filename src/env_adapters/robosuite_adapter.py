"""robosuite adapter."""
from __future__ import annotations

import time
from typing import Any, Dict, List

from .base import OpenEnvAdapter, _safe_import, EnvViewResult, VIEWER_SUPPORTED, VIEWER_UNSUPPORTED


# A small curated default robot per env so the adapter works without the
# user having to know robosuite internals.
_DEFAULT_ENVS: List[Dict[str, Any]] = [
    {"env_id": "Lift", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "single_arm"]},
    {"env_id": "Stack", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "single_arm"]},
    {"env_id": "PickPlace", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "single_arm"]},
    {"env_id": "NutAssembly", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "single_arm"]},
    {"env_id": "Door", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "single_arm"]},
    {"env_id": "Wipe", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "contact"]},
    {"env_id": "ToolHang", "constructor_kwargs": {"robots": "Panda"}, "tags": ["manipulation", "tool"]},
    {"env_id": "TwoArmLift", "constructor_kwargs": {"robots": ["Panda", "Panda"]}, "tags": ["manipulation", "two_arm"]},
    {"env_id": "TwoArmPegInHole", "constructor_kwargs": {"robots": ["Panda", "Panda"]}, "tags": ["manipulation", "two_arm"]},
    {"env_id": "TwoArmHandover", "constructor_kwargs": {"robots": ["Panda", "Panda"]}, "tags": ["manipulation", "two_arm"]},
    {"env_id": "TwoArmTransport", "constructor_kwargs": {"robots": ["Panda", "Panda"]}, "tags": ["manipulation", "two_arm"]},
    {"env_id": "Lift", "constructor_kwargs": {"robots": "Sawyer"}, "tags": ["manipulation", "single_arm", "sawyer"]},
    {"env_id": "Stack", "constructor_kwargs": {"robots": "Sawyer"}, "tags": ["manipulation", "single_arm", "sawyer"]},
    {"env_id": "PickPlace", "constructor_kwargs": {"robots": "Sawyer"}, "tags": ["manipulation", "single_arm", "sawyer"]},
    {"env_id": "Door", "constructor_kwargs": {"robots": "Sawyer"}, "tags": ["manipulation", "single_arm", "sawyer"]},
]


class RobosuiteAdapter(OpenEnvAdapter):
    name = "robosuite"
    package = "robosuite"
    source_repo_url = "https://github.com/ARISE-Initiative/robosuite"
    source_doc_url = "https://robosuite.ai/docs/overview.html"
    license_name = "MIT"
    viewer_supported = True

    def discover_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        return _DEFAULT_ENVS[:max_envs]

    def make_env(self, env_id: str, **kwargs):
        rs = _safe_import("robosuite")
        if rs is None:
            raise ImportError("robosuite not installed")
        defaults = dict(
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            ignore_done=True,
            horizon=200,
        )
        defaults.update(kwargs)
        return rs.make(env_id, **defaults)

    def try_view(self, env_id: str, **kwargs) -> EnvViewResult:
        rs = _safe_import("robosuite")
        if rs is None:
            return EnvViewResult(ok=False, viewer_status=VIEWER_UNSUPPORTED,
                                 error="robosuite not installed")
        env = None
        try:
            view_kwargs = dict(kwargs)
            view_kwargs.update(has_renderer=True, has_offscreen_renderer=False,
                               use_camera_obs=False)
            env = self.make_env(env_id, **view_kwargs)
            env.reset()
            print(f"[viewer] robosuite renderer for {env_id}", flush=True)
            print("[viewer] close the viewer window or press Ctrl+C in this console to exit.", flush=True)
            while True:
                action = self._robosuite_zero_action(env)
                if action is not None:
                    env.step(action)
                env.render()
                time.sleep(1.0 / 30.0)
        except KeyboardInterrupt:
            return EnvViewResult(ok=True, viewer_status=VIEWER_SUPPORTED)
        except Exception as exc:
            return EnvViewResult(ok=False, viewer_status=VIEWER_SUPPORTED,
                                 error=f"robosuite viewer failed: {exc}")
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    def _sample_action(self, env):
        action = self._robosuite_zero_action(env)
        if action is not None:
            return action
        return super()._sample_action(env)

    @staticmethod
    def _robosuite_zero_action(env):
        try:
            import numpy as np
        except Exception:
            return None
        spec_obj = getattr(env, "action_spec", None)
        try:
            spec = spec_obj() if callable(spec_obj) else spec_obj
        except Exception:
            spec = None
        if isinstance(spec, (tuple, list)) and spec:
            try:
                return np.zeros_like(spec[0], dtype=float)
            except Exception:
                pass
        dim = getattr(env, "action_dim", None)
        if dim is not None:
            try:
                return np.zeros(int(dim), dtype=float)
            except Exception:
                pass
        return None
