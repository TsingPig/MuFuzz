"""MyoSuite adapter (biomechanics)."""
from __future__ import annotations

import time
from typing import Any, Dict, List

from .base import OpenEnvAdapter, _safe_import, EnvViewResult, VIEWER_SUPPORTED, VIEWER_UNSUPPORTED


_DEFAULT_ENVS: List[Dict[str, Any]] = [
    {"env_id": "myoElbowPose1D6MRandom-v0", "tags": ["biomech", "elbow"]},
    {"env_id": "myoElbowPose1D6MExoRandom-v0", "tags": ["biomech", "elbow", "exo"]},
    {"env_id": "myoFingerReachFixed-v0",    "tags": ["biomech", "finger"]},
    {"env_id": "myoFingerReachRandom-v0",   "tags": ["biomech", "finger"]},
    {"env_id": "myoHandPoseFixed-v0",       "tags": ["biomech", "hand"]},
    {"env_id": "myoHandPoseRandom-v0",      "tags": ["biomech", "hand"]},
    {"env_id": "myoHandReachFixed-v0",      "tags": ["biomech", "hand"]},
    {"env_id": "myoHandReachRandom-v0",     "tags": ["biomech", "hand"]},
    {"env_id": "myoHandKeyTurnFixed-v0",    "tags": ["biomech", "hand", "object"]},
    {"env_id": "myoHandKeyTurnRandom-v0",   "tags": ["biomech", "hand", "object"]},
    {"env_id": "myoHandObjHoldFixed-v0",    "tags": ["biomech", "hand", "object"]},
    {"env_id": "myoHandObjHoldRandom-v0",   "tags": ["biomech", "hand", "object"]},
    {"env_id": "myoLegStandRandom-v0",      "tags": ["biomech", "leg"]},
    {"env_id": "myoLegWalk-v0",             "tags": ["biomech", "leg"]},
    {"env_id": "myoLegRun-v0",              "tags": ["biomech", "leg"]},
    {"env_id": "myoChallengeChaseTagP1-v0", "tags": ["biomech", "challenge"]},
]


class MyoSuiteAdapter(OpenEnvAdapter):
    name = "myosuite"
    package = "myosuite"
    source_repo_url = "https://github.com/MyoHub/myosuite"
    source_doc_url = "https://myosuite.readthedocs.io/"
    license_name = "Apache-2.0"
    viewer_supported = True

    def discover_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        out = list(_DEFAULT_ENVS)
        gym = _safe_import("gymnasium") or _safe_import("gym")
        if gym is not None:
            try:
                registry = getattr(getattr(gym, "envs", None), "registry", {})
                keys = registry.keys() if hasattr(registry, "keys") else []
                for env_id in sorted(str(k) for k in keys):
                    if env_id.startswith("myo") and not any(e["env_id"] == env_id for e in out):
                        out.append({"env_id": env_id, "tags": ["biomech", "registry"]})
            except Exception:
                pass
        return out[:max_envs]

    def make_env(self, env_id: str, **kwargs):
        ms = _safe_import("myosuite")
        if ms is None:
            raise ImportError("myosuite not installed")
        gym = _safe_import("gymnasium") or _safe_import("gym")
        if gym is None:
            raise ImportError("gymnasium/gym not installed")
        return gym.make(env_id, **kwargs)

    def try_view(self, env_id: str, **kwargs) -> EnvViewResult:
        if _safe_import("myosuite") is None:
            return EnvViewResult(ok=False, viewer_status=VIEWER_UNSUPPORTED,
                                 error="myosuite not installed")
        gym = _safe_import("gymnasium") or _safe_import("gym")
        if gym is None:
            return EnvViewResult(ok=False, viewer_status=VIEWER_UNSUPPORTED,
                                 error="gymnasium/gym not installed")
        env = None
        try:
            view_kwargs = dict(kwargs)
            try:
                view_kwargs["render_mode"] = "human"
                env = gym.make(env_id, **view_kwargs)
            except TypeError:
                env = gym.make(env_id, **kwargs)
            env.reset()
            render = getattr(env, "render", None)
            print(f"[viewer] myosuite human render for {env_id}", flush=True)
            print("[viewer] close the viewer window or press Ctrl+C in this console to exit.", flush=True)
            while True:
                action = self.sample_action(env)
                out = env.step(action)
                if callable(render):
                    render()
                if self._step_done(out):
                    env.reset()
                time.sleep(1.0 / 30.0)
        except KeyboardInterrupt:
            return EnvViewResult(ok=True, viewer_status=VIEWER_SUPPORTED)
        except Exception as exc:
            return EnvViewResult(ok=False, viewer_status=VIEWER_SUPPORTED,
                                 error=f"myosuite viewer failed: {exc}")
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    @staticmethod
    def _step_done(out) -> bool:
        if not isinstance(out, tuple):
            return False
        if len(out) >= 5:
            return bool(out[2]) or bool(out[3])
        if len(out) >= 3:
            return bool(out[2])
        return False
