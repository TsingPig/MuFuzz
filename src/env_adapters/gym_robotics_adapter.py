"""Gymnasium-Robotics adapter."""
from __future__ import annotations

import time
from typing import Any, Dict, List

from .base import (
    OpenEnvAdapter, _safe_import, AdapterStatus, EnvViewResult,
    STATUS_MISSING, STATUS_OK, RUNNABLE_METADATA_ONLY,
    VIEWER_SUPPORTED, VIEWER_UNSUPPORTED,
)


_DEFAULT_ENVS: List[Dict[str, Any]] = [
    {"env_id": "FetchReach-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "manipulation"]},
    {"env_id": "FetchPush-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "manipulation"]},
    {"env_id": "FetchSlide-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "manipulation"]},
    {"env_id": "FetchPickAndPlace-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "manipulation"]},
    {"env_id": "FetchReachDense-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "dense_reward"]},
    {"env_id": "FetchPushDense-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "dense_reward"]},
    {"env_id": "FetchSlideDense-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "dense_reward"]},
    {"env_id": "FetchPickAndPlaceDense-v3", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["fetch", "dense_reward"]},
    {"env_id": "HandReach-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "HandManipulateBlock-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "HandManipulateEgg-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "HandManipulatePen-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "HandReachDense-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dense_reward"]},
    {"env_id": "HandManipulateBlockRotateXYZ-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "rotation"]},
    {"env_id": "HandManipulateBlockRotateZ-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "rotation"]},
    {"env_id": "HandManipulateBlockFull-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "HandManipulateEggRotate-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "rotation"]},
    {"env_id": "HandManipulateEggFull-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "HandManipulatePenRotate-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "rotation"]},
    {"env_id": "HandManipulatePenFull-v2", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["hand", "dexterous"]},
    {"env_id": "AdroitHandDoor-v1", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["adroit", "hand"]},
    {"env_id": "AdroitHandHammer-v1", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["adroit", "hand"]},
    {"env_id": "AdroitHandPen-v1", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["adroit", "hand"]},
    {"env_id": "AdroitHandRelocate-v1", "package": "gymnasium_robotics", "required_modules": ["gymnasium", "gymnasium_robotics"], "tags": ["adroit", "hand"]},
    # Plain Gymnasium-MuJoCo classics that ship with mujoco bindings.
    {"env_id": "InvertedPendulum-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "InvertedDoublePendulum-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Reacher-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Pusher-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "HalfCheetah-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Hopper-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Walker2d-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Ant-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Humanoid-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "HumanoidStandup-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
    {"env_id": "Swimmer-v5", "package": "gymnasium", "required_modules": ["gymnasium"], "tags": ["gymnasium", "classic_mujoco"]},
]


class GymRoboticsAdapter(OpenEnvAdapter):
    name = "gym_robotics"
    package = "gymnasium_robotics"
    source_repo_url = "https://github.com/Farama-Foundation/Gymnasium-Robotics"
    source_doc_url = "https://robotics.farama.org/"
    license_name = "MIT"
    viewer_supported = True

    def dependency_status(self, entry=None) -> AdapterStatus:
        return super().dependency_status(entry)

    def discover_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        out = list(_DEFAULT_ENVS)
        gym = _safe_import("gymnasium")
        gymrob = _safe_import("gymnasium_robotics")
        if gym is not None and gymrob is not None:
            try:
                gymrob.register_robotics_envs()
            except Exception:
                pass
            try:
                ids = sorted(str(k) for k in gym.envs.registry.keys())
                for env_id in ids:
                    if (env_id.startswith(("Fetch", "Hand", "Adroit"))
                            and not any(e["env_id"] == env_id for e in out)):
                        out.append({
                            "env_id": env_id,
                            "package": "gymnasium_robotics",
                            "required_modules": ["gymnasium", "gymnasium_robotics"],
                            "tags": ["registry", "gymnasium_robotics"],
                        })
            except Exception:
                pass
        for entry in out:
            if entry.get("package") == "gymnasium":
                entry.setdefault("source_repo_url", "https://github.com/Farama-Foundation/Gymnasium")
                entry.setdefault("source_doc_url", "https://gymnasium.farama.org/environments/mujoco/")
        return out[:max_envs]

    def make_env(self, env_id: str, **kwargs):
        gym = _safe_import("gymnasium")
        if gym is None:
            raise ImportError("gymnasium not installed")
        # Try to register Gymnasium-Robotics envs if available.
        gymrob = _safe_import("gymnasium_robotics")
        if gymrob is not None:
            try:
                gymrob.register_robotics_envs()
            except Exception:
                pass
        return gym.make(env_id, **kwargs)

    def try_view(self, env_id: str, **kwargs) -> EnvViewResult:
        gym = _safe_import("gymnasium")
        if gym is None:
            return EnvViewResult(ok=False, viewer_status=VIEWER_UNSUPPORTED,
                                 error="gymnasium not installed")
        env = None
        try:
            gymrob = _safe_import("gymnasium_robotics")
            if gymrob is not None:
                gymrob.register_robotics_envs()
            view_kwargs = dict(kwargs)
            view_kwargs["render_mode"] = "human"
            env = gym.make(env_id, **view_kwargs)
            env.reset()
            print(f"[viewer] gymnasium human render for {env_id}", flush=True)
            print("[viewer] close the viewer window or press Ctrl+C in this console to exit.", flush=True)
            while True:
                action = self.sample_action(env)
                out = env.step(action)
                if callable(getattr(env, "render", None)):
                    env.render()
                if self._step_done(out):
                    env.reset()
                time.sleep(1.0 / 30.0)
        except KeyboardInterrupt:
            return EnvViewResult(ok=True, viewer_status=VIEWER_SUPPORTED)
        except Exception as exc:
            return EnvViewResult(ok=False, viewer_status=VIEWER_SUPPORTED,
                                 error=f"gymnasium human render failed: {exc}")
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
