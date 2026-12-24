"""MuJoCo Playground (MJX-backed) adapter."""
from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, List

from .base import (
    AdapterStatus,
    EnvSmokeResult,
    OpenEnvAdapter,
    RUNNABLE_METADATA_ONLY,
    STATUS_MISSING,
    STATUS_OK,
)


_DEFAULT_ENVS: List[Dict[str, Any]] = [
    {"env_id": "playground:CartpoleBalance", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:CartpoleSwingup", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:HumanoidWalk", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:WalkerWalk", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:CheetahRun", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:HopperHop", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:FingerSpin", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:ReacherEasy", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:CartpoleBalanceSparse", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:HumanoidRun", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:WalkerRun", "tags": ["mjx", "dm_control"]},
    {"env_id": "playground:Go1JoystickFlatTerrain", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:BarkourJoystick", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:G1JoystickFlatTerrain", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:G1JoystickRoughTerrain", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:Go1Getup", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:BerkeleyHumanoidJoystickFlatTerrain", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:T1JoystickFlatTerrain", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:ApolloJoystickFlatTerrain", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:H1JoystickGaitTracking", "tags": ["mjx", "locomotion"]},
    {"env_id": "playground:LeapCubeReorient", "tags": ["mjx", "manipulation"]},
    {"env_id": "playground:PandaPickCube", "tags": ["mjx", "manipulation"]},
    {"env_id": "playground:PandaPickCubeCartesian", "tags": ["mjx", "manipulation"]},
    {"env_id": "playground:LeapCubeRotateZAxis", "tags": ["mjx", "manipulation"]},
]

_DM_CONTROL_ENVS = {
    "playground:CartpoleBalance",
    "playground:CartpoleSwingup",
    "playground:HumanoidWalk",
    "playground:WalkerWalk",
    "playground:CheetahRun",
    "playground:HopperHop",
    "playground:FingerSpin",
    "playground:ReacherEasy",
    "playground:CartpoleBalanceSparse",
    "playground:HumanoidRun",
    "playground:WalkerRun",
}


def _default_config_overrides() -> Dict[str, Any]:
    try:
        import jax
    except Exception:
        return {}
    try:
        if jax.devices("cuda"):
            return {}
    except Exception:
        pass
    return {"impl": "jax"}


def _requires_menagerie(env_id: str) -> bool:
    return env_id not in _DM_CONTROL_ENVS


def _apply_compat_patches() -> None:
    try:
        import jax.numpy as jp
    except Exception:
        return

    try:
        math_mod = importlib.import_module("mujoco.mjx._src.math")
        reorient_mod = importlib.import_module(
            "mujoco_playground._src.manipulation.leap_hand.reorient"
        )
        push_cube_mod = importlib.import_module(
            "mujoco_playground._src.manipulation.franka_emika_panda_robotiq.push_cube"
        )
    except Exception:
        return

    def _quat_angle(quat_diff):
        quat_diff = math_mod.normalize(quat_diff)
        return 2.0 * jp.asin(jp.minimum(math_mod.norm(quat_diff[1:]), 1.0))

    cube_reorient_cls = getattr(reorient_mod, "CubeReorient", None)
    if cube_reorient_cls is not None and not getattr(
        cube_reorient_cls._cube_orientation_error, "__mufuzz_patched__", False
    ):
        def _cube_orientation_error(self, data):
            cube_ori = self.get_cube_orientation(data)
            cube_goal_ori = self.get_cube_goal_orientation(data)
            quat_diff = math_mod.quat_mul(cube_ori, math_mod.quat_inv(cube_goal_ori))
            return _quat_angle(quat_diff)

        _cube_orientation_error.__mufuzz_patched__ = True
        cube_reorient_cls._cube_orientation_error = _cube_orientation_error

    push_cube_cls = getattr(push_cube_mod, "PandaRobotiqPushCube", None)
    if push_cube_cls is not None and not getattr(
        push_cube_cls._orientation_error, "__mufuzz_patched__", False
    ):
        def _orientation_error(self, object_quat, target_quat):
            quat_diff = math_mod.quat_mul(object_quat, math_mod.quat_inv(target_quat))
            return _quat_angle(quat_diff)

        _orientation_error.__mufuzz_patched__ = True
        push_cube_cls._orientation_error = _orientation_error


class MujocoPlaygroundAdapter(OpenEnvAdapter):
    name = "mujoco_playground"
    package = "playground"
    source_repo_url = "https://github.com/google-deepmind/mujoco_playground"
    source_doc_url = "https://playground.mujoco.org/"
    license_name = "Apache-2.0"
    viewer_supported = False

    def discover_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        out = []
        for entry in _DEFAULT_ENVS:
            copied = dict(entry)
            copied["package"] = self.package
            copied["required_modules"] = ["mujoco_playground"]
            out.append(copied)
        return out[:max_envs]

    def dependency_status(self, entry: Dict[str, Any] | None = None) -> AdapterStatus:
        try:
            importlib.import_module("mujoco_playground")
        except Exception as exc:
            return AdapterStatus(
                dependency=STATUS_MISSING,
                runnable=RUNNABLE_METADATA_ONLY,
                notes=(
                    "mujoco_playground import failed after attempted "
                    "`python -m pip install mujoco-playground`: "
                    f"{type(exc).__name__}: {exc}; "
                    f"python={sys.version.split()[0]}"
                ),
            )
        return AdapterStatus(dependency=STATUS_OK)

    def make_env(self, env_id: str, **kwargs):
        try:
            mp = importlib.import_module("mujoco_playground")
        except Exception as exc:
            raise ImportError(
                f"mujoco_playground import failed: {type(exc).__name__}: {exc}"
            ) from exc
        _apply_compat_patches()
        registry = getattr(mp, "registry", None)
        if registry is None:
            raise NotImplementedError("mujoco_playground registry not found in this version")
        name = env_id.split(":", 1)[1] if ":" in env_id else env_id
        load = getattr(registry, "load", None)
        if not callable(load):
            raise NotImplementedError("mujoco_playground.registry.load not available")
        load_kwargs = dict(kwargs)
        config_overrides = dict(load_kwargs.pop("config_overrides", {}) or {})
        if "impl" not in config_overrides:
            config_overrides.update(_default_config_overrides())
        if config_overrides:
            load_kwargs["config_overrides"] = config_overrides
        if _requires_menagerie(env_id):
            mjx_env = importlib.import_module("mujoco_playground._src.mjx_env")
            menagerie_path = getattr(mjx_env, "MENAGERIE_PATH", None)
            if menagerie_path is not None and not menagerie_path.exists():
                raise ImportError(
                    "mujoco_menagerie assets are missing for this environment; "
                    "GitHub access is required to fetch them"
                )
        return load(name, **load_kwargs)

    def smoke_rollout(self, env_id: str, *, n_steps: int = 5, **kwargs) -> EnvSmokeResult:
        try:
            env = self.make_env(env_id, **kwargs)
        except Exception as exc:
            return EnvSmokeResult(ok=False, error=f"make_failed: {type(exc).__name__}: {exc}")
        try:
            import jax
            import jax.numpy as jp
        except Exception as exc:
            return EnvSmokeResult(ok=False, error=f"jax_import_failed: {type(exc).__name__}: {exc}")

        action_size = int(getattr(env, "action_size", 0) or 0)
        action_summary = {"type": "mjx_zero", "shape": f"({action_size},)"}
        observation_summary: Dict[str, Any] = {}
        try:
            state = env.reset(jax.random.PRNGKey(0))
            observation_summary = self._obs_summary(getattr(state, "obs", None))
        except Exception as exc:
            return EnvSmokeResult(
                ok=False,
                error=f"reset_failed: {type(exc).__name__}: {exc}",
                action_space_summary=action_summary,
                observation_space_summary=observation_summary,
                model_access_method="env.mj_model/env.mjx_model",
                model_data_available=True,
            )

        steps = 0
        reward_total = 0.0
        done_seen = False
        action = jp.zeros((action_size,), dtype=jp.float32)
        try:
            for _ in range(n_steps):
                state = env.step(state, action)
                steps += 1
                try:
                    reward_total += float(state.reward)
                except Exception:
                    pass
                try:
                    done_seen = done_seen or bool(state.done)
                except Exception:
                    pass
        except Exception as exc:
            return EnvSmokeResult(
                ok=False,
                reset_ok=True,
                n_steps=steps,
                error=f"step_failed: {type(exc).__name__}: {exc}",
                action_space_summary=action_summary,
                observation_space_summary=observation_summary,
                model_access_method="env.mj_model/env.mjx_model",
                model_data_available=True,
            )

        return EnvSmokeResult(
            ok=True,
            reset_ok=True,
            step_ok=True,
            n_steps=steps,
            action_space_summary=action_summary,
            observation_space_summary=observation_summary,
            reward_summary={"total": reward_total},
            done_summary={"seen_done": done_seen},
            model_access_method="env.mj_model/env.mjx_model",
            model_data_available=True,
        )
