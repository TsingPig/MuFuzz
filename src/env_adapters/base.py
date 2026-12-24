"""Adapter base interface for open-source MuJoCo environments."""
from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# AdapterStatus values.
STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_PARTIAL = "partial"
STATUS_BROKEN = "broken"
STATUS_UNKNOWN = "unknown"
RUNNABLE_RUNNABLE = "runnable"
RUNNABLE_RESET_ONLY = "reset_only"
RUNNABLE_CONSTRUCT_FAIL = "construct_fail"
RUNNABLE_METADATA_ONLY = "metadata_only"
VIEWER_SUPPORTED = "supported"
VIEWER_UNSUPPORTED = "unsupported"
VIEWER_UNKNOWN = "unknown"
SMOKE_PASSED = "passed"
SMOKE_FAILED = "failed"
SMOKE_SKIPPED = "skipped"


@dataclass
class AdapterStatus:
    dependency: str = STATUS_UNKNOWN  # ok|missing|partial|unknown
    runnable: str = STATUS_UNKNOWN    # runnable|partial|metadata_only|broken|unknown
    notes: Optional[str] = None


@dataclass
class EnvSmokeResult:
    """Result of resetting + stepping an env a few times."""
    ok: bool
    reset_ok: bool = False
    step_ok: bool = False
    n_steps: int = 0
    obs_summary: Dict[str, Any] = field(default_factory=dict)
    action_space_summary: Dict[str, Any] = field(default_factory=dict)
    observation_space_summary: Dict[str, Any] = field(default_factory=dict)
    reward_summary: Dict[str, Any] = field(default_factory=dict)
    done_summary: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    model_access_method: Optional[str] = None
    model_data_available: bool = False


@dataclass
class EnvViewResult:
    ok: bool
    error: Optional[str] = None
    viewer_status: str = VIEWER_UNKNOWN


def _safe_import(modname: str):
    try:
        return importlib.import_module(modname)
    except Exception:
        return None


class OpenEnvAdapter:
    """Base class. Subclasses override the methods below.

    Adapters should never raise to the caller. Failures are reflected via
    `AdapterStatus.dependency = "missing"` or by returning an
    ``EnvSmokeResult(ok=False, error=...)``.
    """
    name: str = "base"
    package: str = ""
    source_repo_url: str = ""
    source_doc_url: str = ""
    license_name: str = ""
    viewer_supported: bool = False

    # ---- discovery ----
    def is_available(self) -> AdapterStatus:
        mod = _safe_import(self.package) if self.package else None
        if mod is None:
            return AdapterStatus(dependency=STATUS_MISSING, runnable="metadata_only",
                                 notes=f"package '{self.package}' not importable")
        return AdapterStatus(dependency=STATUS_OK, runnable=STATUS_UNKNOWN)

    def package_version(self, package: Optional[str] = None) -> Optional[str]:
        pkg = package or self.package
        if not pkg:
            return None
        try:
            return importlib.metadata.version(pkg)
        except Exception:
            return None

    def dependency_status(self, entry: Optional[Dict[str, Any]] = None) -> AdapterStatus:
        entry = entry or {}
        package = entry.get("package") or self.package
        modules = entry.get("required_modules") or ([package] if package else [])
        missing = [m for m in modules if not _safe_import(m)]
        if missing:
            return AdapterStatus(dependency=STATUS_MISSING,
                                 runnable=RUNNABLE_METADATA_ONLY,
                                 notes="missing modules: " + ", ".join(missing))
        return AdapterStatus(dependency=STATUS_OK, runnable=STATUS_UNKNOWN)

    def viewer_status(self, entry: Optional[Dict[str, Any]] = None,
                      dependency_status: str = STATUS_UNKNOWN) -> str:
        if dependency_status == STATUS_MISSING:
            return VIEWER_UNSUPPORTED
        return VIEWER_SUPPORTED if self.viewer_supported else VIEWER_UNSUPPORTED

    def discover_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        """Return a list of env entry dicts. Each dict must contain
        ``env_id`` and may contain ``constructor_kwargs``.

        Default: empty list (override in subclasses).
        """
        return []

    def list_envs(self, max_envs: int = 50) -> List[Dict[str, Any]]:
        return self.discover_envs(max_envs=max_envs)

    # ---- runtime ----
    def make_env(self, env_id: str, **kwargs):  # pragma: no cover - subclass override
        raise NotImplementedError

    def make(self, env_id: str, **kwargs):
        return self.make_env(env_id, **kwargs)

    def reset(self, env):
        out = env.reset()
        if isinstance(out, tuple) and len(out) >= 1:
            return out[0]
        return out

    def sample_action(self, env) -> Any:
        return self._sample_action(env)

    def step(self, env, action):
        return env.step(action)

    def smoke_rollout(self, env_id: str, *, n_steps: int = 5, **kwargs) -> EnvSmokeResult:
        """Reset + step a few times. Never raises."""
        try:
            env = self.make_env(env_id, **kwargs)
        except Exception as exc:
            return EnvSmokeResult(ok=False, error=f"make_failed: {exc}")
        try:
            action_space_summary = self._space_summary(getattr(env, "action_space", None))
            observation_space_summary = self._space_summary(getattr(env, "observation_space", None))
            try:
                obs = self.reset(env)
                if not observation_space_summary:
                    observation_space_summary = self._obs_summary(obs)
            except Exception as exc:
                return EnvSmokeResult(ok=False, error=f"reset_failed: {exc}",
                                      action_space_summary=action_space_summary,
                                      observation_space_summary=observation_space_summary)
            reset_ok = True
            steps = 0
            reward_total = 0.0
            done_seen = False
            try:
                action_sample = self.sample_action(env)
            except Exception:
                action_sample = None
            try:
                for i in range(n_steps):
                    if action_sample is None:
                        try:
                            action_sample = self.sample_action(env)
                        except Exception:
                            action_sample = None
                    if action_sample is None:
                        return EnvSmokeResult(ok=False, reset_ok=True,
                                              error="no_action_sampler",
                                              action_space_summary=action_space_summary,
                                              observation_space_summary=observation_space_summary)
                    out = self.step(env, action_sample)
                    steps += 1
                    # Try to parse common (obs, reward, done, info) or
                    # (obs, reward, terminated, truncated, info) shapes.
                    if isinstance(out, tuple):
                        if len(out) >= 2:
                            try:
                                reward_total += float(out[1])
                            except Exception:
                                pass
                        if len(out) >= 3:
                            done_seen = done_seen or bool(out[2])
                        if len(out) >= 4:
                            try:
                                done_seen = done_seen or bool(out[3])
                            except Exception:
                                pass
                step_ok = True
            except Exception as exc:
                return EnvSmokeResult(ok=False, reset_ok=reset_ok, n_steps=steps,
                                      error=f"step_failed: {exc}",
                                      action_space_summary=action_space_summary,
                                      observation_space_summary=observation_space_summary,
                                      model_access_method=self._detect_model_access(env))
            model_access, model_data_available = self.try_get_model_data(env)
            return EnvSmokeResult(
                ok=True, reset_ok=reset_ok, step_ok=step_ok, n_steps=steps,
                action_space_summary=action_space_summary,
                observation_space_summary=observation_space_summary,
                reward_summary={"total": reward_total},
                done_summary={"seen_done": done_seen},
                model_access_method=model_access,
                model_data_available=model_data_available,
            )
        finally:
            try:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass

    def smoke(self, env_id: str, *, n_steps: int = 5, **kwargs) -> EnvSmokeResult:
        return self.smoke_rollout(env_id, n_steps=n_steps, **kwargs)

    def try_get_model_data(self, env) -> Tuple[Optional[str], bool]:
        method = self._detect_model_access(env)
        return method, bool(method)

    def try_view(self, env_id: str, **kwargs) -> EnvViewResult:
        return EnvViewResult(ok=False, viewer_status=VIEWER_UNSUPPORTED,
                             error=f"{self.name} viewer is not implemented")

    # ---- helpers ----
    def _sample_action(self, env) -> Any:
        # Try gymnasium-style action_space.sample().
        sp = getattr(env, "action_space", None)
        if sp is not None and hasattr(sp, "sample"):
            return sp.sample()
        # Try dm_control: env.action_spec().shape -> zeros.
        spec_fn = getattr(env, "action_spec", None)
        if callable(spec_fn):
            spec = spec_fn()
            shape = getattr(spec, "shape", None)
            if shape is not None:
                try:
                    import numpy as np
                    return np.zeros(shape, dtype=float)
                except Exception:
                    return None
        return None

    def _space_summary(self, space) -> Dict[str, Any]:
        if space is None:
            return {}
        out: Dict[str, Any] = {"type": type(space).__name__}
        for attr in ("shape", "dtype", "n"):
            try:
                val = getattr(space, attr)
                if val is not None:
                    out[attr] = str(val)
            except Exception:
                pass
        for attr in ("low", "high"):
            try:
                val = getattr(space, attr)
                if val is not None:
                    out[attr] = str(val)
            except Exception:
                pass
        return out

    def _obs_summary(self, obs) -> Dict[str, Any]:
        try:
            import numpy as np
            if isinstance(obs, dict):
                return {k: self._obs_summary(v) for k, v in list(obs.items())[:8]}
            arr = np.asarray(obs)
            return {"shape": str(arr.shape), "dtype": str(arr.dtype)}
        except Exception:
            return {"type": type(obs).__name__}

    def _detect_model_access(self, env) -> Optional[str]:
        # Common access paths.
        candidates = [
            "unwrapped.model",
            "unwrapped.sim.model",
            "sim.model",
            "physics.model",
            "model",
        ]
        for c in candidates:
            try:
                obj = env
                for part in c.split("."):
                    obj = getattr(obj, part)
                if obj is not None:
                    return c
            except Exception:
                continue
        return None


# -----------------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------------
_REGISTRY: Dict[str, OpenEnvAdapter] = {}


def register_adapter(adapter: OpenEnvAdapter) -> None:
    _REGISTRY[adapter.name] = adapter


def get_adapter(name: str) -> OpenEnvAdapter:
    return _REGISTRY[name]


def list_adapters() -> List[str]:
    return list(_REGISTRY.keys())
