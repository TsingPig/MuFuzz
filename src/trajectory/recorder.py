"""Trace recorder + summary statistics for trajectory replays."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class TraceSummary:
    seed_id: str = ""
    layer: str = ""
    model_path: Optional[str] = None
    protocol_id: Optional[str] = None
    protocol_hash: Optional[str] = None
    horizon: Optional[int] = None
    backend: Optional[str] = None
    n_steps: int = 0
    time_min: Optional[float] = None
    time_max: Optional[float] = None
    time_final: Optional[float] = None
    qpos_dim: int = 0
    qvel_dim: int = 0
    qacc_dim: int = 0
    action_dim: int = 0
    sensor_dim: int = 0
    qpos_norm_min: float = 0.0
    qpos_norm_max: float = 0.0
    qpos_norm_initial: Optional[float] = None
    qpos_norm_final: float = 0.0
    qvel_norm_min: float = 0.0
    qvel_norm_max: float = 0.0
    qvel_norm_initial: Optional[float] = None
    qvel_norm_final: float = 0.0
    qacc_norm_min: float = 0.0
    qacc_norm_max: float = 0.0
    qacc_norm_initial: Optional[float] = None
    qacc_norm_final: float = 0.0
    action_norm_min: float = 0.0
    action_norm_max: float = 0.0
    action_norm_initial: Optional[float] = None
    action_norm_final: float = 0.0
    ctrl_norm_max: float = 0.0
    ctrl_norm_final: float = 0.0
    contact_count_min: int = 0
    contact_count_max: int = 0
    contact_count_final: int = 0
    body_z_min: Optional[float] = None
    body_z_max: Optional[float] = None
    body_z_final: Optional[float] = None
    sensor_norm_max: Optional[float] = None
    sensor_norm_final: Optional[float] = None
    reward_min: Optional[float] = None
    reward_max: Optional[float] = None
    reward_final: Optional[float] = None
    reward_total: Optional[float] = None
    finite: bool = True
    nan_detected: bool = False
    inf_detected: bool = False
    warnings: List[str] = field(default_factory=list)
    warning_count: int = 0
    exception_type: Optional[str] = None
    exception_message: Optional[str] = None
    runtime_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["warning_count"] = len(data.get("warnings") or [])
        return _json_safe(data)


def _json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _norm(v) -> float:
    try:
        s = 0.0
        for x in v:
            xx = float(x)
            s += xx * xx
        return math.sqrt(s)
    except Exception:
        return 0.0


def _dim(v) -> int:
    if v is None:
        return 0
    try:
        return len(v)
    except Exception:
        return 0


def _nonfinite_flags(*arrs) -> tuple[bool, bool]:
    nan = False
    inf = False
    for arr in arrs:
        if arr is None:
            continue
        try:
            for x in arr:
                xx = float(x)
                nan = nan or math.isnan(xx)
                inf = inf or math.isinf(xx)
        except Exception:
            continue
    return nan, inf


def _finite_scalar(x) -> bool:
    if x is None:
        return True
    try:
        return math.isfinite(float(x))
    except Exception:
        return True


class TraceRecorder:
    """Streams per-step samples and produces a TraceSummary at the end."""

    def __init__(self):
        self._n = 0
        self._first = True
        self._summary = TraceSummary()

    def step(self, *,
             time: Optional[float] = None,
             qpos=None, qvel=None, qacc=None,
             action=None,
             ncon: Optional[int] = None,
             body_z: Optional[float] = None,
             sensor=None,
             reward: Optional[float] = None) -> None:
        self._n += 1
        s = self._summary
        s.n_steps = self._n

        if time is not None:
            tv = float(time)
            if s.time_min is None or tv < s.time_min:
                s.time_min = tv
            if s.time_max is None or tv > s.time_max:
                s.time_max = tv
            s.time_final = tv

        s.qpos_dim = max(s.qpos_dim, _dim(qpos))
        s.qvel_dim = max(s.qvel_dim, _dim(qvel))
        s.qacc_dim = max(s.qacc_dim, _dim(qacc))
        s.action_dim = max(s.action_dim, _dim(action))
        s.sensor_dim = max(s.sensor_dim, _dim(sensor))

        qn = _norm(qpos) if qpos is not None else 0.0
        vn = _norm(qvel) if qvel is not None else 0.0
        an = _norm(qacc) if qacc is not None else 0.0
        actn = _norm(action) if action is not None else 0.0
        if self._first:
            s.qpos_norm_min = qn; s.qpos_norm_max = qn
            s.qvel_norm_min = vn; s.qvel_norm_max = vn
            s.qacc_norm_min = an; s.qacc_norm_max = an
            s.action_norm_min = actn; s.action_norm_max = actn
            s.qpos_norm_initial = qn
            s.qvel_norm_initial = vn
            s.qacc_norm_initial = an
            s.action_norm_initial = actn
        else:
            s.qpos_norm_min = min(s.qpos_norm_min, qn); s.qpos_norm_max = max(s.qpos_norm_max, qn)
            s.qvel_norm_min = min(s.qvel_norm_min, vn); s.qvel_norm_max = max(s.qvel_norm_max, vn)
            s.qacc_norm_min = min(s.qacc_norm_min, an); s.qacc_norm_max = max(s.qacc_norm_max, an)
            s.action_norm_min = min(s.action_norm_min, actn); s.action_norm_max = max(s.action_norm_max, actn)
        s.qpos_norm_final = qn; s.qvel_norm_final = vn; s.qacc_norm_final = an
        s.action_norm_final = actn
        s.ctrl_norm_max = s.action_norm_max
        s.ctrl_norm_final = actn

        if ncon is not None:
            if self._first:
                s.contact_count_min = ncon; s.contact_count_max = ncon
            else:
                s.contact_count_min = min(s.contact_count_min, ncon)
                s.contact_count_max = max(s.contact_count_max, ncon)
            s.contact_count_final = ncon

        if body_z is not None:
            if s.body_z_min is None or body_z < s.body_z_min:
                s.body_z_min = body_z
            if s.body_z_max is None or body_z > s.body_z_max:
                s.body_z_max = body_z
            s.body_z_final = body_z

        if sensor is not None:
            sn = _norm(sensor)
            s.sensor_norm_max = sn if s.sensor_norm_max is None else max(s.sensor_norm_max, sn)
            s.sensor_norm_final = sn

        if reward is not None:
            try:
                rv = float(reward)
                if s.reward_min is None or rv < s.reward_min:
                    s.reward_min = rv
                if s.reward_max is None or rv > s.reward_max:
                    s.reward_max = rv
                s.reward_final = rv
                s.reward_total = rv if s.reward_total is None else (s.reward_total + rv)
            except Exception:
                pass

        nan, inf = _nonfinite_flags(qpos, qvel, qacc, action, sensor)
        s.nan_detected = s.nan_detected or nan
        s.inf_detected = s.inf_detected or inf
        if nan or inf or not _finite_scalar(reward):
            s.finite = False

        self._first = False

    def warn(self, msg: str) -> None:
        self._summary.warnings.append(msg)
        self._summary.warning_count = len(self._summary.warnings)

    def exception(self, exc: BaseException) -> None:
        self._summary.exception_type = type(exc).__name__
        self._summary.exception_message = str(exc)

    def mark_nonfinite(self) -> None:
        self._summary.finite = False

    def finalize(self) -> TraceSummary:
        self._summary.warning_count = len(self._summary.warnings)
        return self._summary
