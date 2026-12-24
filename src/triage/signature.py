"""Issue signature: stable hash for dedup. Hardened copy of v1 triage.

Only the hashing utilities are kept here; the v1 ExecutionResult / Triage
classes are intentionally left out because v2.0-α has no runner yet.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple


_NORM_PATTERNS = [
    (re.compile(r"0x[0-9a-fA-F]+"), "0xADDR"),
    (re.compile(r"\b\d+\.\d+(?:[eE][+\-]?\d+)?\b"), "NUM"),
    (re.compile(r"\b\d+\b"), "N"),
    (re.compile(r"line\s+N"), "line"),
    (re.compile(r"[A-Za-z]:\\[^\s'\"]+"), "PATH"),
    (re.compile(r"/[^\s'\"]+"), "PATH"),
    (re.compile(r"\s+"), " "),
]


def normalize_msg(msg: Optional[str], max_len: int = 80) -> str:
    if not msg:
        return ""
    s = msg.strip()
    for pat, repl in _NORM_PATTERNS:
        s = pat.sub(repl, s)
    return s[:max_len].strip()


@dataclass(frozen=True)
class IssueSignature:
    sig_hash: str
    failure_kind: str
    exception_type: Optional[str]
    warning_types: Tuple[str, ...]
    returncode: int
    exception_msg_norm: str = ""


def signature(failure_kind: str,
              exception_type: Optional[str],
              warning_types: Tuple[str, ...],
              returncode: int,
              exception_msg: Optional[str] = None) -> IssueSignature:
    msg_norm = normalize_msg(exception_msg)
    payload = repr((failure_kind, exception_type, msg_norm,
                    tuple(sorted(warning_types)), returncode))
    h = hashlib.blake2s(payload.encode("utf-8"), digest_size=8).hexdigest()
    return IssueSignature(
        sig_hash=h,
        failure_kind=failure_kind,
        exception_type=exception_type,
        warning_types=tuple(sorted(warning_types)),
        returncode=returncode,
        exception_msg_norm=msg_norm,
    )


def _exception_type_from_error(error: Optional[str]) -> Optional[str]:
    if not error:
        return None
    for part in str(error).split(":"):
        p = part.strip()
        if p.endswith("Error") or p.endswith("Exception"):
            return p
    return str(error).split(":", 1)[0].strip()[:40] or None


def signature_from_run_result(result: Any) -> IssueSignature:
    """Build the canonical dedup signature for a v2 RunResult."""
    layer = getattr(result, "layer", "") or "unknown"
    reports = list(getattr(result, "oracle_reports", []) or [])
    failed = [r for r in reports if getattr(r, "failed", False)]
    trace = getattr(result, "trace", None)
    warnings = list(getattr(trace, "warnings", []) or [])
    warnings.extend(f"oracle:{getattr(r, 'name', 'unknown')}" for r in failed)
    ok = bool(getattr(result, "ok", False))
    error = getattr(result, "error", None)
    if not ok:
        return signature(
            failure_kind=f"{layer}:replay_failed",
            exception_type=_exception_type_from_error(error),
            warning_types=tuple(warnings),
            returncode=1,
            exception_msg=error,
        )
    if failed:
        msg = ";".join(
            f"{getattr(r, 'name', 'unknown')}:{sorted((getattr(r, 'notes', {}) or {}).keys())}"
            for r in failed
        )
        return signature(
            failure_kind=f"{layer}:oracle_failed",
            exception_type=None,
            warning_types=tuple(warnings),
            returncode=0,
            exception_msg=msg,
        )
    return signature(
        failure_kind=f"{layer}:ok",
        exception_type=None,
        warning_types=tuple(warnings),
        returncode=0,
        exception_msg="",
    )
