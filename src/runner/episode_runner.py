"""Multi-step variation-chain runner for the fuzzing-decision MDP.

A single *episode* is a chain of up to ``episode_steps`` mutation operators
applied successively to the **same** model.  Each step:

    select mutator -> apply on accumulated model -> compile -> rollout ->
    oracle -> per-step reward + done flag

Only structural (compiled, non-runtime) mutations are committed to the
accumulated model for the next step; runtime-only mutations affect a single
rollout and do not change the model structurally.

The chain terminates early (``done=True`` before reaching ``episode_steps``)
when any of the pruning conditions fires:

* ``max_consecutive_compile_fail`` consecutive compile failures, or
* model collapse: committed ``nq``/``nv`` shrinks below ``collapse_ratio`` of
  the chain's initial size.

When ``episode_steps == 1`` the runner is a no-op: ``step_override()`` returns
``None`` (so the original seed XML is used) and every step is terminal, making
the single-step behaviour byte-identical to the legacy bandit loop.
"""
from __future__ import annotations

import os
import tempfile
import uuid
from typing import Any, List, Optional

from .types import RunResult


class EpisodeRunner:
    """Tracks accumulated-model state across a variation chain."""

    def __init__(self, *, episode_steps: int = 1,
                 max_consecutive_compile_fail: int = 2,
                 collapse_ratio: float = 0.5) -> None:
        self.episode_steps = max(int(episode_steps), 1)
        self.max_consecutive_compile_fail = max(int(max_consecutive_compile_fail), 1)
        self.collapse_ratio = float(collapse_ratio)
        # Per-chain state (reset by start_chain).
        self._override: Optional[str] = None
        self._depth = 0
        self._consec_compile_fail = 0
        self._base_size: Optional[int] = None
        self._pruned = False
        self._prune_reason = ""
        self._temp_paths: List[str] = []

    # ------------------------------------------------------------------
    def start_chain(self) -> None:
        """Reset chain state for a fresh (seed, category) starting point."""
        self._cleanup_temps()
        self._override = None
        self._depth = 0
        self._consec_compile_fail = 0
        self._base_size = None
        self._pruned = False
        self._prune_reason = ""

    @property
    def depth(self) -> int:
        return self._depth

    @property
    def pruned(self) -> bool:
        return self._pruned

    @property
    def prune_reason(self) -> str:
        return self._prune_reason

    def step_override(self) -> Optional[str]:
        """Accumulated-model XML path for the next step (None => original seed)."""
        return self._override

    def is_last_step(self, step_index: int) -> bool:
        """True when this step terminates the chain (done flag)."""
        return self._pruned or step_index >= self.episode_steps - 1

    # ------------------------------------------------------------------
    def observe(self, result: RunResult) -> None:
        """Update accumulated-model state from a completed step's RunResult."""
        self._depth += 1
        mut = (result.meta or {}).get("mutation") or {}
        compile_info = mut.get("compile") or {}
        serialized = mut.get("serialized_xml")
        if serialized:
            # Committed structural mutation -> persist for the next step.
            asset_dir = mut.get("serialized_asset_dir") or None
            self._override = self._write_temp(serialized, asset_dir)
            self._consec_compile_fail = 0
            size = self._model_size(compile_info)
            if size is not None:
                if self._base_size is None:
                    self._base_size = size
                elif size < self.collapse_ratio * self._base_size:
                    self._pruned = True
                    self._prune_reason = (
                        f"model_collapse:{size}<{self.collapse_ratio}*{self._base_size}"
                    )
        else:
            # Compile failure or runtime-only mutation. Only a real compile
            # failure counts toward the consecutive-failure prune budget.
            if compile_info and not compile_info.get("ok", True):
                self._consec_compile_fail += 1
                if self._consec_compile_fail >= self.max_consecutive_compile_fail:
                    self._pruned = True
                    self._prune_reason = (
                        f"consecutive_compile_fail:{self._consec_compile_fail}"
                    )

    # ------------------------------------------------------------------
    def _model_size(self, compile_info: dict) -> Optional[int]:
        nq = compile_info.get("nq")
        nv = compile_info.get("nv")
        if nq is None and nv is None:
            return None
        return int(nq or 0) + int(nv or 0)

    def _write_temp(self, xml_text: str, asset_dir: Optional[str]) -> str:
        # Write into the model's asset dir so relative include/mesh paths
        # resolve; fall back to the system temp dir when unavailable.
        target_dir = asset_dir if (asset_dir and os.path.isdir(asset_dir)) else tempfile.gettempdir()
        name = f"_mufuzz_chain_{uuid.uuid4().hex}.xml"
        path = os.path.join(target_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(xml_text)
        self._temp_paths.append(path)
        return path

    def _cleanup_temps(self) -> None:
        for p in self._temp_paths:
            try:
                os.remove(p)
            except OSError:
                pass
        self._temp_paths = []

    def close(self) -> None:
        self._cleanup_temps()
