"""Synthetic scene composition (L1)."""
from __future__ import annotations

from .templates import (
    TEMPLATES,
    list_templates,
    get_template,
    template_metadata,
    l1_quality_label,
    is_main_pool_l1_seed,
)

__all__ = [
    "compose_scene",
    "ComposeRequest",
    "ComposeResult",
    "TEMPLATES",
    "list_templates",
    "get_template",
    "template_metadata",
    "l1_quality_label",
    "is_main_pool_l1_seed",
    "sample_placement",
    "validate_scene_xml",
]

_LAZY_EXPORTS = {
    "compose_scene": (".composer", "compose_scene"),
    "ComposeRequest": (".composer", "ComposeRequest"),
    "ComposeResult": (".composer", "ComposeResult"),
    "sample_placement": (".placements", "sample_placement"),
    "validate_scene_xml": (".validate_scene", "validate_scene_xml"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
