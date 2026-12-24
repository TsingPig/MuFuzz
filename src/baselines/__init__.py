"""Shared baseline utilities.

Random fuzz, rule fuzz, and future learned selectors should share corpus
selection, runner invocation, oracle reports, signatures, and finding logs.
"""
from __future__ import annotations

from .corpus import CorpusSelection, load_corpus
from .logging import BaselineRunLogger, reports_to_dict

__all__ = [
    "CorpusSelection",
    "load_corpus",
    "BaselineRunLogger",
    "reports_to_dict",
]
