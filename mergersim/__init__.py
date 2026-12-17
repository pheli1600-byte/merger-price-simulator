"""Merger price-effects simulator: logit demand + Bertrand pricing."""

from .analysis import compare_all_pairs, run_merger
from .data import load_cereal
from .demand import estimate_logit

__all__ = ["load_cereal", "estimate_logit", "run_merger", "compare_all_pairs"]
