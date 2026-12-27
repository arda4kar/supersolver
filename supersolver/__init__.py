"""supersolver: route a problem to the right algorithm, solve it, and verify the answer."""
import importlib
import math
import re

from .core import REGISTRY, Result, SpecError, plan, solve

__version__ = "0.2.0"
__all__ = ["solve", "plan", "catalog", "find", "Result", "SpecError", "REGISTRY"]

MODULES = ("analytic", "linear", "network", "combinatorial", "routing", "scheduling", "constraint", "queueing", "production",
           "blackbox", "forecast", "uncertainty", "multicriteria", "data", "quality", "economics", "computing",
           "electrical")
_loaded = False


def load_all() -> None:
    global _loaded
    if not _loaded:
        for name in MODULES:
            importlib.import_module(f"{__name__}.{name}")
        _loaded = True


def catalog() -> dict:
    load_all()
    out: dict = {}
    for problem in REGISTRY.values():
        out.setdefault(problem.family, {})[problem.name] = problem.summary
    return out


def find(words: str, limit: int = 8) -> dict:
    """Types whose name, summary or fields contain the words, best match first. Rare words count more."""
    load_all()
    split = lambda text: re.findall(r"[a-z0-9]+", text.lower())  # noqa: E731
    texts = {k: (split(k), split(p.summary), split(str(p.fields))) for k, p in REGISTRY.items()}
    score = dict.fromkeys(REGISTRY, 0.0)
    for w in {w for w in split(words) if len(w) > 1}:
        stem = w.rstrip("s")[:7]
        same = (lambda v: v.startswith(stem)) if len(stem) > 3 else (lambda v: v.rstrip("s") == stem)  # short words must match completely
        hit = {k: 3 * any(map(same, a)) + 2 * any(map(same, b)) + any(map(same, c)) for k, (a, b, c) in texts.items()}
        rare = math.log(1 + len(hit) / max(1, sum(v > 0 for v in hit.values())))
        for k, v in hit.items():
            score[k] += rare * v
    return {k: REGISTRY[k].summary for k in sorted(score, key=lambda k: -score[k])[:limit] if score[k] > 0}
