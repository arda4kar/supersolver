"""Engine shared by every problem type.

A problem type turns a JSON spec into validated data, profiles it, and proposes
an ordered list of steps (cheap to expensive). The engine runs the steps inside
one time budget, hands each step the best solution so far, recomputes every
objective from scratch, and stops as soon as optimality is proven.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

REL_TOL = 1e-6
DEFAULT_TIME = 30.0


class SpecError(ValueError):
    """The spec is malformed; the message says how to fix it."""


@dataclass
class Outcome:
    """What a single step returns."""

    solution: Any = None
    bound: float | None = None
    proven: bool = False
    infeasible: bool = False
    unbounded: bool = False
    note: str = ""
    details: dict = field(default_factory=dict)


@dataclass
class Context:
    data: Any
    incumbent: Any
    objective: float | None
    time_limit: float
    seed: int

    def deadline(self) -> float:
        return time.perf_counter() + self.time_limit


@dataclass
class Step:
    method: str
    why: str
    run: Callable[[Context], Outcome]
    share: float = 1.0  # fraction of the *remaining* budget


@dataclass
class Result:
    type: str
    status: str  # exact | optimal | feasible | estimate | infeasible | unbounded | no_solution
    solution: Any = None
    objective: float | None = None
    sense: str | None = None
    bound: float | None = None
    gap: float | None = None
    method: str = ""
    tier: str = ""
    profile: dict = field(default_factory=dict)
    trials: list = field(default_factory=list)
    verification: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    details: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        out = {"type": self.type, "status": self.status, "meaning": STATUS_MEANING[self.status]}
        for key in ("objective", "sense", "bound", "gap", "method", "tier", "solution", "details",
                    "verification", "warnings", "profile", "trials"):
            value = clean(getattr(self, key))
            if value not in (None, "", {}, []):
                out[key] = value
        out["seconds"] = round(self.seconds, 3)
        return out


STATUS_MEANING = {
    "exact": "Computed exactly by a formula or polynomial-time algorithm.",
    "optimal": "Proven optimal: no better solution exists for this model.",
    "feasible": "Valid solution, optimality NOT proven. See gap (if present) for the worst-case distance.",
    "estimate": "Statistical estimate, subject to uncertainty. See details for the error measured.",
    "infeasible": "Proven: no solution satisfies all constraints.",
    "unbounded": "The objective can improve forever; a constraint is missing from the model.",
    "no_solution": "No valid solution found within the budget. This does NOT prove that none exists.",
}

TIERS = {
    1: "1-analytic: formula or polynomial-time algorithm",
    2: "2-exact: mathematical model solved to proven optimality",
    3: "3-hybrid: heuristic start, exact solver for proof or bound",
    4: "4-metaheuristic: too large to prove, best solution within the budget",
    5: "5-statistical: learned from data and validated out of sample",
}


class Problem:
    """Base class. Subclasses are registered with @register."""

    name = ""
    family = ""
    summary = ""
    fields: dict[str, str] = {}
    example: dict = {}
    sense = "min"

    def load(self, spec: dict) -> Any:
        raise NotImplementedError

    def profile(self, data) -> dict:
        return {}

    # Either implement steps() + evaluate() ...
    def steps(self, data, budget: float) -> tuple[int, list[Step]]:
        raise NotImplementedError

    def evaluate(self, data, solution) -> tuple[float, list[str]]:
        """Return (objective, violations), computed independently of any solver."""
        raise NotImplementedError

    def sense_of(self, data) -> str:
        return self.sense

    def finish(self, data, result: Result) -> None:
        """Hook that adds interpretation to a finished result."""

    # ... or override solve() for analytic and statistical problems.
    def solve(self, data, budget: float, seed: int) -> Result:
        return run_steps(self, data, budget, seed)

    def plan(self, data, budget: float) -> dict:
        tier, steps = self.steps(data, budget)
        return {"tier": TIERS[tier], "steps": [{"method": s.method, "why": s.why} for s in steps]}


REGISTRY: dict[str, Problem] = {}


def register(cls):
    problem = cls()
    REGISTRY[problem.name] = problem
    return cls


def better(a: float, b: float | None, sense: str) -> bool:
    if b is None:
        return True
    return a < b - 1e-12 if sense == "min" else a > b + 1e-12


def rel_gap(objective: float, bound: float, sense: str) -> float:
    diff = objective - bound if sense == "min" else bound - objective
    return max(0.0, diff) / max(1e-9, abs(objective))


def run_steps(problem: Problem, data, budget: float, seed: int) -> Result:
    start = time.perf_counter()
    sense = problem.sense_of(data)
    tier, steps = problem.steps(data, budget)
    result = Result(problem.name, "no_solution", sense=sense, tier=TIERS[tier])
    best, objective, bound, proven, checked = None, None, None, False, 0

    for i, step in enumerate(steps):
        left = budget - (time.perf_counter() - start)
        if left <= 0.05 * budget and best is not None:
            result.trials.append({"method": step.method, "skipped": "time budget used up"})
            continue
        limit = max(0.2, left * (step.share if i < len(steps) - 1 else 1.0))
        t0 = time.perf_counter()
        out = step.run(Context(data, best, objective, limit, seed))
        trial = {"method": step.method, "seconds": round(time.perf_counter() - t0, 3)}
        if out.note:
            trial["note"] = out.note
        result.details.update(out.details)

        if out.infeasible or out.unbounded:
            if best is None:
                result.status = "infeasible" if out.infeasible else "unbounded"
                result.method = step.method
                result.trials.append(trial)
                problem.finish(data, result)
                result.seconds = time.perf_counter() - start
                return result
            result.warnings.append(f"{step.method} reported infeasible/unbounded, which contradicts a "
                                   "verified solution; its claim was ignored.")
        if out.bound is not None and math.isfinite(out.bound):
            trial["bound"] = out.bound
            tighter = bound is None or (out.bound > bound if sense == "min" else out.bound < bound)
            if tighter:
                bound = out.bound
        if out.solution is not None:
            value, violations = problem.evaluate(data, out.solution)
            checked += 1
            if violations:
                trial["rejected"] = violations[:5]
            else:
                trial["objective"] = value
                if better(value, objective, sense):
                    best, objective = out.solution, value
                    result.method = step.method
                if out.proven:
                    proven = True
                    if better(objective, value, sense) and rel_gap(value, objective, sense) > REL_TOL:
                        proven = False
                        result.warnings.append(f"{step.method} claimed optimality, but a better verified "
                                               "solution exists; the claim was ignored.")
        result.trials.append(trial)
        if best is not None and bound is not None and not proven:
            beats = (bound - objective) if sense == "min" else (objective - bound)
            if beats > REL_TOL * max(1.0, abs(objective)):  # never let a wrong bound "prove" anything
                result.warnings.append("A computed bound contradicts a verified solution; the bound was dropped.")
                bound = None
        if best is not None and (proven or (bound is not None and rel_gap(objective, bound, sense) <= REL_TOL)):
            proven = True
            result.details["proven_by"] = step.method
            break

    if best is not None:
        result.solution, result.objective = best, objective
        if proven:
            result.status, result.bound, result.gap = "optimal", objective, 0.0
        else:
            result.status = "feasible"
            if bound is not None:
                result.bound, result.gap = bound, rel_gap(objective, bound, sense)
        result.verification = {"passed": True, "candidates_checked": checked,
                               "how": "objective and every constraint recomputed from the input data"}
    problem.finish(data, result)
    result.seconds = time.perf_counter() - start
    return result


def solve(spec: dict, time_limit: float | None = None, seed: int | None = None) -> Result:
    problem, data, budget, seed0 = prepare(spec, time_limit)
    seed = seed0 if seed is None else seed
    start = time.perf_counter()
    result = problem.solve(data, budget, seed)
    result.seconds = result.seconds or time.perf_counter() - start
    result.profile = {**problem.profile(data), **result.profile}
    return result


def plan(spec: dict, time_limit: float | None = None) -> dict:
    problem, data, budget, _ = prepare(spec, time_limit)
    return clean({"type": problem.name, "family": problem.family, "profile": problem.profile(data),
                  "time_limit": budget, **problem.plan(data, budget)})


def prepare(spec: dict, time_limit: float | None):
    from . import load_all

    load_all()
    if not isinstance(spec, dict) or "type" not in spec:
        raise SpecError('A spec is a JSON object with a "type" field. Run "catalog" to list the types.')
    if spec["type"] not in REGISTRY:
        import difflib

        near = difflib.get_close_matches(str(spec["type"]), REGISTRY, n=3, cutoff=0.4)
        raise SpecError(f'Unknown type "{spec["type"]}".' + (f' Did you mean {", ".join(near)}?' if near else "")
                        + ' Run "catalog" to list the types.')
    problem = REGISTRY[spec["type"]]
    known = set(problem.fields) | {"type", "time_limit", "seed", "comment"}
    unknown = sorted(set(spec) - known)
    if unknown:
        raise SpecError(f'Unknown field(s) for "{problem.name}": {", ".join(unknown)}. '
                        f'Accepted: {", ".join(problem.fields)}.')
    budget = float(time_limit or spec.get("time_limit") or DEFAULT_TIME)
    return problem, problem.load(spec), budget, int(spec.get("seed", 0))


def need(spec: dict, key: str) -> Any:
    if spec.get(key) is None:
        raise SpecError(f'"{spec.get("type")}" needs the field "{key}".')
    return spec[key]


def matrix(value, name: str, square: bool = False):
    """Read a numeric matrix given inline or as {"file": "path.csv"}."""
    import numpy as np

    if isinstance(value, dict) and "file" in value:
        value = np.loadtxt(value["file"], delimiter=value.get("delimiter", ","),
                           skiprows=int(value.get("skip_rows", 0)), ndmin=2)
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as err:
        raise SpecError(f'"{name}" must be a rectangular numeric matrix ({err}).') from err
    if arr.ndim != 2 or 0 in arr.shape:
        raise SpecError(f'"{name}" must be a non-empty 2-D matrix.')
    if square and arr.shape[0] != arr.shape[1]:
        raise SpecError(f'"{name}" must be square, got {arr.shape[0]}x{arr.shape[1]}.')
    if not np.isfinite(arr).all():
        raise SpecError(f'"{name}" contains missing or infinite values.')
    return arr


def vector(value, name: str, length: int | None = None, minimum: float | None = None):
    import numpy as np

    try:
        arr = np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError) as err:
        raise SpecError(f'"{name}" must be a list of numbers ({err}).') from err
    if length is not None and len(arr) != length:
        raise SpecError(f'"{name}" must have {length} entries, got {len(arr)}.')
    if not np.isfinite(arr).all():
        raise SpecError(f'"{name}" contains missing or infinite values.')
    if minimum is not None and (arr < minimum).any():
        raise SpecError(f'"{name}" must be >= {minimum}.')
    return arr


def integer_scale(*arrays, target: float = 1e8) -> float:
    """Scale factor that makes data integral for CP-SAT (1.0 if it already is)."""
    import numpy as np

    flat = np.concatenate([np.ravel(np.asarray(a, dtype=float)) for a in arrays])
    for scale in (1.0, 10.0, 100.0, 1000.0):
        if np.allclose(flat * scale, np.round(flat * scale), atol=1e-9, rtol=0):
            return scale
    top = float(np.abs(flat).max())
    return max(1.0, target / top) if top > 0 else 1.0


def floors(values, scale: float):
    """Scaled values rounded down. Used for durations, distances and loads: the rounded model is a
    relaxation, so its bounds and infeasibility proofs stay valid for the original data."""
    import numpy as np

    return np.floor(np.asarray(values, dtype=float) * scale + 1e-6).astype(np.int64)


def ceils(values, scale: float):
    """Scaled values rounded up. Used for capacities, deadlines and due dates (also a relaxation)."""
    import numpy as np

    return np.ceil(np.asarray(values, dtype=float) * scale - 1e-6).astype(np.int64)


def clean(value):
    """Make a value JSON-safe and readable."""
    import numpy as np

    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if not math.isfinite(value):
            return None
        if abs(value - round(value)) < 1e-9 and abs(value) < 1e15:
            return int(round(value))
        return float(f"{value:.8g}")
    if value is None or isinstance(value, str):
        return value
    return str(value)
