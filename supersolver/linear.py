"""Linear and mixed-integer programming, plus the machinery other types build on."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from . import expr
from .core import Context, Outcome, Problem, SpecError, Step, matrix, need, register, vector


@dataclass
class Model:
    """min or max c'x + c0  subject to  lo <= Ax <= hi,  lb <= x <= ub."""

    names: list[str]
    c: np.ndarray
    A: sparse.csr_matrix
    lo: np.ndarray
    hi: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    integer: np.ndarray
    sense: str = "min"
    c0: float = 0.0
    labels: list[str] = field(default_factory=list)

    @property
    def sign(self) -> float:
        return 1.0 if self.sense == "min" else -1.0


class Builder:
    """Small modelling helper: add variables and rows, then build()."""

    def __init__(self, sense="min"):
        self.sense, self.index, self.names = sense, {}, []
        self.lb, self.ub, self.kind, self.cost = [], [], [], []
        self.rows, self.cols, self.vals = [], [], []
        self.lo, self.hi, self.labels, self.c0 = [], [], [], 0.0

    def var(self, name, lb=0.0, ub=np.inf, integer=False, cost=0.0) -> int:
        if name in self.index:
            raise SpecError(f"Duplicate variable {name}.")
        self.index[name] = len(self.names)
        self.names.append(name)
        self.lb.append(lb), self.ub.append(ub), self.kind.append(int(integer)), self.cost.append(cost)
        return len(self.names) - 1

    def row(self, terms, lo=-np.inf, hi=np.inf, label="") -> None:
        """terms: iterable of (variable index, coefficient)."""
        r = len(self.lo)
        for j, v in terms:
            if v:
                self.rows.append(r), self.cols.append(j), self.vals.append(v)
        self.lo.append(lo), self.hi.append(hi), self.labels.append(label or f"c{r + 1}")

    def build(self) -> Model:
        n, m = len(self.names), len(self.lo)
        A = sparse.csr_matrix((self.vals, (self.rows, self.cols)), shape=(m, n))
        return Model(self.names, np.array(self.cost, float), A, np.array(self.lo, float), np.array(self.hi, float),
                     np.array(self.lb, float), np.array(self.ub, float), np.array(self.kind, int), self.sense,
                     self.c0, self.labels)


def read_model(spec: dict, params: dict | None = None) -> Model:
    if "c" in spec:
        return _read_matrix(spec)
    sense = spec.get("sense", "min")
    if sense not in ("min", "max"):
        raise SpecError('"sense" must be "min" or "max".')
    obj = expr.linear(need(spec, "objective"), params)
    raw = spec.get("constraints", [])
    items = list(raw.items()) if isinstance(raw, dict) else [(str(t), t) for t in raw]
    rows = [(label, *expr.linear_constraint(text, params)) for label, text in items]
    declared = spec.get("variables", {})
    if isinstance(declared, list):
        declared = {name: {} for name in declared}
    used = dict.fromkeys([*declared, *obj.terms, *(v for _, terms, _, _ in rows for v in terms)])
    if declared:
        extra = [name for name in used if name not in declared]
        if extra:
            raise SpecError(f"Variable(s) not declared in \"variables\": {', '.join(extra[:8])}. Check for typos.")
    kind0 = spec.get("default_kind", "integer" if spec.get("type") == "ip" else "continuous")
    b = Builder(sense)
    for name in used:
        info = declared.get(name) or {}
        kind = info.get("kind", kind0)
        if kind not in ("continuous", "integer", "binary"):
            raise SpecError(f'Variable {name}: kind must be continuous, integer or binary, not "{kind}".')
        lb = info.get("lb", 0.0)
        ub = info.get("ub", 1.0 if kind == "binary" else None)
        b.var(name, -np.inf if lb is None or lb == "-inf" else float(lb), np.inf if ub is None or ub == "inf" else float(ub),
              kind != "continuous", obj.terms.get(name, 0.0))
    b.c0 = obj.const
    for label, terms, low, high in rows:
        b.row([(b.index[v], k) for v, k in terms.items()], low, high, label)
    return b.build()


def _read_matrix(spec: dict) -> Model:
    c = vector(spec["c"], "c")
    n = len(c)
    blocks, lo, hi = [], [], []
    if spec.get("A_ub") is not None:
        A = matrix(spec["A_ub"], "A_ub")
        blocks.append(A), hi.extend(vector(need(spec, "b_ub"), "b_ub", len(A))), lo.extend([-np.inf] * len(A))
    if spec.get("A_eq") is not None:
        A = matrix(spec["A_eq"], "A_eq")
        beq = vector(need(spec, "b_eq"), "b_eq", len(A))
        blocks.append(A), hi.extend(beq), lo.extend(beq)
    if any(A.shape[1] != n for A in blocks):
        raise SpecError(f"Every constraint matrix must have {n} columns, one per entry of c.")
    A = sparse.csr_matrix(np.vstack(blocks)) if blocks else sparse.csr_matrix((0, n))
    bounds = spec.get("bounds") or [[0, None]] * n
    if len(bounds) != n:
        raise SpecError(f'"bounds" must have {n} [low, high] pairs.')
    lb = np.array([-np.inf if b[0] is None else b[0] for b in bounds], float)
    ub = np.array([np.inf if b[1] is None else b[1] for b in bounds], float)
    integer = np.array(spec.get("integrality") or [0] * n, int)
    names = spec.get("names") or [f"x{i + 1}" for i in range(n)]
    return Model(names, c, A, np.array(lo, float), np.array(hi, float), lb, ub, integer, spec.get("sense", "min"),
                 0.0, [f"c{i + 1}" for i in range(A.shape[0])])


# --- solvers --------------------------------------------------------------------------------

def highs(model: Model, time_limit: float, lb=None, ub=None, gap: float = 1e-7) -> tuple[Outcome, np.ndarray | None]:
    lb, ub = model.lb if lb is None else lb, model.ub if ub is None else ub
    cons = LinearConstraint(model.A, model.lo, model.hi) if model.A.shape[0] else ()
    res = milp(model.sign * model.c, constraints=cons, bounds=Bounds(lb, ub), integrality=model.integer,
               options={"time_limit": max(0.1, time_limit), "mip_rel_gap": gap})
    if res.status == 2:
        return Outcome(infeasible=True), None
    if res.status == 3:
        return Outcome(unbounded=True), None
    if res.status == 4 and res.x is None:  # HiGHS could not tell infeasible from unbounded
        probe = milp(np.zeros(len(model.c)), constraints=cons, bounds=Bounds(lb, ub), integrality=model.integer,
                     options={"time_limit": max(0.1, time_limit)})
        if probe.status == 2:
            return Outcome(infeasible=True), None
        if probe.x is not None:
            return Outcome(unbounded=True), None
    bound = getattr(res, "mip_dual_bound", None)
    bound = None if bound is None or not np.isfinite(bound) else model.sign * bound + model.c0
    x = res.x
    if x is not None:
        x = np.where(model.integer > 0, np.round(x), x)
    return Outcome(bound=bound, proven=res.status == 0), x


def check(model: Model, x: np.ndarray) -> list[str]:
    tol = 1e-5
    bad = []
    act = model.A @ x
    size = 1.0 + np.maximum(np.abs(np.where(np.isfinite(model.lo), model.lo, 0)),
                            np.abs(np.where(np.isfinite(model.hi), model.hi, 0)))
    for i in np.flatnonzero((act < model.lo - tol * size) | (act > model.hi + tol * size))[:10]:
        bad.append(f"constraint {model.labels[i]}: activity {act[i]:g} outside [{model.lo[i]:g}, {model.hi[i]:g}]")
    for j in np.flatnonzero((x < model.lb - tol) | (x > model.ub + tol))[:10]:
        bad.append(f"variable {model.names[j]} = {x[j]:g} outside its bounds")
    frac = (model.integer > 0) & (np.abs(x - np.round(x)) > tol)
    bad += [f"variable {model.names[j]} = {x[j]:g} is not an integer" for j in np.flatnonzero(frac)[:10]]
    return bad


def lns(model: Model, x0: np.ndarray, ctx: Context) -> Outcome:
    """Large neighbourhood search: free a random part of the integers, solve the rest exactly."""
    rng, end = np.random.default_rng(ctx.seed), ctx.deadline()
    ints = np.flatnonzero(model.integer)
    best, value, free, rounds, wins = x0, float(model.c @ x0), 0.3, 0, 0
    while time.perf_counter() < end:
        rounds += 1
        keep = rng.random(len(ints)) > free
        lb, ub = model.lb.copy(), model.ub.copy()
        fixed = ints[keep]
        lb[fixed] = ub[fixed] = best[fixed]
        out, x = highs(model, min(end - time.perf_counter(), max(0.5, ctx.time_limit / 8)), lb, ub)
        if x is not None and model.sign * (model.c @ x) < model.sign * value - 1e-9:
            best, value, wins = x, float(model.c @ x), wins + 1
        elif out.proven:
            free = min(0.95, free * 1.15)  # solved to the end without gain: look wider
        else:
            free = max(0.05, free * 0.7)  # too big to solve: look closer
    return Outcome(best, note=f"{rounds} neighbourhoods, {wins} improvements")


def diagnose(model: Model, time_limit: float = 5.0) -> list[str]:
    """Cheapest set of constraint relaxations that makes an infeasible model feasible."""
    m, n = model.A.shape
    if m == 0:
        return ["Variable bounds contradict each other."]
    A = sparse.hstack([model.A, sparse.identity(m), -sparse.identity(m)]).tocsr()
    size = 1.0 + np.maximum(np.abs(np.where(np.isfinite(model.lo), model.lo, 0)), np.abs(np.where(np.isfinite(model.hi), model.hi, 0)))
    elastic = Model([], np.r_[np.zeros(n), 1 / size, 1 / size], A, model.lo, model.hi, np.r_[model.lb, np.zeros(2 * m)],
                    np.r_[model.ub, np.full(2 * m, np.inf)], np.r_[model.integer, np.zeros(2 * m, int)])
    _, x = highs(elastic, time_limit)
    if x is None:
        return ["Variable bounds contradict each other."]
    up, down = x[n:n + m], x[n + m:]
    return [f"{model.labels[i]}: must be relaxed by {max(up[i], down[i]):g}" for i in np.flatnonzero(up + down > 1e-6)]


class LinearBacked(Problem):
    """A problem solved through a Model. Subclasses give to_model() and decode()."""

    greedy_name = ""

    def to_model(self, data) -> Model:
        raise NotImplementedError

    def decode(self, data, model: Model, x):
        raise NotImplementedError

    def encode(self, data, model: Model, solution):
        """Inverse of decode; enables LNS from a heuristic start."""
        return None

    def greedy(self, data):
        return None

    def steps(self, data, budget):
        steps = []
        if self.greedy_name:
            steps.append(Step(self.greedy_name, "Instant feasible solution to compare against.",
                              lambda ctx: Outcome(self.greedy(data)), 0.1))
        cache = {}

        def exact(ctx):
            model = cache.setdefault("model", self.to_model(data))
            out, x = highs(model, ctx.time_limit)
            if x is not None:
                cache["x"] = x
                out.solution = self.decode(data, model, x)
            return out

        def improve(ctx):
            model = cache.setdefault("model", self.to_model(data))
            x0 = self.encode(data, model, ctx.incumbent) if ctx.incumbent is not None else None
            x0 = cache.get("x") if x0 is None else x0
            if x0 is None:
                return Outcome(note="no starting solution")
            out = lns(model, x0, ctx)
            out.solution = self.decode(data, model, out.solution)
            return out

        steps.append(Step("HiGHS branch-and-cut", "Exact solver; also returns a bound on the best possible value.", exact, 0.6))
        steps.append(Step("LNS matheuristic", "Runs only if no proof was reached: repairs parts of the best solution exactly.",
                          improve))
        return 2, steps


@register
class LP(LinearBacked):
    name = "lp"
    family = "mathematical programming"
    summary = "Linear / integer / mixed-integer program written as algebra or matrices (product mix, blending, planning)"
    fields = {
        "sense": "min | max", "objective": "'3x + 2y' or {var: coef}",
        "constraints": "list of texts such as '2x + y <= 100', or {label: text}",
        "variables": "{name: {kind: continuous|integer|binary, lb, ub}}; lb defaults to 0, use null for free",
        "default_kind": "kind for variables without one (default continuous)",
        "c": "matrix form: cost vector", "A_ub": "matrix form", "b_ub": "matrix form", "A_eq": "matrix form",
        "b_eq": "matrix form", "bounds": "matrix form: [[low, high], ...]", "integrality": "matrix form: 1 = integer",
        "names": "matrix form: variable names",
    }
    example = {"type": "lp", "sense": "max", "objective": "40 chairs + 70 tables",
               "constraints": {"wood": "4 chairs + 9 tables <= 360", "labor": "3 chairs + 5 tables <= 220"},
               "variables": {"chairs": {"kind": "integer"}, "tables": {"kind": "integer"}}}

    def load(self, spec):
        return read_model(spec)

    def sense_of(self, data):
        return data.sense

    def to_model(self, data):
        return data

    def decode(self, data, model, x):
        return dict(zip(model.names, x.tolist()))

    def encode(self, data, model, solution):
        return np.array([solution[n] for n in model.names])

    def evaluate(self, data, solution):
        x = self.encode(data, data, solution)
        return float(data.c @ x + data.c0), check(data, x)

    def profile(self, data):
        return {"variables": len(data.names), "integer_variables": int(data.integer.sum()),
                "constraints": data.A.shape[0], "nonzeros": int(data.A.nnz),
                "class": "LP (polynomial)" if not data.integer.any() else "MIP (NP-hard in general)"}

    def steps(self, data, budget):
        tier, steps = super().steps(data, budget)
        return tier, steps if data.integer.any() else steps[:1]

    def finish(self, data, result):
        if result.status == "infeasible":
            result.details["smallest_fix"] = diagnose(data)
        if result.solution is None:
            return
        x = self.encode(data, data, result.solution)
        act = data.A @ x
        result.details["constraints"] = {
            data.labels[i]: {"activity": act[i], "binding": bool(min(abs(act[i] - data.lo[i]), abs(data.hi[i] - act[i])) < 1e-6)}
            for i in range(min(50, len(act)))}
        if len(act) > 50:
            result.details["constraints_note"] = f"first 50 of {len(act)} shown"
        if data.integer.any() or not len(act) or result.status != "optimal":
            return
        eq = data.lo == data.hi
        up, low = np.isfinite(data.hi) & ~eq, np.isfinite(data.lo) & ~eq
        A_ub = sparse.vstack([data.A[up], -data.A[low]])
        res = linprog(data.sign * data.c, A_ub, np.r_[data.hi[up], -data.lo[low]], data.A[eq], data.hi[eq],
                      np.c_[data.lb, data.ub], method="highs")
        if res.status != 0:
            return
        price = np.zeros(len(act))
        price[up] += res.ineqlin.marginals[:up.sum()]
        price[low] -= res.ineqlin.marginals[up.sum():]
        price[eq] = res.eqlin.marginals
        result.details["shadow_prices"] = {data.labels[i]: data.sign * price[i] for i in range(min(50, len(act)))}
        result.details["shadow_price_meaning"] = "change of the objective per unit increase of the right-hand side"
