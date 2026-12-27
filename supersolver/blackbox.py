"""Nonlinear, mixed, permutation and expensive black-box optimization."""
from __future__ import annotations

import importlib.util
import itertools
import math
from pathlib import Path

import numpy as np

from . import expr
from .core import Outcome, Problem, SpecError, Step, need, register
from .metaheuristics import CONTINUOUS, PERMUTATION, race

INFEASIBLE = 1e100
EQ_TOL, INEQ_TOL = 1e-4, 1e-6


def load_python(ref: str):
    """Load 'path/to/file.py:function'. This runs the user's own code."""
    path, _, name = str(ref).rpartition(":")
    if not path or not Path(path).is_file():
        raise SpecError(f'{ref!r} must look like "path/to/file.py:function" and the file must exist.')
    module_spec = importlib.util.spec_from_file_location("user_model", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, name):
        raise SpecError(f"{path} has no function {name!r}.")
    return getattr(module, name)


class Space:
    """Maps the unit box to named variables: float, int or choice."""

    def __init__(self, variables: dict):
        if not variables:
            raise SpecError('"variables" must not be empty.')
        self.names, self.info = list(variables), []
        for name, v in variables.items():
            kind = v.get("kind", "choice" if "choices" in v else "float")
            if kind == "choice":
                self.info.append(("choice", list(need({"type": name, **v}, "choices")), None))
                continue
            low, high = v.get("low", v.get("lb")), v.get("high", v.get("ub"))
            if low is None or high is None or not high >= low:
                raise SpecError(f"Variable {name} needs finite low <= high.")
            if kind not in ("float", "int"):
                raise SpecError(f"Variable {name}: kind must be float, int or choice.")
            self.info.append((kind, float(low) if kind == "float" else math.ceil(low), float(high) if kind == "float" else math.floor(high)))
        self.smooth = all(k == "float" for k, *_ in self.info)
        self.size = math.prod(math.inf if k == "float" else (len(a) if k == "choice" else b - a + 1) for k, a, b in self.info)

    def decode(self, X) -> dict:
        out = {}
        for name, (kind, a, b), u in zip(self.names, self.info, np.asarray(X).T):
            if kind == "float":
                out[name] = a + u * (b - a)
            elif kind == "int":
                out[name] = np.minimum(a + np.floor(u * (b - a + 1)), b)
            else:
                idx = np.minimum((u * len(a)).astype(int), len(a) - 1)
                out[name] = np.array(a, dtype=None if all(isinstance(v, (int, float)) for v in a) else object)[idx]
        return out

    def encode(self, values: dict):
        x = []
        for name, (kind, a, b) in zip(self.names, self.info):
            v = values[name]
            x.append((v - a) / (b - a) if kind == "float" and b > a else (v - a + 0.5) / (b - a + 1) if kind == "int"
                     else (a.index(v) + 0.5) / len(a) if kind == "choice" else 0.0)
        return np.array(x, float)

    def rows(self, values: dict) -> list[dict]:
        return [dict(zip(values, row)) for row in zip(*(np.asarray(v).tolist() for v in values.values()))]


class Objective:
    """An expression (vectorized) or a Python function."""

    def __init__(self, source, names):
        self.text = source if isinstance(source, str) else None
        if isinstance(source, dict) and "python" in source:
            self.call = load_python(source["python"])
        elif self.text is not None:
            self.call = expr.function(source, names)
        else:
            raise SpecError('objective must be an expression or {"python": "file.py:function"}.')

    def many(self, space: Space, values: dict, n: int):
        with np.errstate(all="ignore"):
            if self.text is not None:
                F = np.broadcast_to(np.asarray(self.call(values), float), (n,)).copy()
            else:
                F = np.array([float(self.call(row)) for row in space.rows(values)])
        return np.where(np.isfinite(F), F, INFEASIBLE)


@register
class BlackBox(Problem):
    name = "blackbox"
    family = "metaheuristics"
    summary = "Nonlinear or simulation-based optimization; algorithms race and the best one gets the budget"
    fields = {"variables": "{name: {low, high, kind: float|int} or {choices: [...]}}", "objective": "expression, or {python: 'file.py:function'} "
              "taking a dict of values (or the order, for permutations)", "constraints": "expressions with <=, >= or =", "sense": "min | max",
              "permutation": "n: optimize an order of 0..n-1 instead of variables (python objective)",
              "max_evals": "for expensive functions: Bayesian optimization with this many evaluations"}
    example = {"type": "blackbox", "variables": {"x": {"low": -5, "high": 5}, "y": {"low": -5, "high": 5}},
               "objective": "20 + x^2 - 10*cos(2*pi*x) + y^2 - 10*cos(2*pi*y)", "time_limit": 4}

    def load(self, spec):
        sense = spec.get("sense", "min")
        if spec.get("permutation"):
            obj = need(spec, "objective")
            if not isinstance(obj, dict) or spec.get("constraints") or spec.get("variables"):
                raise SpecError("permutation needs a python objective; put constraints inside it as penalties.")
            return {"perm": int(spec["permutation"]), "call": load_python(need(obj, "python")), "sense": sense}
        space = Space(need(spec, "variables"))
        return {"perm": None, "space": space, "obj": Objective(need(spec, "objective"), space.names), "sense": sense,
                "cons": [(t, *expr.violation(t, space.names)) for t in spec.get("constraints", [])], "evals": spec.get("max_evals")}

    def sense_of(self, d):
        return d["sense"]

    def profile(self, d):
        if d["perm"]:
            return {"permutation": d["perm"], "class": "unknown structure (black box)"}
        return {"variables": len(d["space"].names), "constraints": len(d["cons"]), "smooth": d["space"].smooth,
                "space_size": "infinite" if math.isinf(d["space"].size) else d["space"].size,
                "class": "convex quadratic" if self._convex(d) else "nonconvex or unknown: global optimality cannot be proven"}

    def _raw(self, d, values, n):
        """(objective, total violation) for n points."""
        F, V = d["obj"].many(d["space"], values, n), np.zeros(n)
        for _, g, kind in d["cons"]:
            with np.errstate(all="ignore"):
                r = np.broadcast_to(np.asarray(g(values), float), (n,))
            V = V + np.where(np.isfinite(r), np.maximum(0, np.abs(r) - EQ_TOL if kind == "eq" else r - INEQ_TOL), INFEASIBLE)
        return F, V

    def _score(self, d):
        sign = 1.0 if d["sense"] == "min" else -1.0

        def f(X):
            F, V = self._raw(d, d["space"].decode(X), len(X))
            return np.where((V > 0) | (F >= INFEASIBLE), INFEASIBLE * (1 + np.minimum(V, 1e90)), sign * F)
        return f

    def _convex(self, d) -> bool:
        """True if the model is a convex quadratic with linear constraints (then local = global)."""
        if d["perm"] or not d["space"].smooth or d["obj"].text is None or len(d["space"].names) > 40:
            return False
        import sympy as sp

        try:
            f, symbols = expr.symbolic(d["obj"].text)
            xs = list(symbols.values())
            if xs and not sp.Poly(f, *xs).total_degree() <= 2:
                return False
            H = np.array(sp.hessian(f, xs), float) if xs else np.zeros((1, 1))
            for text, *_ in d["cons"]:
                expr.linear_constraint(text)
            return bool((np.linalg.eigvalsh(H) * (1 if d["sense"] == "min" else -1) >= -1e-9).all())
        except (SpecError, sp.PolynomialError, TypeError, ValueError):
            return False

    def steps(self, d, budget):
        if d["perm"]:
            n, sign = d["perm"], 1.0 if d["sense"] == "min" else -1.0

            def f(P):
                F = np.array([sign * float(d["call"](p.tolist())) for p in P])
                return np.where(np.isfinite(F), F, INFEASIBLE)

            if n <= 8:
                def brute(ctx):
                    P = np.array(list(itertools.permutations(range(n))))
                    return Outcome(P[int(np.argmin(f(P)))].tolist(), proven=True)
                return 2, [Step("full enumeration", f"Only {math.factorial(n)} orders exist.", brute)]

            def search(ctx):
                x, _, table, _ = race(PERMUTATION, f, n, ctx.time_limit, ctx.seed)
                return Outcome([int(v) for v in x], details={"race": table})
            return 4, [Step("race: annealing vs. local search vs. genetic", "Unknown structure: let the algorithms compete.", search)]

        space, score = d["space"], self._score(d)

        def as_solution(x):
            return space.rows(space.decode(np.asarray(x)[None]))[0]

        if d["evals"]:
            return 4, [Step("Bayesian optimization (Gaussian process)", "Expensive function: learn a surrogate and spend each evaluation where it pays.",
                            lambda ctx: self._bayes(score, len(space.names), int(d["evals"]), ctx, as_solution))]
        if space.size <= 200_000 and d["obj"].text is not None:
            def enumerate_all(ctx):
                axes = [np.arange(a, b + 1) if k == "int" else np.array(a, dtype=object if any(isinstance(v, str) for v in a) else None)
                        for k, a, b in space.info]
                values = {n: g.ravel() for n, g in zip(space.names, np.meshgrid(*axes, indexing="ij"))}
                F, V = self._raw(d, values, int(space.size))
                F = np.where(V > 0, np.inf, F * (1 if d["sense"] == "min" else -1))
                k = int(np.argmin(F))
                return Outcome(infeasible=True) if not np.isfinite(F[k]) else Outcome(space.rows({n: v[[k]] for n, v in values.items()})[0], proven=True)
            return 2, [Step("full enumeration", f"Only {space.size} combinations exist.", enumerate_all)]

        steps, convex = [], self._convex(d)
        if space.smooth:
            steps.append(Step("multistart SLSQP", "Smooth functions: gradients find precise local optima fast."
                              + (" The model is convex, so a local optimum is global." if convex else ""),
                              lambda ctx: self._slsqp(d, space, score, ctx, as_solution, convex), 0.25))
        if not convex:
            def search(ctx):
                kinds = [k for k in CONTINUOUS if k.name != "CMA-ES" or len(space.names) <= 100]
                start = None if ctx.incumbent is None else np.clip(space.encode(ctx.incumbent), 0, 1)
                x, _, table, early = race(kinds, score, len(space.names), ctx.time_limit * (0.9 if space.smooth else 1), ctx.seed, start)
                for row in table:
                    row["best"] = None if row["best"] >= INFEASIBLE else row["best"] * (1 if d["sense"] == "min" else -1)
                if space.smooth:
                    out = self._slsqp(d, space, score, ctx, as_solution, False, [x])
                    if out.solution and score(np.clip(space.encode(out.solution), 0, 1)[None])[0] < score(x[None])[0]:
                        x = np.clip(space.encode(out.solution), 0, 1)
                return Outcome(as_solution(x), details={"race": table},
                               note="stopped early: independent algorithms and restarts agree on the optimum" if early else "")
            steps.append(Step("race: CMA-ES, DE, PSO, GA, SA", "No algorithm is best everywhere, so they compete and the winner gets the time.", search))
        return (2 if convex else 4), steps

    def _slsqp(self, d, space, score, ctx, as_solution, convex, starts=None):
        from scipy.optimize import minimize

        rng, end, sign = np.random.default_rng(ctx.seed), ctx.deadline(), 1.0 if d["sense"] == "min" else -1.0
        n, best, best_f, ends, done = len(space.names), None, math.inf, [], []
        point = lambda u: space.decode(np.asarray(u)[None])  # noqa: E731
        fun = lambda u: sign * float(d["obj"].many(space, point(u), 1)[0])  # noqa: E731
        cons = [{"type": kind, "fun": (lambda u, g=g, s=(1 if kind == "eq" else -1): s * float(np.ravel(g(point(u)))[0]))} for _, g, kind in d["cons"]]
        queue = list(starts) if starts is not None else [np.full(n, 0.5), *rng.random((3 if convex else 40, n))]
        for u0 in queue:
            if ctx.deadline() - ctx.time_limit > end:
                break
            try:
                r = minimize(fun, u0, method="SLSQP", bounds=[(0, 1)] * n, constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
            except (ValueError, FloatingPointError):
                continue
            x = np.clip(r.x, 0, 1)
            fx = float(score(x[None])[0])
            if fx < INFEASIBLE:
                ends.append(fx)
                if r.success:
                    done.append(fx)
                if fx < best_f:
                    best, best_f = x, fx
        if best is None:
            return Outcome(note="no feasible local optimum found")
        # Convex model: a converged local optimum is global. Ask two independent runs to agree on it.
        proven = convex and sum(abs(e - best_f) <= 1e-7 * max(1, abs(best_f)) for e in done) >= 2
        same = sum(abs(e - best_f) <= 1e-6 * max(1, abs(best_f)) for e in ends)
        return Outcome(as_solution(best), proven=proven, note=f"{same} of {len(ends)} local searches ended at the best value")

    def _bayes(self, score, n, evals, ctx, as_solution):
        import warnings

        from scipy.stats import norm, qmc
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

        rng, end = np.random.default_rng(ctx.seed), ctx.deadline()
        first = min(evals, max(5, 2 * n + 1))
        X = qmc.LatinHypercube(n, seed=ctx.seed).random(first)
        F = score(X)
        kernel = ConstantKernel() * Matern(np.ones(n) * 0.3, (0.02, 20), nu=2.5) + WhiteKernel(1e-5, (1e-9, 1e-1))
        while len(F) < evals and end > ctx.deadline() - ctx.time_limit:
            ok = F < INFEASIBLE
            y = np.where(ok, F, (F[ok].max() + np.ptp(F[ok]) if ok.any() else 1.0))
            mean, sd = y.mean(), y.std() or 1.0
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=2, random_state=ctx.seed).fit(X, (y - mean) / sd)
            top = X[np.argmin(y)]
            cand = np.vstack([rng.random((2000, n)), np.clip(top + rng.normal(0, 0.05, (500, n)), 0, 1), np.clip(top + rng.normal(0, 0.005, (200, n)), 0, 1)])
            mu, s = gp.predict(cand, return_std=True)
            z = ((y.min() - mean) / sd - mu) / np.maximum(s, 1e-12)
            pick = cand[int(np.argmax(np.maximum(s, 1e-12) * (z * norm.cdf(z) + norm.pdf(z))))]
            X, F = np.vstack([X, pick]), np.r_[F, score(pick[None])]
        return Outcome(as_solution(X[int(np.argmin(F))]), note=f"{len(F)} evaluations")

    def evaluate(self, d, sol):
        if d["perm"]:
            return float(d["call"](list(sol))), [] if sorted(sol) == list(range(d["perm"])) else ["not a permutation"]
        values = {k: np.array([v]) for k, v in sol.items()}
        F, V = self._raw(d, values, 1)
        bad = [f"{t} violated" for t, g, kind in d["cons"] if V[0] > 0
               and (abs(float(np.ravel(g(values))[0])) > EQ_TOL if kind == "eq" else float(np.ravel(g(values))[0]) > INEQ_TOL)]
        return float(F[0]), bad + (["objective undefined here"] if F[0] >= INFEASIBLE else [])

    def finish(self, d, result):
        if result.status == "feasible":
            result.warnings.append("Global optimality cannot be certified for this kind of function; agreement between "
                                   "algorithms and restarts is evidence, not proof.")
