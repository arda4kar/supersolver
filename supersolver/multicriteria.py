"""Several objectives or criteria at once: Pareto fronts, goal programming, AHP, TOPSIS."""
from __future__ import annotations

import time

import numpy as np

from . import expr
from .analytic import Analytic
from .blackbox import INFEASIBLE, BlackBox, Objective, Space
from .core import TIERS, Problem, Result, SpecError, matrix, need, register, vector
from .linear import Builder, Model, check, highs, read_model


def nondominated(F: np.ndarray) -> np.ndarray:
    """Mask of nondominated rows (minimization)."""
    keep = np.ones(len(F), bool)
    for i, f in enumerate(F):
        if keep[i]:
            keep &= ~((f <= F).all(1) & (f < F).any(1))
    return keep


def knee(F: np.ndarray) -> int:
    """Point closest to the ideal after scaling each objective to [0, 1]."""
    span = np.ptp(F, 0)
    return int(np.argmin(np.linalg.norm((F - F.min(0)) / np.where(span > 0, span, 1), axis=1)))


@register
class Pareto(Problem):
    name = "pareto"
    family = "multi-objective"
    summary = "Trade-off curve between 2+ objectives: exact epsilon-constraint if linear (2 objectives), NSGA-II otherwise"
    fields = {"objectives": "{name: {expression, sense}}", "variables": "as in lp (linear) or blackbox (low/high required for NSGA-II)",
              "constraints": "list of expressions", "points": "points on the front (default 15)"}
    example = {"type": "pareto", "objectives": {"cost": {"expression": "4x + 6y", "sense": "min"}, "quality": {"expression": "3x + 7y", "sense": "max"}},
               "constraints": ["x + y >= 10", "x + y <= 20", "y <= 12"], "variables": {"x": {"lb": 0, "ub": 20}, "y": {"lb": 0, "ub": 20}}, "points": 6}

    def load(self, spec):
        objectives = need(spec, "objectives")
        if len(objectives) < 2:
            raise SpecError("pareto needs at least two objectives.")
        texts, signs = [], []
        for name, o in objectives.items():
            texts.append(need({"type": f"objective {name}", **o}, "expression"))
            signs.append(1.0 if o.get("sense", "min") == "min" else -1.0)
        d = {"names": list(objectives), "texts": texts, "signs": np.array(signs), "spec": spec, "points": int(spec.get("points", 15)), "models": None}
        if len(texts) == 2:
            try:
                d["models"] = [read_model({"type": "lp", "sense": "min" if s > 0 else "max", "objective": t, "constraints": spec.get("constraints", []),
                                           "variables": need(spec, "variables")}) for t, s in zip(texts, signs)]
            except SpecError as err:
                if "not linear" not in str(err):
                    raise
        if d["models"] is None:
            kinds = {"continuous": "float", "integer": "int", "binary": "int"}
            d["space"] = Space({k: {**v, "kind": kinds.get(v.get("kind"), v.get("kind", "choice" if "choices" in v else "float")),
                                    **({"low": 0, "high": 1} if v.get("kind") == "binary" else {})} for k, v in need(spec, "variables").items()})
            d["obj"] = [Objective(t, d["space"].names) for t in texts]
            d["cons"] = [(t, *expr.violation(t, d["space"].names)) for t in spec.get("constraints", [])]
        return d

    def profile(self, d):
        return {"objectives": len(d["names"]), "linear": d["models"] is not None}

    def plan(self, d, budget):
        step = {"method": "epsilon-constraint with HiGHS", "why": "Linear with two objectives: every point on the front is exact."} if d["models"] else \
               {"method": "NSGA-II", "why": "Nonlinear or 3+ objectives: evolve the whole front at once."}
        return {"tier": TIERS[2 if d["models"] else 4], "steps": [step]}

    def solve(self, d, budget, seed):
        X, F, status, extra = self._exact(d, budget) if d["models"] else self._nsga2(d, budget, seed)
        if X is None:
            return Result(self.name, status, method="", tier="")
        order = np.argsort(F[:, 0] * d["signs"][0])
        rows = [{"objectives": dict(zip(d["names"], F[i])), "solution": X[i]} for i in order]
        k = [int(i) for i in order].index(knee(F * d["signs"]))
        method = "epsilon-constraint (HiGHS)" if d["models"] else "NSGA-II"
        res = Result(self.name, status, rows, method=method, tier=TIERS[2 if d["models"] else 4],
                     details={"balanced_choice": rows[k], "ranges": {n: [F[:, i].min(), F[:, i].max()] for i, n in enumerate(d["names"])}, **extra})
        res.warnings.append("balanced_choice is the point nearest the ideal after scaling; the real choice depends on your priorities.")
        return res

    def _exact(self, d, budget):
        a, b = d["models"]
        end, X, F = time.perf_counter() + budget, [], []

        def lex(first: Model, second: Model, cap=None):
            """Optimize first, then second without losing any of first; avoids weakly efficient points."""
            extra = [] if cap is None else [cap]
            out, x = highs(self._with(first, extra), max(0.5, end - time.perf_counter()))
            if x is None:
                return out, None
            v = first.sign * (first.c @ x)
            _, y = highs(self._with(second, extra + [(first.sign * first.c, v + 1e-9 * max(1, abs(v)))]), max(0.5, end - time.perf_counter()))
            return out, y if y is not None else x

        ends = []
        for p, q in ((a, b), (b, a)):
            out, x = lex(p, q)
            if x is None:
                return None, None, "infeasible" if out.infeasible else "unbounded" if out.unbounded else "no_solution", {}
            ends.append(x)
        lo, hi = b.sign * (b.c @ ends[1]), b.sign * (b.c @ ends[0])
        found, proven = [ends[0]], True
        for eps in np.linspace(hi, lo, max(2, d["points"]))[1:-1]:
            out, x = lex(a, b, (b.sign * b.c, eps + 1e-9 * max(1, abs(eps))))
            proven &= out.proven
            if x is not None:
                found.append(x)
            if time.perf_counter() > end:
                proven = False
                break
        found.append(ends[1])
        for x in found:
            if not check(a, x):
                X.append(dict(zip(a.names, x)))
                F.append([a.c @ x + a.c0, b.c @ x + b.c0])
        F = np.array(F)
        _, first = np.unique(np.round(F, 6), axis=0, return_index=True)
        return [X[i] for i in first], F[first], "optimal" if proven else "feasible", {}

    @staticmethod
    def _with(model: Model, rows):
        from scipy import sparse

        if not rows:
            return model
        A = sparse.vstack([model.A, sparse.csr_matrix(np.array([r for r, _ in rows]))]).tocsr()
        return Model(model.names, model.c, A, np.r_[model.lo, [-np.inf] * len(rows)], np.r_[model.hi, [h for _, h in rows]], model.lb, model.ub,
                     model.integer, model.sense, model.c0, model.labels + ["eps"] * len(rows))

    def _nsga2(self, d, budget, seed):
        rng, end, space = np.random.default_rng(seed), time.perf_counter() + min(budget, 60), d["space"]
        n, dim, tool = 100, len(space.names), BlackBox()

        def score(U):
            values = space.decode(U)
            F = np.stack([o.many(space, values, len(U)) for o in d["obj"]], 1) * d["signs"]
            _, V = tool._raw({"obj": d["obj"][0], "space": space, "cons": d["cons"]}, values, len(U))
            return F, V + np.where((np.abs(F) >= INFEASIBLE).any(1), 1.0, 0)

        def rank(F, V):
            r, crowd, left, level = np.zeros(len(F), int), np.zeros(len(F)), np.flatnonzero(V <= 0), 0
            while len(left):
                front = left[nondominated(F[left])]
                r[front] = level
                for m in range(F.shape[1]):
                    o = front[np.argsort(F[front, m])]
                    crowd[o[[0, -1]]] = np.inf
                    span = F[o[-1], m] - F[o[0], m]
                    if len(o) > 2 and span > 0:
                        crowd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / span
                left, level = np.setdiff1d(left, front), level + 1
            bad = np.flatnonzero(V > 0)
            r[bad[np.argsort(V[bad])]] = level + np.arange(len(bad))
            return r, crowd

        U = rng.random((n, dim))
        F, V = score(U)
        r, c = rank(F, V)
        gens = 0
        while time.perf_counter() < end and gens < 1500:
            gens += 1
            i, j = rng.integers(0, n, (2, n))
            P = U[np.where((r[i] < r[j]) | ((r[i] == r[j]) & (c[i] > c[j])), i, j)]
            A, B, u = P[: n // 2], P[n // 2:], rng.random((n // 2, dim))
            beta = np.where(u < 0.5, (2 * u) ** (1 / 16), (1 / (2 * (1 - u))) ** (1 / 16))
            K = np.vstack([(1 + beta) * A + (1 - beta) * B, (1 - beta) * A + (1 + beta) * B]) / 2
            K = np.clip(K + (rng.random(K.shape) < 1 / dim) * rng.normal(0, rng.choice([0.1, 0.01], K.shape)), 0, 1)
            FK, VK = score(K)
            U, F, V = np.vstack([U, K]), np.vstack([F, FK]), np.r_[V, VK]
            r, c = rank(F, V)
            keep = np.lexsort((-c, r))[:n]
            U, F, V, r, c = U[keep], F[keep], V[keep], r[keep], c[keep]
        good = np.flatnonzero((V <= 0) & (r == 0))
        if not len(good):
            return None, None, "no_solution", {}
        pts = good[np.argsort(F[good, 0])]
        pts = np.unique(pts[np.linspace(0, len(pts) - 1, min(len(pts), d["points"])).round().astype(int)])
        rows = space.rows(space.decode(U[pts]))
        return rows, F[pts] * d["signs"], "feasible", {"generations": gens, "front_size": len(good)}


@register
class GoalProgramming(Problem):
    name = "goal_programming"
    family = "multi-objective"
    summary = "Get as close as possible to several targets, weighted or in strict priority order"
    fields = {"goals": "list of {expression, target, type: at_least|at_most|equal, weight, priority (1 = first)}",
              "constraints": "hard constraints", "variables": "as in lp"}
    example = {"type": "goal_programming", "variables": {"x": {"ub": 40}, "y": {"ub": 40}}, "constraints": ["x + y <= 50"],
               "goals": [{"expression": "10x + 8y", "target": 480, "type": "at_least", "priority": 1},
                         {"expression": "2x + y", "target": 70, "type": "at_most", "priority": 2}]}

    def load(self, spec):
        goals = need(spec, "goals")
        for g in goals:
            if g.get("type", "equal") not in ("at_least", "at_most", "equal"):
                raise SpecError("goal type must be at_least, at_most or equal.")
        base = read_model({"type": "lp", "sense": "min", "objective": "0", "constraints": spec.get("constraints", []),
                           "variables": need(spec, "variables")})
        return {"goals": goals, "base": base}

    def profile(self, d):
        return {"goals": len(d["goals"]), "priorities": len({g.get("priority", 1) for g in d["goals"]})}

    def plan(self, d, budget):
        return {"tier": TIERS[2], "steps": [{"method": "lexicographic goal programming (HiGHS)", "why": "Each priority level is solved exactly, then frozen."}]}

    def solve(self, d, budget, seed):
        m, b = d["base"], Builder()
        for j, name in enumerate(m.names):
            b.var(name, m.lb[j], m.ub[j], bool(m.integer[j]))
        A = m.A.tocoo()
        rows: dict = {i: [] for i in range(m.A.shape[0])}
        for i, j, v in zip(A.row, A.col, A.data):
            rows[i].append((int(j), v))
        for i, terms in rows.items():
            b.row(terms, m.lo[i], m.hi[i], m.labels[i])
        levels: dict = {}
        for k, g in enumerate(d["goals"]):
            e, target = expr.linear(g["expression"]), float(g["target"])
            miss = [v for v in e.terms if v not in b.index]
            if miss:
                raise SpecError(f"Goal {k + 1} uses undeclared variable(s) {miss}.")
            under, over = b.var(f"_under{k}"), b.var(f"_over{k}")
            b.row([(b.index[v], c) for v, c in e.terms.items()] + [(under, 1), (over, -1)], target - e.const, target - e.const)
            kind, w = g.get("type", "equal"), float(g.get("weight", 1)) / max(1.0, abs(target))
            level = levels.setdefault(g.get("priority", 1), {})
            if kind != "at_most":
                level[under] = w
            if kind != "at_least":
                level[over] = w
        x, end, proven = None, time.perf_counter() + budget, True
        for p in sorted(levels):
            model = b.build()
            for j, w in levels[p].items():
                model.c[j] = w
            out, sol = highs(model, max(0.5, end - time.perf_counter()))
            if sol is None:
                if x is None:
                    return Result(self.name, "infeasible" if out.infeasible else "no_solution", method="HiGHS", tier=TIERS[2],
                                  details={"reason": "the hard constraints contradict each other"} if out.infeasible else {})
                proven = False
                break
            x, proven = sol, proven and out.proven
            b.row(levels[p].items(), hi=float(model.c @ x) + 1e-10)
        values = dict(zip(m.names, x))
        report = []
        for g in d["goals"]:
            e = expr.linear(g["expression"])
            got = sum(c * values[v] for v, c in e.terms.items()) + e.const
            kind, t = g.get("type", "equal"), g["target"]
            miss = {"at_least": max(0, t - got), "at_most": max(0, got - t), "equal": abs(got - t)}[kind]
            report.append({"goal": f"{g['expression']} {kind} {t}", "achieved": got, "miss": miss, "met": miss < 1e-6 * max(1, abs(t))})
        bad = check(m, x[: len(m.names)])
        res = Result(self.name, "optimal" if proven else "feasible", values, method="lexicographic goal programming (HiGHS)", tier=TIERS[2], details={"goals": report})
        res.verification = {"passed": not bad, "how": "hard constraints recomputed"}
        return res


@register
class AHP(Analytic):
    name = "ahp"
    family = "multi-objective"
    summary = "Criteria weights from pairwise comparisons, with a consistency check; optionally ranks alternatives"
    method = "principal eigenvector (Saaty)"
    fields = {"comparisons": "square matrix, or upper triangle as {'A>B': 3, 'B>A': 0.5, ...}", "criteria": "names",
              "alternatives": "{criterion: comparison matrix of the alternatives}", "alternative_names": "names"}
    example = {"type": "ahp", "criteria": ["price", "quality", "delivery"], "comparisons": [[1, 3, 5], [1 / 3, 1, 2], [1 / 5, 1 / 2, 1]]}
    RANDOM = [0, 0, 0, 0.58, 0.90, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.54, 1.56, 1.57, 1.59]

    def _weights(self, value, names, label):
        n = len(names)
        if isinstance(value, dict):
            M = np.eye(n)
            for key, v in value.items():
                a, _, b = key.partition(">")
                if a.strip() not in names or b.strip() not in names:
                    raise SpecError(f"Comparison {key!r} must look like 'A>B' with known names.")
                i, j = names.index(a.strip()), names.index(b.strip())
                M[i, j], M[j, i] = v, 1 / v
        else:
            M = matrix(value, label, True)
        if len(M) != n or (M <= 0).any() or not np.allclose(M * M.T, 1, atol=0.05):
            raise SpecError(f"{label}: need a positive {n}x{n} matrix with M[j][i] = 1 / M[i][j].")
        vals, vecs = np.linalg.eig(M)
        k = int(np.argmax(vals.real))
        w = np.abs(vecs[:, k].real)
        ri = self.RANDOM[min(n, 15)]
        return w / w.sum(), ((vals[k].real - n) / (n - 1) / ri if ri else 0.0)

    def solve(self, data, budget, seed):
        names = need(data, "criteria")
        w, cr = self._weights(need(data, "comparisons"), names, "comparisons")
        warnings = [] if cr <= 0.1 else [f"Consistency ratio {cr:.2f} > 0.10: the comparisons contradict each other; revise them."]
        details, solution = {"consistency_ratio": max(0.0, cr)}, dict(zip(names, w))
        if data.get("alternatives"):
            alts, total = need(data, "alternative_names"), 0
            if set(data["alternatives"]) != set(names):
                raise SpecError("alternatives needs one comparison matrix per criterion.")
            for c, wc in zip(names, w):
                local, r = self._weights(data["alternatives"][c], alts, f"alternatives[{c}]")
                total = total + wc * local
                if r > 0.1:
                    warnings.append(f"Consistency ratio for {c} is {r:.2f} > 0.10.")
            details["criteria_weights"] = solution
            solution = dict(sorted(zip(alts, total), key=lambda t: -t[1]))
        return self.answer(solution, warnings=warnings, **details)


@register
class TOPSIS(Analytic):
    name = "topsis"
    family = "multi-objective"
    summary = "Rank alternatives on many criteria, and test how stable the ranking is when weights change"
    method = "TOPSIS + weight sensitivity"
    fields = {"alternatives": "{name: [scores]}", "criteria": "{name: {weight, sense: max|min}}"}
    example = {"type": "topsis", "criteria": {"price": {"weight": 0.5, "sense": "min"}, "quality": {"weight": 0.3, "sense": "max"}, "speed": {"weight": 0.2, "sense": "max"}},
               "alternatives": {"A": [250, 7, 5], "B": [200, 6, 8], "C": [300, 9, 6]}}

    def solve(self, data, budget, seed):
        crit, alts = need(data, "criteria"), need(data, "alternatives")
        names, X = list(alts), matrix(list(alts.values()), "alternatives")
        if X.shape[1] != len(crit):
            raise SpecError(f"Every alternative needs {len(crit)} scores.")
        w = vector([c.get("weight", 1) for c in crit.values()], "weights", minimum=0)
        w, up = w / w.sum(), np.array([c.get("sense", "max") == "max" for c in crit.values()])
        N = X / np.where(np.linalg.norm(X, axis=0) > 0, np.linalg.norm(X, axis=0), 1)

        def score(w):
            V = N * w
            best, worst = np.where(up, V.max(0), V.min(0)), np.where(up, V.min(0), V.max(0))
            a, b = np.linalg.norm(V - best, axis=1), np.linalg.norm(V - worst, axis=1)
            return b / np.where(a + b > 0, a + b, 1)

        s, rng = score(w), np.random.default_rng(seed)
        wins = np.bincount([int(np.argmax(score(v))) for v in rng.dirichlet(w * 50 + 1e-3, 2000)], minlength=len(names)) / 2000
        order = np.argsort(-s)
        dominated = [names[i] for i in range(len(names)) if not nondominated(np.where(up, -X, X))[i]]
        res = self.answer({names[i]: s[i] for i in order}, dominated=dominated,
                          first_place_share={names[i]: wins[i] for i in np.argsort(-wins) if wins[i] > 0},
                          first_place_share_meaning="how often each alternative ranks first when the weights vary by a few points")
        if wins[order[0]] < 0.7:
            res.warnings.append(f"{names[order[0]]} is first in only {wins[order[0]]:.0%} of nearby weightings: the ranking is fragile.")
        return res
