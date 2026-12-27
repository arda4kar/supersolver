"""Packing, covering, location, colouring and quadratic assignment."""
from __future__ import annotations

import itertools
import math
import time

import numpy as np

from .core import Outcome, Problem, SpecError, Step, ceils, floors, integer_scale, matrix, need, register, vector
from .linear import Builder, LinearBacked


def cp_solver(ctx, workers: int = 8):
    from ortools.sat.python import cp_model

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.1, ctx.time_limit)
    solver.parameters.num_workers = workers
    solver.parameters.random_seed = ctx.seed
    return solver, cp_model


def cp_outcome(solver, status, cp_model, decode, scale=1.0, slack=0.0, sense="min") -> Outcome:
    """Translate a CP-SAT status. slack is the worst-case rounding error of the scaled objective."""
    if status == cp_model.INFEASIBLE:
        return Outcome(infeasible=True)
    bound = solver.best_objective_bound
    bound = (bound - slack if sense == "min" else bound + slack) / scale
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Outcome(bound=bound if status == cp_model.UNKNOWN else None)
    return Outcome(decode(), bound, proven=status == cp_model.OPTIMAL and slack == 0)


@register
class Knapsack(LinearBacked):
    name = "knapsack"
    family = "combinatorial"
    summary = "Choose items (or projects) under one or more budgets: 0/1, bounded or multi-dimensional"
    sense = "max"
    greedy_name = "greedy by value density"
    fields = {"values": "list", "weights": "list, or a list per resource", "capacity": "number, or a list per resource",
              "quantities": "available copies per item (default 1)", "names": "item names",
              "conflicts": "pairs of item indices that cannot both be chosen", "requires": "pairs [a, b]: choosing a requires b"}
    example = {"type": "knapsack", "values": [60, 100, 120], "weights": [10, 20, 30], "capacity": 50}

    def load(self, spec):
        v = vector(need(spec, "values"), "values")
        w = need(spec, "weights")
        w = matrix(w if isinstance(w[0], list) else [w], "weights")
        cap = np.atleast_1d(np.asarray(need(spec, "capacity"), float))
        if w.shape != (len(cap), len(v)):
            raise SpecError(f"weights must be {len(cap)} row(s) of {len(v)} numbers.")
        if (w < 0).any() or (cap < 0).any():
            raise SpecError("weights and capacity must be >= 0.")
        names = spec.get("names") or [f"item{i + 1}" for i in range(len(v))]
        if len(names) != len(v) or len(set(names)) != len(v):
            raise SpecError("names must be unique, one per item.")
        q = vector(spec.get("quantities") or [1] * len(v), "quantities", len(v), 0)
        return {"v": v, "w": w, "cap": cap, "q": q, "names": names,
                "conflicts": spec.get("conflicts") or [], "requires": spec.get("requires") or []}

    def profile(self, d):
        return {"items": len(d["v"]), "resources": len(d["cap"]), "class": "NP-hard (weakly); usually easy in practice"}

    def greedy(self, d):
        load, pick, use = np.zeros(len(d["cap"])), {}, (d["w"] / np.maximum(d["cap"], 1e-12)[:, None]).sum(0)
        if d["requires"]:
            return None
        for i in np.argsort(-d["v"] / np.maximum(use, 1e-12)):
            if d["v"][i] <= 0 or any(i in p and any(d["names"][k] in pick for k in p if k != i) for p in d["conflicts"]):
                continue
            with np.errstate(divide="ignore", invalid="ignore"):
                fit = np.where(d["w"][:, i] > 0, (d["cap"] - load + 1e-9) / d["w"][:, i], np.inf).min()
            k = int(min(d["q"][i], fit))
            if k > 0:
                pick[d["names"][i]] = k
                load += k * d["w"][:, i]
        return pick

    def to_model(self, d):
        b = Builder("max")
        for i, name in enumerate(d["names"]):
            b.var(name, 0, d["q"][i], True, d["v"][i])
        for r, cap in enumerate(d["cap"]):
            b.row(enumerate(d["w"][r]), hi=cap)
        for i, j in d["conflicts"]:
            b.row([(i, 1 / d["q"][i]), (j, 1 / d["q"][j])], hi=1)
        for i, j in d["requires"]:
            b.row([(i, 1 / d["q"][i]), (j, -1)], hi=0)
        return b.build()

    def decode(self, d, model, x):
        return {n: int(round(v)) for n, v in zip(d["names"], x) if v > 0.5}

    def encode(self, d, model, sol):
        return np.array([sol.get(n, 0) for n in d["names"]], float)

    def evaluate(self, d, sol):
        x = self.encode(d, None, sol)
        bad = [f"resource {r} over capacity" for r in np.flatnonzero(d["w"] @ x > d["cap"] + 1e-6)]
        if (x > d["q"]).any() or (x < 0).any():
            bad.append("quantity out of range")
        bad += [f"conflict {i},{j}" for i, j in d["conflicts"] if x[i] and x[j]]
        bad += [f"{i} requires {j}" for i, j in d["requires"] if x[i] and not x[j]]
        return float(d["v"] @ x), bad


@register
class BinPacking(Problem):
    name = "bin_packing"
    family = "combinatorial"
    summary = "Pack items into the fewest identical bins (trucks, stock cutting)"
    fields = {"sizes": "list", "capacity": "bin capacity", "quantities": "copies per size", "names": "item names"}
    example = {"type": "bin_packing", "sizes": [4, 8, 1, 4, 2, 1, 7, 3], "capacity": 10}

    def load(self, spec):
        s, cap = vector(need(spec, "sizes"), "sizes", minimum=0), float(need(spec, "capacity"))
        names = spec.get("names") or [f"item{i + 1}" for i in range(len(s))]
        q = vector(spec.get("quantities") or [1] * len(s), "quantities", len(s), 0).astype(int)
        if (s > cap).any():
            raise SpecError(f"An item of size {s.max():g} does not fit in a bin of capacity {cap:g}.")
        items = [(names[i] + (f"#{k + 1}" if q[i] > 1 else ""), s[i]) for i in range(len(s)) for k in range(q[i])]
        return {"names": [n for n, _ in items], "s": np.array([x for _, x in items]), "cap": cap}

    def profile(self, d):
        return {"items": len(d["s"]), "volume_bound": math.ceil(d["s"].sum() / d["cap"] - 1e-9), "class": "NP-hard"}

    def bound(self, d):
        """Martello-Toth L2 lower bound."""
        s, cap = d["s"], d["cap"]
        best = math.ceil(s.sum() / cap - 1e-9)
        for a in np.unique(np.r_[0, s[s <= cap / 2]]):
            big, mid, small = s[s > cap - a], s[(s <= cap - a) & (s > cap / 2)], s[(s <= cap / 2) & (s >= a)]
            extra = small.sum() - (len(mid) * cap - mid.sum())
            best = max(best, len(big) + len(mid) + max(0, math.ceil(extra / cap - 1e-9)))
        return float(best)

    def heuristic(self, d, order, best_fit):
        bins, room = [], []
        for i in order:
            fits = [k for k, r in enumerate(room) if d["s"][i] <= r + 1e-9]
            if fits:
                k = min(fits, key=lambda k: room[k]) if best_fit else fits[0]
                bins[k].append(int(i))
                room[k] -= d["s"][i]
            else:
                bins.append([int(i)])
                room.append(d["cap"] - d["s"][i])
        return bins

    def named(self, d, bins):
        return [[d["names"][i] for i in b] for b in bins]

    def steps(self, d, budget):
        def fast(ctx):
            order = np.argsort(-d["s"])
            bins = min((self.heuristic(d, order, bf) for bf in (True, False)), key=len)
            return Outcome(self.named(d, bins), self.bound(d))

        def search(ctx):
            rng, end, lb = np.random.default_rng(ctx.seed), ctx.deadline(), self.bound(d)
            best, base = None, np.argsort(-d["s"])
            while time.perf_counter() < end:
                order = base[np.argsort(np.arange(len(base)) + rng.normal(0, rng.uniform(0.5, 6), len(base)))]
                bins = self.heuristic(d, order, True)
                if best is None or len(bins) < len(best):
                    best = bins
                if len(best) <= lb:
                    break
            return Outcome(self.named(d, best))

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            scale = integer_scale(d["s"], [d["cap"]], target=1e10)
            size, cap = floors(d["s"], scale), int(ceils(d["cap"], scale))
            K, n, m = int(ctx.objective), len(size), cp.CpModel()
            x = [[m.new_bool_var("") for _ in range(K)] for _ in range(n)]
            y = [m.new_bool_var("") for _ in range(K)]
            for i in range(n):
                m.add_exactly_one(x[i])
            for k in range(K):
                m.add(sum(int(size[i]) * x[i][k] for i in range(n)) <= cap * y[k])
            for k in range(K - 1):
                m.add_implication(y[k + 1], y[k])
            m.add(sum(y) >= int(self.bound(d)))
            m.minimize(sum(y))
            index = {name: i for i, name in enumerate(d["names"])}
            for k, b in enumerate(ctx.incumbent):
                for name in b:
                    m.add_hint(x[index[name]][k], 1)
            status = solver.solve(m)
            return cp_outcome(solver, status, cp, lambda: self.named(d, [b for b in (
                [i for i in range(n) if solver.value(x[i][k])] for k in range(K)) if b]))

        steps = [Step("first/best-fit decreasing + L2 bound", "Often matches the lower bound, which proves optimality.", fast, 0.05),
                 Step("randomized best-fit", "Cheap attempts to save one more bin.", search, 0.15)]
        if len(d["s"]) <= 300:
            steps.append(Step("CP-SAT", "Exact search to save a bin or prove it is impossible.", exact))
        return 3, steps

    def evaluate(self, d, bins):
        size, bad = dict(zip(d["names"], d["s"])), []
        if sorted(n for b in bins for n in b) != sorted(d["names"]):
            bad.append("items missing or duplicated")
        elif any(sum(size[n] for n in b) > d["cap"] + 1e-6 * max(1, d["cap"]) for b in bins):
            bad.append("bin over capacity")
        return float(len(bins)), bad


@register
class SetCover(LinearBacked):
    name = "set_cover"
    family = "combinatorial"
    summary = "Cheapest collection of sets covering every element (station placement, crew pairing)"
    greedy_name = "greedy cost-effectiveness"
    fields = {"sets": "{name: [elements]}", "costs": "{name: cost} (default 1)", "times": "how often each element must be covered (default 1)"}
    example = {"type": "set_cover", "sets": {"A": [1, 2, 3], "B": [2, 4], "C": [3, 4], "D": [4, 5]}}

    def load(self, spec):
        sets = {str(k): set(v) for k, v in need(spec, "sets").items()}
        elements = sorted(set().union(*sets.values()), key=str)
        times = int(spec.get("times", 1))
        rare = [e for e in elements if sum(e in s for s in sets.values()) < times]
        if rare:
            raise SpecError(f"Element(s) {rare[:5]} cannot be covered {times} time(s).")
        costs = {str(k): float(v) for k, v in (spec.get("costs") or {}).items()}
        return {"sets": sets, "elements": elements, "times": times, "cost": {k: costs.get(k, 1.0) for k in sets}}

    def profile(self, d):
        return {"sets": len(d["sets"]), "elements": len(d["elements"]), "class": "NP-hard"}

    def greedy(self, d):
        left, chosen = {e: d["times"] for e in d["elements"]}, []
        while any(left.values()):
            gain = {k: sum(left[e] > 0 for e in s) for k, s in d["sets"].items() if k not in chosen}
            k = min((k for k in gain if gain[k]), key=lambda k: d["cost"][k] / gain[k])
            chosen.append(k)
            for e in d["sets"][k]:
                left[e] = max(0, left[e] - 1)
        return chosen

    def to_model(self, d):
        b = Builder()
        for k in d["sets"]:
            b.var(k, 0, 1, True, d["cost"][k])
        for e in d["elements"]:
            b.row([(b.index[k], 1) for k, s in d["sets"].items() if e in s], lo=d["times"])
        return b.build()

    def decode(self, d, model, x):
        return [k for k, v in zip(d["sets"], x) if v > 0.5]

    def encode(self, d, model, sol):
        return np.array([float(k in sol) for k in d["sets"]])

    def evaluate(self, d, sol):
        bad = [f"{e} not covered" for e in d["elements"] if sum(e in d["sets"][k] for k in sol) < d["times"]]
        return sum(d["cost"][k] for k in sol), bad


@register
class FacilityLocation(LinearBacked):
    name = "facility_location"
    family = "combinatorial"
    summary = "Which facilities to open and who serves whom; optional capacities or a fixed number (p-median)"
    greedy_name = "greedy opening"
    fields = {"fixed": "opening cost per facility", "cost": "matrix facility x customer: cost to serve the whole customer",
              "capacity": "per facility", "demand": "per customer (with capacity)", "open_exactly": "p", "single_source": "default true"}
    example = {"type": "facility_location", "fixed": [100, 120, 90], "cost": [[10, 40, 60, 80], [50, 15, 20, 45], [90, 60, 25, 10]]}

    def load(self, spec):
        cost = matrix(need(spec, "cost"), "cost")
        m, n = cost.shape
        d = {"cost": cost, "fixed": vector(spec.get("fixed") or [0] * m, "fixed", m), "p": spec.get("open_exactly"),
             "cap": None, "demand": np.ones(n), "single": spec.get("single_source", True)}
        if spec.get("capacity") is not None:
            d["cap"] = vector(spec["capacity"], "capacity", m, 0)
            d["demand"] = vector(need(spec, "demand"), "demand", n, 0)
        return d

    def profile(self, d):
        return {"facilities": d["cost"].shape[0], "customers": d["cost"].shape[1], "class": "NP-hard"}

    def greedy(self, d):
        if d["cap"] is not None:
            return None
        m, n = d["cost"].shape
        chosen, near = [], np.full(n, np.inf)
        while len(chosen) < (d["p"] or m):
            rest = [i for i in range(m) if i not in chosen]
            total = {i: np.minimum(near, d["cost"][i]).sum() + d["fixed"][i] for i in rest}
            i = min(total, key=total.get)
            if d["p"] is None and chosen and total[i] >= near.sum():
                break
            chosen.append(i)
            near = np.minimum(near, d["cost"][i])
        best = np.array(chosen)[np.argmin(d["cost"][chosen], axis=0)]
        return {"open": sorted(chosen), "assign": [{int(i): 1.0} for i in best]}

    def to_model(self, d):
        b, (m, n) = Builder(), d["cost"].shape
        y = [b.var(f"open{i}", 0, 1, True, d["fixed"][i]) for i in range(m)]
        x = [[b.var(f"x{i},{j}", 0, 1, d["cap"] is not None and d["single"], d["cost"][i, j]) for j in range(n)] for i in range(m)]
        for j in range(n):
            b.row([(x[i][j], 1) for i in range(m)], 1, 1)
        for i in range(m):
            for j in range(n):
                b.row([(x[i][j], 1), (y[i], -1)], hi=0)
            if d["cap"] is not None:
                b.row([(x[i][j], d["demand"][j]) for j in range(n)] + [(y[i], -d["cap"][i])], hi=0)
        if d["p"] is not None:
            b.row([(v, 1) for v in y], d["p"], d["p"])
        return b.build()

    def decode(self, d, model, x):
        m, n = d["cost"].shape
        share = x[m:].reshape(m, n)
        return {"open": [i for i in range(m) if x[i] > 0.5],
                "assign": [{i: float(share[i, j]) for i in range(m) if share[i, j] > 1e-7} for j in range(n)]}

    def encode(self, d, model, sol):
        m, n = d["cost"].shape
        share = np.zeros((m, n))
        for j, row in enumerate(sol["assign"]):
            for i, v in row.items():
                share[int(i), j] = v
        return np.r_[[float(i in sol["open"]) for i in range(m)], share.ravel()]

    def evaluate(self, d, sol):
        m, n = d["cost"].shape
        x = self.encode(d, None, sol)
        share, bad = x[m:].reshape(m, n), []
        if (np.abs(share.sum(0) - 1) > 1e-6).any():
            bad.append("a customer is not fully served")
        if (share.sum(1)[x[:m] < 0.5] > 1e-6).any():
            bad.append("a closed facility serves customers")
        if d["cap"] is not None and (share @ d["demand"] > d["cap"] * (1 + 1e-6) + 1e-6).any():
            bad.append("capacity exceeded")
        if d["p"] is not None and len(sol["open"]) != d["p"]:
            bad.append("wrong number of facilities")
        return float(d["fixed"] @ x[:m] + (share * d["cost"]).sum()), bad


@register
class GraphColoring(Problem):
    name = "graph_coloring"
    family = "combinatorial"
    summary = "Fewest colours (time slots, frequencies) so that conflicting items differ (exam timetabling)"
    fields = {"edges": "[[a, b], ...] conflicts", "nodes": "optional list, to include items without conflicts"}
    example = {"type": "graph_coloring", "edges": [["math", "physics"], ["math", "chem"], ["physics", "chem"], ["chem", "bio"]]}

    def load(self, spec):
        import networkx as nx

        g = nx.Graph()
        g.add_nodes_from(str(n) for n in spec.get("nodes", []))
        g.add_edges_from((str(a), str(b)) for a, b in need(spec, "edges"))
        if nx.number_of_selfloops(g):
            raise SpecError("A node cannot conflict with itself.")
        return g

    def profile(self, g):
        return {"nodes": len(g), "edges": g.number_of_edges(), "class": "NP-hard"}

    def steps(self, g, budget):
        import networkx as nx

        clique: list = []

        def fast(ctx):
            for v in sorted(g, key=g.degree, reverse=True)[:50]:
                c = [v]
                for u in sorted(g[v], key=g.degree, reverse=True):
                    if all(g.has_edge(u, w) for w in c):
                        c.append(u)
                if len(c) > len(clique):
                    clique[:] = c
            return Outcome(nx.greedy_color(g, "DSATUR"), float(len(clique)))

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            m, K = cp.CpModel(), int(ctx.objective)
            x = {v: [m.new_bool_var("") for _ in range(K)] for v in g}
            y = [m.new_bool_var("") for _ in range(K)]
            for v in g:
                m.add_exactly_one(x[v])
                for k in range(K):
                    m.add_implication(x[v][k], y[k])
                    m.add_hint(x[v][k], int(ctx.incumbent[v] == k))
            for u, v in g.edges:
                for k in range(K):
                    m.add_at_most_one(x[u][k], x[v][k])
            for k, v in enumerate(clique):
                m.add(x[v][k] == 1)
            for k in range(K - 1):
                m.add_implication(y[k + 1], y[k])
            m.minimize(sum(y))
            solver.parameters.symmetry_level = 2
            status = solver.solve(m)
            return cp_outcome(solver, status, cp, lambda: {v: next(k for k in range(K) if solver.value(x[v][k])) for v in g})

        return 3, [Step("DSATUR + clique bound", "Fast colouring; a clique of the same size proves it optimal.", fast, 0.1),
                   Step("CP-SAT", "Removes a colour or proves that none can be removed.", exact)]

    def evaluate(self, g, color):
        bad = [f"{u} and {v} conflict" for u, v in g.edges if color[u] == color[v]]
        return float(len(set(color.values()))), bad[:5]


@register
class QAP(Problem):
    name = "qap"
    family = "combinatorial"
    summary = "Quadratic assignment: place departments in locations to minimize flow x distance (facility layout)"
    fields = {"flow": "matrix department x department", "distance": "matrix location x location", "names": "department names"}
    example = {"type": "qap", "flow": [[0, 5, 2], [5, 0, 3], [2, 3, 0]], "distance": [[0, 8, 15], [8, 0, 13], [15, 13, 0]]}

    def load(self, spec):
        f, d = matrix(need(spec, "flow"), "flow", True), matrix(need(spec, "distance"), "distance", True)
        if f.shape != d.shape:
            raise SpecError("flow and distance must have the same size; add dummy departments with zero flow.")
        return {"f": f, "d": d, "names": spec.get("names") or [f"dept{i + 1}" for i in range(len(f))]}

    def profile(self, d):
        n = len(d["f"])
        return {"departments": n, "log10_solutions": round(math.lgamma(n + 1) / math.log(10), 1),
                "class": "NP-hard; among the hardest to prove, n > 30 is out of reach for exact methods"}

    def steps(self, data, budget):
        f, d, n = data["f"], data["d"], len(data["f"])

        def brute(ctx):
            best = min(itertools.permutations(range(n)), key=lambda p: (f * d[np.ix_(p, p)]).sum())
            return Outcome([int(i) for i in best], proven=True)

        def gilmore_lawler(ctx):
            from scipy.optimize import linear_sum_assignment

            off = ~np.eye(n, dtype=bool)
            frow = np.sort(f[off].reshape(n, n - 1), axis=1)
            drow = -np.sort(-d[off].reshape(n, n - 1), axis=1)
            low = frow @ drow.T + np.outer(np.diag(f), np.diag(d))
            r, c = linear_sum_assignment(low)
            return Outcome([int(i) for i in c], float(low[r, c].sum()))

        def tabu(ctx):
            rng, end, best, best_cost, restarts = np.random.default_rng(ctx.seed), ctx.deadline(), None, np.inf, 0
            iu = np.triu_indices(n, 1)
            while time.perf_counter() < end:
                p = np.array(ctx.incumbent) if restarts == 0 else (
                    rng.permutation(n) if restarts % 2 else self._shuffle(best, rng))
                restarts += 1
                cost, until, idle, it = (f * d[np.ix_(p, p)]).sum(), np.zeros((n, n)), 0, 0
                while idle < 200 * n and time.perf_counter() < end:
                    it += 1
                    delta = self._swaps(f, d, p)[iu]
                    r, s = iu
                    tabu_now = (until[r, p[s]] > it) & (until[s, p[r]] > it)
                    delta = np.where(tabu_now & (cost + delta >= best_cost - 1e-9), np.inf, delta)
                    k = int(np.argmin(delta))
                    if not np.isfinite(delta[k]):
                        idle += 1
                        continue
                    i, j = r[k], s[k]
                    until[i, p[i]], until[j, p[j]] = it + rng.integers(int(0.9 * n), int(1.1 * n) + 2, 2)
                    p[i], p[j] = p[j], p[i]
                    cost += delta[k]
                    if cost < best_cost - 1e-9:
                        best, best_cost, idle = p.copy(), cost, 0
                    else:
                        idle += 1
            return Outcome([int(i) for i in best], note=f"{restarts} restarts")

        if n <= 8:
            return 2, [Step("full enumeration", f"Only {math.factorial(n)} layouts exist.", brute)]
        return 4, [Step("Gilmore-Lawler bound", "Lower bound: tells how far any layout can be from optimal.", gilmore_lawler, 0.1),
                   Step("robust tabu search", "Best-known practical method for this problem class.", tabu)]

    @staticmethod
    def _shuffle(p, rng):
        p, k = p.copy(), rng.choice(len(p), max(3, len(p) // 4), replace=False)
        p[k] = p[rng.permutation(k)]
        return p

    @staticmethod
    def _swaps(f, d, p):
        """Cost change of every pairwise swap, vectorized: O(n^3) once instead of O(n^2) evaluations."""
        D = d[np.ix_(p, p)]
        A, B = f @ D.T, f.T @ D  # A[r,s] = sum_k f[r,k] D[s,k];  B[r,s] = sum_k f[k,r] D[k,s]
        a, b, fd, dd = np.diag(A), np.diag(B), np.diag(f), np.diag(D)
        out = A + A.T - a[:, None] - a[None, :] + B + B.T - b[:, None] - b[None, :]
        # Correct the k = r and k = s terms, where the swapped partner itself moves.
        Fr, Fs, Dr, Ds = fd[:, None], fd[None, :], dd[:, None], dd[None, :]
        G, H = f, D
        wrong = (Fr * (H.T - Dr) + G * (Ds - H) + G.T * (Dr - H.T) + Fs * (H - Ds)
                 + Fr * (H - Dr) + G.T * (Ds - H.T) + G * (Dr - H) + Fs * (H.T - Ds))
        right = Fr * (Ds - Dr) + Fs * (Dr - Ds) + G * (H.T - H) + G.T * (H - H.T)
        return out - wrong + right

    def evaluate(self, data, p):
        n = len(data["f"])
        if sorted(p) != list(range(n)):
            return math.inf, ["not a permutation"]
        return float((data["f"] * data["d"][np.ix_(p, p)]).sum()), []

    def finish(self, data, result):
        if result.solution is not None:
            result.details["layout"] = {data["names"][i]: f"location {loc + 1}" for i, loc in enumerate(result.solution)}
