"""Travelling salesman and vehicle routing."""
from __future__ import annotations

import math
import time
import warnings

import numpy as np

from . import fast
from .combinatorial import cp_outcome, cp_solver
from .core import Context, Outcome, Problem, SpecError, Step, ceils, floors, integer_scale, matrix, need, register, vector


def read_distances(spec) -> np.ndarray:
    if spec.get("distances") is not None:
        d = matrix(spec["distances"], "distances", True)
    else:
        xy = matrix(need(spec, "coords"), "coords")
        if xy.shape[1] != 2:
            raise SpecError('"coords" must be [x, y] pairs ([lat, lon] with metric "haversine").')
        if len(xy) > 6000:
            raise SpecError("More than 6000 points: split the area into clusters first (type cluster), then route each.")
        metric = spec.get("metric", "euclidean")
        if metric == "haversine":
            lat, lon = np.radians(xy).T
            h = (np.sin((lat[:, None] - lat) / 2) ** 2
                 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
            d = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        elif metric == "manhattan":
            d = np.abs(xy[:, None] - xy[None]).sum(-1)
        elif metric == "euclidean":
            d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        else:
            raise SpecError("metric must be euclidean, manhattan or haversine.")
    if spec.get("round"):
        d = np.floor(d + 0.5)
    if (d < 0).any():
        raise SpecError("Distances must be >= 0.")
    np.fill_diagonal(d, 0)
    return d


def one_tree_bound(D: np.ndarray, upper: float, seconds: float, iters: int = 400) -> float:
    """Held-Karp lower bound: subgradient ascent over minimum 1-trees (symmetric distances)."""
    n = len(D)
    pi, best, lam, stall = np.zeros(n), -np.inf, 2.0, 0
    patience = 10 if not fast.AVAILABLE else 30
    D = np.ascontiguousarray(D, dtype=float)
    tree = fast.one_tree if fast.AVAILABLE else one_tree
    tree(D, pi)  # compile before the clock starts
    deadline = time.perf_counter() + seconds
    for _ in range(iters if not fast.AVAILABLE else 20 * iters):
        total, degree = tree(D, pi)
        value = total - 2 * pi.sum()
        if value > best + 1e-9 * abs(best if np.isfinite(best) else 1):
            best, stall = value, 0
        else:
            stall += 1
            if stall >= patience:
                lam, stall = lam / 2, 0
        g = degree - 2
        norm = float(g @ g)
        if norm == 0 or lam < 1e-4 or time.perf_counter() > deadline:
            break
        pi = pi + lam * max(upper - value, 1e-9 * abs(upper)) / norm * g
    return best


def one_tree(D, pi):
    """Minimum 1-tree with node penalties: (weight, degrees). NumPy version of fast.one_tree."""
    n, W = len(D), D + pi[:, None] + pi
    degree, total = np.zeros(n), 0.0
    near, parent, done = W[1].copy(), np.ones(n, int), np.zeros(n, bool)  # Prim on nodes 1..n-1
    done[[0, 1]] = True
    for _ in range(n - 2):
        v = int(np.argmin(np.where(done, np.inf, near)))
        total += near[v]
        degree[v] += 1
        degree[parent[v]] += 1
        done[v] = True
        closer = W[v] < near
        near, parent = np.where(closer, W[v], near), np.where(closer, v, parent)
    two = np.argpartition(W[0, 1:], 1)[:2] + 1
    degree[two] += 1
    degree[0] = 2
    return total + W[0, two].sum(), degree


def pyvrp_routes(d, ctx: Context):
    """Vehicle routing with PyVRP (hybrid genetic search / iterated local search). Rounding is conservative, so routes stay valid."""
    from pyvrp import Client, Depot, ProblemData, VehicleType, solve
    from pyvrp.stop import MaxRuntime

    D, n = d["D"], len(d["D"])
    scale = integer_scale(D, [d["fixed"]], target=1e6)
    dist = np.round(D * scale).astype(int)
    qs = integer_scale(d["q"], d["cap"], target=1e6)
    load = np.ceil(d["q"] * qs - 1e-6).astype(int)
    kw, times, tw, service = {}, np.zeros_like(dist), None, np.zeros(n, int)
    if d["tw"] is not None:
        ts = integer_scale(d["times"], d["service"], d["tw"], target=1e6)
        times, service = np.ceil(d["times"] * ts - 1e-6).astype(int), np.ceil(d["service"] * ts - 1e-6).astype(int)
        tw = np.c_[np.ceil(d["tw"][:, 0] * ts - 1e-6), np.floor(d["tw"][:, 1] * ts + 1e-6)].astype(int)
        kw = {"tw_early": int(tw[0, 0]), "tw_late": int(tw[0, 1])}
    if d["max"] is not None:
        exact = np.allclose(D * scale, dist, atol=1e-9, rtol=0)
        kw["max_distance"] = int(d["max"] * scale) - (0 if exact else n // 2)
    window = (lambda i: {"tw_early": int(tw[i, 0]), "tw_late": int(tw[i, 1])}) if tw is not None else (lambda i: {})
    clients = [Client(0, 0, delivery=[int(load[i])], service_duration=int(service[i]), **window(i)) for i in range(1, n)]
    fleet = [VehicleType(int((d["cap"] == c).sum()), [int(math.floor(c * qs + 1e-6))], fixed_cost=int(round(d["fixed"] * scale)), **kw)
             for c in sorted(set(d["cap"]))]
    data = ProblemData(clients, [Depot(0, 0)], fleet, [dist], [times])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # PyVRP warns about penalties on very small instances
        res = solve(data, stop=MaxRuntime(ctx.time_limit), seed=ctx.seed, collect_stats=False, display=False)
    return [list(map(int, r.visits())) for r in res.best.routes()] if res.is_feasible() else None


def has_pyvrp() -> bool:
    import importlib.util
    import os

    return not os.environ.get("SUPERSOLVER_NO_SPEED") and importlib.util.find_spec("pyvrp") is not None


def ortools_routes(D, vehicles, ctx: Context, start=None, demand=None, capacity=None, times=None, windows=None,
                   service=None, max_distance=None, vehicle_cost=0.0, incumbent=None):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    n = len(D)
    scale = integer_scale(D, target=1e6)
    man = pywrapcp.RoutingIndexManager(n, vehicles, start or 0)
    r = pywrapcp.RoutingModel(man)
    dist = np.round(D * scale).astype(int).tolist()
    r.SetArcCostEvaluatorOfAllVehicles(r.RegisterTransitMatrix(dist))
    if vehicle_cost:
        r.SetFixedCostOfAllVehicles(int(round(vehicle_cost * scale)))
    if demand is not None:
        qs = integer_scale(demand, target=1e6)
        load = np.ceil(demand * qs - 1e-6).astype(int).tolist()
        r.AddDimensionWithVehicleCapacity(r.RegisterUnaryTransitVector(load), 0,
                                          [int(math.floor(c * qs + 1e-6)) for c in capacity], True, "load")
    if max_distance is not None:
        up = np.ceil(D * scale - 1e-6).astype(int).tolist()
        r.AddDimension(r.RegisterTransitMatrix(up), 0, int(max_distance * scale), True, "distance")
    if windows is not None:
        ts = integer_scale(times, service, windows, target=1e6)
        T = np.ceil((times + service[:, None]) * ts - 1e-6).astype(int)
        horizon = int(windows[:, 1].max() * ts) + 1
        r.AddDimension(r.RegisterTransitMatrix(T.tolist()), horizon, horizon, False, "time")
        dim = r.GetDimensionOrDie("time")
        for i in range(1, n):
            dim.CumulVar(man.NodeToIndex(i)).SetRange(int(math.ceil(windows[i, 0] * ts - 1e-6)), int(windows[i, 1] * ts + 1e-6))
        for v in range(vehicles):
            for idx in (r.Start(v), r.End(v)):
                dim.CumulVar(idx).SetRange(int(math.ceil(windows[0, 0] * ts - 1e-6)), int(windows[0, 1] * ts + 1e-6))
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromMilliseconds(int(max(200, ctx.time_limit * 1000)))
    sol = None
    if incumbent:
        r.CloseModelWithParameters(p)
        first = r.ReadAssignmentFromRoutes(incumbent + [[]] * (vehicles - len(incumbent)), True)
        if first is not None:
            sol = r.SolveFromAssignmentWithParameters(first, p)
    if sol is None:
        sol = r.SolveWithParameters(p)
    if sol is None:
        return None
    routes = []
    for v in range(vehicles):
        i, route = sol.Value(r.NextVar(r.Start(v))), []
        while not r.IsEnd(i):
            route.append(man.IndexToNode(i))
            i = sol.Value(r.NextVar(i))
        if route:
            routes.append(route)
    return routes


@register
class TSP(Problem):
    name = "tsp"
    family = "routing"
    summary = "Shortest tour through all points; also sequencing with setup times (open: true)"
    fields = {"coords": "[[x, y], ...]", "distances": "matrix (may be asymmetric)", "metric": "euclidean | manhattan | haversine (km)",
              "open": "true: start at the first point and do not return", "names": "labels", "round": "round distances to integers"}
    example = {"type": "tsp", "coords": [[0, 0], [3, 0], [3, 4], [0, 4], [1, 2], [5, 2]]}

    def load(self, spec):
        D = read_distances(spec)
        if len(D) < 3:
            raise SpecError("A tour needs at least 3 points.")
        S, shift = (D, 0.0) if np.allclose(D, D.T) else (None, 0.0)
        if spec.get("open"):
            if S is not None:  # a dummy last point, tied to the first one, keeps the problem symmetric
                shift = float(D.max()) * 2 + 1
                S = np.pad(D, (0, 1))
                S[0, -1] = S[-1, 0] = -shift
            D = D.copy()
            D[:, 0] = 0
        return {"D": D, "open": bool(spec.get("open")), "names": spec.get("names"), "sym": bool(np.allclose(D, D.T)), "S": S, "shift": shift}

    def profile(self, d):
        n = len(d["D"])
        return {"points": n, "symmetric": d["sym"], "log10_solutions": round(math.lgamma(n) / math.log(10), 1), "class": "NP-hard"}

    def steps(self, d, budget):
        D, n = d["D"], len(d["D"])

        def held_karp(ctx):
            full = 1 << (n - 1)
            cost, prev = np.full((full, n - 1), np.inf), np.zeros((full, n - 1), int)
            for j in range(n - 1):
                cost[1 << j, j] = D[0, j + 1]
            inner = D[1:, 1:]
            for mask in range(1, full):
                for j in range(n - 1):
                    if mask >> j & 1 and mask != 1 << j:
                        options = cost[mask ^ (1 << j)] + inner[:, j]
                        prev[mask, j] = k = int(np.argmin(options))
                        cost[mask, j] = options[k]
            mask, tour = full - 1, []
            j = int(np.argmin(cost[mask] + D[1:, 0]))
            while mask:
                tour.append(j + 1)
                mask, j = mask ^ (1 << j), prev[mask, j]
            return Outcome([0] + tour[::-1], proven=True)

        def construct(ctx):
            left, tour = np.ones(n, bool), [0]
            left[0] = False
            while len(tour) < n:
                v = int(np.argmin(np.where(left, D[tour[-1]], np.inf)))
                tour.append(v)
                left[v] = False
            return Outcome(self._two_opt(D, tour, ctx.deadline()) if d["sym"] else tour)

        def bound(ctx):
            if d["S"] is not None:
                return Outcome(bound=one_tree_bound(d["S"], ctx.objective - d["shift"], ctx.time_limit) + d["shift"])
            from scipy.optimize import linear_sum_assignment

            big = D + np.diag(np.full(n, D.sum() + 1))
            r, c = linear_sum_assignment(big)
            return Outcome(bound=float(big[r, c].sum()))

        def gls(ctx):
            routes = ortools_routes(D, 1, ctx, incumbent=[ctx.incumbent[1:]])
            return Outcome([0] + routes[0]) if routes else Outcome(note="no tour found")

        def local_search(ctx):
            tour, kicks = fast.improve_tour(d["S"], ctx.incumbent + ([n] if d["open"] else []), ctx.time_limit, ctx.seed)
            tour = tour[tour.index(0):] + tour[:tour.index(0)]
            if d["open"]:
                tour = tour[:1] + tour[:1:-1] if tour[1] == n else tour[:-1]
            return Outcome(tour, note=f"{kicks} perturbations")

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            scale = integer_scale(D)
            C, m = np.round(D * scale).astype(int), cp.CpModel()
            slack = 0 if np.allclose(D * scale, C, atol=1e-9, rtol=0) else 0.5 * n
            arc = {(i, j): m.new_bool_var("") for i in range(n) for j in range(n) if i != j}
            m.add_circuit([(i, j, v) for (i, j), v in arc.items()])
            m.minimize(sum(int(C[i, j]) * v for (i, j), v in arc.items()))
            nxt = dict(zip(ctx.incumbent, ctx.incumbent[1:] + ctx.incumbent[:1]))
            for (i, j), v in arc.items():
                m.add_hint(v, int(nxt[i] == j))
            status = solver.solve(m)

            def decode():
                succ, tour = {i: j for (i, j), v in arc.items() if solver.value(v)}, [0]
                while len(tour) < n:
                    tour.append(succ[tour[-1]])
                return tour

            return cp_outcome(solver, status, cp, decode, scale, slack)

        if n <= 12:
            return 2, [Step("Held-Karp dynamic programming", f"{n} points: exact in under a second.", held_karp)]
        start = Step("nearest neighbour + 2-opt", "Instant starting tour.", construct, 0.1)
        search = Step("guided local search (OR-Tools)", "Metaheuristic that escapes local optima.", gls, 0.15 if n <= 150 else 1.0)
        if fast.AVAILABLE and d["S"] is not None and n >= 8:
            search = Step("iterated local search (compiled 2-opt + Or-opt)", "Hundreds of thousands of small repairs around the best tour.",
                          local_search, 0.15 if n <= 150 else 1.0)
        low = Step("Held-Karp 1-tree bound" if d["S"] is not None else "assignment bound", "Lower bound: measures how far the tour can be from optimal.",
                   bound, 0.2)
        if n <= 150:
            return 3, [start, search, low, Step("CP-SAT circuit", f"{n} points: a proof of optimality is realistic.", exact)]
        return 4, [start, low, search]

    @staticmethod
    def _two_opt(D, tour, deadline):
        t, n, improved = np.array(tour), len(tour), True
        while improved and time.perf_counter() < deadline:
            improved = False
            for i in range(n - 1):
                nxt = np.roll(t, -1)
                a, b, js = t[i], nxt[i], np.arange(i + 1, n)
                delta = D[a, t[js]] + D[b, nxt[js]] - D[a, b] - D[t[js], nxt[js]]
                k = int(np.argmin(delta))
                if delta[k] < -1e-9:
                    j = js[k]
                    t[i + 1:j + 1] = t[i + 1:j + 1][::-1]
                    improved = True
        i0 = int(np.flatnonzero(t == tour[0])[0])
        return [int(v) for v in np.roll(t, -i0)]

    def evaluate(self, d, tour):
        if sorted(tour) != list(range(len(d["D"]))):
            return math.inf, ["tour does not visit every point exactly once"]
        return float(d["D"][tour, tour[1:] + tour[:1]].sum()), []

    def finish(self, d, result):
        if result.solution is not None:
            if d["names"]:
                result.details["order"] = [d["names"][i] for i in result.solution]
            result.details["index_base"] = "0 = first point" + ("" if d["open"] else "; the tour returns to it")


@register
class VRP(Problem):
    name = "vrp"
    family = "routing"
    summary = "Vehicle routing with capacities, time windows, service times and route length limits"
    fields = {"coords": "point 0 is the depot", "distances": "matrix, row 0 is the depot", "metric": "euclidean | manhattan | haversine (km)",
              "demands": "per point, depot 0", "capacity": "number, or a list with one entry per vehicle", "vehicles": "available vehicles",
              "vehicle_cost": "fixed cost per vehicle used", "time_windows": "[[open, close], ...] including the depot",
              "times": "travel time matrix (default: distances)", "service": "service time per point", "max_distance": "per route",
              "names": "labels", "round": "round distances to integers"}
    example = {"type": "vrp", "coords": [[0, 0], [2, 4], [4, 2], [-3, 3], [-4, -1], [1, -5], [3, -3]], "demands": [0, 3, 4, 3, 5, 2, 4],
               "capacity": 10, "vehicles": 3, "time_limit": 5}

    def load(self, spec):
        D = read_distances(spec)
        n = len(D)
        q = vector(spec.get("demands") or [0] * n, "demands", n, 0)
        if q[0]:
            raise SpecError("The depot (first point) must have demand 0.")
        K = int(spec.get("vehicles") or n - 1)
        cap = spec.get("capacity")
        cap = np.full(K, q.sum() if cap is None else cap, float) if not isinstance(cap, list) else vector(cap, "capacity", K, 0)
        if q.max() > cap.max():
            raise SpecError(f"A demand of {q.max():g} exceeds the largest vehicle ({cap.max():g}); split that delivery.")
        if q.sum() > cap.sum() + 1e-9:
            raise SpecError(f"Total demand {q.sum():g} exceeds fleet capacity {cap.sum():g}.")
        tw = spec.get("time_windows")
        tw = None if tw is None else matrix(tw, "time_windows")
        if tw is not None and tw.shape != (n, 2):
            raise SpecError(f"time_windows needs {n} [open, close] pairs, depot included.")
        return {"D": D, "q": q, "K": K, "cap": cap, "tw": tw, "times": matrix(spec["times"], "times", True) if spec.get("times") is not None else D,
                "service": vector(spec.get("service") or [0] * n, "service", n, 0), "max": spec.get("max_distance"),
                "fixed": float(spec.get("vehicle_cost") or 0), "names": spec.get("names")}

    def profile(self, d):
        return {"customers": len(d["D"]) - 1, "vehicles": d["K"], "min_vehicles_by_load": math.ceil(d["q"].sum() / d["cap"].max() - 1e-9) if d["cap"].max() else 1,
                "time_windows": d["tw"] is not None, "class": "NP-hard; exact proofs are realistic up to about 25 customers"}

    def steps(self, d, budget):
        n, uniform = len(d["D"]), len(set(d["cap"])) == 1

        def savings(ctx):
            return Outcome(self._savings(d))

        def gls(ctx):
            routes = ortools_routes(d["D"], d["K"], ctx, demand=d["q"], capacity=d["cap"], times=d["times"], windows=d["tw"],
                                    service=d["service"], max_distance=d["max"], vehicle_cost=d["fixed"])
            return Outcome(routes) if routes is not None else Outcome(note="no feasible plan found")

        def genetic(ctx):
            routes = pyvrp_routes(d, ctx)
            return Outcome(routes) if routes is not None else Outcome(note="no feasible plan found")

        steps = []
        if uniform and d["tw"] is None and d["max"] is None:
            steps.append(Step("Clarke-Wright savings", "Instant feasible plan.", savings, 0.05))
        exact = uniform and n <= 41
        modern = has_pyvrp()
        if modern:
            steps.append(Step("PyVRP metaheuristic", "Specialised routing search; won the DIMACS (time windows) and EURO-NeurIPS challenges.", genetic,
                              0.2 if exact else 0.75))
        steps.append(Step("guided local search (OR-Tools)", "Independent second search" + (" as a cross-check." if modern else "."), gls,
                          0.1 if modern and exact else 0.3 if exact else 1.0))
        if exact:
            steps.append(Step("CP-SAT multi-circuit", "Small enough to try for a proof or a lower bound.", lambda ctx: self._exact(d, ctx)))
        return (3 if exact else 4), steps

    @staticmethod
    def _savings(d):
        D, q, cap = d["D"], d["q"], d["cap"][0]
        n = len(D)
        route = {i: [i] for i in range(1, n)}
        s = D[1:, :1] + D[:1, 1:] - D[1:, 1:]
        for flat in np.argsort(-s, axis=None):
            i, j = divmod(int(flat), n - 1)
            a, b = route[i + 1], route[j + 1]
            if s[i, j] <= 0:
                break
            if a is not b and a[-1] == i + 1 and b[0] == j + 1 and q[a].sum() + q[b].sum() <= cap + 1e-9:
                a.extend(b)
                for v in b:
                    route[v] = a
        return list({id(r): r for r in route.values()}.values())

    def _exact(self, d, ctx):
        solver, cp = cp_solver(ctx)
        D, n, m = d["D"], len(d["D"]), cp.CpModel()
        scale = integer_scale(D, [d["fixed"]])
        C, F = np.round(D * scale).astype(int), int(round(d["fixed"] * scale))
        slack = 0 if np.allclose(D * scale, C, atol=1e-9, rtol=0) else 0.5 * (n + d["K"])
        arc = {(i, j): m.new_bool_var("") for i in range(n) for j in range(n) if i != j}
        m.add_multiple_circuit([(i, j, v) for (i, j), v in arc.items()])
        used = sum(arc[0, j] for j in range(1, n))
        m.add(used <= d["K"])

        def cumulative(step, low, high):
            v = [m.new_int_var(int(low[i]), int(high[i]), "") for i in range(n)]
            for (i, j), a in arc.items():
                if j and i:
                    m.add(v[j] >= v[i] + int(step[i, j])).only_enforce_if(a)
                elif j:
                    m.add(v[j] >= int(low[0]) + int(step[0, j])).only_enforce_if(a)
                else:
                    m.add(v[i] + int(step[i, 0]) <= int(high[0])).only_enforce_if(a)

        # Every rounding below relaxes the model, so bounds and infeasibility proofs remain valid;
        # solutions are checked against the original data by evaluate().
        qs = integer_scale(d["q"], [d["cap"][0]])
        q, Q = floors(d["q"], qs), int(ceils(d["cap"][0], qs))
        if q.any():
            cumulative(np.tile(q, (n, 1)), q, np.full(n, Q))
            m.add(used >= math.ceil(int(q.sum()) / Q))
        if d["max"] is not None:
            cumulative(floors(D, scale), np.zeros(n), np.full(n, int(ceils(d["max"], scale))))
        if d["tw"] is not None:
            ts = integer_scale(d["times"], d["service"], d["tw"])
            cumulative(floors(d["times"] + d["service"][:, None], ts), floors(d["tw"][:, 0], ts), ceils(d["tw"][:, 1], ts))
        m.minimize(sum(int(C[i, j]) * v for (i, j), v in arc.items()) + F * used)
        if ctx.incumbent:
            on = {(a, b) for r in ctx.incumbent for a, b in zip([0] + r, r + [0])}
            for key, v in arc.items():
                m.add_hint(v, int(key in on))
        status = solver.solve(m)

        def decode():
            succ, starts = {}, []
            for (i, j), v in arc.items():
                if solver.value(v):
                    if i:
                        succ[i] = j
                    else:
                        starts.append(j)
            routes = []
            for s in starts:
                r = [s]
                while succ[r[-1]]:
                    r.append(succ[r[-1]])
                routes.append(r)
            return routes

        return cp_outcome(solver, status, cp, decode, scale, slack)

    def evaluate(self, d, routes):
        bad = []
        if sorted(v for r in routes for v in r) != list(range(1, len(d["D"]))):
            return math.inf, ["not every customer is visited exactly once"]
        if len(routes) > d["K"]:
            bad.append(f"{len(routes)} routes but only {d['K']} vehicles")
        loads, caps = sorted((d["q"][r].sum() for r in routes), reverse=True), sorted(d["cap"], reverse=True)
        if any(a > b + 1e-6 * max(1, b) for a, b in zip(loads, caps)):
            bad.append("vehicle capacity exceeded")
        total = 0.0
        for r in routes:
            stops = [0] + r + [0]
            length = d["D"][stops[:-1], stops[1:]].sum()
            total += length + d["fixed"]
            if d["max"] is not None and length > d["max"] * (1 + 1e-6):
                bad.append(f"route {r} too long ({length:g})")
            if d["tw"] is not None and self._schedule(d, r) is None:
                bad.append(f"route {r} misses a time window")
        return float(total), bad

    @staticmethod
    def _schedule(d, route):
        t, prev, out = d["tw"][0, 0], 0, []
        for v in route + [0]:
            t = max(t + d["service"][prev] * (prev > 0) + d["times"][prev, v], d["tw"][v, 0])
            if t > d["tw"][v, 1] + 1e-6 * max(1, d["tw"][v, 1]):
                return None
            out.append(float(t))
            prev = v
        return out

    def finish(self, d, result):
        if result.solution is None:
            return
        name = (lambda i: d["names"][i]) if d["names"] else (lambda i: i)
        info = []
        for r in result.solution:
            stops = [0] + r + [0]
            row = {"stops": [name(i) for i in stops], "load": d["q"][r].sum(), "distance": d["D"][stops[:-1], stops[1:]].sum()}
            if d["tw"] is not None:
                row["arrivals"] = self._schedule(d, r)
            info.append(row)
        result.details["routes"] = info
