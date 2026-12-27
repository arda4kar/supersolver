"""Polynomial-time network problems, solved exactly at any practical size."""
from __future__ import annotations

import numpy as np

from .analytic import Analytic
from .core import Result, SpecError, TIERS, matrix, need, register, vector
from .linear import Builder, LinearBacked


def read_graph(spec, weight="weight", directed=True):
    import networkx as nx

    g = nx.DiGraph() if directed else nx.Graph()
    for edge in need(spec, "edges"):
        if len(edge) != 3:
            raise SpecError(f"Each edge is [from, to, {weight}], got {edge}.")
        u, v, w = str(edge[0]), str(edge[1]), float(edge[2])
        if g.has_edge(u, v):  # parallel edges: keep the best
            w = g[u][v][weight] + w if weight == "capacity" else min(w, g[u][v][weight])
        g.add_edge(u, v, **{weight: w})
    return g


@register
class Assignment(Analytic):
    name = "assignment"
    family = "network"
    summary = "Match workers to tasks one-to-one at minimum cost (or maximum value)"
    method = "Hungarian / Jonker-Volgenant algorithm"
    fields = {"cost": "matrix rows x columns", "sense": "min | max", "rows": "row names", "columns": "column names"}
    example = {"type": "assignment", "cost": [[9, 2, 7], [6, 4, 3], [5, 8, 1]], "rows": ["Ali", "Banu", "Can"],
               "columns": ["cut", "weld", "paint"]}

    def load(self, spec):
        cost = matrix(need(spec, "cost"), "cost")
        rows = spec.get("rows") or [str(i) for i in range(cost.shape[0])]
        cols = spec.get("columns") or [str(j) for j in range(cost.shape[1])]
        if (len(rows), len(cols)) != cost.shape:
            raise SpecError("rows / columns names do not match the matrix shape.")
        return {"cost": cost, "rows": rows, "cols": cols, "sense": spec.get("sense", "min")}

    def solve(self, data, budget, seed):
        from scipy.optimize import linear_sum_assignment

        r, c = linear_sum_assignment(data["cost"], maximize=data["sense"] == "max")
        res = self.answer({data["rows"][i]: data["cols"][j] for i, j in zip(r, c)}, float(data["cost"][r, c].sum()),
                          "optimal")
        res.sense = data["sense"]
        return res


@register
class Transportation(LinearBacked):
    name = "transportation"
    family = "network"
    summary = "Ship from supply points to demand points at minimum cost; reports unmet demand if supply is short"
    fields = {"cost": "matrix supply x demand", "supply": "list", "demand": "list", "sources": "names", "destinations": "names",
              "shortage_cost": "penalty per unmet unit (needed when total supply < total demand)"}
    example = {"type": "transportation", "cost": [[4, 6, 9], [5, 3, 8]], "supply": [120, 80], "demand": [70, 60, 50]}

    def load(self, spec):
        cost = matrix(need(spec, "cost"), "cost")
        supply = vector(need(spec, "supply"), "supply", cost.shape[0], 0)
        demand = vector(need(spec, "demand"), "demand", cost.shape[1], 0)
        penalty = spec.get("shortage_cost")
        if demand.sum() > supply.sum() + 1e-9 and penalty is None:
            raise SpecError(f"Demand ({demand.sum():g}) exceeds supply ({supply.sum():g}). Give a shortage_cost to allow unmet demand.")
        return {"cost": cost, "supply": supply, "demand": demand, "penalty": penalty,
                "src": spec.get("sources") or [f"S{i + 1}" for i in range(len(supply))],
                "dst": spec.get("destinations") or [f"D{j + 1}" for j in range(len(demand))]}

    def to_model(self, d):
        b, (m, n) = Builder(), d["cost"].shape
        x = [[b.var(f"{i},{j}", cost=d["cost"][i, j]) for j in range(n)] for i in range(m)]
        u = [b.var(f"short{j}", cost=d["penalty"]) for j in range(n)] if d["penalty"] is not None else None
        for i in range(m):
            b.row([(x[i][j], 1) for j in range(n)], hi=d["supply"][i])
        for j in range(n):
            b.row([(x[i][j], 1) for i in range(m)] + ([(u[j], 1)] if u else []), d["demand"][j], d["demand"][j])
        return b.build()

    def decode(self, d, model, x):
        m, n = d["cost"].shape
        ship = x[:m * n].reshape(m, n)
        return {"shipments": [[d["src"][i], d["dst"][j], float(ship[i, j])] for i in range(m) for j in range(n) if ship[i, j] > 1e-9],
                "unmet": {d["dst"][j]: float(v) for j, v in enumerate(x[m * n:]) if v > 1e-9}}

    def evaluate(self, d, sol):
        ship = np.zeros(d["cost"].shape)
        for s, t, q in sol["shipments"]:
            ship[d["src"].index(s), d["dst"].index(t)] += q
        short = np.array([sol["unmet"].get(t, 0.0) for t in d["dst"]])
        bad = []
        if (ship.sum(1) > d["supply"] + 1e-6).any():
            bad.append("supply exceeded")
        if (np.abs(ship.sum(0) + short - d["demand"]) > 1e-6).any():
            bad.append("demand not balanced")
        return float((ship * d["cost"]).sum() + (d["penalty"] or 0) * short.sum()), bad

    def steps(self, data, budget):
        return 1, super().steps(data, budget)[1][:1]

    def profile(self, d):
        return {"sources": len(d["src"]), "destinations": len(d["dst"]), "class": "LP (polynomial)"}


@register
class ShortestPath(Analytic):
    name = "shortest_path"
    family = "network"
    summary = "Cheapest route between two nodes; negative weights allowed"
    method = "Dijkstra / Bellman-Ford"
    fields = {"edges": "[[from, to, weight], ...]", "source": "start", "target": "end", "directed": "default true"}
    example = {"type": "shortest_path", "edges": [["A", "B", 4], ["A", "C", 2], ["C", "B", 1], ["B", "D", 5]],
               "source": "A", "target": "D"}

    def solve(self, data, budget, seed):
        import networkx as nx

        g = read_graph(data, directed=data.get("directed", True))
        s, t = str(need(data, "source")), str(need(data, "target"))
        if s not in g or t not in g:
            raise SpecError(f"Node {s if s not in g else t} does not appear in any edge.")
        negative = any(w < 0 for *_, w in g.edges.data("weight"))
        try:
            path = nx.shortest_path(g, s, t, weight="weight", method="bellman-ford" if negative else "dijkstra")
        except nx.NetworkXNoPath:
            return Result(self.name, "infeasible", method=self.method, tier=TIERS[1], details={"reason": f"no path from {s} to {t}"})
        except nx.NetworkXUnbounded:
            return Result(self.name, "unbounded", method=self.method, tier=TIERS[1], details={"reason": "negative cycle"})
        return self.answer(path, float(nx.path_weight(g, path, "weight")), "optimal")


@register
class MaxFlow(Analytic):
    name = "max_flow"
    family = "network"
    summary = "Maximum flow and the bottleneck (minimum cut)"
    method = "preflow-push"
    fields = {"edges": "[[from, to, capacity], ...]", "source": "start", "target": "end"}
    example = {"type": "max_flow", "edges": [["s", "a", 10], ["s", "b", 5], ["a", "b", 15], ["a", "t", 5], ["b", "t", 10]],
               "source": "s", "target": "t"}

    def solve(self, data, budget, seed):
        import networkx as nx

        g = read_graph(data, "capacity")
        s, t = str(need(data, "source")), str(need(data, "target"))
        if s not in g or t not in g:
            raise SpecError("source and target must both appear in the edges.")
        value, flow = nx.maximum_flow(g, s, t)
        cut, (left, _) = nx.minimum_cut(g, s, t)
        res = self.answer([[u, v, f] for u, row in flow.items() for v, f in row.items() if f > 0], float(value), "optimal",
                          bottleneck_edges=[[u, v] for u, v in g.edges if u in left and v not in left])
        res.verification = {"passed": abs(value - cut) < 1e-6 * max(1, value), "how": "max flow equals min cut"}
        return res


@register
class SpanningTree(Analytic):
    name = "spanning_tree"
    family = "network"
    summary = "Cheapest way to connect all nodes (cabling, pipelines)"
    method = "Kruskal's algorithm"
    fields = {"edges": "[[a, b, weight], ...] (undirected)"}
    example = {"type": "spanning_tree", "edges": [["A", "B", 4], ["B", "C", 8], ["A", "C", 2], ["C", "D", 3]]}

    def solve(self, data, budget, seed):
        import networkx as nx

        g = read_graph(data, directed=False)
        if not nx.is_connected(g):
            return Result(self.name, "infeasible", method=self.method, tier=TIERS[1], details={"reason": "graph is not connected"})
        tree = nx.minimum_spanning_tree(g)
        return self.answer([[u, v, w] for u, v, w in tree.edges.data("weight")], float(tree.size("weight")), "optimal")


@register
class CriticalPath(Analytic):
    name = "critical_path"
    family = "network"
    summary = "Project duration, critical activities and slack (CPM/PERT)"
    method = "critical path method"
    fields = {"tasks": "{name: {duration: number or [optimistic, likely, pessimistic], after: [predecessors]}}",
              "deadline": "optional: P(finish by deadline), PERT normal approximation"}
    example = {"type": "critical_path", "tasks": {"design": {"duration": 3}, "build": {"duration": 5, "after": ["design"]},
               "docs": {"duration": 2, "after": ["design"]}, "test": {"duration": 2, "after": ["build", "docs"]}}}

    def solve(self, data, budget, seed):
        import networkx as nx
        from scipy.stats import norm

        g, mean, var = nx.DiGraph(), {}, {}
        for name, t in need(data, "tasks").items():
            d = need({"type": f"task {name}", **t}, "duration")
            mean[name] = (d[0] + 4 * d[1] + d[2]) / 6 if isinstance(d, list) else float(d)
            var[name] = ((d[2] - d[0]) / 6) ** 2 if isinstance(d, list) else 0.0
            g.add_node(name)
            g.add_edges_from((p, name) for p in t.get("after", []))
        if set(g) - set(mean):
            raise SpecError(f"Undefined predecessor(s): {sorted(set(g) - set(mean))}.")
        if not nx.is_directed_acyclic_graph(g):
            raise SpecError(f"Circular dependency: {nx.find_cycle(g)}.")
        order = list(nx.topological_sort(g))
        start, late = {}, {}
        for n in order:
            start[n] = max((start[p] + mean[p] for p in g.predecessors(n)), default=0.0)
        end = max(start[n] + mean[n] for n in order)
        for n in reversed(order):
            late[n] = min((late[s] for s in g.successors(n)), default=end) - mean[n]
        table = {n: {"start": start[n], "finish": start[n] + mean[n], "slack": late[n] - start[n]} for n in order}
        critical = [n for n in order if table[n]["slack"] < 1e-9]
        details, warnings = {"critical": critical}, []
        if data.get("deadline") is not None:
            sd = sum(var[n] for n in critical) ** 0.5
            details["P(on time)"] = float(norm.cdf((data["deadline"] - end) / sd)) if sd else float(end <= data["deadline"])
            if sd:
                warnings.append("PERT looks only at the critical path, so P(on time) is optimistic when other paths have little slack.")
        return self.answer(table, end, "exact", warnings=warnings, **details)
