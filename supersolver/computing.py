"""Cloud, IT and computer engineering: placement, commitments, caches, task graphs, real-time tasks, scaling laws, logic, partitioning, traffic."""
from __future__ import annotations

import itertools
import math
import time
from collections import Counter, OrderedDict, deque

import numpy as np

from .analytic import Analytic
from .combinatorial import cp_outcome, cp_solver
from .core import TIERS, Outcome, Problem, Result, SpecError, Step, floors, integer_scale, need, register, vector
from .data import Statistical
from .linear import Builder, LinearBacked, diagnose, highs
from .production import pattern_packing

FAMILY = "computing and cloud"


@register
class Placement(Problem):
    name = "placement"
    family = FAMILY
    summary = "Place VMs, containers or services on the cheapest mix of servers: CPU, memory and more, several server types, anti-affinity"
    fields = {"workloads": "{name: {resource: amount, ..., count: copies, spread: true (copies on different nodes)}}", "nodes": "{type: {resource: capacity, ..., cost, available}}",
              "apart": "[[workload, workload, ...], ...]: at most one of these per node", "reserve": "share of every node kept free, e.g. 0.1", "spare_nodes": "extra nodes of the largest used type for failover"}
    example = {"type": "placement", "workloads": {"web": {"cpu": 2, "mem": 4, "count": 6, "spread": True}, "api": {"cpu": 4, "mem": 8, "count": 4}, "db": {"cpu": 8, "mem": 64, "count": 2, "spread": True}, "job": {"cpu": 1, "mem": 2, "count": 10}},
               "nodes": {"small": {"cpu": 8, "mem": 32, "cost": 0.4}, "large": {"cpu": 32, "mem": 128, "cost": 1.5}, "memory": {"cpu": 16, "mem": 128, "cost": 1.0}}}

    def load(self, spec):
        wl, nodes = need(spec, "workloads"), need(spec, "nodes")
        res = sorted({r for v in nodes.values() for r in v} - {"cost", "available"})
        extra = {r for v in wl.values() for r in v} - set(res) - {"count", "spread"}
        if extra:
            raise SpecError(f"No node offers {', '.join(sorted(extra))}.")
        keep = 1 - float(spec.get("reserve", 0))
        W = np.array([[float(v.get(r, 0)) for v in wl.values()] for r in res])
        nd = [(np.array([float(v.get(r, 0)) * keep for r in res]), float(need({"type": self.name, **v}, "cost")), v.get("available")) for v in nodes.values()]
        for i, k in enumerate(wl):
            if not any((W[:, i] <= cap + 1e-9).all() for cap, _, _ in nd):
                raise SpecError(f"{k} does not fit on any node type.")
        names = list(wl)
        groups = [[i] for i, v in enumerate(wl.values()) if v.get("spread")] + [[names.index(k) for k in g] for g in spec.get("apart") or []]
        return {"names": names, "types": list(nodes), "res": res, "W": W, "q": np.array([int(v.get("count", 1)) for v in wl.values()]), "nodes": nd, "groups": groups, "spare": int(spec.get("spare_nodes", 0))}

    def profile(self, d):
        return {"workload_types": len(d["q"]), "instances": int(d["q"].sum()), "resources": len(d["res"]), "node_types": len(d["nodes"]), "class": "vector bin packing (NP-hard)"}

    def steps(self, d, budget):
        return 3, [Step("best-fit decreasing on every node type", "Instant plan.", lambda ctx: Outcome(self.greedy(d)), 0.05),
                   Step("column generation over node patterns", "Prices whole node loads; its lower bound is far stronger than adding up CPU and memory.",
                        lambda ctx: pattern_packing(d["W"], d["q"], d["nodes"], ctx, d["groups"]))]

    def greedy(self, d):
        best = None
        for s, (cap, cost, count) in enumerate(d["nodes"]):
            if any((d["W"][:, i] > cap + 1e-9).any() for i in range(len(d["q"]))):
                continue
            use = d["W"] / np.maximum(cap, 1e-12)[:, None]
            bins: list = []
            for i in np.argsort(-use.max(0)):
                for _ in range(d["q"][i]):
                    fits = [b for b in bins if (b[0] >= d["W"][:, i] - 1e-9).all() and all(i not in g or sum(b[1][j] for j in g) == 0 for g in d["groups"])]
                    b = min(fits, key=lambda b: float(((b[0] - d["W"][:, i]) / np.maximum(cap, 1e-12)).sum()), default=None)
                    if b is None:
                        bins.append(b := [cap.copy(), np.zeros(len(d["q"]), int)])
                    b[0] -= d["W"][:, i]
                    b[1][i] += 1
            if (count is None or len(bins) <= count) and (best is None or len(bins) * cost < best[0]):
                best = (len(bins) * cost, [(s, b[1]) for b in bins])
        if best is None:
            return None
        packed = Counter((s, tuple(int(v) for v in p)) for s, p in best[1])
        return [[s, list(p), n] for (s, p), n in packed.items()]

    def evaluate(self, d, plan):
        made, used, bad = np.zeros(len(d["q"])), np.zeros(len(d["nodes"])), []
        for s, p, n in plan:
            p = np.array(p)
            if (d["W"] @ p > d["nodes"][s][0] * (1 + 1e-9) + 1e-6).any():
                bad.append("a node is overloaded")
            if any(p[g].sum() > 1 for g in d["groups"]):
                bad.append("copies that must be apart share a node")
            made += n * p
            used[s] += n
        if (made < d["q"]).any():
            bad.append("not every instance is placed")
        bad += [f"only {v[2]} nodes of type {d['types'][s]}" for s, v in enumerate(d["nodes"]) if v[2] is not None and used[s] > v[2]]
        return float(sum(d["nodes"][s][1] * n for s, _, n in plan)), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        left, rows, total, cap = d["q"].copy(), [], np.zeros(len(d["res"])), np.zeros(len(d["res"]))
        for s, p, n in result.solution:
            for _ in range(n):  # patterns may hold more copies than needed: drop the surplus
                real = np.minimum(p, left)
                left -= real
                load = d["W"] @ real
                total, cap = total + load, cap + d["nodes"][s][0]
                rows.append({"node": d["types"][s], "holds": {d["names"][i]: int(v) for i, v in enumerate(real) if v}, "load": {r: float(a / b) if b else 0 for r, a, b in zip(d["res"], load, d["nodes"][s][0])}})
        result.details.update(nodes=rows, node_count=dict(Counter(r["node"] for r in rows)), utilization={r: a / b if b else None for r, a, b in zip(d["res"], total, cap)}, objective_meaning="total node cost")
        if d["spare"]:
            s = max((x[0] for x in result.solution), key=lambda k: d["nodes"][k][1])
            result.details["with_spare_nodes"] = {"add": f"{d['spare']} x {d['types'][s]}", "total_cost": result.objective + d["spare"] * d["nodes"][s][1]}
        result.details["solution_format"] = "[node type index, copies per workload, number of nodes]"


@register
class CloudCommitment(LinearBacked):
    name = "cloud_commitment"
    family = FAMILY
    summary = "How much cloud capacity to reserve, cover with a savings plan, run on spot or pay on demand, from the usage history"
    fields = {"usage": "{family: [units used in each hour]} or one list", "on_demand": "price per unit-hour, or {family: price}", "reserved": "effective price per reserved unit-hour, or {family: price}; paid whether used or not",
              "savings_plan": "discount rate on on-demand prices for a flexible hourly commitment, e.g. 0.28", "spot": "{price: share of the on-demand price, max_share: share of each hour that tolerates interruption, overhead: extra work}",
              "growth": "multiply the history, e.g. 1.1"}
    example = {"type": "cloud_commitment", "usage": {"general": [40, 42, 38, 60, 90, 95, 88, 50, 41, 39, 62, 93], "memory": [10, 10, 12, 15, 20, 22, 20, 12, 10, 11, 14, 21]}, "on_demand": {"general": 0.1, "memory": 0.15},
               "reserved": {"general": 0.062, "memory": 0.09}, "savings_plan": 0.28}

    def load(self, spec):
        u = need(spec, "usage")
        u = u if isinstance(u, dict) else {"all": u}
        T = len(next(iter(u.values())))
        use = {k: vector(v, f"usage of {k}", T, 0) * float(spec.get("growth", 1)) for k, v in u.items()}
        price = lambda key: {k: (float(v[k]) if k in v else None) if isinstance(v, dict) else None if v is None else float(v) for k in use for v in [spec.get(key)]}  # noqa: E731
        od, rs, spot = price("on_demand"), price("reserved"), spec.get("spot")
        if any(v is None for v in od.values()):
            raise SpecError("on_demand needs a price for every family.")
        # identical hours are merged: a year of history often has few distinct rows
        rows = Counter(zip(*[np.round(v, 6) for v in use.values()]))
        return {"f": list(use), "U": np.array(list(rows)), "n": np.array(list(rows.values()), float), "od": od, "rs": rs, "sp": spec.get("savings_plan"), "spot": spot, "T": T}

    def profile(self, d):
        return {"hours": d["T"], "distinct_hours": len(d["n"]), "families": len(d["f"]), "class": "LP (polynomial)"}

    def steps(self, d, budget):
        return 2, super().steps(d, budget)[1][:1]

    def to_model(self, d):
        b, T = Builder("min"), d["T"]
        sp = None if d["sp"] is None else b.var("savings_plan", cost=T)
        R = {f: b.var(f"reserved[{f}]", cost=T * d["rs"][f]) for f in d["f"] if d["rs"][f] is not None}
        for t, n in enumerate(d["n"]):
            plan = []
            for i, f in enumerate(d["f"]):
                u, terms = d["U"][t, i], [(b.var(f"od[{t},{f}]", cost=n * d["od"][f]), 1)]
                if f in R:
                    x = b.var(f"r[{t},{f}]")
                    b.row([(x, 1), (R[f], -1)], hi=0)
                    terms.append((x, 1))
                if sp is not None:
                    x = b.var(f"s[{t},{f}]")
                    plan.append((x, d["od"][f] * (1 - float(d["sp"]))))
                    terms.append((x, 1))
                if d["spot"]:
                    x = b.var(f"spot[{t},{f}]", 0, u * float(d["spot"].get("max_share", 1)), cost=n * d["od"][f] * float(d["spot"]["price"]) * (1 + float(d["spot"].get("overhead", 0))))
                    terms.append((x, 1))
                b.row(terms, lo=u)
            if sp is not None:
                b.row(plan + [(sp, -1)], hi=0)
        return b.build()

    def decode(self, d, model, x):
        get = {n: float(v) for n, v in zip(model.names, x)}
        return {"reserved_units": {f: get[f"reserved[{f}]"] for f in d["f"] if d["rs"][f] is not None}, "savings_plan_per_hour": get.get("savings_plan", 0.0)}

    def bill(self, d, sol):
        """Cost of a commitment, hour by hour: reservations first, then spot, then the savings plan, then on demand."""
        R = np.array([sol["reserved_units"].get(f, 0.0) for f in d["f"]])
        od, rs = np.array([d["od"][f] for f in d["f"]]), np.array([d["rs"][f] or 0.0 for f in d["f"]])
        rest = np.maximum(d["U"] - R, 0)
        spot_cost = np.zeros(len(d["n"]))
        if d["spot"]:
            k = float(d["spot"]["price"]) * (1 + float(d["spot"].get("overhead", 0)))
            sp_rate = 1 - float(d["sp"] or 0)
            if k < 1:
                share = np.minimum(rest, d["U"] * float(d["spot"].get("max_share", 1)))
                need_plan = sol["savings_plan_per_hour"] / sp_rate if d["sp"] is not None else 0.0
                spare = np.maximum((rest @ od) - need_plan, 0)  # already committed money is used before spot
                value = share @ od
                factor = np.minimum(1, np.divide(spare, value, out=np.zeros_like(value), where=value > 0))
                spot_cost = value * factor * k
                left = rest @ od - value * factor
            else:
                left = rest @ od
        else:
            left = rest @ od
        S = sol["savings_plan_per_hour"]
        covered = np.minimum(left, S / (1 - float(d["sp"]))) if d["sp"] is not None else 0.0
        hourly = R @ rs + S + spot_cost + left - covered
        return float(d["n"] @ hourly), {"on_demand": float(d["n"] @ (left - covered)), "spot": float(d["n"] @ spot_cost), "reserved": float(d["T"] * (R @ rs)), "savings_plan": d["T"] * S}

    def evaluate(self, d, sol):
        bad = ["negative commitment"] if min([*sol["reserved_units"].values(), sol["savings_plan_per_hour"]]) < -1e-9 else []
        return self.bill(d, sol)[0], bad

    def finish(self, d, result):
        if result.solution is None:
            return
        cost, parts = self.bill(d, result.solution)
        none = float(d["n"] @ (d["U"] @ np.array([d["od"][f] for f in d["f"]])))
        use = {f: float(d["n"] @ np.minimum(d["U"][:, i], result.solution["reserved_units"][f]) / max(1e-12, d["T"] * result.solution["reserved_units"][f])) if result.solution["reserved_units"].get(f) else None for i, f in enumerate(d["f"])}
        result.details.update(cost_parts=parts, all_on_demand=none, saving=1 - cost / none if none else 0, reservation_utilization=use, objective_meaning=f"cost over the {d['T']} hours given")
        result.warnings.append("This is the best commitment for the history you gave. Commit a little less if usage may fall, and buy in steps.")
        if d["T"] < 24 * 28:
            result.warnings.append("The history covers less than four weeks; weekly and monthly peaks may be missing.")


# --- caches -----------------------------------------------------------------------------------

def _lru(trace, size):
    c, hits = OrderedDict(), 0
    for k in trace:
        if k in c:
            c.move_to_end(k)
            hits += 1
        else:
            if len(c) >= size:
                c.popitem(last=False)
            c[k] = True
    return hits


def _fifo(trace, size):
    c, q, hits = set(), deque(), 0
    for k in trace:
        if k in c:
            hits += 1
        else:
            if len(c) >= size:
                c.discard(q.popleft())
            c.add(k), q.append(k)
    return hits


def _lfu(trace, size):
    import heapq

    freq, last, heap, c, hits = Counter(), {}, [], set(), 0
    for t, k in enumerate(trace):
        freq[k] += 1
        last[k] = t
        if k in c:
            hits += 1
        else:
            if len(c) >= size:
                while True:
                    f, s, v = heapq.heappop(heap)
                    if v in c and freq[v] == f and last[v] == s:
                        c.discard(v)
                        break
            c.add(k)
        heapq.heappush(heap, (freq[k], t, k))
    return hits


def _sieve(trace, size):
    nxt, prv, seen, head, tail, hand, hits = {}, {}, {}, None, None, None, 0  # nxt points towards the head (newer)
    for k in trace:
        if k in seen:
            seen[k] = True
            hits += 1
            continue
        if len(seen) >= size:
            o = hand if hand is not None else tail
            while seen[o]:
                seen[o] = False
                o = nxt[o] if nxt[o] is not None else tail
            hand = nxt[o]
            a, b = prv[o], nxt[o]
            if a is not None:
                nxt[a] = b
            else:
                tail = b
            if b is not None:
                prv[b] = a
            else:
                head = a
            del seen[o], nxt[o], prv[o]
        seen[k], nxt[k], prv[k] = False, None, head
        if head is not None:
            nxt[head] = k
        else:
            tail = k
        head = k
    return hits


def _s3fifo(trace, size):
    small_cap = max(1, size // 10)
    small, main, ghost, freq, inside, hits = deque(), deque(), OrderedDict(), {}, set(), 0
    for k in trace:
        if k in inside:
            freq[k] = min(3, freq[k] + 1)
            hits += 1
            continue
        while len(inside) >= size:
            if len(small) >= small_cap or not main:
                v = small.popleft()
                if freq[v] > 0:
                    freq[v] = 0
                    main.append(v)
                else:
                    inside.discard(v)
                    ghost[v] = True
                    if len(ghost) > size:
                        ghost.popitem(last=False)
            else:
                v = main.popleft()
                if freq[v] > 0:
                    freq[v] -= 1
                    main.append(v)
                else:
                    inside.discard(v)
        freq[k] = 0
        inside.add(k)
        if ghost.pop(k, None):
            main.append(k)
        else:
            small.append(k)
    return hits


def _belady(trace, size):
    import heapq

    nxt, last = [0] * len(trace), {}
    for t in range(len(trace) - 1, -1, -1):
        nxt[t] = last.get(trace[t], math.inf)
        last[trace[t]] = t
    c, heap, hits = {}, [], 0
    for t, k in enumerate(trace):
        if k in c:
            hits += 1
        elif len(c) >= size:
            while True:
                n, v = heapq.heappop(heap)
                if c.get(v) == -n:
                    del c[v]
                    break
        c[k] = nxt[t]
        heapq.heappush(heap, (-nxt[t], k))
    return hits


POLICIES = {"LRU": _lru, "FIFO": _fifo, "LFU": _lfu, "SIEVE": _sieve, "S3-FIFO": _s3fifo}


@register
class Cache(Statistical):
    name = "cache"
    family = FAMILY
    summary = "Cache size and eviction policy: replays a request trace (LRU, FIFO, LFU, SIEVE, S3-FIFO against the clairvoyant optimum) or uses a Zipf model"
    fields = {"trace": "list of requested keys, in order", "items": "without a trace: number of distinct objects", "zipf": "with items: popularity exponent (web about 0.7-1.0)", "sizes": "cache sizes to compare (objects)",
              "target_hit_rate": "find the smallest LRU size", "memory_cost": "per object kept", "miss_cost": "per miss", "requests": "number of requests the costs refer to"}
    example = {"type": "cache", "items": 100000, "zipf": 0.9, "sizes": [1000, 5000, 20000], "target_hit_rate": 0.6}
    steps_text = (("trace replay or Che approximation", "Replays the real requests if there are any; otherwise a fixed-point formula predicts LRU."),)

    def load(self, spec):
        if spec.get("trace") is None and spec.get("items") is None:
            raise SpecError("Give a trace, or items and zipf.")
        return spec

    def solve(self, d, budget, seed):
        from scipy.optimize import brentq

        cm, cc = float(d.get("memory_cost", 0)), float(d.get("miss_cost", 0))
        if d.get("trace") is not None:
            tr = list(d["trace"])
            n, uniq = len(tr), len(set(tr))
            sizes = [int(s) for s in d.get("sizes") or sorted({max(1, int(uniq * f)) for f in (0.01, 0.05, 0.1, 0.25, 0.5)})]
            rows = {str(s): {**{k: f(tr, s) / n for k, f in POLICIES.items()}, "optimum (clairvoyant)": _belady(tr, s) / n} for s in sizes}
            hit = lambda s: _lru(tr, s) / n  # noqa: E731
            top, method = 1 - uniq / n, "trace replay"
        else:
            N, a = int(d["items"]), float(need(d, "zipf"))
            w = np.arange(1, N + 1, dtype=float) ** -a
            w, n, uniq = w / w.sum(), int(d.get("requests", 1_000_000)), N

            def hit(s):
                if s >= N:
                    return 1.0
                f = lambda T: (-np.expm1(-w * T)).sum() - s  # noqa: E731
                hi = 1.0
                while f(hi) < 0:
                    hi *= 2
                return float(w @ -np.expm1(-w * brentq(f, 0, hi)))

            sizes = [int(s) for s in d.get("sizes") or [max(1, int(N * f)) for f in (0.01, 0.05, 0.1, 0.25)]]
            rows = {str(s): {"LRU": hit(s), "most popular objects kept (upper limit)": float(w[:s].sum())} for s in sizes}
            top, method = 1.0, "Che approximation"
        sol: dict = {"hit_rates": rows}
        if d.get("target_hit_rate") is not None:
            goal = float(d["target_hit_rate"])
            if goal > top + 1e-12:
                return self.result({**sol, "size_for_target": None}, None, method, [f"No cache reaches {goal:.0%}: first requests always miss, so the limit is {top:.1%}."])
            lo, hi = 0, uniq
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if hit(mid) >= goal else (mid, hi)
            sol["size_for_target"] = hi
        if cm and cc:
            n0 = int(d.get("requests", n))
            grid = sorted({max(1, int(uniq * f)) for f in np.geomspace(1 / uniq, 1, 40)})
            cost = {s: cm * s + cc * n0 * (1 - hit(s)) for s in grid}
            s = min(cost, key=cost.get)
            sol["cheapest_size"], sol["cost"] = s, cost[s]
        if d.get("trace") is not None:
            mid = rows[str(sizes[len(sizes) // 2])]
            sol["best_policy"] = max(POLICIES, key=lambda k: mid[k])
        return self.result(sol, sol.get("size_for_target"), method, ["The model assumes independent requests; bursts and trends change the hit rate. Replay a real trace if you have one."] if d.get("trace") is None else [], requests=n, distinct=uniq)


@register
class TaskGraph(Problem):
    name = "task_graph"
    family = FAMILY
    summary = "Schedule dependent tasks on different processors, cores or build agents, with data transfer times (pipelines, CI, workflows)"
    fields = {"tasks": "{name: time, or {processor: time} if machines differ}", "processors": "[names] or a number", "edges": "[[before, after, transfer time if on different processors], ...]"}
    example = {"type": "task_graph", "processors": 2, "tasks": {"load": 3, "clean": 4, "train_a": 8, "train_b": 7, "plots": 2, "report": 2},
               "edges": [["load", "clean", 1], ["clean", "train_a", 2], ["clean", "train_b", 2], ["clean", "plots", 1], ["train_a", "report", 1], ["train_b", "report", 1], ["plots", "report", 0]]}

    def load(self, spec):
        import networkx as nx

        proc = need(spec, "processors")
        proc = [f"P{i + 1}" for i in range(proc)] if isinstance(proc, int) else list(proc)
        names, t = list(need(spec, "tasks")), []
        for k, v in spec["tasks"].items():
            if isinstance(v, dict) and not v:
                raise SpecError(f"{k} cannot run anywhere.")
            t.append([float(v.get(p, math.inf)) if isinstance(v, dict) else float(v) for p in proc])
        idx = {k: i for i, k in enumerate(names)}
        try:
            edges = [(idx[e[0]], idx[e[1]], float(e[2]) if len(e) > 2 else 0.0) for e in spec.get("edges") or []]
        except KeyError as err:
            raise SpecError(f"Unknown task {err}.") from err
        g = nx.DiGraph([(a, b) for a, b, _ in edges])
        g.add_nodes_from(range(len(names)))
        if not nx.is_directed_acyclic_graph(g):
            raise SpecError("The dependencies contain a cycle.")
        return {"n": names, "p": proc, "t": np.array(t), "e": edges, "order": list(nx.topological_sort(g))}

    def profile(self, d):
        low, end = d["t"].min(1), np.zeros(len(d["n"]))
        for i in d["order"]:
            end[i] = low[i] + max((end[a] for a, b, _ in d["e"] if b == i), default=0.0)
        return {"tasks": len(d["n"]), "processors": len(d["p"]), "critical_path": float(end.max()), "work_per_processor": float(low.sum() / len(d["p"])), "class": "NP-hard"}

    def heft(self, d):
        """Heterogeneous Earliest Finish Time with insertion."""
        t, finite = d["t"], np.where(np.isfinite(d["t"]), d["t"], np.nan)
        mean, rank = np.nanmean(finite, 1), np.zeros(len(d["n"]))
        share = 1 - 1 / len(d["p"])
        for i in reversed(d["order"]):
            rank[i] = mean[i] + max((c * share + rank[b] for a, b, c in d["e"] if a == i), default=0.0)
        busy, out = [[] for _ in d["p"]], [None] * len(d["n"])
        place = {i: k for k, i in enumerate(d["order"])}
        for i in sorted(range(len(rank)), key=lambda i: (-rank[i], place[i])):
            best = None
            for p in range(len(d["p"])):
                if not math.isfinite(t[i, p]):
                    continue
                ready = max((out[a][1] + t[a, out[a][0]] + (c if out[a][0] != p else 0) for a, b, c in d["e"] if b == i), default=0.0)
                s = ready
                for a, b in busy[p]:
                    if s + t[i, p] <= a + 1e-12:
                        break
                    s = max(s, b)
                if best is None or s + t[i, p] < best[0]:
                    best = (s + t[i, p], p, s)
            out[i] = [best[1], best[2]]
            busy[best[1]] = sorted(busy[best[1]] + [(best[2], best[0])])
        return out

    def steps(self, d, budget):
        def exact(ctx):
            solver, cp = cp_solver(ctx)
            m, t = cp.CpModel(), d["t"]
            scale = integer_scale(t[np.isfinite(t)], [c for *_, c in d["e"]] or [0])
            top = int(math.ceil(ctx.objective * scale)) + 1
            start, end, on, per = [], [], [], [[] for _ in d["p"]]
            for i in range(len(t)):
                s, e = m.new_int_var(0, top, ""), m.new_int_var(0, top, "")
                lits = {}
                for p in range(len(d["p"])):
                    if math.isfinite(t[i, p]):
                        lits[p] = m.new_bool_var("")
                        dur = int(floors(t[i, p], scale))
                        per[p].append(m.new_optional_interval_var(s, dur, e, lits[p], ""))
                m.add_exactly_one(lits.values())
                start.append(s), end.append(e), on.append(lits)
            for p in per:
                m.add_no_overlap(p)
            for a, b, c in d["e"]:
                m.add(start[b] >= end[a])
                lag = int(floors(c, scale))
                if lag:
                    for p, x in on[a].items():
                        m.add(start[b] >= end[a] + lag).only_enforce_if([x] + ([~on[b][p]] if p in on[b] else []))
            span = m.new_int_var(0, top, "")
            m.add_max_equality(span, end)
            m.minimize(span)
            for i, (p, s) in enumerate(ctx.incumbent):
                m.add_hint(start[i], int(s * scale))
                for q, x in on[i].items():
                    m.add_hint(x, int(p == q))
            whole = np.allclose(t[np.isfinite(t)] * scale, np.round(t[np.isfinite(t)] * scale), atol=1e-9, rtol=0)
            return cp_outcome(solver, solver.solve(m), cp, lambda: self.compact(d, [(next(p for p, x in on[i].items() if solver.value(x)), solver.value(start[i])) for i in range(len(t))]), scale, 0 if whole else 1e-9)

        return 3, [Step("HEFT list scheduling", "The standard heuristic for unequal processors.", lambda ctx: Outcome(self.heft(d)), 0.05),
                   Step("CP-SAT with transfer times", "Improves the plan and proves how good it is.", exact)]

    @staticmethod
    def compact(d, plan):
        """Rebuild exact start times from the assignment and the order (undoes rounding)."""
        t, out, free = d["t"], [None] * len(plan), [0.0] * len(d["p"])
        place = {i: k for k, i in enumerate(d["order"])}
        for i in sorted(range(len(plan)), key=lambda i: (plan[i][1], place[i])):
            p = plan[i][0]
            s = max([free[p]] + [out[a][1] + t[a, out[a][0]] + (c if out[a][0] != p else 0) for a, b, c in d["e"] if b == i])
            out[i] = [p, s]
            free[p] = s + t[i, p]
        return out

    def evaluate(self, d, plan):
        t, bad = d["t"], []
        end = [s + t[i, p] for i, (p, s) in enumerate(plan)]
        for a, b, c in d["e"]:
            if plan[b][1] < end[a] + (c if plan[a][0] != plan[b][0] else 0) - 1e-6:
                bad.append(f"{d['n'][b]} starts before its input from {d['n'][a]} arrives")
        for p in range(len(d["p"])):
            row = sorted((s, end[i]) for i, (q, s) in enumerate(plan) if q == p)
            if any(x[1] > y[0] + 1e-6 for x, y in zip(row, row[1:])):
                bad.append(f"{d['p'][p]} runs two tasks at once")
        return float(max(end)), bad

    def finish(self, d, result):
        if result.solution is not None:
            result.details["schedule"] = {p: [{"task": d["n"][i], "start": s, "end": s + d["t"][i, q]} for i, (q, s) in sorted(enumerate(result.solution), key=lambda r: r[1][1]) if q == k] for k, p in enumerate(d["p"])}
            result.details["speedup"] = float(d["t"].sum(0).min() / result.objective) if np.isfinite(d["t"].sum(0)).any() else None
            result.details["objective_meaning"] = "finish time of the last task"


@register
class RealTime(Analytic):
    name = "real_time"
    family = FAMILY
    summary = "Will periodic tasks always meet their deadlines on one processor? Exact response-time analysis (fixed priority) and EDF test"
    method = "response-time analysis"
    fields = {"tasks": "{name: {time: worst-case execution, period, deadline (default: period), jitter, blocking}}", "priorities": "[names, highest first] (default: deadline monotonic, which is optimal)", "switch_cost": "context switch time"}
    example = {"type": "real_time", "tasks": {"sensor": {"time": 1, "period": 4}, "control": {"time": 2, "period": 6}, "log": {"time": 3, "period": 13}}}

    @staticmethod
    def response(tasks, order):
        out = {}
        for k, name in enumerate(order):
            t = tasks[name]
            hp, r, limit = [tasks[h] for h in order[:k]], t["C"] + t["B"], t["D"] - t["J"]
            if sum(h["C"] / h["T"] for h in hp) + t["C"] / t["T"] > 1 + 1e-12:
                out[name] = math.inf
                continue
            while True:
                new = t["C"] + t["B"] + sum(math.ceil((r + h["J"]) / h["T"] - 1e-9) * h["C"] for h in hp)
                if new > limit + 1e-9 or abs(new - r) < 1e-12:
                    r = new
                    break
                r = new
            out[name] = r + t["J"] if r <= limit + 1e-9 else math.inf
        return out

    @staticmethod
    def edf(tasks):
        """Processor demand test. Returns the first time at which demand exceeds supply, or None."""
        U = sum(t["C"] / t["T"] for t in tasks.values())
        if U > 1 + 1e-12:
            return 0.0
        B = max(t["B"] for t in tasks.values())
        if all(t["D"] >= t["T"] and t["J"] == 0 for t in tasks.values()) and B == 0:
            return None
        busy = sum(t["C"] for t in tasks.values()) + B  # deadlines inside the first busy period are enough
        for _ in range(100_000):
            new = B + sum(math.ceil((busy + t["J"]) / t["T"] - 1e-9) * t["C"] for t in tasks.values())
            if new == busy:
                break
            busy = new
        points = sorted({k * t["T"] + t["D"] - t["J"] for t in tasks.values() for k in range(int(busy / t["T"]) + 1) if k * t["T"] + t["D"] - t["J"] <= busy})
        if len(points) > 500_000:
            raise SpecError("The busy period is too long to test every deadline.")
        for x in points:
            if B + sum(max(0, math.floor((x + t["J"] - t["D"]) / t["T"] + 1e-9) + 1) * t["C"] for t in tasks.values()) > x + 1e-9:
                return x
        return None

    def solve(self, data, budget, seed):
        cs, tasks = float(data.get("switch_cost", 0)), {}
        for k, v in need(data, "tasks").items():
            v = {"type": self.name, **v}
            tasks[k] = {"C": float(need(v, "time")) + 2 * cs, "T": float(need(v, "period")), "D": float(v.get("deadline") or v["period"]), "J": float(v.get("jitter", 0)), "B": float(v.get("blocking", 0))}
            if tasks[k]["D"] > tasks[k]["T"]:
                raise SpecError(f"{k}: deadlines longer than the period are not supported.")
        order = data.get("priorities") or sorted(tasks, key=lambda k: (tasks[k]["D"] - tasks[k]["J"], tasks[k]["T"]))
        if set(order) != set(tasks):
            raise SpecError("priorities must list every task once.")
        U, n = sum(t["C"] / t["T"] for t in tasks.values()), len(tasks)
        R, miss = self.response(tasks, order), self.edf(tasks)
        ok = all(math.isfinite(r) for r in R.values())
        fits = lambda k: all(math.isfinite(r) for r in self.response({a: {**t, "C": t["C"] * k, "B": t["B"] * k} for a, t in tasks.items()}, order).values())  # noqa: E731
        lo, hi = 0.0, 1 / U
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fits(mid) else (lo, mid)
        return self.answer({"fixed_priority_ok": ok, "edf_ok": miss is None, "worst_response": R}, U, objective_meaning="processor utilization", priority_order=order, late_tasks=[k for k, r in R.items() if not math.isfinite(r)],
                           edf_first_overload=miss, load_factor=lo, load_factor_meaning="all execution times can be multiplied by this and still fit (below 1: the processor must be faster)", liu_layland_bound=n * (2 ** (1 / n) - 1))


@register
class Scalability(Statistical):
    name = "scalability"
    family = FAMILY
    summary = "Fit measurements: throughput against load (Universal Scalability Law: peak, bottleneck) or run time against input size (complexity)"
    fields = {"load": "users, threads or nodes", "throughput": "measured throughput", "sizes": "alternative: input sizes", "times": "with sizes: run times", "predict": "loads or sizes to predict", "target": "with load: throughput needed"}
    example = {"type": "scalability", "load": [1, 2, 4, 8, 16, 32, 64], "throughput": [100, 192, 355, 610, 900, 1010, 880], "predict": [24, 128]}
    steps_text = (("least squares on competing laws", "Compared by corrected AIC, so extra parameters must earn their place."),)

    def load(self, spec):
        a, b = ("sizes", "times") if spec.get("sizes") is not None else ("load", "throughput")
        x = vector(need(spec, a), a, None, 1e-12)
        y = vector(need(spec, b), b, len(x), 1e-12)
        if len(x) < 4:
            raise SpecError("At least 4 measurements are needed.")
        return {"x": x, "y": y, "time": a == "sizes", "new": vector(spec.get("predict") or [], "predict"), "target": spec.get("target")}

    def solve(self, d, budget, seed):
        from scipy.optimize import least_squares

        x, y, n = d["x"], d["y"], len(d["x"])
        aicc = lambda r, k: n * math.log(max(float(r @ r), 1e-300) / n) + 2 * k + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else math.inf)  # noqa: E731
        if d["time"]:
            laws = {"O(1)": lambda v: v ** 0, "O(log n)": lambda v: np.log2(v + 1), "O(n)": lambda v: v, "O(n log n)": lambda v: v * np.log2(v + 1), "O(n^1.5)": lambda v: v ** 1.5, "O(n^2)": lambda v: v ** 2, "O(n^2 log n)": lambda v: v ** 2 * np.log2(v + 1), "O(n^3)": lambda v: v ** 3}
            fits = {}
            for k, f in laws.items():  # relative errors: long runs must not drown the short ones; overhead a >= 0
                r = least_squares(lambda p: (p[0] + p[1] * f(x)) / y - 1, [y.min() / 2, (y / f(x)).min()], bounds=(0, np.inf), x_scale=[y.min(), (y / f(x)).min()])
                fits[k] = (aicc(r.fun, 2), r.x, f)
            slope = float(np.polyfit(np.log(x), np.log(y), 1)[0])
            best = min(fits, key=lambda k: fits[k][0])
            p, f = fits[best][1:]
            close = [k for k in fits if fits[k][0] - fits[best][0] < 4]
            pred = {f"{v:g}": float(p[0] + p[1] * f(v)) for v in d["new"]}
            warn = [f"The data cannot separate {', '.join(close)}; measure larger sizes."] if len(close) > 1 else []
            warn += ["Predictions far beyond the measured sizes ignore cache and memory limits."] if len(d["new"]) and d["new"].max() > 10 * x.max() else []
            return self.result({"law": best, "predictions": pred}, None, "complexity fit", warn, overhead=p[0], coefficient=p[1], loglog_slope=slope, candidates=close)
        fit = least_squares(lambda p: p[0] * x / (1 + p[1] * (x - 1) + p[2] * x * (x - 1)) / y - 1, [y[0] / x[0], 0.05, 1e-3], bounds=(0, [np.inf, 1, np.inf]), x_scale=[y[0] / x[0], 0.05, 1e-3])
        lam, s, k = fit.x
        f = lambda v: lam * v / (1 + s * (v - 1) + k * v * (v - 1))  # noqa: E731
        peak = math.sqrt((1 - s) / k) if k > 1e-12 else math.inf
        sol = {"single_unit_throughput": lam, "contention": s, "coordination": k, "peak_load": peak, "peak_throughput": float(f(peak)) if math.isfinite(peak) else lam / s if s > 0 else None, "predictions": {f"{v:g}": float(f(v)) for v in d["new"]}}
        if d["target"] is not None:
            grid = np.arange(1, int(min(peak, 1e6)) + 1)
            hit = np.flatnonzero(f(grid) >= d["target"])
            sol["load_for_target"] = int(grid[hit[0]]) if len(hit) else None
        error = float(np.abs(fit.fun).mean())
        warn = [f"The law misses the measurements by {error:.0%} on average; check them for noise or a change of configuration."] if error > 0.1 else []
        if math.isfinite(peak) and peak > 2 * x.max():
            warn.append("The peak lies far outside the measured range; treat it as a rough guess.")
        limit = "work that cannot run in parallel (locks, a single database)" if s * max(1, x.max()) > k * x.max() ** 2 else "coordination between units (cache coherence, chatter between nodes)"
        return self.result(sol, sol["peak_throughput"], "Universal Scalability Law", warn, main_limit=limit, mean_error=error, parallel_share=1 - s)


@register
class LogicMinimize(Problem):
    name = "logic_minimize"
    family = FAMILY
    summary = "Smallest two-level logic circuit (sum of products) for a truth table with don't-cares; exact"
    fields = {"inputs": "[names], most significant first", "ones": "row numbers with output 1", "dont_care": "row numbers that never occur", "expression": "alternative to ones, e.g. 'a and (b or not c)'"}
    example = {"type": "logic_minimize", "inputs": ["a", "b", "c", "d"], "ones": [4, 8, 10, 11, 12, 15], "dont_care": [9, 14]}

    def load(self, spec):
        names = need(spec, "inputs")
        n = len(names)
        if n > 12:
            raise SpecError("At most 12 inputs.")
        if spec.get("expression"):
            from .constraint import Reader, parse

            tree = parse(spec["expression"])
            ones = [r for r in range(2 ** n) if Reader({k: bool(r >> (n - 1 - i) & 1) for i, k in enumerate(names)}).eval(tree)]
        else:
            ones = [int(v) for v in need(spec, "ones")]
        dc = {int(v) for v in spec.get("dont_care") or []}
        if any(not 0 <= v < 2 ** n for v in [*ones, *dc]):
            raise SpecError(f"Row numbers must lie in 0..{2 ** n - 1}.")
        return {"names": names, "n": n, "ones": sorted(set(ones) - dc), "dc": dc}

    def profile(self, d):
        return {"inputs": d["n"], "ones": len(d["ones"]), "class": "NP-hard (set cover over prime implicants)"}

    @staticmethod
    def primes(terms):
        level, out = {(t, 0) for t in terms}, set()
        while level:
            used, nxt = set(), set()
            by: dict = {}
            for v, mask in level:
                by.setdefault(mask, set()).add(v)
            for mask, vals in by.items():
                for v in vals:
                    bit = 1
                    while bit <= max(terms):
                        if not mask & bit and not v & bit and v | bit in vals:
                            nxt.add((v, mask | bit))
                            used |= {(v, mask), (v | bit, mask)}
                        bit <<= 1
            out |= level - used
            level = nxt
        return sorted(out)

    def steps(self, d, budget):
        def run(ctx):
            if not d["ones"]:
                return Outcome([], proven=True)
            pr = self.primes(d["ones"] + sorted(d["dc"]))
            b = Builder("min")
            for v, m in pr:
                b.var(f"{v}|{m}", 0, 1, True, self.price(d, (v, m)))
            for o in d["ones"]:
                b.row([(j, 1) for j, (v, m) in enumerate(pr) if o & ~m == v], lo=1)
            out, x = highs(b.build(), ctx.time_limit)
            out.solution = None if x is None else [list(pr[j]) for j in np.flatnonzero(x > 0.5)]
            out.note = f"{len(pr)} prime implicants"
            return out

        return 2, [Step("Quine-McCluskey + exact set cover", "All prime implicants, then the cheapest cover: fewest terms first, then fewest literals.", run)]

    @staticmethod
    def price(d, term):
        return 100 + d["n"] - bin(term[1]).count("1")

    def evaluate(self, d, sol):
        cover = lambda r: any(r & ~m == v for v, m in sol)  # noqa: E731
        ones = set(d["ones"])
        bad = [f"row {r} is wrong" for r in range(2 ** d["n"]) if r not in d["dc"] and cover(r) != (r in ones)][:5]
        return float(sum(self.price(d, t) for t in sol)), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        n, terms = d["n"], []
        for v, m in result.solution:
            lits = [("" if v >> (n - 1 - i) & 1 else "not ") + k for i, k in enumerate(d["names"]) if not m >> (n - 1 - i) & 1]
            terms.append(" and ".join(lits) or "true")
        result.details.update(expression=" or ".join(f"({t})" if " and " in t else t for t in terms) or "false", terms=len(terms), literals=sum(n - bin(m).count("1") for _, m in result.solution),
                              objective_meaning="100 x terms + literals", solution_format="[values, mask of inputs that do not matter]")


@register
class GraphPartition(Problem):
    name = "graph_partition"
    family = FAMILY
    summary = "Split a graph into balanced groups with few connections between them (services, database shards, circuit blocks, teams)"
    fields = {"edges": "[[a, b, weight], ...]", "parts": "number of groups (default 2)", "sizes": "{node: size} (default 1)", "imbalance": "allowed excess over the average, default 0.1", "apart": "pairs in different groups", "together": "pairs in the same group"}
    example = {"type": "graph_partition", "parts": 2, "edges": [["a", "b", 5], ["b", "c", 4], ["a", "c", 3], ["d", "e", 5], ["e", "f", 4], ["d", "f", 3], ["c", "d", 1], ["b", "e", 1]]}

    def load(self, spec):
        E = need(spec, "edges")
        names = list(dict.fromkeys([*(spec.get("sizes") or {}), *(v for e in E for v in e[:2])]))
        idx, k = {v: i for i, v in enumerate(names)}, int(spec.get("parts", 2))
        w = np.zeros((len(names),) * 2)
        for e in E:
            if e[0] != e[1]:
                w[idx[e[0]], idx[e[1]]] += float(e[2]) if len(e) > 2 else 1.0
        if (w < 0).any():
            raise SpecError("Weights must be >= 0.")
        w += w.T
        size = np.array([float((spec.get("sizes") or {}).get(v, 1)) for v in names])
        cap = max(size.sum() / k * (1 + float(spec.get("imbalance", 0.1))), size.max())
        if (size == 1).all():
            cap = max(cap, math.ceil(len(names) / k))
        pair = lambda key: [(idx[a], idx[b]) for a, b in spec.get(key) or []]  # noqa: E731
        return {"n": names, "k": k, "w": w, "s": size, "cap": cap, "apart": pair("apart"), "together": pair("together")}

    def profile(self, d):
        return {"nodes": len(d["n"]), "edges": int(np.count_nonzero(d["w"]) // 2), "parts": d["k"], "class": "NP-hard"}

    def steps(self, d, budget):
        n, k, w, s = len(d["n"]), d["k"], d["w"], d["s"]

        def search(ctx):
            """Tabu search over moves and swaps, with a penalty for overfull groups."""
            rng, end, best, value, runs = np.random.default_rng(ctx.seed), ctx.deadline(), None, math.inf, 0
            unit = max(1.0, w.sum() / max(1, n))
            while time.perf_counter() < end and runs < 60:
                runs += 1
                part = rng.permutation(np.arange(n) % k)
                link = np.array([w[:, part == p].sum(1) for p in range(k)]).T
                load, tabu = np.bincount(part, s, k), np.zeros((n, k), int)
                for it in range(200 + 20 * n):
                    over = np.maximum(load - d["cap"], 0)
                    after = np.maximum(load[None] + s[:, None] - d["cap"], 0) - over[None]
                    relief = np.maximum(load[part] - s - d["cap"], 0) - over[part]
                    delta = link[np.arange(n), part][:, None] - link + unit * (after + relief[:, None])
                    delta[np.arange(n), part] = np.inf
                    delta[tabu > it] = np.inf
                    i, p = divmod(int(np.argmin(delta + rng.random((n, k)) * 1e-9)), k)
                    if not np.isfinite(delta[i, p]):
                        continue
                    q = part[i]
                    link[:, q] -= w[:, i]
                    link[:, p] += w[:, i]
                    load[q] -= s[i]
                    load[p] += s[i]
                    part[i], tabu[i, q] = p, it + 5 + rng.integers(max(2, n // 5))
                    if (load <= d["cap"] + 1e-9).all():
                        cut = (w[part[:, None] != part[None]]).sum() / 2 if it % 10 == 0 or delta[i, p] <= 0 else math.inf
                        if cut < value - 1e-9 and not self.evaluate(d, part.tolist())[1]:
                            best, value = part.tolist(), cut
                    if time.perf_counter() > end:
                        break
            return Outcome(best, note=f"{runs} starts")

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            m, scale = cp.CpModel(), integer_scale(w)
            W = floors(w, scale)
            ss = integer_scale(s, [d["cap"]])
            x = [[m.new_bool_var("") for _ in range(k)] for _ in range(n)]
            for i in range(n):
                m.add_exactly_one(x[i])
                for p in range(i + 1, k):  # group numbers are interchangeable
                    m.add(x[i][p] == 0)
            for p in range(k):
                m.add(sum(int(math.floor(s[i] * ss + 1e-6)) * x[i][p] for i in range(n)) <= int(math.ceil(d["cap"] * ss - 1e-6)))
            for a, b in d["together"]:
                for p in range(k):
                    m.add(x[a][p] == x[b][p])
            for a, b in d["apart"]:
                for p in range(k):
                    m.add_at_most_one(x[a][p], x[b][p])
            cut = []
            for i, j in zip(*np.nonzero(np.triu(W))):
                c = m.new_bool_var("")
                for p in range(k):
                    m.add(c >= x[i][p] - x[j][p])
                    m.add(c >= x[j][p] - x[i][p])
                cut.append(int(W[i, j]) * c)
            m.minimize(sum(cut) if cut else 0)
            whole = np.allclose(w * scale, W, atol=1e-9, rtol=0)
            return cp_outcome(solver, solver.solve(m), cp, lambda: [next(p for p in range(k) if solver.value(x[i][p])) for i in range(n)], scale, 0 if whole else len(cut))

        steps = [Step("tabu search", "Moves nodes between groups and escapes local optima.", search, 0.3 if n <= 150 else 1.0)]
        if n <= 150 or d["apart"] or d["together"]:
            steps.append(Step("CP-SAT", "Proof or lower bound for moderate sizes.", exact))
        return 3 if len(steps) > 1 else 4, steps

    def evaluate(self, d, part):
        p = np.array(part)
        bad = ["a group is too large"] if (np.bincount(p, d["s"], d["k"]) > d["cap"] * (1 + 1e-9) + 1e-9).any() else []
        bad += ["nodes that must be apart are together" for a, b in d["apart"] if p[a] == p[b]] + ["nodes that must be together are apart" for a, b in d["together"] if p[a] != p[b]]
        return float(d["w"][p[:, None] != p[None]].sum() / 2), bad

    def finish(self, d, result):
        if result.solution is not None:
            p = np.array(result.solution)
            result.details.update(groups=[[d["n"][i] for i in np.flatnonzero(p == g)] for g in range(d["k"])], objective_meaning="weight of connections between groups", share_cut=result.objective / max(1e-12, d["w"].sum() / 2))


@register
class Traffic(LinearBacked):
    name = "multicommodity_flow"
    family = "network"
    summary = "Route several demands over shared links: lowest cost, or lowest peak utilization (traffic engineering); can also choose which links to build"
    fields = {"links": "[{from, to, capacity, cost (per unit), build_cost, both_ways}, ...]", "demands": "[{from, to, amount}, ...]", "goal": "cost | balance (minimize the highest link utilization)", "single_path": "true: a demand may not be split"}
    example = {"type": "multicommodity_flow", "goal": "balance", "links": [{"from": "A", "to": "B", "capacity": 10, "both_ways": True}, {"from": "B", "to": "C", "capacity": 10, "both_ways": True}, {"from": "A", "to": "C", "capacity": 5, "both_ways": True}],
               "demands": [{"from": "A", "to": "C", "amount": 6}, {"from": "A", "to": "B", "amount": 3}]}

    def load(self, spec):
        L, D = [], [(v["from"], v["to"], float(v["amount"])) for v in need(spec, "demands")]
        for v in need(spec, "links"):
            v = {"type": self.name, **v}
            for a, b in [(v["from"], v["to"])] + ([(v["to"], v["from"])] if v.get("both_ways") else []):
                L.append({"a": a, "b": b, "cap": float(need(v, "capacity")), "cost": float(v.get("cost", 0)), "build": float(v.get("build_cost", 0)), "pair": len(L) - 1 if (a, b) != (v["from"], v["to"]) else None})
        nodes = sorted({x for v in L for x in (v["a"], v["b"])})
        if any(a not in nodes or b not in nodes or a == b for a, b, _ in D):
            raise SpecError("Every demand needs two different nodes that have links.")
        if spec.get("goal", "cost") not in ("cost", "balance"):
            raise SpecError("goal must be cost or balance.")
        return {"L": L, "D": D, "N": nodes, "balance": spec.get("goal") == "balance", "single": bool(spec.get("single_path"))}

    def profile(self, d):
        hard = d["single"] or any(v["build"] for v in d["L"])
        return {"nodes": len(d["N"]), "links": len(d["L"]), "demands": len(d["D"]), "class": "NP-hard" if hard else "LP (polynomial)"}

    def to_model(self, d):
        b = Builder("min")
        top = b.var("peak", 0, np.inf if d["balance"] else 1, False, 1.0 if d["balance"] else 0.0)
        f = [[b.var(f"f[{k},{e}]", 0, 1, d["single"], (1e-6 if d["balance"] else v["cost"]) * q) for e, v in enumerate(d["L"])] for k, (_, _, q) in enumerate(d["D"])]
        for k, (s, t, _) in enumerate(d["D"]):
            for n in d["N"]:
                net = float(n == s) - float(n == t)
                b.row([(f[k][e], 1) for e, v in enumerate(d["L"]) if v["a"] == n] + [(f[k][e], -1) for e, v in enumerate(d["L"]) if v["b"] == n], net, net, f"flow of demand {k + 1} at {n}")
        y: dict = {}
        for e, v in enumerate(d["L"]):
            use = [(f[k][e], q) for k, (*_, q) in enumerate(d["D"])]
            b.row(use + [(top, -v["cap"])], hi=0, label=f"capacity {v['a']}-{v['b']}") if d["balance"] else b.row(use, hi=v["cap"], label=f"capacity {v['a']}-{v['b']}")
            if v["build"]:
                y[e] = y[v["pair"]] if v["pair"] is not None else b.var(f"build[{e}]", 0, 1, True, v["build"])
                for k in range(len(d["D"])):
                    b.row([(f[k][e], 1), (y[e], -1)], hi=0)
        return b.build()

    def decode(self, d, model, x):
        F = {n: v for n, v in zip(model.names, x)}
        return [[max(0.0, float(F[f"f[{k},{e}]"])) if F[f"f[{k},{e}]"] > 1e-9 else 0.0 for e in range(len(d["L"]))] for k in range(len(d["D"]))]

    def evaluate(self, d, sol):
        F, bad = np.array(sol), []
        q = np.array([v for *_, v in d["D"]])
        for k, (s, t, _) in enumerate(d["D"]):
            for n in d["N"]:
                net = sum(F[k, e] * ((v["a"] == n) - (v["b"] == n)) for e, v in enumerate(d["L"]))
                if abs(net - ((n == s) - (n == t))) > 1e-6:
                    bad.append(f"demand {k + 1} is lost at {n}")
        load, cap = q @ F, np.array([v["cap"] for v in d["L"]])
        if not d["balance"] and (load > cap * (1 + 1e-6) + 1e-6).any():
            bad.append("a link is overloaded")
        if d["single"] and (np.abs(F - np.round(F)) > 1e-6).any():
            bad.append("a demand is split")
        if d["balance"]:
            return float((load / np.maximum(cap, 1e-12)).max() + 1e-6 * load.sum()), bad
        built = {v["pair"] if v["pair"] is not None else e for e, v in enumerate(d["L"]) if load[e] > 1e-9 and v["build"]}
        return float(load @ [v["cost"] for v in d["L"]] + sum(d["L"][e]["build"] for e in built)), bad

    def finish(self, d, result):
        if result.status == "infeasible":
            result.details["smallest_fix"] = diagnose(self.to_model(d))
        if result.solution is None:
            return
        F = np.array(result.solution)
        load = np.array([v for *_, v in d["D"]]) @ F
        result.details.update(links=[{"link": f"{v['a']}->{v['b']}", "load": load[e], "utilization": load[e] / v["cap"] if v["cap"] else None} for e, v in enumerate(d["L"]) if load[e] > 1e-9],
                              routes=[{"demand": f"{s}->{t}", "shares": {f"{v['a']}->{v['b']}": F[k, e] for e, v in enumerate(d["L"]) if F[k, e] > 1e-9}} for k, (s, t, _) in enumerate(d["D"])],
                              solution_format="share of each demand on each link", objective_meaning="highest link utilization (a tiny cost for detours is added)" if d["balance"] else "total cost")
        if d["balance"] and result.objective > 1:
            result.warnings.append("The network cannot carry this traffic: the best possible peak utilization is above 100 %.")
