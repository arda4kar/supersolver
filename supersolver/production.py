"""Production and inventory planning: lot sizing, MRP, line balancing, rosters, (s,S) policies, cutting and 2-D packing."""
from __future__ import annotations

import math
import time

import numpy as np

from .analytic import Analytic, distribution
from .combinatorial import cp_outcome, cp_solver
from .core import Outcome, Problem, SpecError, Step, ceils, floors, integer_scale, need, register, vector
from .linear import Builder, LinearBacked, diagnose, highs

FAMILY = "production and inventory"


@register
class LotSizing(LinearBacked):
    name = "lot_sizing"
    family = FAMILY
    summary = "When and how much to produce or order over several periods: setup vs holding cost, capacity, overtime, backlog, many items"
    fields = {"items": "{name: {demand: [per period], setup_cost, holding_cost, unit_cost (number or per period), stock, final_stock, backlog_cost, unit_time, setup_time}}",
              "capacity": "time per period (number or list)", "overtime": "extra time per period", "overtime_cost": "per time unit"}
    example = {"type": "lot_sizing", "items": {"A": {"demand": [20, 50, 10, 50, 50, 10, 20, 40, 20, 30], "setup_cost": 100, "holding_cost": 1}}}

    def load(self, spec):
        items, T = {}, None
        for k, v in need(spec, "items").items():
            v = {"type": "lot_sizing", **v}
            dem = vector(need(v, "demand"), f"demand of {k}", T, 0)
            T = len(dem)
            stock, dem = float(v.get("stock", 0)), dem.copy()
            dem[-1] += float(v.get("final_stock", 0))
            gross = dem.copy()
            for t in range(T):  # opening stock covers the first demands
                use = min(stock, dem[t])
                dem[t], stock = dem[t] - use, stock - use
            c = v.get("unit_cost", 0)
            items[k] = {"net": dem, "gross": gross, "K": float(v.get("setup_cost", 0)), "h": float(need(v, "holding_cost")), "b": v.get("backlog_cost"),
                        "c": vector(c if isinstance(c, list) else [c] * T, "unit_cost", T), "a": float(v.get("unit_time", 1)), "s": float(v.get("setup_time", 0)),
                        "stock": float(v.get("stock", 0))}
        cap = spec.get("capacity")
        cap = None if cap is None else vector(cap if isinstance(cap, list) else [cap] * T, "capacity", T, 0)
        over = spec.get("overtime", 0)
        return {"items": items, "T": T, "cap": cap, "over": vector(over if isinstance(over, list) else [over] * T, "overtime", T, 0), "oc": float(spec.get("overtime_cost", 0))}

    def profile(self, d):
        return {"items": len(d["items"]), "periods": d["T"], "capacity": d["cap"] is not None,
                "class": "polynomial (dynamic program)" if self.easy(d) else "NP-hard (capacity links items and periods)"}

    @staticmethod
    def easy(d):
        return d["cap"] is None and all(v["b"] is None for v in d["items"].values())

    def steps(self, d, budget):
        if self.easy(d):
            return 1, [Step("Wagner-Whitin dynamic program", "Without capacity limits the items are independent and an exact recursion exists.", lambda ctx: Outcome(self.wagner(d), proven=True))]
        return super().steps(d, budget)

    def wagner(self, d):
        T, plan = d["T"], {}
        for k, v in d["items"].items():
            best, prev = [0.0] + [math.inf] * T, [0] * (T + 1)
            for t in range(1, T + 1):
                hold = 0.0
                for s in range(t, 0, -1):  # one lot in period s covers s..t
                    hold += sum(v["net"][s:t]) * v["h"] if s < t else 0.0
                    lot = v["net"][s - 1:t].sum()
                    cost = best[s - 1] + (v["K"] + v["c"][s - 1] * lot + hold if lot > 0 else 0.0)
                    if cost < best[t] - 1e-12:
                        best[t], prev[t] = cost, s
            x, t = np.zeros(T), T
            while t > 0:
                s = prev[t]
                x[s - 1] = v["net"][s - 1:t].sum()
                t = s - 1
            plan[k] = x.tolist()
        return plan

    def to_model(self, d):
        """Facility-location form: z[s,t] = share of the demand of period t made in period s. Its relaxation is much tighter than big-M."""
        b, T = Builder("min"), d["T"]
        use = [[] for _ in range(T)]
        for k, v in d["items"].items():
            y = [b.var(f"setup[{k},{s}]", 0, 1, True, v["K"]) for s in range(T)]
            for s in range(T):
                use[s].append((y[s], v["s"]))
            for t in range(T):
                q = v["net"][t]
                if q <= 0:
                    continue
                z = {}
                for s in range(T):
                    if s > t and v["b"] is None:
                        break
                    z[s] = b.var(f"z[{k},{s},{t}]", 0, 1, False, q * (v["c"][s] + (v["h"] * (t - s) if s <= t else float(v["b"]) * (s - t))))
                    b.row([(z[s], 1), (y[s], -1)], hi=0)
                    use[s].append((z[s], q * v["a"]))
                b.row([(j, 1) for j in z.values()], 1, 1, f"demand of {k} in period {t + 1}")
        if d["cap"] is not None:
            for s in range(T):
                o = b.var(f"overtime[{s}]", 0, d["over"][s], False, d["oc"])
                b.row(use[s] + [(o, -1)], hi=d["cap"][s], label=f"capacity in period {s + 1}")
        return b.build()

    def decode(self, d, model, x):
        out = {k: np.zeros(d["T"]) for k in d["items"]}
        for name, v in zip(model.names, x):
            if name.startswith("z[") and v > 1e-9:
                k, s, t = name[2:-1].rsplit(",", 2)
                out[k][int(s)] += v * d["items"][k]["net"][int(t)]
        return {k: np.round(v, 9).tolist() for k, v in out.items()}

    def evaluate(self, d, plan):
        total, bad, T = 0.0, [], d["T"]
        load = np.zeros(T)
        for k, v in d["items"].items():
            x = np.array(plan[k])
            stock = v["stock"] + np.cumsum(x) - np.cumsum(v["gross"])
            base = np.maximum(v["stock"] - np.cumsum(v["gross"]), 0)  # stock that was there anyway costs the same in every plan
            tol = 1e-6 * max(1.0, v["gross"].sum())
            if (x < -tol).any() or (v["b"] is None and (stock < -tol).any()) or stock[-1] < -tol:
                bad.append(f"demand of {k} not met")
            made = x > tol
            total += v["K"] * made.sum() + v["c"] @ x + v["h"] * (np.maximum(stock, 0) - base).sum() + float(v["b"] or 0) * np.maximum(-stock, 0).sum()
            load += v["a"] * x + v["s"] * made
        if d["cap"] is not None:
            extra = np.maximum(load - d["cap"], 0)
            total += d["oc"] * extra.sum()
            if (extra > d["over"] + 1e-6 * (1 + d["cap"])).any():
                bad.append("capacity exceeded")
        return float(total), bad

    def finish(self, d, result):
        if result.status == "infeasible":
            result.details["smallest_fix"] = diagnose(self.to_model(d))
        if result.solution is not None:
            result.details["stock"] = {k: v["stock"] + np.cumsum(result.solution[k]) - np.cumsum(v["gross"]) for k, v in d["items"].items()}
            result.details["cost_note"] = "holding cost of the opening stock is left out because no decision can change it"


@register
class MRP(Analytic):
    name = "mrp"
    family = FAMILY
    summary = "Material requirements planning: explodes a bill of materials into dated order releases for every part"
    method = "MRP explosion by low-level code"
    fields = {"demand": "{end item: [per period]}", "bom": "{parent: {component: quantity}}",
              "items": "{name: {lead_time (periods), stock, safety_stock, receipts: {period: quantity}, lot: 'L4L' | number (multiple of) | {min: q} | {periods: n} | {setup_cost, holding_cost}}}"}
    example = {"type": "mrp", "demand": {"table": [0, 0, 0, 40, 0, 60]}, "bom": {"table": {"top": 1, "leg": 4}, "leg": {"wood": 2}},
               "items": {"table": {"lead_time": 1, "stock": 10}, "top": {"lead_time": 2}, "leg": {"lead_time": 1, "stock": 50, "lot": 100}, "wood": {"lead_time": 1, "receipts": {"1": 100}}}}

    def solve(self, data, budget, seed):
        import networkx as nx

        dem, bom, info = need(data, "demand"), data.get("bom") or {}, data.get("items") or {}
        g = nx.DiGraph([(a, b) for a, row in bom.items() for b in row])
        g.add_nodes_from(dem)
        if not nx.is_directed_acyclic_graph(g):
            raise SpecError(f"The bill of materials contains a cycle: {' -> '.join(e[0] for e in nx.find_cycle(g))}.")
        T = max(len(v) for v in dem.values())
        gross = {k: np.zeros(T) for k in g}
        for k, v in dem.items():
            gross[k][:len(v)] += vector(v, f"demand of {k}", None, 0)
        out, late = {}, []
        for k in nx.topological_sort(g):
            it = info.get(k, {})
            L, safe, stock, rec = int(it.get("lead_time", 0)), float(it.get("safety_stock", 0)), float(it.get("stock", 0)), np.zeros(T)
            for t, q in (it.get("receipts") or {}).items():
                rec[int(t) - 1] += float(q)
            net, s = np.zeros(T), stock
            for t in range(T):
                s += rec[t] - gross[k][t]
                if s < safe - 1e-9:
                    net[t], s = safe - s, safe
            due = self.lots(net, it.get("lot", "L4L"), k)
            release, urgent = np.zeros(T), 0.0
            for t in np.flatnonzero(due > 0):
                if t - L >= 0:
                    release[t - L] += due[t]
                else:
                    urgent += due[t]
                    release[0] += due[t]
                    late.append(f"{k}: {due[t]:g} needed in period {t + 1} should have been ordered {L - t} period(s) before the plan starts")
            level = stock + np.cumsum(rec + due - gross[k])
            out[k] = {"gross": gross[k], "net": net, "due": due, "release": release, "stock": level}
            for child, q in bom.get(k, {}).items():
                gross[child] += float(q) * release
        return self.answer({k: v["release"] for k, v in out.items()}, None, table=out, periods=f"1..{T}; release = when to place the order", late_orders=late,
                           warnings=["Some orders are already late: expedite them or move the demand."] if late else [])

    @staticmethod
    def lots(net, rule, name):
        T, out = len(net), np.zeros(len(net))
        if rule == "L4L":
            return net.copy()
        if isinstance(rule, dict) and "setup_cost" in rule:
            d = LotSizing().load({"type": "lot_sizing", "items": {"x": {"demand": net.tolist(), **rule}}})
            return np.array(LotSizing().wagner(d)["x"])
        if isinstance(rule, dict) and "periods" in rule:
            t = 0
            while t < T:
                if net[t] > 0:
                    out[t] = net[t:t + int(rule["periods"])].sum()
                    t += int(rule["periods"])
                else:
                    t += 1
            return out
        if not isinstance(rule, (int, float, dict)) or (isinstance(rule, dict) and "min" not in rule):
            raise SpecError(f"Unknown lot rule for {name}: {rule!r}.")
        spare = 0.0
        for t in range(T):
            want = net[t] - spare
            spare = max(0.0, -want)
            if want > 1e-9:
                out[t] = max(want, float(rule["min"])) if isinstance(rule, dict) else math.ceil(want / rule - 1e-9) * rule
                spare = out[t] - want
        return out


@register
class LineBalancing(Problem):
    name = "line_balancing"
    family = FAMILY
    summary = "Assembly line balancing: fewest stations for a cycle time, or the shortest cycle for a number of stations"
    fields = {"tasks": "{name: time}", "precedence": "[[before, after], ...]", "cycle_time": "takt time: minimizes stations", "stations": "alternative: minimizes the cycle time",
              "available_time": "with output: cycle time = available_time / output", "output": "units needed in available_time",
              "together": "pairs on the same station", "apart": "pairs on different stations"}
    example = {"type": "line_balancing", "tasks": {"A": 5, "B": 3, "C": 4, "D": 3, "E": 6, "F": 5, "G": 2},
               "precedence": [["A", "B"], ["A", "C"], ["B", "D"], ["B", "E"], ["C", "E"], ["C", "F"], ["D", "G"], ["E", "G"]], "cycle_time": 10}

    def load(self, spec):
        import networkx as nx

        tasks = need(spec, "tasks")
        names, idx = list(tasks), {k: i for i, k in enumerate(tasks)}
        pairs = lambda key: [(idx[a], idx[b]) for a, b in spec.get(key) or []]  # noqa: E731
        try:
            prec, same, apart = pairs("precedence"), pairs("together"), pairs("apart")
        except KeyError as err:
            raise SpecError(f"Unknown task {err}.") from err
        g = nx.DiGraph(prec)
        g.add_nodes_from(range(len(names)))
        if not nx.is_directed_acyclic_graph(g):
            raise SpecError("The precedence relations contain a cycle.")
        t = vector(list(tasks.values()), "tasks", minimum=0)
        cycle = spec.get("cycle_time")
        if cycle is None and spec.get("output"):
            cycle = float(need(spec, "available_time")) / float(spec["output"])
        if (cycle is None) == (spec.get("stations") is None):
            raise SpecError("Give either cycle_time (or available_time and output) or stations.")
        if cycle is not None and t.max() > cycle + 1e-9:
            raise SpecError(f"Task {names[int(t.argmax())]} takes {t.max():g}, longer than the cycle time {cycle:g}: split it or duplicate the station.")
        return {"names": names, "t": t, "prec": prec, "same": same, "apart": apart, "C": None if cycle is None else float(cycle), "m": spec.get("stations"),
                "order": list(nx.topological_sort(g)), "after": {i: nx.descendants(g, i) for i in g}, "before": {i: nx.ancestors(g, i) for i in g}}

    def profile(self, d):
        low = math.ceil(d["t"].sum() / d["C"] - 1e-9) if d["C"] else max(d["t"].max(), d["t"].sum() / d["m"])
        return {"tasks": len(d["t"]), "simple_bound": low, "class": "NP-hard"}

    def rpw(self, d, C):
        """Ranked positional weight rule."""
        w = [d["t"][i] + d["t"][list(d["after"][i])].sum() for i in range(len(d["t"]))]
        left, st, k, load = set(range(len(w))), {}, 0, 0.0
        while left:
            ready = [i for i in left if not d["before"][i] & left and load + d["t"][i] <= C + 1e-9]
            if ready:
                i = max(ready, key=lambda j: w[j])
                st[i], load = k, load + d["t"][i]
                left.remove(i)
            else:
                k, load = k + 1, 0.0
        return [st[i] for i in range(len(w))]

    def steps(self, d, budget):
        def rule(ctx):
            if d["C"]:
                return Outcome(self.rpw(d, d["C"]))
            low, high = max(d["t"].max(), d["t"].sum() / d["m"]), d["t"].sum()
            for _ in range(40):
                mid = (low + high) / 2
                low, high = (low, mid) if max(self.rpw(d, mid)) < d["m"] else (mid, high)
            return Outcome(self.rpw(d, high))

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            m, n = cp.CpModel(), len(d["t"])
            scale = integer_scale(d["t"], [d["C"] or 0])
            t = floors(d["t"], scale)
            top = max(ctx.incumbent) + 1 if ctx.incumbent and d["C"] else d["m"] or n
            x = [[m.new_bool_var("") for _ in range(top)] for _ in range(n)]
            st = [m.new_int_var(0, top - 1, "") for _ in range(n)]
            for i in range(n):
                m.add_exactly_one(x[i])
                m.add(st[i] == sum(k * v for k, v in enumerate(x[i])))
                if d["C"]:  # earliest and latest station from the work that must come before or after
                    C = int(ceils(d["C"], scale))
                    m.add(st[i] >= max(0, -(-int(t[i] + t[list(d["before"][i])].sum()) // C) - 1))
            for a, b in d["prec"]:
                m.add(st[a] <= st[b])
            for a, b in d["same"]:
                m.add(st[a] == st[b])
            for a, b in d["apart"]:
                m.add(st[a] != st[b])
            if d["C"]:
                last = m.new_int_var(0, top - 1, "")
                m.add_max_equality(last, st)
                for k in range(top):
                    m.add(sum(int(t[i]) * x[i][k] for i in range(n)) <= C)
                m.add((last + 1) * C >= int(t.sum()))
                m.minimize(last + 1)
                done = lambda: [solver.value(s) for s in st]  # noqa: E731
                if ctx.incumbent:
                    for i, k in enumerate(ctx.incumbent):
                        m.add_hint(st[i], k)
                return cp_outcome(solver, solver.solve(m), cp, done)
            load = m.new_int_var(int(max(t.max(), -(-int(t.sum()) // top))), int(t.sum()), "")
            for k in range(top):
                m.add(sum(int(t[i]) * x[i][k] for i in range(n)) <= load)
            m.minimize(load)
            slack = 0 if np.allclose(d["t"] * scale, t, atol=1e-9, rtol=0) else float(n)
            return cp_outcome(solver, solver.solve(m), cp, lambda: [solver.value(s) for s in st], scale, slack)

        return 3, [Step("ranked positional weight", "Classic rule, instant start.", rule, 0.05),
                   Step("CP-SAT assignment", "Constraint programming beats integer programming on this problem and can prove the minimum.", exact)]

    def evaluate(self, d, st):
        n = max(st) + 1
        load = np.bincount(st, weights=d["t"], minlength=n)
        bad = [f"{d['names'][a]} must come before {d['names'][b]}" for a, b in d["prec"] if st[a] > st[b]]
        bad += ["tasks that belong together are split" for a, b in d["same"] if st[a] != st[b]] + ["tasks that must be apart share a station" for a, b in d["apart"] if st[a] == st[b]]
        if d["C"]:
            if load.max() > d["C"] * (1 + 1e-9) + 1e-9:
                bad.append("cycle time exceeded")
            return float(n), bad
        if n > d["m"]:
            bad.append("too many stations")
        return float(load.max()), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        st, n = result.solution, max(result.solution) + 1
        load = np.bincount(st, weights=d["t"], minlength=n)
        C = d["C"] or load.max()
        result.details.update(stations=[{"tasks": [d["names"][i] for i in d["order"] if st[i] == k], "time": load[k], "idle": C - load[k]} for k in range(n)],
                              cycle_time=C, efficiency=d["t"].sum() / (n * C), smoothness_index=math.sqrt(((load.max() - load) ** 2).sum()))


@register
class Roster(Problem):
    name = "roster"
    family = FAMILY
    summary = "Shift roster for staff: coverage, rest rules, limits on consecutive days, skills, days off, wishes and fairness"
    fields = {"employees": "[names] or {name: {max_shifts, min_shifts, off: [days], skills: [shifts allowed], wishes: {'day,shift': points}}}", "days": "number of days",
              "shifts": "[names], e.g. ['day', 'night']", "demand": "{shift: number or list per day}", "forbidden": "[[shift, next day's shift], ...], e.g. [['night', 'day']]",
              "max_consecutive": "working days in a row", "min_consecutive_off": "shortest block of days off", "max_shifts": "per employee (default)", "min_shifts": "per employee (default)",
              "shortage_cost": "price of one missing person (default 1000; makes an impossible demand visible instead of infeasible)", "fairness": "weight on max - min shifts (default 1)",
              "first_weekday": "0 = Monday; needed for complete_weekends", "complete_weekends": "true: work both weekend days or neither"}
    example = {"type": "roster", "employees": ["Ada", "Ben", "Cem", "Dea", "Eli"], "days": 7, "shifts": ["day", "night"], "demand": {"day": 2, "night": 1},
               "forbidden": [["night", "day"]], "max_consecutive": 5, "max_shifts": 5}

    def load(self, spec):
        emp = need(spec, "employees")
        emp = {k: {} for k in emp} if isinstance(emp, list) else emp
        D, S, dem = int(need(spec, "days")), list(need(spec, "shifts")), need(spec, "demand")
        if set(dem) - set(S):
            raise SpecError("demand names an unknown shift.")
        need_ = np.array([vector(v if isinstance(v, list) else [v] * D, f"demand of {s}", D, 0) for s, v in ((s, dem.get(s, 0)) for s in S)]).astype(int)
        return {"emp": emp, "names": list(emp), "D": D, "S": S, "need": need_, "bad": [(S.index(a), S.index(b)) for a, b in spec.get("forbidden") or []],
                "run": spec.get("max_consecutive"), "rest": spec.get("min_consecutive_off"), "max": spec.get("max_shifts", D), "min": spec.get("min_shifts", 0),
                "short": int(spec.get("shortage_cost", 1000)), "fair": int(spec.get("fairness", 1)), "first": spec.get("first_weekday"), "weekend": bool(spec.get("complete_weekends"))}

    def profile(self, d):
        return {"employees": len(d["emp"]), "days": d["D"], "shifts": len(d["S"]), "person_shifts_needed": int(d["need"].sum()), "class": "NP-hard"}

    def limits(self, d, k):
        e = d["emp"][k]
        return int(e.get("min_shifts", d["min"])), int(e.get("max_shifts", d["max"])), {int(x) - 1 for x in e.get("off") or []}, e.get("skills")

    @staticmethod
    def wishes(d, k):
        for key, w in (d["emp"][k].get("wishes") or {}).items():
            day, shift = key.split(",")
            yield int(day) - 1, d["S"].index(shift.strip()), int(w)

    def weekends(self, d):
        return [t for t in range(d["D"] - 1) if (t + int(d["first"] or 0)) % 7 == 5] if d["weekend"] else []

    def steps(self, d, budget):
        def run(ctx):
            solver, cp = cp_solver(ctx)
            m, N, D, S = cp.CpModel(), len(d["names"]), d["D"], len(d["S"])
            x = [[[m.new_bool_var("") for _ in range(S)] for _ in range(D)] for _ in range(N)]
            on = [[sum(x[n][t]) for t in range(D)] for n in range(N)]
            cost, totals = [], []
            for n, k in enumerate(d["names"]):
                low, high, off, skills = self.limits(d, k)
                for t in range(D):
                    m.add_at_most_one(x[n][t])
                    for s in range(S):
                        if t in off or (skills is not None and d["S"][s] not in skills):
                            m.add(x[n][t][s] == 0)
                    if t + 1 < D:
                        for a, b in d["bad"]:
                            m.add_at_most_one(x[n][t][a], x[n][t + 1][b])
                if d["run"]:
                    for t in range(D - int(d["run"])):
                        m.add(sum(on[n][t:t + int(d["run"]) + 1]) <= int(d["run"]))
                for size in range(1, int(d["rest"] or 1)):  # no block of days off shorter than required
                    for t in range(1, D - size):
                        m.add(on[n][t - 1] + on[n][t + size] - sum(on[n][t:t + size]) <= 1)
                for t in self.weekends(d):
                    m.add(on[n][t] == on[n][t + 1])
                total = m.new_int_var(low, high, "")
                m.add(total == sum(on[n]))
                totals.append(total)
                cost += [-w * x[n][t][s] for t, s, w in self.wishes(d, k)]
            for s in range(S):
                for t in range(D):
                    q = int(d["need"][s, t])
                    miss = m.new_int_var(0, q, "")
                    m.add(sum(x[n][t][s] for n in range(N)) + miss >= q)
                    m.add(sum(x[n][t][s] for n in range(N)) <= q)
                    cost.append(d["short"] * miss)
            top, bottom = m.new_int_var(0, D, ""), m.new_int_var(0, D, "")
            m.add_max_equality(top, totals)
            m.add_min_equality(bottom, totals)
            m.minimize(sum(cost) + d["fair"] * (top - bottom))
            status = solver.solve(m)
            return cp_outcome(solver, status, cp, lambda: {k: [next((d["S"][s] for s in range(S) if solver.value(x[n][t][s])), "-") for t in range(D)] for n, k in enumerate(d["names"])})

        return 2, [Step("CP-SAT", "Rostering rules are logical, which suits constraint programming; missing people are priced so that a plan always appears.", run)]

    def evaluate(self, d, plan):
        bad, cost, count, totals = [], 0, np.zeros_like(d["need"]), []
        for k in d["names"]:
            row = [d["S"].index(v) if v != "-" else None for v in plan[k]]
            low, high, off, skills = self.limits(d, k)
            work = [v is not None for v in row]
            totals.append(sum(work))
            if not low <= sum(work) <= high:
                bad.append(f"{k}: {sum(work)} shifts outside [{low}, {high}]")
            for t, v in enumerate(row):
                if v is None:
                    continue
                count[v, t] += 1
                if t in off or (skills is not None and d["S"][v] not in skills):
                    bad.append(f"{k} cannot work {d['S'][v]} on day {t + 1}")
                if t + 1 < d["D"] and (v, row[t + 1]) in d["bad"]:
                    bad.append(f"{k}: forbidden sequence on day {t + 1}")
            text = "".join("w" if w else "o" for w in work)
            if d["run"] and "w" * (int(d["run"]) + 1) in text:
                bad.append(f"{k}: too many days in a row")
            if any("w" + "o" * s + "w" in text for s in range(1, int(d["rest"] or 1))):
                bad.append(f"{k}: rest block too short")
            if any(work[t] != work[t + 1] for t in self.weekends(d)):
                bad.append(f"{k}: split weekend")
            cost -= sum(w for t, s, w in self.wishes(d, k) if row[t] == s)
        if (count > d["need"]).any():
            bad.append("more people than needed on a shift")
        return float(cost + d["short"] * np.maximum(d["need"] - count, 0).sum() + d["fair"] * (max(totals) - min(totals))), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        count = np.zeros_like(d["need"])
        for row in result.solution.values():
            for t, v in enumerate(row):
                if v != "-":
                    count[d["S"].index(v), t] += 1
        miss = d["need"] - count
        gaps = [f"day {t + 1}, {d['S'][s]}: {miss[s, t]} missing" for s, t in zip(*np.nonzero(miss > 0))]
        result.details.update(shifts_per_person={k: sum(v != "-" for v in row) for k, row in result.solution.items()}, missing=gaps, objective_meaning="shortage cost + unfairness - fulfilled wishes")
        if gaps:
            result.warnings.append("The staff cannot cover the demand under these rules; see missing.")


@register
class InventoryPolicy(Analytic):
    name = "inventory_policy"
    family = FAMILY
    summary = "Optimal (s, S) policy with random demand, periodic review and lead time: reorder at or below s, fill up to S"
    method = "Zheng-Federgruen algorithm"
    fields = {"demand": "demand per period: {dist: ...} or a list of past values", "order_cost": "fixed cost per order", "holding_cost": "per unit and period",
              "shortage_cost": "per unit backordered and period", "lead_time": "whole periods (default 0)"}
    example = {"type": "inventory_policy", "demand": {"dist": "poisson", "mean": 10}, "order_cost": 64, "holding_cost": 1, "shortage_cost": 9, "lead_time": 0}

    @staticmethod
    def pmf(info):
        if isinstance(info, list):
            x = np.round(vector(info, "demand", minimum=0)).astype(int)
            return np.bincount(x) / len(x)
        d = distribution(info)
        top = int(math.ceil(d.ppf(1 - 1e-10))) + 1
        if top > 20_000:
            raise SpecError("Demand is too large for unit steps; express it in boxes or pallets.")
        k = np.arange(top + 1)
        p = d.pmf(k) if hasattr(d.dist, "pmf") else np.diff(np.r_[0.0, d.cdf(k + 0.5)])
        return p / p.sum()

    @staticmethod
    def tables(p, h, b, L):
        """G(y): expected holding and shortage cost of one period when the inventory position is y. Returns (G, offset)."""
        total = p
        for _ in range(L):
            total = np.convolve(total, p)
        n, mean = len(total), float(np.arange(len(total)) @ total)
        y = np.arange(-n, 2 * n)
        cdf = np.cumsum(total)
        left = np.r_[np.zeros(n), np.cumsum(np.r_[0.0, cdf[:-1]]), (np.arange(n, 2 * n) - mean)]  # E[(y - D)+]
        return h * left + b * (left + mean - y), -n

    def solve(self, data, budget, seed):
        K, h, b, L = (float(need(data, k)) for k in ("order_cost", "holding_cost", "shortage_cost")), None, None, int(data.get("lead_time", 0))
        K, h, b = K
        if h <= 0 or b <= 0 or K < 0:
            raise SpecError("holding_cost and shortage_cost must be positive, order_cost >= 0.")
        p = self.pmf(need(data, "demand"))
        if p[0] >= 1 - 1e-12:
            raise SpecError("Demand is always zero.")
        G, off = self.tables(p, h, b, L)
        g = lambda y: G[y - off] if off <= y < off + len(G) else (G[-1] + h * (y - off - len(G) + 1) if y >= off else G[0] + b * (off - y))  # noqa: E731
        m, M = [1 / (1 - p[0])], [0.0]  # renewal density and its running sum
        def extend(j):
            while len(M) <= j:
                k = len(m)
                m.append(sum(p[i] * m[k - i] for i in range(1, min(k, len(p) - 1) + 1)) / (1 - p[0]))
                M.append(M[-1] + m[k - 1])
        def cost(s, S):
            extend(S - s)
            return (K + sum(m[j] * g(S - j) for j in range(S - s))) / M[S - s]
        ystar = int(np.argmin(G)) + off
        s = ystar - 1
        while cost(s, ystar) > g(s):
            s -= 1
        s0, S0 = s, ystar
        c0, S = cost(s0, S0), ystar + 1
        while g(S) <= c0:
            c = cost(s0, S)
            if c < c0:
                S0 = S
                while cost(s0, S0) <= g(s0 + 1):
                    s0 += 1
                c0 = cost(s0, S0)
            S += 1
        mean = float(np.arange(len(p)) @ p)
        sm = math.sqrt(2 * K * mean / h) if K else 0
        return self.answer({"s": s0, "S": S0}, c0, "optimal", objective_meaning="long-run cost per period", rule=f"when the inventory position (on hand + on order - backorders) is {s0} or less, order up to {S0}",
                           mean_time_between_orders=M[S0 - s0], eoq_for_comparison=sm, demand_mean=mean)


def close_patterns(W, cap, room, groups, dual, fee, slack, end, limit=300_000):
    """All maximal patterns of one node type whose reduced cost is at most slack, or None if there are too many."""
    m, R = len(room), range(len(W))
    order = sorted((i for i in range(m) if room[i] > 0), key=lambda i: -max((W[r, i] / cap[r] for r in R if cap[r] > 0), default=0))
    size, tol = [[float(W[r, i]) for r in R] for i in range(m)], [1e-9 * (1 + c) for c in cap]
    member = [[g for g, v in enumerate(groups) if i in v] for i in range(m)]
    worth = [[0.0] * (len(order) + 1) for _ in R]  # best dual value per unit of a resource among the items still to come
    free = [0.0] * (len(order) + 1)
    for k in range(len(order) - 1, -1, -1):
        i = order[k]
        free[k] = free[k + 1] + dual[i] * room[i]
        for r in R:
            worth[r][k] = max(worth[r][k + 1], dual[i] / size[i][r] if size[i][r] > 0 else math.inf if dual[i] > 0 else 0.0)
    found, p, used, seen = [], [0] * m, [0] * len(groups), 0

    def fits(i, rem):
        return p[i] < room[i] and all(size[i][r] <= rem[r] + tol[r] for r in R) and not any(used[g] for g in member[i])

    def go(k, rem, value):
        nonlocal seen
        seen += 1
        if seen > limit or (seen % 2000 == 0 and time.perf_counter() > end):
            return False
        more = min([free[k], *(max(0.0, rem[r]) * worth[r][k] if worth[r][k] < math.inf else math.inf for r in R)])
        if fee - value - more > slack:
            return True
        if k == len(order):
            if not any(fits(i, rem) for i in order):
                found.append(np.array(p))
            return True
        i, top = order[k], 0
        if not any(used[g] for g in member[i]):
            top = min([int(room[i]), *([1] if member[i] else []), *(math.floor((rem[r] + tol[r]) / size[i][r]) for r in R if size[i][r] > 0)])
        for n in range(top, -1, -1):
            p[i] = n
            for g in member[i]:
                used[g] += n
            ok = go(k + 1, [rem[r] - n * size[i][r] for r in R], value + n * dual[i])
            for g in member[i]:
                used[g] -= n
            p[i] = 0
            if not ok:
                return False
        return True

    return found if go(0, [float(c) for c in cap], 0.0) else None


def pattern_packing(W, q, nodes, ctx, groups=()) -> Outcome:
    """Column generation for cutting and vector packing, closed by reduced-cost enumeration of the remaining patterns.

    W[r, i]: use of resource r by item type i; q[i]: copies; nodes: (capacity vector, cost, available or None);
    groups: lists of item types of which one node may hold at most one piece. Solution: [[node type, pieces per item type, count], ...].
    """
    from scipy.optimize import linprog

    end, m = ctx.deadline(), len(q)
    limited = [s for s, v in enumerate(nodes) if v[2] is not None]
    room = np.array([[min(q[i], math.floor(min((cap[r] + 1e-9) / W[r, i] if W[r, i] > 0 else math.inf for r in range(len(W))) if W[:, i].any() else q[i])) for i in range(m)] for cap, _, _ in nodes], int)
    for g in groups:
        room[:, list(g)] = np.minimum(room[:, list(g)], 1)
    cols = [(s, np.eye(m, dtype=int)[i] * room[s, i]) for s in range(len(nodes)) for i in range(m) if room[s, i] > 0]
    if ctx.incumbent:
        cols += [(s, np.array(p)) for s, p, _ in ctx.incumbent]
    big, bound = 1e4 * max(v[1] for v in nodes), -math.inf
    while True:
        A = np.array([np.r_[-p, [1.0 if s == k else 0.0 for k in limited]] for s, p in cols]).T
        A = np.c_[A, np.r_[-np.eye(m), np.zeros((len(limited), m))]]  # missing pieces, at a prohibitive price
        c = np.r_[[nodes[s][1] for s, _ in cols], np.full(m, big)]
        r = linprog(c, A, np.r_[-q, [nodes[k][2] for k in limited]].astype(float), method="highs")
        dual = -r.ineqlin.marginals
        fresh, low = [], r.fun
        for s, (cap, cost, count) in enumerate(nodes):
            b = Builder("max")
            for i in range(m):
                b.var(str(i), 0, room[s, i], True, max(0.0, dual[i]))
            for row, limit in zip(W, cap):
                b.row(enumerate(row), hi=limit)
            for g in groups:
                b.row([(i, 1) for i in g], hi=1)
            out, x = highs(b.build(), max(0.2, end - time.perf_counter()))
            if x is None or out.bound is None:
                low = -math.inf
                continue
            fee = cost + (dual[m + limited.index(s)] if s in limited else 0.0)
            low -= max(0.0, out.bound - fee) * (count if count is not None else int(q.sum()))
            if float(np.maximum(dual[:m], 0) @ x) - fee > 1e-7 * max(1, cost):
                fresh.append((s, x.astype(int)))
        bound = max(bound, low)
        if not fresh or time.perf_counter() > end - 0.4 * ctx.time_limit:
            break
        cols += fresh
    if r.x[-m:].sum() > 1e-6 and not fresh:
        return Outcome(infeasible=True)
    prices = {v[1] for v in nodes}
    unit = next((u for u in (max(prices), 1.0, 0.1, 0.01) if all(abs(p / u - round(p / u)) < 1e-9 for p in prices)), None)
    if math.isfinite(bound) and unit:  # every total is a multiple of unit
        bound = math.ceil(bound / unit - 1e-6) * unit

    def master(cols, seconds):
        b = Builder("min")
        for k, (s, _) in enumerate(cols):
            b.var(str(k), 0, nodes[s][2] if nodes[s][2] is not None else int(q.sum()), True, nodes[s][1])
        for i in range(m):
            b.row([(k, int(p[i])) for k, (_, p) in enumerate(cols)], lo=int(q[i]))
        for k0 in limited:
            b.row([(k, 1) for k, (s, _) in enumerate(cols) if s == k0], hi=nodes[k0][2])
        out, x = highs(b.build(), max(0.5, seconds))
        return out, None if x is None else [[cols[k][0], cols[k][1].tolist(), int(round(v))] for k, v in enumerate(x) if v > 0.5]

    price = lambda plan: sum(nodes[s][1] * n for s, _, n in plan)  # noqa: E731
    _, plan = master(cols, 0.4 * (end - time.perf_counter()))
    if ctx.incumbent and (plan is None or price(ctx.incumbent) < price(plan)):
        plan = ctx.incumbent
    note = f"{len(cols)} patterns"
    if plan is not None and not fresh and price(plan) > bound + 1e-9 * max(1, bound):
        # A better plan can only use patterns whose reduced cost fits into the gap. If all of them can be listed, the master problem is exact.
        full, slack = [(s, np.array(p)) for s, p, _ in plan], price(plan) - r.fun - (unit or 0) + 1e-6 * max(1, abs(r.fun))
        for s, (cap, cost, _) in enumerate(nodes):
            more = close_patterns(W, cap, room[s], groups, np.maximum(dual[:m], 0), cost + (dual[m + limited.index(s)] if s in limited else 0.0), slack, end - 0.3 * (end - time.perf_counter()))
            if more is None:
                break
            full += [(s, p) for p in more]
        else:
            out, better = master(full, end - time.perf_counter())
            if better is not None and price(better) < price(plan):
                plan = better
            if out.bound is not None:
                bound = max(bound, min(out.bound, price(plan)))
            note = f"all {len(full)} patterns that could improve the plan"
    return Outcome(plan, bound if math.isfinite(bound) else None, note=note)


@register
class CuttingStock(Problem):
    name = "cutting_stock"
    family = FAMILY
    summary = "Cut ordered lengths from stock bars, rolls or profiles with the least material; several stock lengths, saw width"
    fields = {"stock": "length, or [{length, cost, available}, ...]", "lengths": "ordered lengths", "quantities": "pieces per length", "kerf": "material lost per cut", "names": "labels"}
    example = {"type": "cutting_stock", "stock": 5600, "lengths": [1380, 1520, 1560, 1710, 1820, 1880, 1930, 2000, 2050, 2100, 2140, 2150, 2200],
               "quantities": [22, 25, 12, 14, 18, 18, 20, 10, 12, 14, 16, 18, 20]}

    def load(self, spec):
        kerf = float(spec.get("kerf", 0))
        L = vector(need(spec, "lengths"), "lengths", minimum=1e-9)
        q = vector(need(spec, "quantities"), "quantities", len(L), 0).astype(int)
        st = need(spec, "stock")
        st = st if isinstance(st, list) else [{"length": st}]
        st = [{"length": float(s["length"]), "cost": float(s.get("cost", s["length"] if len(st) > 1 else 1)), "n": s.get("available")} for s in st]
        if L.max() > max(s["length"] for s in st):
            raise SpecError(f"The piece of length {L.max():g} is longer than every stock length.")
        return {"L": L, "q": q, "st": st, "kerf": kerf, "names": spec.get("names") or [f"{v:g}" for v in L]}

    def profile(self, d):
        return {"piece_types": len(d["L"]), "pieces": int(d["q"].sum()), "stock_lengths": len(d["st"]), "material_bound": float(d["L"] @ d["q"] / max(s["length"] for s in d["st"])),
                "class": "NP-hard; column generation usually ends within one bar of the optimum"}

    def steps(self, d, budget):
        return 3, [Step("first-fit decreasing", "Instant plan.", lambda ctx: Outcome(self.ffd(d)), 0.02),
                   Step("column generation (Gilmore-Gomory)", "Only useful cutting patterns are created, each by solving a knapsack; the relaxation gives a very strong bound.", lambda ctx: self.generate(d, ctx))]

    def ffd(self, d):
        s = min((k for k, v in enumerate(d["st"]) if v["length"] >= d["L"].max()), key=lambda k: d["st"][k]["cost"] / d["st"][k]["length"])
        if d["st"][s]["n"] is not None:
            return None
        bars = []
        for i in np.argsort(-d["L"]):
            for _ in range(d["q"][i]):
                w = d["L"][i] + d["kerf"]
                for bar in bars:
                    if bar[0] >= w - 1e-9:
                        break
                else:
                    bars.append(bar := [d["st"][s]["length"] + d["kerf"], np.zeros(len(d["L"]), int)])
                bar[0] -= w
                bar[1][i] += 1
        return self.pack([(s, b[1]) for b in bars])

    @staticmethod
    def pack(used):
        count: dict = {}
        for s, p in used:
            key = (s, tuple(int(v) for v in p))
            count[key] = count.get(key, 0) + 1
        return [[s, list(p), n] for (s, p), n in sorted(count.items(), key=lambda kv: -kv[1])]

    def generate(self, d, ctx):
        nodes = [(np.array([v["length"] + d["kerf"]]), v["cost"], v["n"]) for v in d["st"]]
        return pattern_packing((d["L"] + d["kerf"])[None], d["q"], nodes, ctx)

    def evaluate(self, d, plan):
        made, bad, used = np.zeros(len(d["L"])), [], np.zeros(len(d["st"]))
        for s, p, n in plan:
            p = np.array(p)
            if (d["L"] + d["kerf"]) @ p > d["st"][s]["length"] + d["kerf"] + 1e-6 or (p < 0).any() or n < 0:
                bad.append(f"pattern {p.tolist()} does not fit")
            made += n * p
            used[s] += n
        if (made < d["q"]).any():
            bad.append("not all pieces are cut")
        bad += [f"only {v['n']} bars of length {v['length']:g} exist" for k, v in enumerate(d["st"]) if v["n"] is not None and used[k] > v["n"]]
        return float(sum(d["st"][s]["cost"] * n for s, _, n in plan)), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        length = sum(d["st"][s]["length"] * n for s, _, n in result.solution)
        result.details.update(patterns=[{"stock": d["st"][s]["length"], "repeat": n, "cut": {d["names"][i]: k for i, k in enumerate(p) if k}, "waste": d["st"][s]["length"] - float(d["L"] @ np.array(p))}
                                        for s, p, n in result.solution], bars=sum(n for *_, n in result.solution), material_used=float(d["L"] @ d["q"]) / length)
        result.details["solution_format"] = "[stock index, pieces per length, number of bars]"


@register
class Packing2D(Problem):
    name = "packing_2d"
    family = FAMILY
    summary = "Place rectangles without overlap: shortest strip, or fewest sheets, pallets or panels; optional rotation"
    fields = {"rectangles": "[[width, height], ...]", "quantities": "copies", "width": "sheet or strip width", "height": "sheet height; leave out for a strip of open length",
              "rotate": "true: 90 degree turns allowed", "names": "labels"}
    example = {"type": "packing_2d", "rectangles": [[4, 3], [3, 3], [5, 2], [2, 5], [4, 4], [3, 2]], "width": 9, "rotate": True}

    def load(self, spec):
        rows = need(spec, "rectangles")
        q = spec.get("quantities") or [1] * len(rows)
        names = spec.get("names") or [f"r{i + 1}" for i in range(len(rows))]
        items = [(names[i] + (f"#{k + 1}" if q[i] > 1 else ""), float(w), float(h)) for i, (w, h) in enumerate(rows) for k in range(int(q[i]))]
        W, H, rot = float(need(spec, "width")), spec.get("height"), bool(spec.get("rotate"))
        for n, w, h in items:
            if not any(a <= W + 1e-9 and (H is None or b <= H + 1e-9) for a, b in ([(w, h), (h, w)] if rot else [(w, h)])):
                raise SpecError(f"{n} ({w:g} x {h:g}) does not fit.")
        return {"names": [n for n, *_ in items], "s": np.array([(w, h) for _, w, h in items]), "W": W, "H": None if H is None else float(H), "rot": rot}

    def profile(self, d):
        area = float(d["s"].prod(1).sum())
        return {"rectangles": len(d["s"]), "area_bound": area / d["W"] if d["H"] is None else math.ceil(area / (d["W"] * d["H"]) - 1e-9), "class": "NP-hard"}

    def skyline(self, d, order, turn):
        """Bottom-left skyline: put each rectangle at the lowest place where it fits."""
        sheets, out = [], [None] * len(order)
        cap = math.inf if d["H"] is None else d["H"]
        for i in order:
            best = None
            for k in range(len(sheets) + 1):
                sky = sheets[k] if k < len(sheets) else [(0.0, 0.0)]
                for r in (0, 1) if turn else (0,):
                    w, h = d["s"][i][::-1] if r else d["s"][i]
                    for x, _ in sky:
                        if x + w > d["W"] + 1e-9:
                            continue
                        ends = [b[0] for b in sky[1:]] + [d["W"]]
                        y = max(lvl for (a, lvl), e in zip(sky, ends) if a < x + w - 1e-9 and e > x + 1e-9)
                        if y + h <= cap + 1e-9 and (best is None or (y + h, x) < best[:2]):
                            best = (y + h, x, y, w, k, r)
                if best is not None:
                    break
            top, x, y, w, k, r = best
            if k == len(sheets):
                sheets.append([(0.0, 0.0)])
            sky = sheets[k]
            ends = [b[0] for b in sky[1:]] + [d["W"]]
            new = [(a, lvl) for a, lvl in sky if a < x - 1e-9] + [(x, top)]
            for (a, lvl), e in zip(sky, ends):
                if e > x + w + 1e-9:
                    new.append((max(a, x + w), lvl))
            sheets[k] = new
            out[i] = [k, x, y, r]
        return out

    def steps(self, d, budget):
        def heuristic(ctx):
            s, rng, end = d["s"], np.random.default_rng(ctx.seed), time.perf_counter() + min(ctx.time_limit, 3.0)
            keys = [-s.max(1), -s.prod(1), -s[:, 1], -s[:, 0], -s.sum(1)]
            best, value, r = None, math.inf, 0
            while r < len(keys) or (time.perf_counter() < end and r < 5000):
                key = keys[r] if r < len(keys) else keys[r % 5] * rng.uniform(0.7, 1.3, len(s))
                sol = self.skyline(d, np.argsort(key), d["rot"])
                v = self.evaluate(d, sol)[0]
                if v < value:
                    best, value = sol, v
                r += 1
            return Outcome(best, note=f"{r} orderings")

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            m, n = cp.CpModel(), len(d["s"])
            scale = integer_scale(d["s"], [d["W"], d["H"] or 0])
            a, W = floors(d["s"], scale), int(ceils(d["W"], scale))
            sheets = max(p[0] for p in ctx.incumbent) + 1
            H = int(ceils(d["H"], scale)) if d["H"] else int(ceils(ctx.objective, scale))
            total = H * sheets
            xs, ys, xi, yi, rot, sheet = [], [], [], [], [], []
            top = m.new_int_var(0, total, "")
            for i in range(n):
                w, h = int(a[i, 0]), int(a[i, 1])
                t = m.new_bool_var("") if d["rot"] and w != h else 0
                pw, ph = (w + (h - w) * t, h + (w - h) * t)
                x, y = m.new_int_var(0, W, ""), m.new_int_var(0, total, "")
                x2, y2 = m.new_int_var(0, W, ""), m.new_int_var(0, total, "")
                xi.append(m.new_interval_var(x, pw, x2, ""))
                yi.append(m.new_interval_var(y, ph, y2, ""))
                if d["H"]:  # sheets are stacked on one tall strip; a rectangle must stay within its sheet
                    k = m.new_int_var(0, sheets - 1, "")
                    m.add(y >= k * H)
                    m.add(y2 <= (k + 1) * H)
                    m.add(top >= k + 1)
                    sheet.append(k)
                else:
                    m.add(top >= y2)
                xs.append(x), ys.append(y), rot.append(t)
            m.add_no_overlap_2d(xi, yi)
            m.add_cumulative(xi, [h.size_expr() for h in yi], total) if not d["H"] else None
            area = int((a[:, 0] * a[:, 1]).sum())
            m.add(top * (W * H if d["H"] else W) >= area)
            m.minimize(top)

            def decode():
                out = []
                for i in range(n):
                    k = solver.value(sheet[i]) if d["H"] else 0
                    out.append([k, solver.value(xs[i]) / scale, (solver.value(ys[i]) - k * H * (d["H"] is not None)) / scale, int(solver.value(rot[i])) if not isinstance(rot[i], int) else 0])
                return out

            return cp_outcome(solver, solver.solve(m), cp, decode, 1.0 if d["H"] else scale)

        return 3, [Step("skyline bottom-left with many orderings", "Fast and usually close to the best layout.", heuristic, 0.25),
                   Step("CP-SAT no-overlap 2-D", "Searches for a better layout or proves that none exists.", exact)]

    def evaluate(self, d, sol):
        bad, box = [], []
        for i, (k, x, y, r) in enumerate(sol):
            w, h = d["s"][i][::-1] if r else d["s"][i]
            if r and not d["rot"]:
                bad.append(f"{d['names'][i]} may not be turned")
            if x < -1e-6 or y < -1e-6 or x + w > d["W"] + 1e-6 or (d["H"] and y + h > d["H"] + 1e-6):
                bad.append(f"{d['names'][i]} sticks out")
            box.append((k, x, y, x + w, y + h))
        for i in range(len(box)):
            for j in range(i):
                p, q = box[i], box[j]
                if p[0] == q[0] and min(p[3], q[3]) - max(p[1], q[1]) > 1e-6 and min(p[4], q[4]) - max(p[2], q[2]) > 1e-6:
                    bad.append(f"{d['names'][i]} overlaps {d['names'][j]}")
        return float(max(b[0] for b in box) + 1 if d["H"] else max(b[4] for b in box)), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        n = int(result.objective) if d["H"] else 1
        area = d["W"] * (d["H"] * n if d["H"] else result.objective)
        result.details.update(placement=[{"name": d["names"][i], "sheet": k + 1, "x": x, "y": y, "turned": bool(r)} for i, (k, x, y, r) in enumerate(result.solution)],
                              area_used=float(d["s"].prod(1).sum()) / area, objective_meaning="sheets" if d["H"] else "strip length")


@register
class SafetyStock(Problem):
    name = "safety_stock"
    family = FAMILY
    summary = "Where to hold safety stock in a supply chain with several stages, and how much (guaranteed-service model)"
    fields = {"stages": "{name: {time: processing or transport periods (whole), holding_cost: per unit and period at this stage, demand_mean, demand_sd (stages that serve customers), quote: longest delivery time promised to the customer (default 0), supplier_time: wait for outside suppliers (default 0)}}",
              "links": "[[supplier stage, customer stage, units needed per unit (default 1)], ...]", "service_level": "share of periods covered, default 0.95"}
    example = {"type": "safety_stock", "stages": {"parts": {"time": 6, "holding_cost": 1}, "assembly": {"time": 2, "holding_cost": 4}, "shop A": {"time": 1, "holding_cost": 5, "demand_mean": 100, "demand_sd": 30},
               "shop B": {"time": 3, "holding_cost": 5, "demand_mean": 60, "demand_sd": 25}}, "links": [["parts", "assembly"], ["assembly", "shop A"], ["assembly", "shop B"]]}

    def load(self, spec):
        import networkx as nx
        from scipy.stats import norm

        st = need(spec, "stages")
        g = nx.DiGraph()
        g.add_nodes_from(st)
        for a, b, *q in need(spec, "links"):
            if a not in st or b not in st:
                raise SpecError(f"Link {a} - {b} uses an unknown stage.")
            g.add_edge(a, b, q=float(q[0]) if q else 1.0)
        if not nx.is_directed_acyclic_graph(g):
            raise SpecError("The supply chain contains a cycle.")
        order = list(nx.topological_sort(g))
        mean, var, longest = {}, {}, {}
        for k in reversed(order):  # demand of a supplier is the pooled demand of its customers
            v, down = st[k], [(c, g[k][c]["q"]) for c in g.successors(k)]
            if not down and v.get("demand_sd") is None:
                raise SpecError(f"{k} serves customers and needs demand_mean and demand_sd.")
            mean[k] = float(v.get("demand_mean", 0)) + sum(q * mean[c] for c, q in down)
            var[k] = float(v.get("demand_sd", 0)) ** 2 + sum(q * q * var[c] for c, q in down)
        for k in order:
            v = {"type": self.name, **st[k]}
            t, wait = need(v, "time"), v.get("supplier_time", 0)
            if int(t) != t or int(wait) != wait or min(t, wait) < 0:
                raise SpecError("Times must be whole numbers >= 0; choose a smaller period if needed.")
            longest[k] = int(t) + max([int(wait), *(longest[p] for p in g.predecessors(k))])
        level = float(spec.get("service_level", 0.95))
        if not 0.5 < level < 1:
            raise SpecError("service_level must lie between 0.5 and 1.")
        return {"g": g, "order": order, "time": {k: int(st[k]["time"]) for k in order}, "wait": {k: int(st[k].get("supplier_time", 0)) for k in order}, "h": {k: float(need({"type": self.name, **st[k]}, "holding_cost")) for k in order}, "mean": mean,
                "sd": {k: math.sqrt(v) for k, v in var.items()}, "longest": longest, "z": float(norm.ppf(level)), "quote": {k: int(st[k].get("quote", 0)) for k in order if st[k].get("demand_sd") is not None}}

    def profile(self, d):
        return {"stages": len(d["order"]), "links": d["g"].number_of_edges(), "class": "concave minimization (NP-hard on general networks)"}

    def cost(self, d, k, tau):
        return d["h"][k] * d["z"] * d["sd"][k] * np.sqrt(tau)

    def net_times(self, d, sol):
        return {k: max([d["wait"][k], *(sol[p] for p in d["g"].predecessors(k))]) + d["time"][k] - sol[k] for k in d["order"]}

    def steps(self, d, budget):
        def exact(ctx):
            solver, cp = cp_solver(ctx)
            m, total = cp.CpModel(), sum(self.cost(d, k, d["longest"][k]) for k in d["order"])
            scale = 1e9 / total if total else 1.0
            S = {k: m.new_int_var(0, min(d["longest"][k], d["quote"].get(k, 10 ** 9)), k) for k in d["order"]}
            costs = []
            for k in d["order"]:
                come = m.new_int_var(d["wait"][k], d["longest"][k], "")
                for p in d["g"].predecessors(k):
                    m.add(come >= S[p])
                tau, c = m.new_int_var(0, d["longest"][k], ""), m.new_int_var(0, 10 ** 10, "")
                m.add(tau == come + d["time"][k] - S[k])
                m.add_element(tau, [int(v) for v in np.floor(self.cost(d, k, np.arange(d["longest"][k] + 1)) * scale)], c)  # rounded down: the bound stays valid
                costs.append(c)
            m.minimize(sum(costs))
            status = solver.solve(m)
            if status == cp.INFEASIBLE:
                return Outcome(infeasible=True)
            found = {k: solver.value(v) for k, v in S.items()} if status in (cp.OPTIMAL, cp.FEASIBLE) else None
            return Outcome(found, solver.best_objective_bound / scale)

        return 2, [Step("stock at every stage", "Every stage delivers from stock; feasible starting point.", lambda ctx: Outcome({k: 0 for k in d["order"]})),
                   Step("CP-SAT on the guaranteed-service model", "Whole delivery times are enough for the optimum because the constraints are totally unimodular and the cost is concave.", exact)]

    def evaluate(self, d, sol):
        tau = self.net_times(d, sol)
        bad = [f"{k} promises a delivery time it cannot keep" for k, v in tau.items() if v < 0] + [f"{k} delivers later than quoted" for k, q in d["quote"].items() if sol[k] > q] + [f"{k} has a negative delivery time" for k, v in sol.items() if v < 0]
        return float(sum(self.cost(d, k, max(0, v)) for k, v in tau.items())), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        tau = self.net_times(d, result.solution)
        every = float(sum(self.cost(d, k, d["time"][k] + (0 if d["g"].in_degree(k) else d["wait"][k])) for k in d["order"]))
        result.details.update(stages={k: {"delivery_time": result.solution[k], "covered_periods": tau[k], "safety_stock": d["z"] * d["sd"][k] * math.sqrt(tau[k]), "base_stock": d["mean"][k] * tau[k] + d["z"] * d["sd"][k] * math.sqrt(tau[k])} for k in d["order"]},
                              cost_if_every_stage_holds_stock=every, saving=every - result.objective, objective_meaning="holding cost of the safety stock per period; the solution lists the delivery time each stage promises (0 = delivers from stock)",
                              assumption="demand beyond the service level is handled by overtime or expediting; independent demands")
