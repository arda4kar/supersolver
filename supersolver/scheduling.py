"""Machine and project scheduling."""
from __future__ import annotations

import math
import time

import numpy as np

from .combinatorial import cp_outcome, cp_solver
from .core import Outcome, Problem, SpecError, Step, ceils, floors, integer_scale, matrix, need, register, vector


def tardiness_details(finish, due):
    return {j: max(0.0, finish[j] - due[j]) for j in finish if finish[j] > due[j] + 1e-9}


@register
class JobShop(Problem):
    name = "job_shop"
    family = "scheduling"
    summary = "Job shop and flexible job shop: each job follows its own machine route"
    fields = {"jobs": "list (or {name: route}); a route is a list of [machine, duration], or {machine: duration, ...} for alternatives",
              "objective": "makespan | weighted_tardiness", "due": "per job", "weights": "per job", "release": "per job"}
    example = {"type": "job_shop", "jobs": {"J1": [["cut", 3], ["weld", 2], ["paint", 2]], "J2": [["cut", 2], ["paint", 1], ["weld", 4]],
                                            "J3": [["weld", 4], ["paint", 3]]}}

    def load(self, spec):
        raw = need(spec, "jobs")
        raw = raw if isinstance(raw, dict) else {f"J{i + 1}": r for i, r in enumerate(raw)}
        jobs = []
        for name, route in raw.items():
            ops = []
            for op in route:
                opts = {str(m): float(t) for m, t in op.items()} if isinstance(op, dict) else {str(op[0]): float(op[1])}
                if not opts or min(opts.values()) < 0:
                    raise SpecError(f"Job {name}: every operation needs a machine and a duration >= 0.")
                ops.append(opts)
            jobs.append(ops)
        n, goal = len(jobs), spec.get("objective", "makespan")
        if goal not in ("makespan", "weighted_tardiness"):
            raise SpecError("objective must be makespan or weighted_tardiness.")
        due = vector(need(spec, "due") if goal != "makespan" else spec.get("due") or [0] * n, "due", n)
        return {"names": list(raw), "jobs": jobs, "goal": goal, "due": due, "has_due": spec.get("due") is not None,
                "w": vector(spec.get("weights") or [1] * n, "weights", n, 0), "rel": vector(spec.get("release") or [0] * n, "release", n, 0),
                "machines": sorted({m for ops in jobs for o in ops for m in o})}

    def profile(self, d):
        ops = sum(map(len, d["jobs"]))
        return {"jobs": len(d["jobs"]), "machines": len(d["machines"]), "operations": ops,
                "flexible": any(len(o) > 1 for ops_ in d["jobs"] for o in ops_),
                "class": "NP-hard; hard to prove already at 15 jobs x 15 machines"}

    def score(self, d, finish):
        if d["goal"] == "makespan":
            return max(finish)
        return float(sum(w * max(0.0, f - u) for w, f, u in zip(d["w"], finish, d["due"])))

    def dispatch(self, d, priority):
        """Build an active schedule; priority(job, op) -> smaller goes first."""
        free, ready, nxt, out = dict.fromkeys(d["machines"], 0.0), list(d["rel"]), [0] * len(d["jobs"]), []
        todo = sum(map(len, d["jobs"]))
        while len(out) < todo:
            cand = []
            for j, ops in enumerate(d["jobs"]):
                if nxt[j] < len(ops):
                    m, t = min(ops[nxt[j]].items(), key=lambda mt: max(free[mt[0]], ready[j]) + mt[1])
                    cand.append((max(free[m], ready[j]), j, m, t))
            _, _, m0, _ = min(cand, key=lambda c: c[0] + c[3])
            limit = min(c[0] + c[3] for c in cand if c[2] == m0)
            s, j, m, t = min((c for c in cand if c[2] == m0 and c[0] < limit + 1e-12), key=lambda c: priority(c[1], nxt[c[1]]))
            out.append((j, nxt[j], m, float(s), float(s + t)))
            free[m] = ready[j] = s + t
            nxt[j] += 1
        return out

    def steps(self, d, budget):
        n_ops = sum(map(len, d["jobs"]))
        mint = [[min(o.values()) for o in ops] for ops in d["jobs"]]
        tail = [np.r_[np.cumsum(t[::-1])[::-1], 0].tolist() for t in mint]

        def bound():
            if d["goal"] != "makespan":
                return 0.0
            low = max(d["rel"][j] + tail[j][0] for j in range(len(mint)))
            for m in d["machines"]:
                fixed = [(d["rel"][j] + tail[j][0] - tail[j][k], o[m], tail[j][k + 1]) for j, ops in enumerate(d["jobs"])
                         for k, o in enumerate(ops) if set(o) == {m}]
                if fixed:
                    low = max(low, min(f[0] for f in fixed) + sum(f[1] for f in fixed) + min(f[2] for f in fixed))
            return float(low)

        def rules(ctx):
            options = [lambda j, k: mint[j][k], lambda j, k: -tail[j][k], lambda j, k: -mint[j][k], lambda j, k: d["due"][j],
                       lambda j, k: (d["due"][j] - tail[j][k]) / d["w"][j] if d["w"][j] else math.inf]
            best = min((self.dispatch(d, r) for r in options), key=lambda s: self._value(d, s))
            return Outcome(best, bound())

        def noisy(ctx):
            rng, end, best, tries = np.random.default_rng(ctx.seed), ctx.deadline(), ctx.incumbent, 0
            value = ctx.objective
            while time.perf_counter() < end:
                a, noise = rng.random(), rng.gumbel(size=(len(mint), max(map(len, mint)))) * rng.uniform(0, 0.3) * np.mean(tail[0][:1] or [1])
                s = self.dispatch(d, lambda j, k: (1 - a) * (d["due"][j] if d["goal"] != "makespan" else 0) - a * tail[j][k] + noise[j, k])
                tries += 1
                if self._value(d, s) < value - 1e-9:
                    best, value = s, self._value(d, s)
            return Outcome(best, note=f"{tries} schedules")

        out = [Step("priority rules (SPT, MWKR, LPT, EDD, slack)", "Instant schedules; the best one starts the search.", rules, 0.05)]
        if n_ops > 1500:
            out.append(Step("randomized dispatching", "Very large instance: sample many schedules.", noisy, 0.3))
        out.append(Step("CP-SAT interval model", "Best open solver for shop scheduling; mixes exact search with large neighbourhood search.",
                        lambda ctx: self._cp(d, ctx)))
        return (3 if n_ops <= 400 else 4), out

    def _value(self, d, sched):
        finish = [0.0] * len(d["jobs"])
        for j, _, _, _, e in sched:
            finish[j] = max(finish[j], e)
        return self.score(d, finish)

    def _cp(self, d, ctx):
        solver, cp = cp_solver(ctx)
        times = [t for ops in d["jobs"] for o in ops for t in o.values()]
        # Durations round down and due dates up: a relaxation, so the bound is valid. decode() keeps only
        # the order of the operations and rebuilds the times from the original data.
        scale = integer_scale(times, d["rel"], d["due"])
        up, down = (lambda t: int(ceils(t, scale))), (lambda t: int(floors(t, scale)))
        whole = all(abs(down(t) - t * scale) < 1e-5 for t in [*times, *d["rel"], *d["due"]])
        horizon = up(max(e for *_, e in ctx.incumbent)) + (0 if d["goal"] == "makespan" else sum(map(up, times)))
        m, on, start, finish, pick = cp.CpModel(), {k: [] for k in d["machines"]}, {}, [], {}
        hint = {(j, k): (mc, s) for j, k, mc, s, _ in ctx.incumbent}
        for j, ops in enumerate(d["jobs"]):
            prev = down(d["rel"][j])
            for k, o in enumerate(ops):
                s = start[j, k] = m.new_int_var(0, horizon, "")
                e = m.new_int_var(0, horizon, "")
                m.add(s >= prev)
                m.add_hint(s, up(hint[j, k][1]))
                for mc, t in o.items():
                    if len(o) == 1:
                        on[mc].append(m.new_interval_var(s, down(t), e, ""))
                    else:
                        b = pick[j, k, mc] = m.new_bool_var("")
                        m.add_hint(b, int(hint[j, k][0] == mc))
                        on[mc].append(m.new_optional_interval_var(s, down(t), e, b, ""))
                if len(o) > 1:
                    m.add_exactly_one(pick[j, k, mc] for mc in o)
                prev = e
            finish.append(prev)
        for ivs in on.values():
            m.add_no_overlap(ivs)
        if d["goal"] == "makespan":
            top = m.new_int_var(0, horizon, "")
            m.add_max_equality(top, finish)
            m.minimize(top)
            obj_scale = scale
        else:
            late = []
            for f, u in zip(finish, d["due"]):
                late.append(m.new_int_var(0, horizon, ""))
                m.add(late[-1] >= f - up(u))
            ws = integer_scale(d["w"])
            m.minimize(sum(int(floors(w, ws)) * t for w, t in zip(d["w"], late)))
            obj_scale = scale * ws
            whole &= bool(np.allclose(floors(d["w"], ws), d["w"] * ws, atol=1e-5, rtol=0))
        status = solver.solve(m)

        def decode():
            sched, free, ready = [], {}, list(map(float, d["rel"]))
            for j, k in sorted(start, key=lambda jk: (solver.value(start[jk]), jk[1], jk[0])):
                o = d["jobs"][j][k]
                mc = next(iter(o)) if len(o) == 1 else next(x for x in o if solver.value(pick[j, k, x]))
                b = max(ready[j], free.get(mc, 0.0))
                ready[j] = free[mc] = b + o[mc]
                sched.append((j, k, mc, b, ready[j]))
            return sched

        out = cp_outcome(solver, status, cp, decode, obj_scale)
        out.proven &= whole  # otherwise the engine decides from the gap
        return out

    def evaluate(self, d, sched):
        bad, at, by = [], {(j, k): (s, e) for j, k, _, s, e in sched}, {}
        if len(at) != sum(map(len, d["jobs"])):
            return math.inf, ["operations missing"]
        for j, k, m, s, e in sched:
            if m not in d["jobs"][j][k] or abs(e - s - d["jobs"][j][k][m]) > 1e-6:
                bad.append(f"operation {k + 1} of {d['names'][j]} has a wrong machine or duration")
            if s < (at[j, k - 1][1] if k else d["rel"][j]) - 1e-6:
                bad.append(f"operation {k + 1} of {d['names'][j]} starts too early")
            by.setdefault(m, []).append((s, e))
        for m, slots in by.items():
            slots = sorted(x for x in slots if x[1] > x[0])
            if any(b[0] < a[1] - 1e-6 for a, b in zip(slots, slots[1:])):
                bad.append(f"overlap on {m}")
        return self._value(d, sched), bad

    def finish(self, d, result):
        if result.solution is None:
            return
        rows = sorted(result.solution, key=lambda r: (r[2], r[3]))
        end = {}
        for j, _, _, _, e in rows:
            end[d["names"][j]] = max(end.get(d["names"][j], 0), e)
        total = max(end.values())
        gantt: dict = {}
        for j, k, m, s, e in rows:
            gantt.setdefault(m, []).append([d["names"][j], s, e])
        result.solution = gantt
        result.details.update(format="machine: [job, start, end]", completion=end,
                              utilization={m: sum(e - s for _, s, e in g) / total for m, g in gantt.items()} if total else {})
        if d["has_due"]:
            result.details["late_jobs"] = tardiness_details(end, dict(zip(d["names"], d["due"])))


@register
class FlowShop(Problem):
    name = "flow_shop"
    family = "scheduling"
    summary = "Permutation flow shop: every job visits the machines in the same order; minimize makespan"
    fields = {"times": "matrix job x machine", "names": "job names"}
    example = {"type": "flow_shop", "times": [[5, 9, 8], [9, 3, 10], [9, 4, 5], [4, 8, 8]]}

    def load(self, spec):
        p = matrix(need(spec, "times"), "times")
        if (p < 0).any():
            raise SpecError("times must be >= 0.")
        return {"p": p.tolist(), "names": spec.get("names") or [f"J{i + 1}" for i in range(len(p))]}

    def profile(self, d):
        n, m = len(d["p"]), len(d["p"][0])
        return {"jobs": n, "machines": m, "log10_solutions": round(math.lgamma(n + 1) / math.log(10), 1),
                "class": "polynomial (Johnson)" if m <= 2 else "NP-hard"}

    @staticmethod
    def makespan(p, seq):
        c = [0.0] * len(p[0])
        for j in seq:
            t = 0.0
            for k, d in enumerate(p[j]):
                t = c[k] = max(t, c[k]) + d
        return c[-1]

    @staticmethod
    def insert(p, seq, job):
        """Best position for a job in O(n m) with Taillard's acceleration."""
        m, n, pj = len(p[0]), len(seq), p[job]
        tails = [[0.0] * (m + 1)]
        for j in reversed(seq):
            last, row = tails[-1], [0.0] * (m + 1)
            for k in range(m - 1, -1, -1):
                row[k] = max(row[k + 1], last[k]) + p[j][k]
            tails.append(row)
        tails.reverse()
        head, best, where = [0.0] * m, math.inf, 0
        for i in range(n + 1):
            t, worst, tail = 0.0, 0.0, tails[i]
            for k in range(m):
                t = max(t, head[k]) + pj[k]
                worst = max(worst, t + tail[k])
            if worst < best:
                best, where = worst, i
            if i < n:
                t = 0.0
                for k, x in enumerate(p[seq[i]]):
                    t = head[k] = max(t, head[k]) + x
        return best, seq[:where] + [job] + seq[where:]

    def steps(self, d, budget):
        p, n, m = d["p"], len(d["p"]), len(d["p"][0])

        def johnson(ctx):
            two = [row if m == 2 else [row[0], 0] for row in p]
            first = sorted((j for j in range(n) if two[j][0] < two[j][1]), key=lambda j: two[j][0])
            last = sorted((j for j in range(n) if two[j][0] >= two[j][1]), key=lambda j: -two[j][1])
            return Outcome(first + last, proven=True)

        def neh(ctx):
            seq: list = []
            for j in sorted(range(n), key=lambda j: -sum(p[j])):
                _, seq = self.insert(p, seq, j)
            a = np.array(p)
            heads, tails = np.cumsum(a, 1) - a, a.sum(1, keepdims=True) - np.cumsum(a, 1)
            low = max(a.sum(1).max(), max(a[:, k].sum() + (heads[:, k].min() + tails[:, k].min()) for k in range(m)))
            return Outcome(seq, float(low))

        def greedy(ctx):
            rng, end = np.random.default_rng(ctx.seed), ctx.deadline()
            cur, val = list(ctx.incumbent), ctx.objective
            best, best_val, it = cur, val, 0
            temp = 0.4 * float(np.mean(p)) / 10
            low = neh(ctx).bound
            while time.perf_counter() < end and best_val > low + 1e-9:
                it += 1
                out = [cur[i] for i in rng.choice(n, min(4, n - 1), replace=False)]
                seq = [j for j in cur if j not in out]
                for j in out:
                    new, seq = self.insert(p, seq, j)
                for j in rng.permutation(n).tolist():
                    trial, cand = self.insert(p, [x for x in seq if x != j], j)
                    if trial < new - 1e-9:
                        new, seq = trial, cand
                if new <= val or rng.random() < math.exp(-(new - val) / max(temp, 1e-9)):
                    cur, val = seq, new
                    if val < best_val - 1e-9:
                        best, best_val = cur, val
            return Outcome(best, note=f"{it} iterations")

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            scale = integer_scale(p)
            P, model = np.round(np.array(p) * scale).astype(int), cp.CpModel()
            slack = 0 if np.allclose(P, np.array(p) * scale, atol=1e-9) else 0.5 * (n + m)
            x = [[model.new_bool_var("") for _ in range(n)] for _ in range(n)]  # job j at position i
            for j in range(n):
                model.add_exactly_one(x[j])
                model.add_exactly_one(x[i][j] for i in range(n))
                model.add_hint(x[ctx.incumbent[j]][j], 1)
            top = int(math.ceil(ctx.objective * scale)) + n + m
            c = [[model.new_int_var(0, top, "") for _ in range(m)] for _ in range(n)]
            for i in range(n):
                for k in range(m):
                    dur = sum(int(P[j, k]) * x[j][i] for j in range(n))
                    model.add(c[i][k] >= (c[i - 1][k] if i else 0) + dur)
                    if k:
                        model.add(c[i][k] >= c[i][k - 1] + dur)
            model.minimize(c[-1][-1])
            status = solver.solve(model)
            return cp_outcome(solver, status, cp, lambda: [next(j for j in range(n) if solver.value(x[j][i])) for i in range(n)], scale, slack)

        if m <= 2:
            return 1, [Step("Johnson's rule", "Two machines: a sorting rule is provably optimal.", johnson)]
        out = [Step("NEH + machine bound", "Best constructive rule for flow shops.", neh, 0.1),
               Step("iterated greedy", "State-of-the-art simple metaheuristic for this problem.", greedy, 0.4 if n <= 20 else 1.0)]
        if n <= 20:
            out.append(Step("CP-SAT position model", "Small enough to try for a proof.", exact))
        return (3 if n <= 20 else 4), out

    def evaluate(self, d, seq):
        if sorted(seq) != list(range(len(d["p"]))):
            return math.inf, ["not a permutation of the jobs"]
        return float(self.makespan(d["p"], seq)), []

    def finish(self, d, result):
        if result.solution is not None:
            result.solution = [d["names"][j] for j in result.solution]


@register
class ParallelMachines(Problem):
    name = "parallel_machines"
    family = "scheduling"
    summary = "Split jobs over parallel machines to finish earliest (load balancing); identical or unrelated machines"
    fields = {"durations": "per job (identical machines)", "machines": "number of machines", "times": "matrix job x machine (unrelated)",
              "names": "job names"}
    example = {"type": "parallel_machines", "durations": [7, 5, 4, 4, 3, 3, 2], "machines": 3}

    def load(self, spec):
        if spec.get("times") is not None:
            t = matrix(spec["times"], "times")
        else:
            t = np.tile(vector(need(spec, "durations"), "durations", minimum=0)[:, None], (1, int(need(spec, "machines"))))
        return {"t": t, "same": bool(np.allclose(t, t[:, :1])), "names": spec.get("names") or [f"J{i + 1}" for i in range(len(t))]}

    def profile(self, d):
        return {"jobs": d["t"].shape[0], "machines": d["t"].shape[1], "identical": d["same"], "class": "NP-hard; usually easy in practice"}

    def steps(self, d, budget):
        t = d["t"]
        n, m = t.shape

        def lpt(ctx):
            load, where = np.zeros(m), [0] * n
            for j in np.argsort(-t.min(1)):
                k = int(np.argmin(load + t[j]))
                load[k] += t[j, k]
                where[j] = k
            return Outcome(where, float(max(t.min(1).max(), t.min(1).sum() / m)))

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            scale = integer_scale(t)
            T, model = np.round(t * scale).astype(int), cp.CpModel()
            slack = 0 if np.allclose(T, t * scale, atol=1e-9) else 0.5 * n
            x = [[model.new_bool_var("") for _ in range(m)] for _ in range(n)]
            top = model.new_int_var(0, int(T.max(1).sum()), "")
            for j in range(n):
                model.add_exactly_one(x[j])
                model.add_hint(x[j][ctx.incumbent[j]], 1)
            for k in range(m):
                model.add(sum(int(T[j, k]) * x[j][k] for j in range(n)) <= top)
            model.add(m * top >= int(T.min(1).sum()))
            model.minimize(top)
            status = solver.solve(model)
            return cp_outcome(solver, status, cp, lambda: [next(k for k in range(m) if solver.value(x[j][k])) for j in range(n)], scale, slack)

        return 3, [Step("LPT rule + load bound", "Longest job first; the average load is a lower bound.", lpt, 0.05),
                   Step("CP-SAT", "Balances the loads exactly.", exact)]

    def evaluate(self, d, where):
        load = np.zeros(d["t"].shape[1])
        for j, k in enumerate(where):
            load[k] += d["t"][j, k]
        return float(load.max()), [] if len(where) == len(d["t"]) else ["jobs missing"]

    def finish(self, d, result):
        if result.solution is not None:
            w = result.solution
            result.solution = {f"M{k + 1}": [d["names"][j] for j in range(len(w)) if w[j] == k] for k in range(d["t"].shape[1])}
            result.details["load"] = {f"M{k + 1}": sum(d["t"][j, k] for j in range(len(w)) if w[j] == k) for k in range(d["t"].shape[1])}


@register
class SingleMachine(Problem):
    name = "single_machine"
    family = "scheduling"
    summary = "Order jobs on one machine; picks a provably optimal sorting rule when one exists"
    fields = {"durations": "per job", "due": "per job", "weights": "per job", "release": "per job", "names": "job names",
              "objective": "completion | weighted_completion | max_lateness | late_jobs | tardiness | weighted_tardiness"}
    example = {"type": "single_machine", "durations": [4, 2, 6, 3], "due": [5, 6, 12, 8], "objective": "tardiness"}

    GOALS = ("completion", "weighted_completion", "max_lateness", "late_jobs", "tardiness", "weighted_tardiness")

    def load(self, spec):
        p = vector(need(spec, "durations"), "durations", minimum=0)
        goal = need(spec, "objective")
        if goal not in self.GOALS:
            raise SpecError(f"objective must be one of {', '.join(self.GOALS)}.")
        n = len(p)
        due = vector(need(spec, "due") if goal not in ("completion", "weighted_completion") else spec.get("due") or [0] * n, "due", n)
        w = vector(need(spec, "weights") if goal.startswith("weighted") else [1] * n, "weights", n, 0)
        return {"p": p, "due": due, "w": w, "rel": vector(spec.get("release") or [0] * n, "release", n, 0), "goal": goal,
                "names": spec.get("names") or [f"J{i + 1}" for i in range(n)]}

    def rule(self, d):
        """Name of the optimal sorting rule, or None if the case is NP-hard."""
        if d["rel"].any():
            return None
        return {"completion": "SPT", "weighted_completion": "WSPT (Smith)", "max_lateness": "EDD (Jackson)", "late_jobs": "Moore-Hodgson"}.get(d["goal"])

    def profile(self, d):
        return {"jobs": len(d["p"]), "class": "polynomial (sorting rule)" if self.rule(d) else "NP-hard"}

    def steps(self, d, budget):
        p, due, w, rel, n = d["p"], d["due"], d["w"], d["rel"], len(d["p"])
        ratio = p / np.maximum(w, 1e-12)
        orders = {"SPT": np.argsort(p, kind="stable"), "WSPT (Smith)": np.argsort(ratio, kind="stable"), "EDD (Jackson)": np.argsort(due, kind="stable")}

        def moore():
            on, late, t = [], [], 0.0
            for j in orders["EDD (Jackson)"]:
                on.append(j)
                t += p[j]
                if t > due[j] + 1e-9:
                    k = max(on, key=lambda i: p[i])
                    on.remove(k)
                    late.append(k)
                    t -= p[k]
            return on + late

        name = self.rule(d)
        if name:
            seq = moore() if name == "Moore-Hodgson" else orders[name]
            return 1, [Step(name, "This objective has a sorting rule that is provably optimal.", lambda ctx: Outcome([int(j) for j in seq], proven=True))]

        def rules(ctx):
            options = [*orders.values(), moore(), np.lexsort((p, rel))]
            seq = [int(j) for j in min(options, key=lambda s: self.evaluate(d, s)[0])]
            best, improved, end = self.evaluate(d, seq)[0], True, ctx.deadline()
            while improved and time.perf_counter() < end:  # insertion descent
                improved = False
                for i in range(n):
                    for k in range(n):
                        s = seq[:i] + seq[i + 1:]
                        s.insert(k, seq[i])
                        v = self.evaluate(d, s)[0]
                        if v < best - 1e-9:
                            seq, best, improved = s, v, True
                    if time.perf_counter() > end:
                        break
            return Outcome(seq)

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            scale, ws = integer_scale(p, due, rel, target=1e7), integer_scale(w, target=1e7)
            P, R, U, W = floors(p, scale), floors(rel, scale), ceils(due, scale), floors(w, ws)  # a relaxation
            whole = all(np.allclose(a, b * k, atol=1e-5, rtol=0) for a, b, k in ((P, p, scale), (R, rel, scale), (U, due, scale), (W, w, ws)))
            H, m = int(R.max() + P.sum()), cp.CpModel()
            s = [m.new_int_var(int(R[j]), H, "") for j in range(n)]
            m.add_no_overlap([m.new_fixed_size_interval_var(s[j], int(P[j]), "") for j in range(n)])
            t = 0
            for j in ctx.incumbent:
                t = max(t, int(R[j]))
                m.add_hint(s[j], t)
                t += int(P[j])
            goal, obj_scale = d["goal"], scale * ws
            end = [s[j] + int(P[j]) for j in range(n)]
            if goal.endswith("completion"):
                m.minimize(sum(int(W[j]) * end[j] for j in range(n)))
            elif goal == "max_lateness":
                top, obj_scale = m.new_int_var(-int(abs(U).max()), H + int(abs(U).max()), ""), scale
                for j in range(n):
                    m.add(top >= end[j] - int(U[j]))
                m.minimize(top)
            elif goal == "late_jobs":
                late, obj_scale = [m.new_bool_var("") for _ in range(n)], 1.0
                for j in range(n):
                    m.add(end[j] <= int(U[j])).only_enforce_if(~late[j])
                m.minimize(sum(late))
            else:
                late = [m.new_int_var(0, H + int(abs(U).max()), "") for _ in range(n)]
                for j in range(n):
                    m.add(late[j] >= end[j] - int(U[j]))
                m.minimize(sum(int(W[j]) * late[j] for j in range(n)))
            status = solver.solve(m)
            out = cp_outcome(solver, status, cp, lambda: sorted(range(n), key=lambda j: (solver.value(s[j]), P[j])), obj_scale)
            out.proven &= whole
            return out

        return 3, [Step("dispatch rules + insertion search", "Good start in milliseconds.", rules, 0.15),
                   Step("CP-SAT", "This objective is NP-hard: search and proof by constraint programming.", exact)]

    def _ends(self, d, seq):
        t, out = 0.0, {}
        for j in seq:
            t = max(t, d["rel"][j]) + d["p"][j]
            out[int(j)] = float(t)
        return out

    def evaluate(self, d, seq):
        if sorted(int(j) for j in seq) != list(range(len(d["p"]))):
            return math.inf, ["not a permutation of the jobs"]
        e = self._ends(d, seq)
        c = np.array([e[j] for j in range(len(e))])
        late = c - d["due"]
        return float({"completion": c.sum(), "weighted_completion": (d["w"] * c).sum(), "max_lateness": late.max(),
                      "late_jobs": (late > 1e-9).sum()}.get(d["goal"], (d["w"] * np.maximum(0, late)).sum())), []

    def finish(self, d, result):
        if result.solution is not None:
            e = self._ends(d, result.solution)
            result.details["completion"] = {d["names"][j]: t for j, t in e.items()}
            result.solution = [d["names"][j] for j in result.solution]


@register
class ProjectSchedule(Problem):
    name = "project_schedule"
    family = "scheduling"
    summary = "Resource-constrained project scheduling (RCPSP): precedence plus limited crews or machines"
    fields = {"tasks": "{name: {duration, after: [...], uses: {resource: amount}}}", "resources": "{resource: capacity}"}
    example = {"type": "project_schedule", "resources": {"crew": 4},
               "tasks": {"A": {"duration": 3, "uses": {"crew": 2}}, "B": {"duration": 4, "uses": {"crew": 3}},
                         "C": {"duration": 2, "after": ["A"], "uses": {"crew": 2}}, "D": {"duration": 3, "after": ["A", "B"], "uses": {"crew": 3}}}}

    def load(self, spec):
        import networkx as nx

        tasks, cap = need(spec, "tasks"), {k: float(v) for k, v in need(spec, "resources").items()}
        g = nx.DiGraph()
        for name, t in tasks.items():
            need({"type": f"task {name}", **t}, "duration")
            g.add_node(name)
            g.add_edges_from((p, name) for p in t.get("after", []))
            for r, a in t.get("uses", {}).items():
                if a > cap.get(r, -1):
                    raise SpecError(f"Task {name} needs {a} of {r}, but only {cap.get(r, 0):g} exist.")
        if set(g) != set(tasks):
            raise SpecError(f"Undefined predecessor(s): {sorted(set(g) - set(tasks))}.")
        if not nx.is_directed_acyclic_graph(g):
            raise SpecError(f"Circular dependency: {nx.find_cycle(g)}.")
        return {"t": tasks, "cap": cap, "g": g, "order": list(nx.topological_sort(g))}

    def profile(self, d):
        return {"tasks": len(d["t"]), "resources": len(d["cap"]), "class": "NP-hard"}

    def steps(self, d, budget):
        t, tail = d["t"], {}
        for n in reversed(d["order"]):
            tail[n] = t[n]["duration"] + max((tail[s] for s in d["g"].successors(n)), default=0)
        path = max(tail.values())

        def build(rank):
            """Serial schedule generation: place tasks by rank at their earliest feasible time."""
            start: dict = {}
            left = set(t)
            while left:
                n = max((x for x in left if all(p in start for p in d["g"].predecessors(x))), key=rank)
                es = max((start[p] + t[p]["duration"] for p in d["g"].predecessors(n)), default=0)
                for s in sorted({es, *(start[x] + t[x]["duration"] for x in start if start[x] + t[x]["duration"] > es)}):
                    if not self._over(d, {**start, n: s}, only=n):
                        start[n] = s
                        break
                left.remove(n)
            return start

        def serial(ctx):
            start = build(lambda x: tail[x])
            energy = max((sum(t[n]["duration"] * t[n].get("uses", {}).get(r, 0) for n in t) / c for r, c in d["cap"].items() if c), default=0)
            return Outcome(start, float(max(path, energy)))

        def exact(ctx):
            solver, cp = cp_solver(ctx)
            scale = integer_scale([x["duration"] for x in t.values()], target=1e7)
            dur = {n: int(floors(t[n]["duration"], scale)) for n in t}  # a relaxation: the bound stays valid
            whole = all(abs(dur[n] - t[n]["duration"] * scale) < 1e-5 for n in t)
            H, m = int(math.ceil(ctx.objective * scale)) + len(t), cp.CpModel()
            s = {n: m.new_int_var(0, H, "") for n in t}
            iv = {n: m.new_fixed_size_interval_var(s[n], dur[n], "") for n in t}
            for n in t:
                m.add_hint(s[n], int(math.ceil(ctx.incumbent[n] * scale)))
            for a, b in d["g"].edges:
                m.add(s[b] >= s[a] + dur[a])
            for r, c in d["cap"].items():
                users = [n for n in t if t[n].get("uses", {}).get(r)]
                rs = integer_scale([c] + [t[n]["uses"][r] for n in users], target=1e6)
                m.add_cumulative([iv[n] for n in users], [int(floors(t[n]["uses"][r], rs)) for n in users], int(ceils(c, rs)))
            top = m.new_int_var(0, H, "")
            m.add_max_equality(top, [s[n] + dur[n] for n in t])
            m.minimize(top)
            status = solver.solve(m)
            out = cp_outcome(solver, status, cp, lambda: build(lambda x: -solver.value(s[x])), scale)
            out.proven &= whole
            return out

        return 3, [Step("serial schedule, longest tail first", "Fast plan; critical path and workload give a lower bound.", serial, 0.05),
                   Step("CP-SAT cumulative model", "Exact search with resource reasoning.", exact)]

    @staticmethod
    def _over(d, start, only=None):
        t = d["t"]
        points = [start[only], *(s for s in start.values() if start[only] < s < start[only] + t[only]["duration"])] if only else start.values()
        for r, c in d["cap"].items():
            for x in points:
                if sum(t[n].get("uses", {}).get(r, 0) for n, s in start.items() if s - 1e-9 <= x < s + t[n]["duration"] - 1e-9) > c + 1e-9:
                    return f"{r} overloaded at time {x:g}"
        return ""

    def evaluate(self, d, start):
        t, bad = d["t"], []
        for a, b in d["g"].edges:
            if start[b] < start[a] + t[a]["duration"] - 1e-6:
                bad.append(f"{b} starts before {a} ends")
        over = self._over(d, start)
        return float(max(start[n] + t[n]["duration"] for n in t)), bad + ([over] if over else [])

    def finish(self, d, result):
        if result.solution is not None:
            result.solution = {n: {"start": s, "end": s + d["t"][n]["duration"]} for n, s in sorted(result.solution.items(), key=lambda x: x[1])}
