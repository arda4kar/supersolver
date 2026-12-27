"""Waiting lines: exact formulas, staffing, queueing networks and discrete-event simulation."""
from __future__ import annotations

import heapq
import math
import time

import numpy as np

from .analytic import Analytic, distribution
from .core import TIERS, Problem, Result, SpecError, matrix, need, register

FAMILY = "queues and simulation"


def birth_death(birth, death, tol=1e-15, limit=200_000):
    """Stationary probabilities of a birth-death chain; birth(k), death(k) are rates in state k. Works on logs, so it cannot overflow."""
    logs, k, peak = [0.0], 0, 0.0
    while k < limit:
        up = birth(k)
        if up <= 0:
            break
        logs.append(logs[-1] + math.log(up) - math.log(death(k + 1)))
        k += 1
        peak = max(peak, logs[-1])
        if logs[-1] < peak + math.log(tol) and up < death(k + 1):
            ratio = up / death(k + 1)
            if logs[-1] + math.log(1 / (1 - ratio)) < peak + math.log(tol):
                break
    else:
        raise SpecError("The queue is too close to saturation to enumerate its states.")
    p = np.exp(np.array(logs) - peak)
    return p / p.sum()


def erlang_b(a: float, c: int) -> float:
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c(a: float, c: int) -> float:
    b = erlang_b(a, c)
    return b / (1 - a / c * (1 - b)) if a < c else 1.0


def queue_metrics(lam, mu, c, capacity=None, patience=None, population=None, ca2=1.0, cs2=1.0, target=None):
    """Steady-state metrics of one station. Returns (metrics, method, exact)."""
    markov = ca2 == 1 and cs2 == 1
    a = lam / mu
    if capacity is not None or patience is not None or population is not None:
        if not markov:
            raise SpecError("Limited capacity, impatience or a finite population need exponential times here; use the type simulation otherwise.")
        theta = 0.0 if patience is None else 1.0 / patience
        room = math.inf if capacity is None else int(capacity)
        if room < c:
            raise SpecError("capacity counts everyone in the system, so it must be at least the number of servers.")
        birth = (lambda k: 0.0 if k >= room else (population - k) * lam if population is not None else lam)
        if population is None and theta == 0 and room == math.inf and a >= c:
            raise SpecError("unstable")
        p = birth_death(birth, lambda k: min(k, c) * mu + max(0, k - c) * theta)
        k = np.arange(len(p))
        rates = np.array([birth(int(i)) if population is not None else lam for i in k])
        offered = float(p @ rates)
        blocked = float(p[int(room)] * rates[-1]) if room < math.inf and len(p) > room else 0.0
        enter = offered - blocked
        Lq, busy = float(p @ np.maximum(k - c, 0)), float(p @ np.minimum(k, c))
        left = theta * Lq
        out = {"utilization": busy / c, "L": Lq + busy, "Lq": Lq, "W": (Lq + busy) / enter, "Wq": Lq / enter,
               "P_wait": float((p * rates)[(k >= c) & (k < room)].sum() / enter), "P_empty": float(p[0]), "throughput": enter - left}
        if room < math.inf:
            out["P_blocked"] = blocked / offered
        if patience is not None:
            out["P_abandon"] = left / enter
        name = "/".join(["M", "M", str(c)]) + (f"/{room}" if room < math.inf else "") + ("+M (Erlang A)" if patience is not None else "")
        return out, f"{name}{' with a finite population' if population is not None else ''}: birth-death chain", True
    if a >= c:
        raise SpecError("unstable")
    rho, wait = a / c, erlang_c(a, c)
    Wq = wait / (c * mu - lam)
    exact, name = True, f"M/M/{c} (Erlang C)"
    if not markov:
        if c == 1 and ca2 == 1:
            Wq, name = lam * (1 + cs2) / mu ** 2 / (2 * (1 - rho)), "M/G/1 (Pollaczek-Khinchine)"
        else:
            Wq, exact = Wq * (ca2 + cs2) / 2, False
            if ca2 < 1:  # Kraemer and Langenbach-Belz correction for regular arrivals
                Wq *= math.exp(-2 * (1 - rho) / (3 * wait) * (1 - ca2) ** 2 / (ca2 + cs2)) if ca2 + cs2 > 0 else 0.0
            name = f"G/G/{c} (Allen-Cunneen approximation)"
    out = {"utilization": rho, "L": lam * Wq + a, "Lq": lam * Wq, "W": Wq + 1 / mu, "Wq": Wq, "throughput": lam}
    if markov:
        out["P_wait"], out["P_empty"] = wait, float(birth_death(lambda k: lam, lambda k: min(k, c) * mu)[0]) if rho < 0.999 else None
        if target is not None:
            out["P(wait<=target)"] = 1 - wait * math.exp(-(c * mu - lam) * target)
    elif c == 1 and ca2 == 1:
        out["P_wait"] = rho
    return out, name, exact


@register
class Queue(Analytic):
    name = "queue"
    family = FAMILY
    summary = "Waiting line with c servers: waiting times, losses, impatience; or the number of servers needed (staffing, tills, agents, threads)"
    method = "queueing formulas"
    fields = {"arrival_rate": "customers per time unit (per idle customer if population is given)", "service_rate": "customers one server completes per time unit",
              "service_time": "alternative: mean service time", "servers": "number of servers; leave out to find the best number",
              "capacity": "most customers in the system, including those in service", "patience": "mean time before a waiting customer gives up",
              "population": "finite number of customers (machines that break down)", "arrival_cv2": "squared coefficient of variation of the times between arrivals (1 = random)",
              "service_cv2": "same for service times (0 = constant, 1 = exponential)",
              "target_wait": "report or require P(wait <= this); customers who give up count as not served in time", "service_level": "with target_wait: required probability, e.g. 0.8",
              "max_wait": "largest acceptable mean wait", "max_loss": "largest acceptable share of blocked or lost customers",
              "server_cost": "per server and time unit", "wait_cost": "per customer in the system and time unit", "loss_cost": "per lost customer"}
    example = {"type": "queue", "arrival_rate": 100, "service_time": 0.05, "target_wait": 0.0055556, "service_level": 0.8}

    def solve(self, data, budget, seed):
        lam = float(need(data, "arrival_rate"))
        mu = float(data["service_rate"]) if data.get("service_rate") else 1 / float(need(data, "service_time"))
        if lam <= 0 or mu <= 0:
            raise SpecError("Rates must be positive.")
        target = data.get("target_wait")
        extra = {k: data.get(k) for k in ("capacity", "patience", "population")}
        extra.update(ca2=float(data.get("arrival_cv2", 1)), cs2=float(data.get("service_cv2", 1)), target=target)

        def look(c):
            try:
                m, name, exact = queue_metrics(lam, mu, c, **extra)
            except SpecError as err:
                if str(err) == "unstable":
                    return None
                raise
            if target is not None and "P(wait<=target)" not in m:
                m["P(wait<=target)"] = self.tail(m, target, lam, mu, c, extra)
            loss = m.get("P_blocked", 0) + (1 - m.get("P_blocked", 0)) * m.get("P_abandon", 0)
            offered = m["throughput"] / max(1e-12, 1 - loss)
            m["cost"] = c * float(data.get("server_cost", 0)) + m["L"] * float(data.get("wait_cost", 0)) + offered * loss * float(data.get("loss_cost", 0))
            m["P_lost"] = loss
            return m, name, exact

        goals = [("max_wait", lambda m, v: m["Wq"] <= v), ("max_loss", lambda m, v: m["P_lost"] <= v),
                 ("service_level", lambda m, v: (m["P(wait<=target)"] or 0) >= v)]
        goals = [(k, f, float(data[k])) for k, f in goals if data.get(k) is not None]
        if data.get("service_level") is not None and target is None:
            raise SpecError("service_level needs target_wait.")
        priced = any(data.get(k) for k in ("server_cost", "wait_cost", "loss_cost"))
        if data.get("servers") is not None:
            found = look(int(data["servers"]))
            if found is None:
                need_c = math.floor(lam / mu) + 1
                return Result(self.name, "infeasible", method="stability condition", tier=TIERS[1],
                              details={"reason": f"Work arrives faster than it is served; the line grows forever. At least {need_c} servers are needed."})
            m, name, exact = found
            missed = [k for k, f, v in goals if not f(m, v)]
            cost = m.pop("cost")
            return self.answer(m, cost if priced else m["Wq"], "exact" if exact else "estimate", name,
                               objective_meaning="cost per time unit" if priced else "mean waiting time in line", goals_missed=missed)
        if not goals and not (data.get("server_cost") and (data.get("wait_cost") or data.get("loss_cost"))):
            raise SpecError("Give servers, or a goal (service_level, max_wait, max_loss), or server_cost with wait_cost or loss_cost.")
        start = 1 if extra["patience"] is not None or extra["capacity"] is not None or extra["population"] is not None else math.floor(lam / mu) + 1
        best, table, worse, cap = None, [], 0, start + 20_000
        c = start
        if not data.get("server_cost") or goals:  # metrics improve with every server: gallop, then bisect
            good = lambda k: (r := look(k)) is not None and all(f(r[0], v) for _, f, v in goals)  # noqa: E731
            step, low = 1, start - 1
            while not good(low + step):
                low, step = low + step, step * 2
                if low > cap:
                    raise SpecError("No reasonable number of servers reaches the goal.")
            high = low + step
            while high - low > 1:
                mid = (low + high) // 2
                low, high = (low, mid) if good(mid) else (mid, high)
            c = high
        while True:
            r = look(c)
            if r is not None:
                table.append((c, r))
                if best is None or r[0]["cost"] < best[1][0]["cost"] - 1e-12:
                    best, worse = (c, r), 0
                else:
                    worse += 1
            if not data.get("server_cost") or not (data.get("wait_cost") or data.get("loss_cost")) or worse >= 5 or c > cap:
                break
            c += 1
        c, (m, name, exact) = best
        rows = {}
        for k in sorted({max(1, c - 2), max(1, c - 1), c, c + 1, c + 2}):
            r = look(k)
            rows[str(k)] = "unstable" if r is None else {key: r[0].get(key) for key in ("utilization", "Wq", "P(wait<=target)", "P_lost") + (("cost",) if priced else ()) if r[0].get(key) is not None}
        cost = m.pop("cost")
        return self.answer({"servers": c, **m}, cost if priced else c, "optimal" if exact else "estimate", name + (", cheapest" if worse else ", smallest sufficient") + " number of servers",
                           objective_meaning="cost per time unit" if priced else "number of servers", nearby=rows)

    @staticmethod
    def tail(m, t, lam, mu, c, extra):
        """P(served after waiting at most t) for an entering customer when room, patience or population is limited.

        With j customers ahead in line the next step forward comes at rate c mu + j theta, and the customer gives up at rate theta.
        The first-passage probabilities follow from uniformization.
        """
        if all(extra[k] is None for k in ("capacity", "patience", "population")):
            return None
        theta, N = 0.0 if extra["patience"] is None else 1 / extra["patience"], extra["population"]
        room = math.inf if extra["capacity"] is None else int(extra["capacity"])
        birth = lambda k: 0.0 if k >= room else lam if N is None else max(0, N - k) * lam  # noqa: E731
        p = birth_death(birth, lambda k: min(k, c) * mu + max(0, k - c) * theta)
        seen = p * np.array([birth(k) for k in range(len(p))])  # state found by an entering customer
        seen /= seen.sum()
        ahead = np.arange(max(0, len(p) - c))
        if not len(ahead) or t <= 0:
            return float(seen[:c].sum())
        step = c * mu + ahead * theta
        top = step[-1] + theta
        n = top * t
        if n > 200_000:
            return None
        from scipy.stats import poisson

        weight, f, total = poisson.pmf(np.arange(int(n + 10 * math.sqrt(n) + 30)), n), np.zeros(len(ahead)), np.zeros(len(ahead))
        for w in weight:  # f[j] = probability of having been served after k uniform steps
            total += w * f
            f = f + (step * (np.r_[1.0, f[:-1]] - f) - theta * f) / top
        return float(seen[:c].sum() + seen[c:] @ total)


@register
class QueueNetwork(Analytic):
    name = "queue_network"
    family = FAMILY
    summary = "Several stations with routing: finds the bottleneck; open (arrivals from outside) or closed (fixed number of jobs, pallets, users)"
    method = "Jackson network"
    fields = {"stations": "{name: {service_rate or service_time, servers, arrival_rate (open networks), service_cv2}}",
              "routing": "{from: {to: probability}}; what is left over leaves the system", "jobs": "closed network: jobs in circulation",
              "think_time": "closed network: delay outside the stations", "visits": "closed network without routing: {station: visits per cycle}"}
    example = {"type": "queue_network", "stations": {"web": {"arrival_rate": 40, "service_rate": 30, "servers": 2}, "app": {"service_rate": 25, "servers": 3},
               "db": {"service_rate": 90}}, "routing": {"web": {"app": 0.8}, "app": {"db": 1.0}, "db": {"app": 0.3}}}

    def solve(self, data, budget, seed):
        st = need(data, "stations")
        names = list(st)
        n = len(names)
        mu = np.array([float(st[k].get("service_rate") or 1 / float(need({"type": self.name, **st[k]}, "service_time"))) for k in names])
        c = np.array([int(st[k].get("servers", 1)) for k in names])
        R = np.zeros((n, n))
        for a, row in (data.get("routing") or {}).items():
            for b, p in row.items():
                if a not in st or b not in st:
                    raise SpecError(f"Unknown station in routing: {a} -> {b}.")
                R[names.index(a), names.index(b)] = float(p)
        if (R.sum(1) > 1 + 1e-9).any() or (R < 0).any():
            raise SpecError("Routing probabilities must be >= 0 and sum to at most 1 per station.")
        if data.get("jobs") is not None:
            return self.closed(data, names, mu, c, R)
        ext = np.array([float(st[k].get("arrival_rate", 0)) for k in names])
        if ext.sum() <= 0:
            raise SpecError("An open network needs arrival_rate at one station or more; for a closed one give jobs.")
        try:
            lam = np.linalg.solve(np.eye(n) - R.T, ext)
        except np.linalg.LinAlgError as err:
            raise SpecError("Jobs can never leave this network; check the routing.") from err
        rho = lam / (c * mu)
        cv = np.array([float(st[k].get("service_cv2", 1)) for k in names])
        if (rho >= 1).any():
            worst = {k: f"needs {math.floor(a / m) + 1} servers, has {s}" for k, a, m, s, r in zip(names, lam, mu, c, rho) if r >= 1}
            return Result(self.name, "infeasible", method="stability condition", tier=TIERS[1], details={"overloaded": worst})
        rows, L = {}, 0.0
        for i, k in enumerate(names):
            if lam[i] <= 0:
                rows[k] = {"arrivals": 0}
                continue
            m, _, _ = queue_metrics(lam[i], mu[i], int(c[i]), cs2=cv[i])
            L += m["L"]
            rows[k] = {"arrivals": lam[i], "utilization": m["utilization"], "wait": m["Wq"], "in_system": m["L"]}
        exact = (cv == 1).all()
        return self.answer({"time_in_system": L / ext.sum(), "jobs_in_system": L, "stations": rows, "bottleneck": names[int(np.argmax(rho))]}, L / ext.sum(),
                           "exact" if exact else "estimate", "open Jackson network" if exact else "decomposition approximation",
                           objective_meaning="mean time from entry to exit", max_total_arrivals=ext.sum() / rho.max())

    def closed(self, data, names, mu, c, R):
        n, N, Z = len(names), int(data["jobs"]), float(data.get("think_time", 0))
        if data.get("visits"):
            v = np.array([float(data["visits"].get(k, 0)) for k in names])
        else:
            if not np.allclose(R.sum(1), 1):
                raise SpecError("In a closed network every routing row must sum to 1 (or give visits).")
            v = np.linalg.lstsq(np.vstack([R.T - np.eye(n), np.eye(n)[0]]), np.r_[np.zeros(n), 1.0], rcond=None)[0]
        # exact mean value analysis with load-dependent marginal probabilities
        p = [np.r_[1.0, np.zeros(N)] for _ in range(n)]
        curve = []
        for k in range(1, N + 1):
            W = np.array([sum(j / (mu[i] * min(j, c[i])) * p[i][j - 1] for j in range(1, k + 1)) for i in range(n)])
            X = k / (Z + v @ W)
            for i in range(n):
                j = np.arange(1, k + 1)
                new = np.zeros(N + 1)
                new[1:k + 1] = X * v[i] / (mu[i] * np.minimum(j, c[i])) * p[i][:k]
                new[0] = max(0.0, 1 - new.sum())
                p[i] = new
            curve.append(X)
        rho = X * v / (mu * c)
        rows = {k: {"utilization": rho[i], "time_per_visit": W[i], "in_system": X * v[i] * W[i]} for i, k in enumerate(names)}
        cap = 1 / max(v / (mu * c))
        return self.answer({"throughput": X, "cycle_time": N / X, "stations": rows, "bottleneck": names[int(np.argmax(rho))]}, X, "exact", "mean value analysis",
                           objective_meaning="completed cycles per time unit", throughput_limit=cap,
                           throughput_by_jobs={str(k + 1): curve[k] for k in sorted({0, N // 4, N // 2, 3 * N // 4, N - 1}) if k < N})


# --- simulation -------------------------------------------------------------------------------

def sampler(info, rng, size=4096):
    """Endless draws from {"dist": ...}, a constant, or a list of observed values."""
    if isinstance(info, (int, float)):
        while True:
            yield float(info)
    if isinstance(info, list):
        data = np.asarray(info, float)
        draw = lambda: rng.choice(data, size)  # noqa: E731
    else:
        d = distribution(info)
        draw = lambda: d.rvs(size, random_state=rng)  # noqa: E731
    while True:
        yield from np.maximum(np.asarray(draw(), float), 0).tolist()


def mser(y):
    """Warm-up length by the MSER rule: the cut that minimizes the standard error of what remains."""
    y = np.asarray(y, float)
    m = len(y)
    tail, sq, left = np.cumsum(y[::-1])[::-1], np.cumsum(y[::-1] ** 2)[::-1], m - np.arange(m)
    stat = (sq - tail ** 2 / left) / left ** 2
    return int(np.argmin(stat[:m // 2 + 1]))


@register
class Simulation(Problem):
    name = "simulation"
    family = FAMILY
    summary = "Discrete-event simulation of a process: any distributions, priorities, limited buffers, breakdowns, several job types; compares scenarios"
    fields = {"stations": "{name: {servers, service: {dist...} or constant or {job type: ...}, buffer (waiting places), discipline: fifo | priority | spt, "
              "failure: {uptime: {...}, repair: {...}}, setup (time when the job type changes)}}",
              "arrivals": "{job type: {interarrival: {dist...}, route: [stations], priority (small = first), batch}}; routes may use routing instead",
              "routing": "{from: {to: probability}} for random routes; start with route: [first station]",
              "horizon": "simulated time per run", "runs": "independent runs (default: adaptive)", "precision": "target relative half-width of the interval, default 0.02",
              "warmup": "time to discard (default: MSER rule on pilot runs)", "terminating": "true: start empty and stop at horizon (a shop day); no warm-up is removed",
              "wait_target": "report the share of jobs that wait at most this long in total",
              "scenarios": "{name: {station: {changed fields}}} compared on common random numbers"}
    example = {"type": "simulation", "stations": {"cut": {"servers": 1, "service": {"dist": "triangular", "low": 2, "mode": 3, "high": 5}},
               "paint": {"servers": 2, "service": {"dist": "lognormal", "mu": 1.8, "sigma": 0.4}}},
               "arrivals": {"part": {"interarrival": {"dist": "exponential", "rate": 0.25}, "route": ["cut", "paint"]}}, "horizon": 5000,
               "scenarios": {"third painter": {"paint": {"servers": 3}}}}

    def load(self, spec):
        st, arr = need(spec, "stations"), need(spec, "arrivals")
        routing = spec.get("routing") or {}
        for k, a in arr.items():
            for s in need({"type": "simulation", **a}, "route"):
                if s not in st:
                    raise SpecError(f"Job type {k} visits the unknown station {s}.")
            need({"type": "simulation", **a}, "interarrival")
        for a, row in routing.items():
            if a not in st or any(b not in st for b in row) or sum(row.values()) > 1 + 1e-9:
                raise SpecError(f"Routing from {a}: unknown station or probabilities above 1.")
        for k, s in st.items():
            need({"type": "simulation", **s}, "service")
            if s.get("discipline", "fifo") not in ("fifo", "priority", "spt"):
                raise SpecError("discipline must be fifo, priority or spt.")
        for name, change in (spec.get("scenarios") or {}).items():
            if any(k not in st for k in change):
                raise SpecError(f"Scenario {name} changes an unknown station.")
        d = {"st": st, "arr": arr, "routing": routing, "T": float(need(spec, "horizon")), "runs": spec.get("runs"), "eps": float(spec.get("precision", 0.02)),
             "warmup": spec.get("warmup"), "term": bool(spec.get("terminating")), "target": spec.get("wait_target"), "scen": spec.get("scenarios") or {}}
        rng = np.random.default_rng(0)
        for info in [a["interarrival"] for a in arr.values()] + [x for s in st.values() for x in self.times(s["service"], arr).values()]:
            next(sampler(info, rng))
        return d

    @staticmethod
    def times(service, arr):
        """Service time description per job type."""
        return {k: service[k] for k in arr if k in service} if isinstance(service, dict) and "dist" not in service else {k: service for k in arr}

    def profile(self, d):
        return {"stations": len(d["st"]), "job_types": len(d["arr"]), "scenarios": 1 + len(d["scen"])}

    def plan(self, d, budget):
        return {"tier": TIERS[5], "steps": [{"method": "discrete-event simulation", "why": "No formula covers this process."},
                                            {"method": "MSER warm-up rule, independent runs", "why": "Confidence intervals show how far the averages can be trusted."}]}

    def run(self, d, stations, seed, horizon):
        """One replication. Every random source has its own stream, so scenarios see the same customers."""
        order = {k: i for i, k in enumerate(sorted(d["st"]))}
        stream = lambda *key: np.random.default_rng([seed, *key])  # noqa: E731
        kinds = list(d["arr"])
        serve = {(s, k): sampler(info, stream(1, order[s], kinds.index(k))) for s in stations for k, info in self.times(stations[s]["service"], d["arr"]).items()}
        inter = {k: sampler(a["interarrival"], stream(2, i)) for i, (k, a) in enumerate(d["arr"].items())}
        coin = stream(3)
        fail = {s: (sampler(v["failure"]["uptime"], stream(4, order[s])), sampler(v["failure"]["repair"], stream(5, order[s]))) for s, v in stations.items() if v.get("failure")}
        free = {s: int(v.get("servers", 1)) for s, v in stations.items()}
        room = {s: math.inf if v.get("buffer") is None else int(v["buffer"]) for s, v in stations.items()}
        rule = {s: v.get("discipline", "fifo") for s, v in stations.items()}
        line: dict = {s: [] for s in stations}
        blocked: dict = {s: [] for s in stations}  # jobs that finished elsewhere and wait for a place here
        last, busy, area, mark = dict.fromkeys(stations), dict.fromkeys(stations, 0.0), dict.fromkeys(stations, 0.0), dict.fromkeys(stations, 0.0)
        events, tick, done, lost, down, waits = [], 0, [], 0, dict.fromkeys(stations, 0), {s: [] for s in stations}

        def push(t, what, *args):
            nonlocal tick
            tick += 1
            heapq.heappush(events, (t, tick, what, args))

        def track(s, t):
            area[s] += len(line[s]) * (t - mark[s])
            mark[s] = t

        def start(s, t):
            while free[s] > 0 and down[s] == 0 and line[s]:
                track(s, t)
                _, _, job, since, dur = heapq.heappop(line[s])
                job["wait"] += t - since
                waits[s].append((t, t - since))
                if stations[s].get("setup") and last[s] not in (None, job["kind"]):
                    dur += float(stations[s]["setup"])
                last[s] = job["kind"]
                free[s] -= 1
                busy[s] += min(dur, max(0.0, horizon - t))
                push(t + dur, "end", s, job)
                if blocked[s]:  # a place in the buffer opened
                    src, j = blocked[s].pop(0)
                    free[src] += 1
                    enter(s, t, j)
                    start(src, t)

        def enter(s, t, job):
            nonlocal tick
            tick += 1
            if (s, job["kind"]) not in serve:
                raise SpecError(f"Station {s} has no service time for job type {job['kind']}.")
            dur = next(serve[s, job["kind"]])
            key = {"fifo": 0.0, "priority": job["prio"], "spt": dur}[rule[s]]
            track(s, t)
            heapq.heappush(line[s], (key, tick, job, t, dur))
            start(s, t)

        def has_room(s):
            return len(line[s]) < room[s] or (free[s] > 0 and down[s] == 0 and not line[s])

        for k in kinds:
            push(next(inter[k]), "new", k)
        for s in fail:
            push(next(fail[s][0]), "down", s)
        limit = 3_000_000
        while events:
            t, _, what, args = heapq.heappop(events)
            if t > horizon:
                break
            limit -= 1
            if limit < 0:
                raise SpecError("More than 3 million events in one run: shorten the horizon.")
            if what == "new":
                k = args[0]
                a = d["arr"][k]
                push(t + next(inter[k]), "new", k)
                for _ in range(int(a.get("batch", 1))):
                    job = {"kind": k, "prio": float(a.get("priority", 0)), "born": t, "wait": 0.0, "step": 0}
                    if has_room(a["route"][0]):
                        enter(a["route"][0], t, job)
                    else:
                        lost += 1
            elif what == "end":
                s, job = args
                route = d["arr"][job["kind"]]["route"]
                job["step"] += 1
                nxt = route[job["step"]] if job["step"] < len(route) else None
                if nxt is None and s in d["routing"]:
                    u = coin.random()
                    for b, p in d["routing"][s].items():
                        u -= p
                        if u < 0:
                            nxt = b
                            break
                if nxt is not None and not has_room(nxt) and nxt != s:
                    blocked[nxt].append((s, job))  # keeps its server until there is room
                    continue
                free[s] += 1
                if nxt is None:
                    done.append((job["born"], t, job["wait"], job["kind"]))
                else:
                    enter(nxt, t, job)
                start(s, t)
            elif what == "down":
                s = args[0]
                down[s] = 1
                push(t + next(fail[s][1]), "up", s)
            else:
                s = args[0]
                down[s] = 0
                push(t + next(fail[s][0]), "down", s)
                start(s, t)
        for s in stations:
            track(s, horizon)
        in_system = sum(len(line[s]) for s in stations)
        return {"done": done, "lost": lost, "busy": busy, "area": area, "waits": waits, "left": in_system}

    def measure(self, d, stations, seed, cut):
        r, T = self.run(d, stations, seed, d["T"]), d["T"]
        done = [x for x in r["done"] if x[0] >= cut]
        if not done:
            raise SpecError("No job finished within the horizon; make it longer.")
        flow, wait = np.array([b - a for a, b, _, _ in done]), np.array([w for _, _, w, _ in done])
        out = {"throughput": sum(b >= cut for _, b, _, _ in r["done"]) / (T - cut), "time_in_system": flow.mean(), "wait": wait.mean(), "wait_p95": np.quantile(wait, 0.95)}
        if d["target"] is not None:
            out["P(wait<=target)"] = float((wait <= d["target"]).mean())
        if any(v.get("buffer") is not None for v in stations.values()):
            out["lost_share"] = r["lost"] / max(1, r["lost"] + len(r["done"]))
        for k in d["arr"] if len(d["arr"]) > 1 else ():
            mine = [b - a for a, b, _, kind in done if kind == k]
            if mine:
                out[f"time_in_system[{k}]"] = float(np.mean(mine))
        for s, v in stations.items():
            out[f"utilization[{s}]"] = r["busy"][s] / (T * int(v.get("servers", 1)))
            w = [x for t, x in r["waits"][s] if t >= cut]
            out[f"wait[{s}]"] = float(np.mean(w)) if w else 0.0
        return out, r["left"]

    def solve(self, d, budget, seed):
        from scipy.stats import t as student

        end = time.perf_counter() + budget
        cases = {"base": d["st"], **{k: {s: {**v, **ch.get(s, {})} for s, v in d["st"].items()} for k, ch in d["scen"].items()}}
        warn, cut = [], 0.0
        if not d["term"]:
            if d["warmup"] is not None:
                cut = float(d["warmup"])
            else:
                bins = 100  # averaging several pilot runs per time slice separates the start-up trend from noise
                total, count = np.zeros(bins), np.zeros(bins)
                for i in range(8):
                    for a, b, _, _ in self.run(d, d["st"], seed + 10 ** 6 + i, d["T"])["done"]:
                        k = min(bins - 1, int(a / d["T"] * bins))
                        total[k] += b - a
                        count[k] += 1
                k = mser((total / np.maximum(count, 1))[:max(10, int(np.count_nonzero(count) * 0.95))])
                cut = d["T"] * k / bins
                if k >= 40:
                    warn.append("The start-up phase does not fade within the horizon: the system may be overloaded, or the horizon is too short.")
        rows: dict = {k: [] for k in cases}
        want = int(d["runs"]) if d["runs"] else None
        i, piled = 0, dict.fromkeys(cases, 0)
        while True:
            for k, st in cases.items():
                m, left = self.measure(d, st, seed + i, cut)
                rows[k].append(m)
                piled[k] += left
            i += 1
            if want is not None:
                if i >= want or time.perf_counter() > end:
                    break
                continue
            if i >= 10:
                x = np.array([r["time_in_system"] for r in rows["base"]])
                if student.ppf(0.975, i - 1) * x.std(ddof=1) / math.sqrt(i) <= d["eps"] * x.mean() or i >= 1000:
                    break
            if time.perf_counter() > end and i >= 3:
                warn.append(f"Stopped after {i} runs because the time was used up; the intervals are wider than requested.")
                break

        def interval(values):
            x = np.array(values)
            half = student.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else math.nan
            return {"mean": x.mean(), "low": x.mean() - half, "high": x.mean() + half}

        summary = {k: {m: interval([r[m] for r in rs if m in r]) for m in rs[0]} for k, rs in rows.items()}
        for k, st in cases.items():
            full = [s for s in st if summary[k][f"utilization[{s}]"]["mean"] > 0.985]
            if full and not d["term"]:
                warn.append(f"{k}: {', '.join(full)} is practically saturated; the waiting time grows with the horizon and has no steady value.")
        details = {"runs": i, "warmup_removed": cut, "horizon": d["T"], "interval": "95% confidence interval of the mean"}
        if len(cases) > 1:
            details["difference_to_base"] = {k: {m: interval([a[m] - b[m] for a, b in zip(rows[k], rows["base"])])
                                                 for m in ("time_in_system", "wait", "throughput")} for k in cases if k != "base"}
        return Result(self.name, "estimate", summary if len(cases) > 1 else summary["base"], summary["base"]["time_in_system"]["mean"],
                      method="discrete-event simulation with independent runs", tier=TIERS[5], details={**details, "objective_meaning": "mean time in system (base case)"}, warnings=warn)
