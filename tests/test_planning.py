"""Rules, routing, queues, simulation and production planning against brute force, exact formulas and published values."""
import itertools
import math

import numpy as np
import pytest

import supersolver as s
from supersolver import fast
from supersolver.core import SpecError


def solve(t=6, **spec):
    r = s.solve(spec, time_limit=t).to_dict()
    assert not [w for w in r.get("warnings", []) if "contradict" in w], r["warnings"]  # model and evaluate() disagree
    return r


# --- constraint language ---

def test_constraint_matches_enumeration():
    rng = np.random.default_rng(1)
    for _ in range(12):
        a, b, c, k = (int(v) for v in rng.integers(1, 6, 4))
        r = solve(type="constraint", variables={"x": [0, 6], "y": [-3, 5], "z": {"values": [1, 4, 6]}}, sense="max",
                  constraints=[f"x*y + z <= {10 + k}", f"abs(x - y) >= {k % 3} or z = 4", "implies(x > 3, y < 3)", "max(x, z) != 5"],
                  objective=f"{a} x + {b} y - {c} z + (x = z)")
        best = max(a * x + b * y - c * z + (x == z) for x in range(7) for y in range(-3, 6) for z in (1, 4, 6)
                   if x * y + z <= 10 + k and (abs(x - y) >= k % 3 or z == 4) and (x <= 3 or y < 3) and max(x, z) != 5)
        assert (r["status"], r["objective"]) == ("optimal", best)


def test_constraint_globals():
    r = solve(type="constraint", variables={"s": {"size": 4, "low": 0, "high": 20}}, data={"d": [3, 4, 2, 5], "q": [1, 2, 2, 1]}, constraints=["cumulative(s, d, q, 3)", "no_overlap([s[0], s[3]], [3, 5])"],
              objective="max(s[i] + d[i] for i in range(4))", sense="min")
    brute = min(max(a + d for a, d in zip(st, (3, 4, 2, 5))) for st in itertools.product(range(9), repeat=4)
                if (st[0] + 3 <= st[3] or st[3] + 5 <= st[0]) and all(sum(q for a, d, q in zip(st, (3, 4, 2, 5), (1, 2, 2, 1)) if a <= t < a + d) <= 3 for t in range(14)))
    assert r["status"] == "optimal" and r["objective"] == brute
    tour = solve(type="constraint", variables={"n": {"size": 5, "low": 0, "high": 4}}, data={"c": [[0, 3, 9, 9, 1], [1, 0, 3, 9, 9], [9, 1, 0, 3, 9], [9, 9, 1, 0, 3], [3, 9, 9, 1, 0]]},
                 constraints=["circuit(n)"], objective="sum(c[i][n[i]] for i in range(5))")
    assert tour["objective"] == 5
    assert solve(type="constraint", variables={"x": {"size": 3, "low": 0, "high": 9}}, constraints=["table([x[0], x[1]], [[1, 2], [3, 4]])", "x[2] = x[0] * x[1] // 5", "x[2] in [2, 7]"])["solution"]["x"] == [3, 4, 2]


def test_constraint_conflict_and_errors():
    r = solve(type="constraint", variables={"x": [0, 10], "y": [0, 10]}, constraints={"a": "x + y >= 15", "b": "x <= 6", "c": "y <= 8", "free": "x >= 1"})
    assert r["status"] == "infeasible" and r["details"]["conflicting_rules"] == ["a", "b", "c"]
    for bad in ("x + 1", "x.real > 1", "__import__('os')", "x / 2 = 1", "q > 1", "x > 1.5 y"):
        with pytest.raises(SpecError):
            solve(type="constraint", variables={"x": [0, 3], "y": [0, 3]}, constraints=[bad])


# --- routing kernels ---

@pytest.mark.skipif(not fast.AVAILABLE, reason="numba missing")
def test_compiled_tour_kernel():
    rng = np.random.default_rng(0)
    length = lambda D, t: D[t, np.roll(t, -1)].sum()  # noqa: E731
    for n in (5, 8, 13, 60):
        for seed in range(8):
            xy = rng.random((n, 2))
            D = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
            t = rng.permutation(n).astype(np.int64)
            near = np.argsort(D + 9 * np.eye(n), 1)[:, :min(10, n - 1)].astype(np.int64)
            before = length(D, t)
            gain = fast._kicks(D, near, t, 200, seed)
            assert sorted(t) == list(range(n)) and before - gain == pytest.approx(length(D, t))
            if n == 8:
                assert length(D, t) == pytest.approx(min(length(D, np.array((0, *p))) for p in itertools.permutations(range(1, 8))) if seed < 2 else length(D, t))


def test_open_tour_large_and_bound():
    xy = (np.random.default_rng(4).random((30, 2)) * 100).tolist()
    exact = solve(12, type="tsp", coords=xy, open=True)
    assert exact["status"] == "optimal" and exact["solution"][0] == 0
    big = solve(4, type="tsp", coords=(np.random.default_rng(4).random((400, 2)) * 100).tolist(), open=True)
    assert big["status"] == "feasible" and big["gap"] < 0.04


# --- queues ---

def test_queue_formulas():
    q = lambda **k: solve(type="queue", **k)["solution"]  # noqa: E731
    assert q(arrival_rate=2, service_rate=3, servers=1)["Wq"] == pytest.approx(2 / 3)
    assert q(arrival_rate=2, service_rate=3, servers=1, service_cv2=0)["Wq"] == pytest.approx(1 / 3)  # M/D/1 waits half as long
    r = q(arrival_rate=2, service_rate=3, servers=2, capacity=2)  # Erlang B
    a = 2 / 3
    assert r["P_blocked"] == pytest.approx(a * a / 2 / (1 + a + a * a / 2))
    r = q(arrival_rate=10, service_rate=1, servers=7, patience=1)  # patience = service time: the number in system is Poisson(10)
    assert r["L"] == pytest.approx(10) and r["P_empty"] == pytest.approx(math.exp(-10))
    # machine repair, solved as a linear system
    n, lam, mu = 5, 0.3, 1.0
    Q = np.zeros((n + 1, n + 1))
    for k in range(n):
        Q[k, k + 1], Q[k + 1, k] = (n - k) * lam, min(k + 1, 2) * mu
    Q -= np.diag(Q.sum(1))
    p = np.linalg.lstsq(np.vstack([Q.T, np.ones(n + 1)]), np.r_[np.zeros(n + 1), 1], rcond=None)[0]
    assert q(arrival_rate=lam, service_rate=mu, servers=2, population=n)["L"] == pytest.approx(p @ np.arange(n + 1))
    assert solve(type="queue", arrival_rate=5, service_rate=1, servers=4)["status"] == "infeasible"


def test_waiting_time_with_impatience():
    k = dict(type="queue", arrival_rate=4, service_rate=1, servers=5)
    assert solve(**k, capacity=400, target_wait=0.7)["solution"]["P(wait<=target)"] == pytest.approx(solve(**k, target_wait=0.7)["solution"]["P(wait<=target)"])
    r = solve(type="queue", arrival_rate=4, service_rate=1, servers=3, patience=2, target_wait=0.6)["solution"]
    share = []
    for seed in range(8):
        g, free, now, ok, n = np.random.default_rng(seed), [0.0] * 3, 0.0, 0, 20_000
        for a, b, p in zip(g.exponential(0.25, n), g.exponential(1, n), g.exponential(2, n)):
            now += a
            wait = max(0.0, min(free) - now)
            if wait <= p:
                free[free.index(min(free))] = now + wait + b
                ok += wait <= 0.6
        share.append(ok / n)
    assert abs(np.mean(share) - r["P(wait<=target)"]) < 4 * np.std(share, ddof=1) / math.sqrt(8)
    best = solve(type="queue", arrival_rate=100, service_time=0.05, target_wait=20 / 3600, service_level=0.8, patience=0.1)
    assert best["solution"]["servers"] == 7 and best["details"]["nearby"]["6"]["P(wait<=target)"] < 0.8


def test_staffing_is_minimal():
    base = dict(type="queue", arrival_rate=100, service_time=0.05, target_wait=20 / 3600)
    r = solve(**base, service_level=0.8)
    c = r["solution"]["servers"]
    p = [solve(**base, servers=k)["solution"]["P(wait<=target)"] for k in (c - 1, c)]
    assert p[0] < 0.8 <= p[1]
    cost = lambda k: solve(type="queue", arrival_rate=50, service_rate=6, server_cost=20, wait_cost=30, servers=k)["objective"]  # noqa: E731
    r = solve(type="queue", arrival_rate=50, service_rate=6, server_cost=20, wait_cost=30)
    assert r["objective"] == pytest.approx(min(cost(k) for k in range(9, 25)))


def test_closed_network_matches_markov_chain():
    r = solve(type="queue_network", stations={"a": {"service_rate": 2, "servers": 2}, "b": {"service_rate": 3}}, routing={"a": {"b": 1}, "b": {"a": 1}}, jobs=4)
    n, Q = 4, np.zeros((5, 5))  # state = jobs at a
    for k in range(n + 1):
        if k:
            Q[k, k - 1] = min(k, 2) * 2
        if k < n:
            Q[k, k + 1] = 3
    Q -= np.diag(Q.sum(1))
    p = np.linalg.lstsq(np.vstack([Q.T, np.ones(5)]), np.r_[np.zeros(5), 1], rcond=None)[0]
    assert r["solution"]["throughput"] == pytest.approx(3 * (1 - p[4]))


def test_simulation_agrees_with_theory():
    exp = lambda rate: {"dist": "exponential", "rate": rate}  # noqa: E731
    r = s.solve({"type": "simulation", "stations": {"a": {"servers": 2, "service": exp(1)}, "b": {"service": exp(2.5)}}, "arrivals": {"x": {"interarrival": exp(1.4), "route": ["a", "b"]}},
                 "horizon": 1500, "runs": 40}, time_limit=20).to_dict()
    theory = solve(type="queue_network", stations={"a": {"service_rate": 1, "servers": 2, "arrival_rate": 1.4}, "b": {"service_rate": 2.5}}, routing={"a": {"b": 1}})["objective"]
    m = r["solution"]["time_in_system"]
    assert abs(m["mean"] - theory) < 2.2 * (m["high"] - m["mean"])
    lost = s.solve({"type": "simulation", "stations": {"a": {"service": exp(1), "buffer": 2}}, "arrivals": {"x": {"interarrival": exp(1), "route": ["a"]}}, "horizon": 2000, "runs": 30}, time_limit=20).to_dict()["solution"]["lost_share"]
    assert abs(lost["mean"] - 0.25) < 2.2 * (lost["high"] - lost["mean"])  # M/M/1/3 at full load blocks 1 in 4


# --- production ---

def test_lot_sizing_against_enumeration():
    rng = np.random.default_rng(2)
    for _ in range(5):
        dem, K, h = rng.integers(0, 40, 6), float(rng.integers(20, 120)), 1.5
        def cost(mask):
            total, last = 0.0, None
            for t in range(6):
                if mask >> t & 1:
                    last, total = t, total + K
                if dem[t]:
                    if last is None:
                        return math.inf
                    total += h * (t - last) * dem[t]
            return total
        best = min(cost(m) for m in range(64))
        spec = {"items": {"A": {"demand": dem.tolist(), "setup_cost": K, "holding_cost": h}}}
        assert solve(type="lot_sizing", **spec)["objective"] == pytest.approx(best)
        r = solve(type="lot_sizing", **spec, capacity=1000)  # the integer model must agree with the recursion
        assert r["status"] == "optimal" and r["objective"] == pytest.approx(best)


def test_mrp_example():
    r = solve(type="mrp", demand={"X": [0, 0, 100]}, bom={"X": {"Y": 2}}, items={"X": {"lead_time": 1, "stock": 20}, "Y": {"lead_time": 1, "safety_stock": 10, "stock": 10}})
    assert r["solution"] == {"X": [0, 80, 0], "Y": [160, 0, 0]}
    late = solve(type="mrp", demand={"X": [5]}, items={"X": {"lead_time": 2}})
    assert late["details"]["late_orders"] and late["warnings"]


JACKSON = {"tasks": {str(i + 1): t for i, t in enumerate([6, 2, 5, 7, 1, 2, 3, 6, 5, 5, 4])}, "precedence": [["1", "2"], ["1", "3"], ["1", "4"], ["1", "5"], ["2", "6"], ["3", "7"], ["4", "7"], ["5", "7"], ["6", "8"], ["7", "9"], ["8", "10"], ["9", "11"], ["10", "11"]]}


@pytest.mark.parametrize("cycle,stations", [(7, 8), (9, 6), (10, 5), (13, 4), (14, 4), (21, 3)])
def test_line_balancing_jackson(cycle, stations):  # published optima of the Jackson instance
    assert (r := solve(type="line_balancing", **JACKSON, cycle_time=cycle))["objective"] == stations and r["status"] == "optimal"


def test_line_balancing_cycle():
    r = solve(type="line_balancing", **JACKSON, stations=4)
    assert r["status"] == "optimal" and r["objective"] == 12


def test_roster_rules():
    r = solve(type="roster", employees={"A": {"off": [1, 2]}, "B": {"skills": ["day"]}, "C": {}, "D": {"wishes": {"3,night": 5}}}, days=7, shifts=["day", "night"], demand={"day": 1, "night": 1},
              forbidden=[["night", "day"]], max_consecutive=3, min_consecutive_off=2, max_shifts=5)
    assert r["status"] == "optimal" and not r["details"]["missing"]
    assert r["solution"]["A"][:2] == ["-", "-"] and "night" not in r["solution"]["B"]
    short = solve(type="roster", employees=["A"], days=3, shifts=["day"], demand={"day": 1}, max_consecutive=1)
    assert len(short["details"]["missing"]) == 1 and short["warnings"]


# Zheng and Federgruen (1991), Table I: mean demand, s*, S*, cost for K=64, h=1, p=9, no lead time
ZF = """10 6 40 35.022|15 10 49 42.698|20 14 62 49.173|25 19 56 54.262|30 23 66 57.819|35 28 77 61.215|40 33 87 64.512|45 37 97 67.776|50 42 108 70.975|55 47 118 74.149|60 52 129 77.306
65 56 75 78.518|70 62 81 79.037|75 67 86 79.554|21 15 65 50.406|22 16 68 51.632|23 17 52 52.757|24 18 54 53.518|51 43 110 71.611|52 44 112 72.246|59 51 126 76.679|61 52 131 77.929|63 54 73 78.287|64 55 74 78.402"""


@pytest.mark.parametrize("row", ZF.replace("\n", "|").split("|"))
def test_inventory_policy_published(row):
    mean, s0, S0, cost = map(float, row.split())
    r = solve(type="inventory_policy", demand={"dist": "poisson", "mean": mean}, order_cost=64, holding_cost=1, shortage_cost=9)
    assert (r["solution"]["s"], r["solution"]["S"]) == (s0, S0) and r["objective"] == pytest.approx(cost, abs=6e-4)


def test_inventory_policy_by_simulation():
    r = solve(type="inventory_policy", demand=[0, 1, 2, 2, 3, 5], order_cost=10, holding_cost=1, shortage_cost=6, lead_time=2)
    rng, lo, hi = np.random.default_rng(0), r["solution"]["s"], r["solution"]["S"]
    D, pos, pipe, net, total, n = rng.choice([0, 1, 2, 2, 3, 5], 200_000), hi, [0, 0], hi, 0.0, 200_000
    for x in D:
        order = hi - pos if pos <= lo else 0
        pos += order
        total += 10 * (order > 0)
        pipe.append(order)
        net += pipe.pop(0)
        net, pos = net - x, pos - x
        total += max(net, 0) + 6 * max(-net, 0)
    assert total / n == pytest.approx(r["objective"], rel=0.02)


def test_cutting_stock():
    assert solve(type="cutting_stock", stock=5600, lengths=[1380, 1520, 1560, 1710, 1820, 1880, 1930, 2000, 2050, 2100, 2140, 2150, 2200], quantities=[22, 25, 12, 14, 18, 18, 20, 10, 12, 14, 16, 18, 20])["objective"] == 73
    r = solve(type="cutting_stock", stock=[{"length": 10, "cost": 10}, {"length": 6, "cost": 5.5, "available": 2}], lengths=[5.5, 3, 2], quantities=[3, 4, 5], kerf=0.2)
    pats = {6: [(1, 0, 0), (0, 1, 1), (0, 0, 2), (0, 1, 0)], 10: [p for p in itertools.product(range(2), range(4), range(5)) if 5.7 * p[0] + 3.2 * p[1] + 2.2 * p[2] <= 10.2]}
    best = {(0, 0, 0): 0.0}
    need = (3, 4, 5)
    for size, cost, reps in ((6, 5.5, 2), (10, 10, 12)):
        for _ in range(reps):
            nxt = dict(best)
            for state, c in best.items():
                for p in pats[size]:
                    new = tuple(min(n, a + b) for n, a, b in zip(need, state, p))
                    nxt[new] = min(nxt.get(new, math.inf), c + cost)
            best = nxt
    assert r["objective"] == pytest.approx(best[need])


def test_packing_2d():
    r = solve(type="packing_2d", rectangles=[[2, 12], [7, 12], [8, 6], [3, 6], [3, 5], [5, 5], [3, 12], [3, 7], [5, 7], [2, 6], [3, 2], [4, 2], [3, 4], [4, 4], [9, 2], [11, 2]], width=20, t=15)
    assert r["objective"] == 20 and r["status"] == "optimal"  # Hopper and Turton C1P1
    r = solve(type="packing_2d", rectangles=[[6, 6]], quantities=[5], width=10, height=13)
    assert r["objective"] == 3 and r["status"] == "optimal"


def test_safety_stock_against_enumeration():
    from scipy.stats import norm

    rng = np.random.default_rng(0)
    for _ in range(6):
        n = 5
        T, h = rng.integers(1, 4, n), np.sort(rng.integers(1, 20, n))
        links = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.45]
        ends = {i: int(rng.integers(0, 2)) for i in range(n) if all(a != i for a, _ in links)}
        var = [0.0] * n
        for i in reversed(range(n)):
            var[i] = float(rng.integers(5, 20)) ** 2 if i in ends else sum(var[j] for a, j in links if a == i)
        stages = {str(i): {"time": int(T[i]), "holding_cost": int(h[i]), **({"demand_mean": 50, "demand_sd": math.sqrt(var[i]), "quote": ends[i]} if i in ends else {})} for i in range(n)}
        r = solve(type="safety_stock", stages=stages, links=[[str(a), str(b)] for a, b in links])
        best = math.inf
        for S in itertools.product(*(range(ends.get(i, 9) + 1) for i in range(n))):
            tau = [max([0, *(S[a] for a, b in links if b == i)]) + T[i] - S[i] for i in range(n)]
            if min(tau) >= 0:
                best = min(best, sum(h[i] * norm.ppf(0.95) * math.sqrt(var[i] * tau[i]) for i in range(n)))
        assert r["status"] == "optimal" and r["objective"] == pytest.approx(best, rel=1e-6)
