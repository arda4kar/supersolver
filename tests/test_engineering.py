"""Quality, reliability, economics, computing and electrical types against brute force and textbook results."""
import itertools
import math

import numpy as np
import pytest

import supersolver as s
from supersolver import quality
from supersolver.core import SpecError


def solve(t=6, **spec):
    r = s.solve(spec, time_limit=t).to_dict()
    assert not [w for w in r.get("warnings", []) if "contradict" in w], r["warnings"]  # model and evaluate() disagree
    return r


# --- quality ---

def test_chart_constants():
    for n, d2, d3, c in ((2, 1.128, 0.853, 0.7979), (5, 2.326, 0.864, 0.9400), (10, 3.078, 0.797, 0.9727)):
        assert quality.range_constants(n) == pytest.approx((d2, d3), abs=1e-3) and quality.c4(n) == pytest.approx(c, abs=1e-4)


def test_control_charts():
    rng = np.random.default_rng(0)
    x = rng.normal(10, 1, 60)
    x[40:] += 1.2
    r = solve(type="control_chart", data=x.tolist(), baseline=30, chart="cusum")
    assert not r["solution"]["in_control"] and 41 <= r["solution"]["signals"]["upward shift"][0] <= 52
    assert solve(type="control_chart", data=x.tolist(), baseline=30, chart="ewma")["solution"]["first_signal"] > 40
    r = solve(type="control_chart", data=[12, 15, 8, 10, 4, 7, 16, 9, 14, 10, 5, 6, 17, 12, 22, 8, 10, 5, 13, 11, 20, 18, 24, 15, 9, 12, 7, 13, 9, 6], sizes=50)
    assert r["solution"]["center"] == pytest.approx(0.2313, abs=1e-4) and r["solution"]["upper"] == pytest.approx(0.4102, abs=1e-4)  # Montgomery, orange juice cans
    assert {15, 23} <= set(r["solution"]["signals"]["1 point beyond 3 sigma"])


def test_capability_skewed():
    x = np.random.default_rng(1).lognormal(0, 0.5, 400)
    r = solve(type="process_capability", data=x.tolist(), usl=6)
    m, sd = np.log(x).mean(), np.log(x).std()  # percentile method on the fitted lognormal
    fitted = (6 - math.exp(m)) / (math.exp(m + 3 * sd) - math.exp(m))
    assert r["solution"]["Cpk"] is None and r["objective"] == pytest.approx(fitted, rel=0.05) and r["warnings"]


def test_acceptance_plan_is_minimal():
    from scipy.stats import binom

    r = solve(type="acceptance_sampling", aql=0.02, ltpd=0.08)["solution"]
    ok = lambda n, c: binom.cdf(c, n, 0.02) >= 0.95 and binom.cdf(c, n, 0.08) <= 0.10  # noqa: E731
    assert ok(r["n"], r["c"]) and not any(ok(n, c) for n in range(1, r["n"]) for c in range(r["c"] + 2))


def test_designs():
    X, res, _ = quality.fractional(7, 4)
    assert X.shape == (8, 7) and res == 3 and np.allclose(X.T @ X, 8 * np.eye(7))
    assert quality.fractional(5, 1)[1] == 5 and quality.fractional(8, 4)[1] == 4 and quality.fractional(6, 2)[1] == 4
    for n in (8, 12, 16, 20, 24):
        P = quality.plackett_burman(n)
        assert np.allclose(P.T @ P, n * np.eye(n - 1))
    f = {k: [0, 1] for k in "abcde"}
    assert len(solve(type="design_experiment", factors=f, goal="optimize", runs=26)["solution"]["runs"]) == 26  # D-optimal
    r = solve(type="design_experiment", factors={"a": [0, 10], "b": [1, 2], "c": [3, 5]}, goal="optimize")
    assert all(0 <= v["a"] <= 10 for v in r["solution"]["runs"])


def test_experiment_analysis_recovers_truth():
    rng = np.random.default_rng(3)
    runs = solve(type="design_experiment", factors={"a": [0, 10], "b": [0, 4], "noise": [0, 1]}, goal="optimize", replicates=2)["solution"]["runs"]
    y = [50 - (v["a"] - 6) ** 2 + 3 * v["b"] + rng.normal(0, 0.5) for v in runs]
    data = {k: [v[k] for v in runs] for k in runs[0]}
    r = solve(type="analyze_experiment", data={**data, "y": y}, response="y", goal="max")
    names = {e["term"] for e in r["solution"]["effects"]}
    assert {"a", "b", "a^2"} <= names and r["solution"]["best_settings"]["a"] == pytest.approx(6, abs=0.4) and r["objective"] == pytest.approx(62, abs=1.5)


def test_gauge():
    rng = np.random.default_rng(5)
    part, oper = rng.normal(0, 3, 10), [-0.3, 0, 0.3]
    rows = [(p, o, part[p] + oper[o] + rng.normal(0, 0.4)) for p in range(10) for o in range(3) for _ in range(3)]
    r = solve(type="gauge_rr", data={"part": [a for a, *_ in rows], "operator": [b for _, b, _ in rows], "value": [c for *_, c in rows]})
    assert r["objective"] == pytest.approx(100 * math.sqrt((0.16 + 0.09) / (0.16 + 0.09 + part.var(ddof=1))), rel=0.35)


# --- reliability ---

def test_life_data():
    rng = np.random.default_rng(2)
    x = 1000 * rng.weibull(2.5, 400)
    r = solve(type="life_data", failures=x[x < 1100].tolist(), survivors=[1100] * int((x >= 1100).sum()), distribution="weibull")
    p = r["solution"]["parameters"]
    assert p["shape"] == pytest.approx(2.5, rel=0.12) and p["scale"] == pytest.approx(1000, rel=0.06) and r["details"]["failure_rate"].startswith("rising")
    few = solve(type="life_data", failures=[150, 340, 560, 800, 1130, 1720, 2470, 4210, 5230, 6890])
    assert "no evidence" in few["details"]["failure_rate"]


def test_system_reliability_bridge():
    p = dict(zip("abcde", (0.9, 0.8, 0.7, 0.95, 0.6)))
    paths = [["a", "b"], ["c", "d"], ["a", "e", "d"], ["c", "e", "b"]]
    r = solve(type="system_reliability", components=p, system={"parallel": [{"series": q} for q in paths]})
    brute = sum(math.prod(p[k] if v else 1 - p[k] for k, v in zip("abcde", st)) for st in itertools.product((0, 1), repeat=5) if any(all(st["abcde".index(k)] for k in q) for q in paths))
    assert r["objective"] == pytest.approx(brute)
    assert solve(type="system_reliability", components={"x": 0.9}, system={"k_of_n": [2, ["x1", "x2", "x3"]]})["objective"] == pytest.approx(0.972)


def test_redundancy_enumeration():
    st = {"a": (0.8, 12), "b": (0.7, 9), "c": (0.9, 25)}
    for spec, key in ((dict(target=0.97), "cost"), (dict(budget=110), "rel")):
        r = solve(type="redundancy", stages={k: {"reliability": a, "cost": c} for k, (a, c) in st.items()}, **spec)
        table = [(math.prod(1 - (1 - a) ** n for n, (a, _) in zip(ns, st.values())), sum(n * c for n, (_, c) in zip(ns, st.values()))) for ns in itertools.product(range(1, 9), repeat=3)]
        assert r["status"] == "optimal"
        if key == "cost":
            assert r["objective"] == min(c for R, c in table if R >= 0.97)
        else:
            assert r["details"]["system_reliability"] == pytest.approx(max(R for R, c in table if c <= 110))


def test_maintenance_optimum():
    r = solve(type="maintenance", life={"dist": "weibull", "shape": 2, "scale": 100}, planned_cost=10, failure_cost=100)
    t = np.linspace(0.01, 400, 200_001)
    R = np.exp(-(t / 100) ** 2)
    cost = (10 * R + 100 * (1 - R)) / (np.cumsum(R) * (t[1] - t[0]))
    assert r["objective"] == pytest.approx(cost[2000:].min(), rel=2e-3)
    assert solve(type="maintenance", life={"dist": "exponential", "rate": 0.01}, planned_cost=10, failure_cost=100)["solution"]["policy"] == "run to failure"


# --- economics ---

def test_cash_flow():
    r = solve(type="cash_flow", rate=0.1, projects={"A": [-100, 60, 60], "B": [-100, 0, 130]})["details"]["projects"]
    assert r["A"]["npv"] == pytest.approx(4.1322, abs=1e-4) and r["A"]["irr"] == pytest.approx(0.130662, abs=1e-5) and r["B"]["irr"] == pytest.approx(0.140175, abs=1e-5)
    multi = solve(type="cash_flow", rate=0.15, projects={"X": [-1000, 2300, -1320]})
    assert multi["details"]["projects"]["X"]["irr_candidates"] == pytest.approx([0.1, 0.2]) and multi["warnings"]
    loan = solve(type="depreciation", loan={"amount": 10000, "rate": 0.01, "periods": 12})
    assert loan["objective"] == pytest.approx(888.49, abs=0.01) and loan["details"]["schedule"][-1]["balance"] == pytest.approx(0, abs=1e-6)
    life = solve(type="depreciation", cost=100, resale=[60, 40, 25, 15], operating=[10, 20, 35, 55], rate=0)
    assert life["solution"]["replace_after"] == 1 or life["objective"] == pytest.approx(min((100 - r_ + sum([10, 20, 35, 55][:n])) / n for n, r_ in enumerate([60, 40, 25, 15], 1)))


def test_risk_analysis():
    from scipy.stats import norm

    r = solve(type="risk_analysis", inputs={"a": {"dist": "normal", "mean": 10, "sd": 3}, "b": {"dist": "normal", "mean": 5, "sd": 4}}, output="a - b", target=0)["solution"]["result"]
    assert r["sd"] == pytest.approx(5, rel=0.01) and r["P(>=target)"] == pytest.approx(norm.cdf(1), abs=2e-3)
    r = solve(type="risk_analysis", inputs={"a": {"dist": "normal", "mean": 10, "sd": 3}, "b": {"dist": "normal", "mean": 5, "sd": 4}}, output="a - b", correlations=[["a", "b", 0.8]])["solution"]["result"]
    rho = 2 * math.sin(math.pi * 0.8 / 6)
    assert r["sd"] == pytest.approx(math.sqrt(25 - 24 * rho), rel=0.01)
    r = solve(type="risk_analysis", inputs={"r": 0.1, "x": {"dist": "uniform", "low": 59, "high": 61}}, output="npv(r, -100, x, x)")
    assert r["objective"] == pytest.approx(4.1322, abs=0.01)


def test_work_study():
    r = solve(type="work_study", learning={"first_unit": 100, "rate": 0.8, "units": 4})
    assert r["solution"]["time_of_unit"] == pytest.approx(64) and r["objective"] == pytest.approx(100 + 80 + 70.21 + 64, abs=0.01)
    assert solve(type="work_study", observations=[1.0, 1.0, 1.0], rating=1.2, allowance=0.2)["objective"] == pytest.approx(1.5)


# --- computing ---

def test_placement_against_enumeration():
    rng = np.random.default_rng(7)
    for _ in range(4):
        w = {f"w{i}": {"cpu": int(rng.integers(1, 6)), "mem": int(rng.integers(1, 9))} for i in range(6)}
        nodes = {"s": {"cpu": 6, "mem": 8, "cost": 5}, "l": {"cpu": 12, "mem": 20, "cost": 9}}
        r = solve(type="placement", workloads=w, nodes=nodes, apart=[["w0", "w1"]])
        need = [tuple(v.values()) for v in w.values()]

        def price(group):
            c, m = sum(need[i][0] for i in group), sum(need[i][1] for i in group)
            return math.inf if {0, 1} <= set(group) else 5 if c <= 6 and m <= 8 else 9 if c <= 12 and m <= 20 else math.inf

        best = [0.0] + [math.inf] * 63
        for mask in range(1, 64):
            sub = mask
            while sub:
                best[mask] = min(best[mask], best[mask ^ sub] + price([i for i in range(6) if sub >> i & 1]))
                sub = (sub - 1) & mask
        assert r["objective"] == best[63]


def test_cloud_commitment_is_quantile_and_beats_neighbours():
    u = np.random.default_rng(1).integers(10, 60, 300)
    r = solve(type="cloud_commitment", usage=u.tolist(), on_demand=1.0, reserved=0.6)
    cost = lambda R: 300 * 0.6 * R + np.maximum(u - R, 0).sum()  # noqa: E731
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(min(cost(R) for R in range(61)))
    fam = {"a": u[:100].tolist(), "b": u[100:200].tolist()}
    r = solve(type="cloud_commitment", usage=fam, on_demand={"a": 1, "b": 2}, reserved={"a": 0.55, "b": 1.3}, savings_plan=0.3, spot={"price": 0.4, "max_share": 0.3})
    assert r["status"] == "optimal" and r["gap"] == 0  # the hour-by-hour bill reproduces the model


def test_cache_policies():
    from supersolver import computing as c

    rng = np.random.default_rng(0)
    w = np.arange(1, 501) ** -0.9
    trace = rng.choice(500, 20_000, p=w / w.sum()).tolist()

    def slow_lru(size):
        box, hits = [], 0
        for k in trace[:4000]:
            hits += k in box
            box = [k] + [v for v in box if v != k]
            box = box[:size]
        return hits

    assert c._lru(trace[:4000], 50) == slow_lru(50)
    best = c._belady(trace, 50)
    assert all(f(trace, 50) <= best for f in c.POLICIES.values()) and c._sieve(trace, 50) > c._fifo(trace, 50)
    assert c._belady([1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5], 3) == 5 and c._fifo([1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5], 3) == 3  # classic page reference string
    assert solve(type="cache", items=500, zipf=0.9, sizes=[50])["solution"]["hit_rates"]["50"]["LRU"] == pytest.approx(c._lru(trace, 50) / 20_000, abs=0.02)


def test_task_graph_heft_paper():
    comp = [[14, 16, 9], [13, 19, 18], [11, 13, 19], [13, 8, 17], [12, 13, 10], [13, 16, 9], [7, 15, 11], [5, 11, 14], [18, 12, 20], [21, 7, 16]]
    edges = [(1, 2, 18), (1, 3, 12), (1, 4, 9), (1, 5, 11), (1, 6, 14), (2, 8, 19), (2, 9, 16), (3, 7, 23), (4, 8, 27), (4, 9, 23), (5, 9, 13), (6, 8, 15), (7, 10, 17), (8, 10, 11), (9, 10, 13)]
    r = solve(10, type="task_graph", processors=["P1", "P2", "P3"], tasks={str(i + 1): dict(zip(("P1", "P2", "P3"), row)) for i, row in enumerate(comp)}, edges=[[str(a), str(b), c] for a, b, c in edges])
    assert r["trials"][0]["objective"] == 80 and r["objective"] <= 73  # HEFT gives 80 on the example of Topcuoglu et al.


def test_real_time_against_simulation():
    rng = np.random.default_rng(3)
    for _ in range(25):
        T = rng.choice([4, 5, 6, 8, 10, 12], 3, replace=False)
        C = [int(rng.integers(1, max(2, t // 2))) for t in T]
        r = solve(type="real_time", tasks={str(i): {"time": c, "period": int(t)} for i, (c, t) in enumerate(zip(C, T))})
        order = [int(k) for k in r["details"]["priority_order"]]
        left, ok, H = [0] * 3, True, math.lcm(*map(int, T))
        for t in range(H):
            for i in range(3):
                if t % T[i] == 0:
                    ok &= left[i] == 0
                    left[i] = C[i]
            run = next((i for i in order if left[i]), None)
            if run is not None:
                left[run] -= 1
        ok &= not any(left)
        assert r["solution"]["fixed_priority_ok"] == ok
        assert r["solution"]["edf_ok"] == (sum(c / t for c, t in zip(C, T)) <= 1 + 1e-12)


def test_scalability():
    x = np.array([1, 2, 4, 8, 16, 32, 64])
    y = 50 * x / (1 + 0.05 * (x - 1) + 0.0004 * x * (x - 1))
    r = solve(type="scalability", load=x.tolist(), throughput=y.tolist())["solution"]
    assert r["contention"] == pytest.approx(0.05, abs=1e-4) and r["peak_load"] == pytest.approx(math.sqrt(0.95 / 0.0004), rel=1e-2)
    n = np.array([1000, 3000, 10_000, 100_000, 1_000_000])
    assert solve(type="scalability", sizes=n.tolist(), times=(2 + 3e-6 * n * np.log2(n + 1)).tolist())["solution"]["law"] == "O(n log n)"
    assert solve(type="scalability", sizes=n.tolist(), times=(1e-9 * n ** 2 + 0.01).tolist())["solution"]["law"] == "O(n^2)"


def test_logic_minimization_is_smallest():
    rng = np.random.default_rng(0)
    for _ in range(6):
        ones = [i for i in range(8) if rng.random() < 0.5]
        r = solve(type="logic_minimize", inputs=["a", "b", "c"], ones=ones)
        cubes = [(v, m) for m in range(8) for v in range(8) if not v & m]
        covers = {(v, m): frozenset(i for i in range(8) if i & ~m == v) for v, m in cubes}
        good = [c for c in cubes if covers[c] <= set(ones)]
        k = next(k for k in range(9) if any(frozenset().union(*(covers[c] for c in pick)) == set(ones) for pick in itertools.combinations(good, k)))
        assert r["details"]["terms"] == k
    assert solve(type="logic_minimize", inputs=["a", "b", "c"], expression="a and b or a and not b or c and not c")["details"]["expression"] == "a"


def test_graph_partition():
    rng = np.random.default_rng(2)
    w = np.triu(rng.integers(0, 6, (10, 10)), 1)
    r = solve(type="graph_partition", parts=2, imbalance=0, edges=[[int(i), int(j), int(w[i, j])] for i, j in zip(*np.nonzero(w))])
    best = min(sum(w[i, j] for i in range(10) for j in range(i + 1, 10) if (i in g) != (j in g)) for g in itertools.combinations(range(10), 5))
    assert r["objective"] == best and r["status"] == "optimal"


def test_traffic():
    L = [{"from": "s", "to": "a", "capacity": 4, "cost": 1}, {"from": "a", "to": "t", "capacity": 4, "cost": 1}, {"from": "s", "to": "t", "capacity": 10, "cost": 5}]
    assert solve(type="multicommodity_flow", links=L, demands=[{"from": "s", "to": "t", "amount": 6}])["objective"] == pytest.approx(18)
    assert solve(type="multicommodity_flow", links=L, demands=[{"from": "s", "to": "t", "amount": 6}], single_path=True)["objective"] == pytest.approx(30)
    assert solve(type="multicommodity_flow", links=L, demands=[{"from": "s", "to": "t", "amount": 7}], goal="balance")["objective"] == pytest.approx(0.5, abs=1e-3)
    r = solve(type="multicommodity_flow", links=[{**v, "build_cost": 10} for v in L], demands=[{"from": "s", "to": "t", "amount": 3}])
    assert r["objective"] == pytest.approx(25)
    assert solve(type="multicommodity_flow", links=L, demands=[{"from": "s", "to": "t", "amount": 20}])["details"]["smallest_fix"]


# --- electrical ---

def test_circuits():
    bridge = solve(type="circuit", netlist=["V1 a 0 10", "R1 a b 1k", "R2 a c 2k", "R3 b 0 3k", "R4 c 0 4k", "R5 b c 5k"])
    A = np.array([[1 / 1 + 1 / 3 + 1 / 5, -1 / 5], [-1 / 5, 1 / 2 + 1 / 4 + 1 / 5]])
    v = np.linalg.solve(A, [10 / 1, 10 / 2])
    assert [bridge["solution"]["voltages"][k] for k in "bc"] == pytest.approx(v) and bridge["verification"]["passed"]
    amp = solve(type="circuit", netlist=["V1 in 0 0.5", "R1 in m 1k", "R2 m out 10k", "U1 out 0 m"])
    assert amp["solution"]["voltages"]["out"] == pytest.approx(-5)
    rc = solve(type="circuit", analysis="ac", netlist=["V1 in 0 1", "R1 in out 1k", "C1 out 0 1u"], frequencies=[1, "100k"], output="out")
    assert rc["solution"]["out"]["minus_3db_frequencies"][0] == pytest.approx(1 / (2 * math.pi * 1e-3), rel=1e-3)
    d = solve(type="circuit", netlist=["V1 in 0 5", "R1 in a 1k", "D1 a 0"])
    va = d["solution"]["voltages"]["a"]
    assert (5 - va) / 1000 == pytest.approx(1e-14 * (math.exp(va / 0.025852) - 1), rel=1e-5) and d["verification"]["passed"]
    with pytest.raises(SpecError):
        solve(type="circuit", netlist=["V1 a 0 5", "V2 a 0 3"])


def test_transient():
    r = solve(type="circuit", analysis="transient", netlist=["V1 in 0 1", "R1 in x 10", "L1 x out 1m", "C1 out 0 10u"], time="2m", output="out", step="0.5u")
    a, w0 = 10 / 2e-3, 1e4
    wd = math.sqrt(w0 ** 2 - a ** 2)
    assert r["solution"]["out"]["max"] == pytest.approx(1 + math.exp(-a * math.pi / wd), abs=2e-3)
    rect = solve(type="circuit", analysis="transient", netlist=["V1 in 0 0", "D1 in out", "R1 out 0 1k", "C1 out 0 100u"], sources={"V1": "10*sin(2*pi*50*t)"}, time="100m", output="out")
    assert 8.5 < rect["solution"]["out"]["max"] < 9.5 and 0.8 < rect["solution"]["out"]["ripple_second_half"] < 2


def test_power_flow_limits():
    r = solve(type="power_flow", buses={"1": {"kind": "slack"}, "2": {"kind": "pv", "v": 1.05, "p_gen": 50, "q_max": 10}, "3": {"p_load": 120, "q_load": 40}},
              lines=[{"from": "1", "to": "2", "x": 0.1, "r": 0.01}, {"from": "2", "to": "3", "x": 0.1, "r": 0.01, "limit": 80}, {"from": "1", "to": "3", "x": 0.1, "r": 0.01}])
    b = r["solution"]["buses"]
    assert b["2"]["q_gen"] == pytest.approx(10, abs=1e-6) and b["2"]["v"] < 1.05 and r["verification"]["passed"]
    assert solve(type="power_flow", buses={"1": {"kind": "slack"}, "2": {"p_load": 1000}}, lines=[{"from": "1", "to": "2", "x": 0.1}])["status"] == "no_solution"


def test_unit_commitment():
    r = solve(type="unit_commitment", units={"a": {"min": 150, "max": 600, "cost": [561, 7.92, 0.001562]}, "b": {"min": 100, "max": 400, "cost": [310, 7.85, 0.00194]}, "c": {"min": 50, "max": 200, "cost": [78, 7.97, 0.00482], "must_run": True}}, demand=850)
    assert [v[0] for v in r["solution"]["units"].values()] == pytest.approx([393.2, 334.6, 122.2], abs=0.3) and r["status"] == "optimal"  # Wood and Wollenberg
    U = {"a": (20, 60, 100, 20, 200), "b": (10, 50, 60, 30, 50), "c": (5, 30, 10, 50, 5)}
    dem = [40, 90, 120, 70, 25]
    r = solve(type="unit_commitment", units={k: {"min": lo, "max": hi, "cost": [f, c], "start_cost": st, "min_up": 2, "min_down": 2, "on": -5} for k, (lo, hi, f, c, st) in U.items()}, demand=dem)

    def legal(seq):
        runs = [(k, len(list(g))) for k, g in itertools.groupby((0,) * 5 + seq)]
        return all(n >= 2 for _, n in runs[:-1])

    options = [q for q in itertools.product((0, 1), repeat=5) if legal(q)]
    best = math.inf
    for plan in itertools.product(options, repeat=3):
        total = 0.0
        for t, need in enumerate(dem):
            on = [v for v, q in zip(U.values(), plan) if q[t]]
            rest = need - sum(v[0] for v in on)
            if rest < 0 or need > sum(v[1] for v in on):
                total = math.inf
                break
            total += sum(v[2] + v[3] * v[0] for v in on) + sum(v[4] for v, q in zip(U.values(), plan) if q[t] and (t == 0 or not q[t - 1]))
            for lo, hi, _, c, _ in sorted(on, key=lambda v: v[3]):
                x = min(rest, hi - lo)
                rest, total = rest - x, total + c * x
        best = min(best, total)
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(best)


def test_battery_dynamic_program():
    price, load = [1, 5, 2, 8, 1, 6], [2, 3, 1, 4, 2, 3]
    r = solve(type="battery", load=load, buy_price=price, energy=4, power=2, efficiency=1.0, start=0.5)
    states = {2: 0.0}
    for p, q in zip(price, load):
        nxt = {}
        for soc, c in states.items():
            for u in range(-2, 3):
                if 0 <= soc + u <= 4:
                    nxt[soc + u] = min(nxt.get(soc + u, math.inf), c + p * max(0, q + u))
        states = nxt
    assert r["objective"] == pytest.approx(min(c for soc, c in states.items() if soc >= 2)) and r["status"] == "optimal"
    odd = solve(type="battery", load=[1, 1, 1, 1], buy_price=[-1, 3, -2, 4], sell_price=[0, 5, 0, 1], energy=3, power=3, efficiency=0.8)
    assert odd["status"] == "optimal" and odd["verification"]["passed"]
    size = solve(type="battery", load=load, buy_price=price, energy_cost=1.0, power=2, max_energy=10)
    assert size["status"] == "optimal" and 0 <= size["solution"]["energy"] <= 10


@pytest.mark.parametrize("spec", [dict(gain=1, lags=[1], delay=1), dict(gain=2, lags=[10, 3, 1], delay=0.5, controller="pid"), dict(gain=-0.2, integrating=True, delay=2), dict(gain=1, lags=[1, 1, 1, 1])])
def test_pid(spec):
    r = solve(type="pid_tuning", **spec)
    p, base = r["details"]["performance"], r["details"]["simc_rule"]
    assert r["verification"]["passed"] and p["Ms"] <= 1.62 and math.copysign(1, r["solution"]["Kc"]) == math.copysign(1, spec["gain"])
    assert base["Ms"] > 1.62 or 0.5 * p["IAE_disturbance"] / base["IAE_disturbance"] + 0.5 * p["IAE_setpoint"] / base["IAE_setpoint"] <= 1.001


def test_simc_reference():  # Grimholt and Skogestad: SIMC PI with tau_c = delay on exp(-s)/(s+1) gives Ms = 1.59
    base = solve(type="pid_tuning", gain=1, lags=[1], delay=1)["details"]["simc_rule"]
    assert (base["Kc"], base["Ti"]) == pytest.approx((0.5, 1.0)) and base["Ms"] == pytest.approx(1.59, abs=0.005) and (base["IAE_setpoint"], base["IAE_disturbance"]) == pytest.approx((2.169, 2.035), abs=0.02)  # both errors recomputed with a fine Euler simulation


def test_step_test_fit():
    t = np.linspace(0, 60, 61)
    y = 3 + 2 * 1.5 * np.where(t > 4, 1 - np.exp(-(t - 4) / 9), 0)
    m = solve(type="pid_tuning", step_test={"t": t.tolist(), "y": y.tolist(), "step": 2})["details"]["model"]
    assert (m["gain"], m["lag"], m["delay"]) == pytest.approx((1.5, 9, 4), rel=0.02)


def test_control():
    r = solve(type="control_analysis", num=[1], den=[1, 1, 1])
    assert r["details"]["step"]["overshoot"] == pytest.approx(math.exp(-math.pi * 0.5 / math.sqrt(0.75)), abs=1e-3)
    m = solve(type="control_analysis", num=[10], den=[1, 6, 5, 0], feedback=True)["details"]["margins"]
    assert m["gain_margin"] == pytest.approx(3, rel=1e-4) and m["phase_margin_deg"] == pytest.approx(25.4, abs=0.1)
    assert not solve(type="control_analysis", num=[40], den=[1, 6, 5, 0], feedback=True)["solution"]["stable"]
    k = solve(type="control_analysis", A=[[0, 1], [0, 0]], B=[[0], [1]], Q=[1, 0], R=[1])["solution"]["K"]
    assert k[0] == pytest.approx([1, math.sqrt(2)])


@pytest.mark.parametrize("band,p,q", [("lowpass", 1000, 1500), ("highpass", 1500, 1000), ("bandpass", [1000, 1500], [800, 1800]), ("bandstop", [800, 1800], [1000, 1500])])
def test_filters(band, p, q):
    for extra in ({}, {"linear_phase": True}, {"family": "butter"}):
        r = solve(type="filter_design", band=band, **{"pass": p, "stop": q}, sample_rate=8000, **extra)
        assert r["verification"]["passed"], (extra, r["details"]["achieved"])
    assert solve(type="filter_design", band=band, **{"pass": p, "stop": q})["verification"]["passed"]


def test_component_values():
    r = solve(type="component_values", parts={"R1": {"series": "E12", "low": "1k", "high": "82k"}, "R2": {"series": "E12", "low": "1k", "high": "82k"}}, formula="1/(1/R1+1/R2)", target="5k")
    base = [1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2]
    v = [b * d for d in (1e3, 1e4) for b in base]
    assert r["objective"] == pytest.approx(min(abs(1 / (1 / a + 1 / b) - 5000) for a in v for b in v))


def test_ac_power_and_spectrum():
    r = solve(type="ac_power", loads={"m": {"p": 100, "pf": 0.8}}, voltage=400, target_pf=1.0)["solution"]
    assert r["capacitor_kvar"] == pytest.approx(75) and r["current_a"] == pytest.approx(125000 / (math.sqrt(3) * 400))
    t = np.arange(1000) / 1000
    x = 3 * np.sin(2 * np.pi * 50.4 * t) + 0.3 * np.sin(2 * np.pi * 151.2 * t) + 0.001 * np.random.default_rng(0).normal(size=1000)
    r = solve(type="spectrum", signal=x.tolist(), sample_rate=1000)["solution"]
    assert r["tones"][0]["frequency"] == pytest.approx(50.4, abs=0.05) and r["thd"] == pytest.approx(0.1, abs=0.003) and r["snr_db"] > 55


def test_placement_needs_all_patterns():  # patterns made by column generation alone stop at 1.48
    r = solve(type="placement", workloads={"web": {"cpu": 2, "mem": 4, "count": 6}, "api": {"cpu": 1, "mem": 2, "count": 8}, "a": {"cpu": 4, "mem": 16}, "b": {"cpu": 4, "mem": 16}, "cache": {"cpu": 1, "mem": 8, "count": 2}},
              nodes={"g": {"cpu": 8, "mem": 32, "cost": 0.38}, "c": {"cpu": 8, "mem": 16, "cost": 0.34}, "m": {"cpu": 8, "mem": 64, "cost": 0.5}}, apart=[["a", "b"]])
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(1.44)


def test_pattern_enumeration_matches_brute_force():
    from supersolver.production import close_patterns

    rng = np.random.default_rng(3)
    for _ in range(20):
        W, cap, room = rng.integers(1, 6, (2, 4)).astype(float), rng.integers(6, 14, 2).astype(float), rng.integers(1, 4, 4)
        dual, groups = rng.random(4), [[0, 1]] if rng.random() < 0.5 else []
        ok = lambda p: all(v <= r for v, r in zip(p, room)) and (W @ p <= cap).all() and all(sum(p[i] for i in g) <= 1 for g in groups)  # noqa: E731
        every = [p for p in itertools.product(range(4), repeat=4) if ok(p)]
        best = {p for p in every if not any(ok(tuple(v + (i == j) for j, v in enumerate(p))) for i in range(4)) and 3 - dual @ p <= 1.2}
        found = close_patterns(W, cap, room, groups, dual, 3.0, 1.2, math.inf)
        assert {tuple(int(v) for v in p) for p in found} == best and len(found) == len(best)


def test_lifting():  # factors from the metric NIOSH equation, frequency factor from its Table 5
    r = solve(type="lifting", load=15, horizontal=40, vertical=30, distance=70, angle=30, per_minute=3, hours=1.5, grip="fair")
    limit = 23 * (25 / 40) * (1 - 0.003 * 45) * (0.82 + 4.5 / 70) * (1 - 0.0032 * 30) * 0.79 * 0.95
    assert r["solution"]["recommended_limit_kg"] == pytest.approx(limit) and next(iter(r["details"]["limit_if_factor_were_ideal"])) == "horizontal"
    assert solve(type="lifting", load=5, horizontal=30, vertical=50, distance=30, per_minute=9, hours=8)["solution"]["recommended_limit_kg"] == 0
    assert solve(type="lifting", load=23, horizontal=20, vertical=75, distance=20, per_minute=0.1, hours=1)["objective"] == pytest.approx(1)


def test_unit_commitment_published_and_restarts():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
    import run

    r = solve(20, **run.ten_units())  # Kazarlis et al.: best published cost 563,938
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(563_937.69, abs=0.5)
    unit = {"min": 10, "max": 100, "cost": [1000, 10], "start_cost": 50, "cold_start_cost": 300, "cold_after": 2, "on": 5}
    small = {"min": 5, "max": 30, "cost": [10, 20], "must_run": True}
    for idle, start in ((2, 50), (3, 300)):  # off for exactly the limit is still a hot start
        r = solve(type="unit_commitment", units={"big": unit, "small": small}, demand=[90] + [20] * idle + [90])
        assert r["solution"]["units"]["big"][1:-1] == [None] * idle and r["status"] == "optimal"
        assert r["objective"] == pytest.approx(2 * (1000 + 850 + 10 + 100) + idle * 410 + start)
