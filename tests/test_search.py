"""Hard combinatorial problems: small instances against brute force, larger ones for validity."""
import itertools
import math

import numpy as np
import pytest

import supersolver as s
from supersolver.scheduling import FlowShop

RNG = np.random.default_rng(11)


def solve(**spec):
    return s.solve({"time_limit": 5, **spec}).to_dict()


def tour_length(D, t):
    return sum(D[a][b] for a, b in zip(t, t[1:] + t[:1]))


@pytest.mark.parametrize("symmetric, is_open", [(True, False), (False, False), (True, True)])
def test_tsp_brute_force(symmetric, is_open):
    D = RNG.integers(1, 99, (8, 8))
    D = D + D.T if symmetric else D
    np.fill_diagonal(D, 0)
    best = min(sum(D[a, b] for a, b in zip((0, *p), p)) + (0 if is_open else D[p[-1], 0]) for p in itertools.permutations(range(1, 8)))
    r = solve(type="tsp", distances=D.tolist(), open=is_open)
    assert (r["status"], r["objective"]) == ("optimal", best)


def test_tsp_medium_proof_and_large_gap():
    r = solve(type="tsp", coords=RNG.random((40, 2)).tolist(), time_limit=20)
    assert r["status"] == "optimal"
    r = solve(type="tsp", coords=RNG.random((300, 2)).tolist(), time_limit=6)
    assert r["status"] == "feasible" and r["gap"] < 0.08 and r["bound"] <= r["objective"]


def test_vrp_brute_force():
    xy, q, cap = RNG.integers(0, 50, (7, 2)), [0, 3, 4, 2, 5, 3, 4], 9
    D = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    route = {}
    for k in range(1, 7):
        for c in itertools.combinations(range(1, 7), k):
            if sum(q[i] for i in c) <= cap:
                route[frozenset(c)] = min(tour_length(D, [0, *p]) for p in itertools.permutations(c))

    def split(left):
        if not left:
            return 0.0
        first = min(left)
        return min((v + split(left - r) for r, v in route.items() if first in r and r <= left), default=math.inf)

    r = solve(type="vrp", coords=xy.tolist(), demands=q, capacity=cap, vehicles=6, time_limit=8)
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(split(frozenset(range(1, 7))))


def test_vrp_time_windows_and_infeasible():
    base = dict(type="vrp", coords=[[0, 0], [10, 0], [0, 10], [-10, 0]], vehicles=2, service=[0, 5, 5, 5], time_limit=4)
    r = solve(**base, time_windows=[[0, 100], [10, 12], [40, 60], [10, 12]])
    assert r["status"] == "optimal" and len(r["solution"]) == 2
    r = solve(**{**base, "vehicles": 1}, time_windows=[[0, 100], [10, 12], [40, 60], [10, 12]])
    assert r["status"] in ("infeasible", "no_solution")


def test_job_shop_known_optimum():
    ft06 = [[2, 1, 0, 3, 1, 6, 3, 7, 5, 3, 4, 6], [1, 8, 2, 5, 4, 10, 5, 10, 0, 10, 3, 4], [2, 5, 3, 4, 5, 8, 0, 9, 1, 1, 4, 7],
            [1, 5, 0, 5, 2, 5, 3, 3, 4, 8, 5, 9], [2, 9, 1, 3, 4, 5, 5, 4, 0, 3, 3, 1], [1, 3, 3, 3, 5, 9, 0, 10, 4, 4, 2, 1]]
    r = solve(type="job_shop", jobs=[[[f"M{x[k]}", x[k + 1]] for k in range(0, 12, 2)] for x in ft06], time_limit=10)
    assert (r["status"], r["objective"]) == ("optimal", 55)


def test_job_shop_flexible_tardiness():
    r = solve(type="job_shop", jobs=[[{"A": 3, "B": 5}, {"C": 2}], [{"A": 4, "B": 4}, {"C": 3}]], due=[5, 7], objective="weighted_tardiness", weights=[2, 1])
    assert (r["status"], r["objective"]) == ("optimal", 1)  # C is free for job 2 only after job 1: 5 + 3 = 8 > 7


def test_fractional_data_still_gives_proofs():
    p = (RNG.random((5, 3)) * 10).tolist()
    r = solve(type="job_shop", jobs=[[[f"M{k}", t] for k, t in enumerate(row)] for row in p])
    assert r["status"] == "optimal" and r["objective"] <= min(FlowShop.makespan(p, q) for q in itertools.permutations(range(5))) * (1 + 1e-7)  # results are printed with 8 digits
    t = {k: {"duration": float(v), "uses": {"r": float(u)}} for k, v, u in zip("abcdef", RNG.random(6) * 9, RNG.random(6))}
    assert solve(type="project_schedule", resources={"r": 1.3}, tasks=t)["status"] == "optimal"
    r = solve(type="bin_packing", sizes=RNG.uniform(0.2, 0.6, 12).tolist(), capacity=1.0)
    assert r["status"] == "optimal"


def test_flow_shop():
    p = RNG.integers(1, 60, (7, 4)).tolist()
    best = min(FlowShop.makespan(p, q) for q in itertools.permutations(range(7)))
    assert solve(type="flow_shop", times=p)["objective"] == best
    two = RNG.integers(1, 60, (7, 2)).tolist()
    r = solve(type="flow_shop", times=two)
    assert r["status"] == "optimal" and r["objective"] == min(FlowShop.makespan(two, q) for q in itertools.permutations(range(7)))
    for _ in range(20):  # accelerated insertion equals the direct computation
        seq, job = RNG.permutation(6).tolist(), 6
        value, new = FlowShop.insert(p, seq, job)
        assert value == FlowShop.makespan(p, new) == min(FlowShop.makespan(p, seq[:i] + [job] + seq[i:]) for i in range(7))


@pytest.mark.parametrize("goal", ["completion", "weighted_completion", "max_lateness", "late_jobs", "tardiness", "weighted_tardiness"])
@pytest.mark.parametrize("release", [False, True])
def test_single_machine(goal, release):
    problem = s.REGISTRY.get("single_machine") or (s.load_all(), s.REGISTRY["single_machine"])[1]
    spec = dict(type="single_machine", durations=RNG.integers(1, 20, 6).tolist(), due=RNG.integers(5, 50, 6).tolist(), weights=RNG.integers(1, 9, 6).tolist(), objective=goal)
    if release:
        spec["release"] = RNG.integers(0, 25, 6).tolist()
    d = problem.load(spec)
    best = min(problem.evaluate(d, q)[0] for q in itertools.permutations(range(6)))
    r = solve(**spec)
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(best)


def test_parallel_machines_and_project():
    t = RNG.integers(1, 40, 8).tolist()
    best = min(max(sum(x for x, k in zip(t, w) if k == m) for m in range(3)) for w in itertools.product(range(3), repeat=8))
    assert solve(type="parallel_machines", durations=t, machines=3)["objective"] == best
    r = solve(type="project_schedule", resources={"r": 1}, tasks={k: {"duration": v, "uses": {"r": 1}} for k, v in zip("abc", (2, 3, 4))})
    assert (r["status"], r["objective"]) == ("optimal", 9)


def test_packing_colouring_covering():
    r = solve(type="bin_packing", sizes=[6] * 6 + [10] * 6 + [16] * 6 + [34] * 6, capacity=100 / 1.5)
    assert r["status"] == "optimal"
    cycle = [[i, (i + 1) % 7] for i in range(7)]
    assert solve(type="graph_coloring", edges=cycle)["objective"] == 3
    r = solve(type="set_cover", sets={"big": [1, 2, 3, 4], "l": [1, 2, 5], "r": [3, 4, 6]})
    assert (r["status"], r["objective"]) == ("optimal", 2)


def test_facility_location_brute_force():
    cost, fixed = RNG.integers(1, 60, (5, 8)), RNG.integers(20, 90, 5)
    best = min(fixed[list(o)].sum() + cost[list(o)].min(0).sum() for k in range(1, 6) for o in itertools.combinations(range(5), k))
    assert solve(type="facility_location", fixed=fixed.tolist(), cost=cost.tolist())["objective"] == best


def test_qap_tabu_matches_enumeration():
    f, d = RNG.integers(0, 9, (9, 9)), RNG.integers(0, 9, (9, 9))
    P = np.array(list(itertools.permutations(range(9))))
    best = min(int((f[None] * d[c[:, :, None], c[:, None, :]]).sum((1, 2)).min()) for c in np.array_split(P, 40))
    r = solve(type="qap", flow=f.tolist(), distance=d.tolist(), time_limit=3)
    assert r["objective"] == best and r.get("bound", 0) <= best


@pytest.mark.parametrize("text, best", [("20 + x^2 - 10cos(2pi*x) + y^2 - 10cos(2pi*y)", 0), ("(1-x)^2 + 100(y-x^2)^2", 0), ("-abs(sin(x)*cos(y)*exp(abs(1 - sqrt(x^2+y^2)/pi)))", None)])
def test_blackbox_known_functions(text, best):
    r = solve(type="blackbox", objective=text.replace("2pi", "2*pi"), variables={"x": {"low": -10, "high": 10}, "y": {"low": -10, "high": 10}}, time_limit=4)
    assert r["objective"] == pytest.approx(-19.2085 if best is None else best, abs=1e-3)


def test_blackbox_constraints_mixed_and_convex():
    r = solve(type="blackbox", objective="x*n", constraints=["x + n >= 7.5", "x >= 0.5"], variables={"x": {"low": 0, "high": 9}, "n": {"low": 1, "high": 9, "kind": "int"}}, time_limit=3)
    assert r["objective"] == pytest.approx(3.5, abs=1e-3) and r["solution"]["n"] == 7
    r = solve(type="blackbox", objective="(x-3)^2 + (y-2)^2", constraints=["x + y <= 3"], variables={"x": {"low": 0, "high": 9}, "y": {"low": 0, "high": 9}})
    assert r["status"] == "optimal" and r["objective"] == pytest.approx(2, abs=1e-5)
    r = solve(type="blackbox", objective="(a-3)^2 + b", variables={"a": {"choices": [1, 2, 5]}, "b": {"low": 0, "high": 5, "kind": "int"}})
    assert (r["status"], r["objective"]) == ("optimal", 1)


def test_blackbox_python_permutation_and_expensive(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("def order(p):\n    return sum(abs(v - i) for i, v in enumerate(p[::-1]))\n\ndef slow(v):\n    return (v['x'] - 0.3)**2 + (v['y'] + 0.2)**2\n")
    r = solve(type="blackbox", permutation=12, objective={"python": f"{f}:order"}, time_limit=4)
    assert r["objective"] == 0
    r = solve(type="blackbox", objective={"python": f"{f}:slow"}, max_evals=25, time_limit=20, variables={"x": {"low": -1, "high": 1}, "y": {"low": -1, "high": 1}})
    assert r["objective"] < 0.01
