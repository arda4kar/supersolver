"""Exact methods checked against brute force, theory or an independent formulation."""
import itertools

import numpy as np
import pytest

import supersolver as s

RNG = np.random.default_rng(7)


def solve(**spec):
    return s.solve({"time_limit": 5, **spec}).to_dict()


def test_math_tasks():
    assert solve(type="math", expression="comb(49, 6)")["objective"] == 13983816
    assert solve(type="math", task="integrate", expression="x^2", low=0, high=3)["objective"] == 9
    assert solve(type="math", task="limit", expression="sin(x)/x", at=0)["objective"] == 1
    r = solve(type="math", task="optimize", expression="x^3 - 3x", low=0, high=3)
    assert r["objective"] == -2 and r["solution"]["numeric"] == 1
    assert solve(type="math", task="optimize", expression="x^3")["status"] == "unbounded"
    assert len(solve(type="math", task="solve", equations=["x^2 = 4"])["solution"]["solutions"]) == 2


def test_probability_and_bayes():
    assert solve(type="probability", dist="normal", mean=100, sd=15, at_least=130)["objective"] == pytest.approx(0.02275, abs=1e-5)
    assert solve(type="probability", dist="poisson", mean=3, equal=0)["objective"] == pytest.approx(np.exp(-3))
    assert solve(type="bayes", priors={"a": .01, "b": .99}, likelihoods={"a": .99, "b": .05})["solution"]["a"] == pytest.approx(1 / 6, abs=1e-6)


def test_lp_shadow_prices_match_finite_difference():
    base = dict(type="lp", sense="max", objective="5a + 4b")
    r = solve(**base, constraints={"m": "6a + 4b <= 24", "l": "a + 2b <= 6", "lo": "a >= 1"})
    up = solve(**base, constraints={"m": "6a + 4b <= 25", "l": "a + 2b <= 6", "lo": "a >= 1"})
    assert r["objective"] == 21 and r["details"]["shadow_prices"]["m"] == pytest.approx(up["objective"] - 21)


def test_lp_status():
    r = solve(type="lp", objective="x", constraints={"a": "x >= 5", "b": "x <= 3"})
    assert r["status"] == "infeasible" and "2" in r["details"]["smallest_fix"][0]
    assert solve(type="lp", sense="max", objective="x")["status"] == "unbounded"


def test_mip_brute_force():
    for _ in range(5):
        v, w = RNG.integers(1, 50, 12), RNG.integers(1, 30, (2, 12))
        cap = (w.sum(1) // 2).tolist()
        best = max(int(v @ x) for x in map(np.array, itertools.product((0, 1), repeat=12)) if (w @ x <= cap).all())
        r = solve(type="knapsack", values=v.tolist(), weights=w.tolist(), capacity=cap)
        assert (r["status"], r["objective"]) == ("optimal", best)


def test_knapsack_logic():
    r = solve(type="knapsack", values=[10, 9, 8], weights=[1, 1, 1], capacity=2, conflicts=[[0, 1]], requires=[[0, 2]])
    assert r["objective"] == 18


def test_assignment_rectangular_max():
    c = RNG.integers(0, 99, (4, 6))
    best = max(sum(c[i, j] for i, j in enumerate(p)) for p in itertools.permutations(range(6), 4))
    assert solve(type="assignment", cost=c.tolist(), sense="max")["objective"] == best


def test_critical_path_pert():
    r = solve(type="critical_path", tasks={"a": {"duration": [1, 2, 9]}, "b": {"duration": 4, "after": ["a"]}}, deadline=7)
    assert r["objective"] == 7 and r["details"]["P(on time)"] == 0.5


def test_mdp_equals_value_iteration():
    n, g = 6, 0.9
    P, R = RNG.dirichlet(np.ones(n), (n, 3)), RNG.random((n, 3))
    v = np.zeros(n)
    for _ in range(500):
        v = (R + g * P @ v).max(1)
    T = {str(i): {f"a{a}": {"reward": R[i, a], "to": {str(j): P[i, a, j] for j in range(n)}} for a in range(3)} for i in range(n)}
    r = solve(type="mdp", discount=g, transitions=T)
    assert r["verification"]["passed"] and [r["details"]["value"][str(i)] for i in range(n)] == pytest.approx(v.tolist(), rel=1e-5)


def test_newsvendor_beats_neighbours():
    base = dict(type="newsvendor", price=25, cost=10, salvage=4)
    d = [3, 5, 8, 8, 9, 12, 15, 20, 21, 30]
    q = solve(**base, demand=d)["solution"]["order"]
    profit = lambda q: np.mean([25 * min(q, x) + 4 * max(q - x, 0) - 10 * q for x in d])  # noqa: E731
    r = solve(**base, demand=d)
    assert profit(q) == max(profit(k) for k in range(40)) and r["objective"] == pytest.approx(profit(q))


def test_inventory_discount():
    r = solve(type="inventory", demand=10000, order_cost=5.5, holding_rate=0.2, discounts=[[0, 2.2], [1000, 2.0], [2000, 1.8]])
    q = np.arange(1, 6000)
    price = np.where(q >= 2000, 1.8, np.where(q >= 1000, 2.0, 2.2))
    total = 10000 * price + 10000 / q * 5.5 + q / 2 * 0.2 * price
    assert r["solution"]["order_quantity"] == q[total.argmin()] and r["objective"] == pytest.approx(total.min())


def test_stochastic_program():
    spec = dict(s.REGISTRY["stochastic_program"].example)
    r = solve(**spec)
    profit = lambda q: sum(p * (25 * min(q, d) + 4 * max(q - d, 0) - 10 * q) for p, d in ((.4, 300), (.4, 500), (.2, 800)))  # noqa: E731
    assert r["objective"] == pytest.approx(max(profit(q) for q in range(1001)))
    assert r["details"]["value_of_stochastic_solution"] == pytest.approx(profit(500) - profit(480))
    averse = solve(**spec, risk={"cvar_level": 0.6, "weight": 1.0})
    assert averse["solution"]["order"] == pytest.approx(300, abs=1e-3) and averse["details"]["worst_case"] > r["details"]["worst_case"]


def test_robust_lp_survives_worst_case():
    r = solve(**s.REGISTRY["robust_lp"].example)
    x = r["solution"]
    assert 6 * x["a"] + 4 * x["b"] + max(x["a"], 0.8 * x["b"]) <= 240 + 1e-6
    assert solve(**{**s.REGISTRY["robust_lp"].example, "gamma": 0})["objective"] == 210


def test_pareto_and_goals():
    r = solve(**s.REGISTRY["pareto"].example)
    f = [(p["objectives"]["cost"], p["objectives"]["quality"]) for p in r["solution"]]
    assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(f, f[1:]))
    g = solve(**s.REGISTRY["goal_programming"].example)["details"]["goals"]
    assert g[0]["met"] and g[1]["miss"] == pytest.approx(20)


def test_nsga2_finds_known_front():
    r = solve(type="pareto", objectives={"f1": {"expression": "x^2"}, "f2": {"expression": "(x-2)^2"}}, variables={"x": {"low": -10, "high": 10}}, time_limit=2)
    assert all(np.sqrt(p["objectives"]["f1"]) + np.sqrt(p["objectives"]["f2"]) == pytest.approx(2, abs=0.01) for p in r["solution"])


def test_ahp_consistency():
    ok = solve(type="ahp", criteria=["a", "b", "c"], comparisons={"a>b": 2, "b>c": 2, "a>c": 4})
    assert ok["details"]["consistency_ratio"] < 1e-6 and ok["solution"]["a"] == pytest.approx(4 / 7)
    assert solve(type="ahp", criteria=["a", "b", "c"], comparisons={"a>b": 5, "b>c": 5, "c>a": 5})["warnings"]
