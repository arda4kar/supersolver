"""Engine rules, input checks, expression safety and every documented example."""
import json

import numpy as np
import pytest

import supersolver as s
from supersolver import core, expr
from supersolver.cli import main

s.load_all()
EXPECTED = {"math": None, "probability": 56 / 1024, "lp": 3020, "assignment": 9, "transportation": 890, "shortest_path": 8, "max_flow": 15, "spanning_tree": 9,
            "critical_path": 10, "knapsack": 220, "bin_packing": 3, "set_cover": 2, "graph_coloring": 3, "job_shop": 11, "decision_table": 52, "decision_tree": 40}


@pytest.mark.parametrize("name", [n for n, p in s.REGISTRY.items() if p.example])
def test_example(name):
    spec = {"time_limit": 3, **s.REGISTRY[name].example}
    spec["time_limit"] = min(3, spec["time_limit"])
    assert s.plan(spec)["steps"]
    out = s.solve(spec).to_dict()
    json.dumps(out)
    assert out["status"] in ("exact", "optimal", "feasible", "estimate")
    assert out.get("verification", {"passed": True})["passed"] and not [w for w in out.get("warnings", []) if "contradict" in w]
    if EXPECTED.get(name) is not None:
        assert out["objective"] == pytest.approx(EXPECTED[name])


def test_documented_fields_cover_examples():
    for name, p in s.REGISTRY.items():
        assert p.summary and p.fields and p.family, name
        assert set(p.example) - {"type", "time_limit", "seed", "comment"} <= set(p.fields), name


class Fake(core.Problem):
    name = "fake"

    def __init__(self, outcomes):
        self.outcomes = outcomes

    def steps(self, data, budget):
        return 3, [core.Step(f"s{i}", "", lambda ctx, o=o: o) for i, o in enumerate(self.outcomes)]

    def evaluate(self, data, solution):
        return float(solution), ["negative"] if solution < 0 else []


def run(*outcomes):
    return core.run_steps(Fake(outcomes), None, 5, 0)


def test_engine_rejects_invalid_solution():
    r = run(core.Outcome(-5, proven=True), core.Outcome(7))
    assert (r.status, r.objective) == ("feasible", 7)


def test_engine_ignores_false_optimality_claim():
    r = run(core.Outcome(5), core.Outcome(9, proven=True))
    assert (r.status, r.objective) == ("feasible", 5) and r.warnings


def test_engine_ignores_false_infeasibility_claim():
    r = run(core.Outcome(5), core.Outcome(infeasible=True))
    assert r.status == "feasible" and r.warnings


def test_engine_drops_impossible_bound():
    r = run(core.Outcome(5), core.Outcome(bound=8.0))
    assert r.objective == 5 and r.bound is None and r.status != "optimal"


def test_engine_stops_at_matching_bound():
    r = run(core.Outcome(5, bound=5.0), core.Outcome(1))
    assert r.status == "optimal" and len(r.trials) == 1


def test_no_solution_is_not_infeasible():
    assert run(core.Outcome(-1)).status == "no_solution"


@pytest.mark.parametrize("text", ["__import__('os')", "x.__class__", "[1,2]", "lambda: 1", "x if y else z", "'a'", "9**9**9**9", "open(1)", "x**99999999", "exec(x)"])
def test_expressions_are_safe(text):
    with pytest.raises(core.SpecError):
        expr.function(text, ["x", "y", "z"])


def test_expression_syntax():
    assert expr.linear("3x + 2(y - 1) - x/2").terms == {"x": 2.5, "y": 2.0}
    assert expr.linear("1e3 x").terms == {"x": 1000.0}
    assert expr.linear_constraint("2x + 3 ≤ y + 10") == ({"x": 2.0, "y": -1.0}, -np.inf, 7.0)
    assert expr.linear_constraint("1 <= x + y <= 5")[1:] == (1.0, 5.0)
    assert expr.function("x^2 + min(x, 1)", ["x"])({"x": np.array([3.0])})[0] == 10
    long = " + ".join(f"{i} x{i}" for i in range(1, 5001))
    assert len(expr.linear(long).terms) == 5000
    # long sums are parsed term by term and must mean the same as short ones
    rng, names = np.random.default_rng(0), [f"x{i}" for i in range(9)]
    parts = [f"{rng.choice(['+', '-'])} {rng.choice(['1e-3*', '2.5 ', '', '-', '(1 - 3)*'])}{rng.choice(names)}" for _ in range(900)]
    text, point = "-x0 " + " ".join(parts), {n: float(v) for n, v in zip(names, rng.random(9))}
    want = eval(text.replace("2.5 ", "2.5*"), {}, dict(point))
    lin = expr.linear(text)
    assert len(text) > 2000 and sum(c * point[n] for n, c in lin.terms.items()) + lin.const == pytest.approx(want)
    assert expr.function(text, names)(point) == pytest.approx(want)
    coefs, low, high = expr.linear_constraint(f"{text} >= x1 - 4")
    assert (low, high) == (-4.0, np.inf) and coefs["x1"] == pytest.approx(lin.terms["x1"] - 1)
    with pytest.raises(core.SpecError):
        expr.linear(long + " +")
    for bad in ("x*y", "x^2", "x <"):
        with pytest.raises(core.SpecError):
            expr.linear(bad)


@pytest.mark.parametrize("spec, hint", [
    ({"type": "tps"}, "tsp"), ({"type": "tsp", "cords": []}, "cords"), ({"type": "tsp"}, "coords"), ({"type": "lp", "objective": "x", "constraints": ["x < 5"]}, "Strict"),
    ({"type": "lp", "objective": "x + yy", "variables": {"x": {}, "y": {}}}, "yy"), ({"type": "transportation", "cost": [[1]], "supply": [1], "demand": [2]}, "shortage"),
    ({"type": "vrp", "coords": [[0, 0], [1, 1], [2, 2]], "demands": [0, 9, 1], "capacity": 5}, "split"), ({"type": "forecast", "series": [1, 2, 3], "horizon": 2}, "fewer than 4"),
    ({"type": "bayes", "priors": {"a": 0.5}, "likelihoods": {"a": 1}}, "sum to 1"), ({}, "type")])
def test_errors_explain_themselves(spec, hint):
    with pytest.raises(core.SpecError, match=hint):
        s.solve(spec)


def test_cli(tmp_path, capsys):
    f, out = tmp_path / "p.json", tmp_path / "r.json"
    f.write_text(json.dumps(s.REGISTRY["lp"].example), encoding="utf-8")
    assert main(["solve", str(f), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["objective"] == 3020
    assert main(["plan", str(f)]) == 0 and main(["catalog"]) == 0 and main(["describe", "tsp"]) == 0
    f.write_text("{bad", encoding="utf-8")
    capsys.readouterr()
    assert main(["solve", str(f)]) == 2 and "not valid JSON" in capsys.readouterr().out
