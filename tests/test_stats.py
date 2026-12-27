"""Statistical modules: recover known truths from simulated data."""
import numpy as np
import pandas as pd
import pytest

import supersolver as s
from supersolver.core import SpecError


def solve(**spec):
    return s.solve({"time_limit": 20, **spec}).to_dict()


def test_forecast_seasonal_beats_naive():
    rng, t = np.random.default_rng(0), np.arange(72)
    y = 100 + t + 20 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, 72)
    truth = 100 + np.arange(72, 84) + 20 * np.sin(2 * np.pi * np.arange(72, 84) / 12)
    r = solve(type="forecast", series=y.tolist(), horizon=12, season=12)
    f = np.array([p["value"] for p in r["solution"]])
    assert np.abs(f - truth).mean() < 4 and r["details"]["holdout"]["MASE"] < 0.8
    assert all(p["low"] <= p["value"] <= p["high"] for p in r["solution"])


def test_forecast_respects_time_limit():
    import time

    t = np.arange(700)
    y = 80 + 0.05 * t + 15 * np.sin(2 * np.pi * t / 7) + np.random.default_rng(0).normal(0, 4, 700)
    solve(type="forecast", series=y[:60].tolist(), horizon=3, season=7)  # imports
    start = time.perf_counter()
    r = solve(type="forecast", series=y.tolist(), horizon=14, season=7, time_limit=4)
    assert time.perf_counter() - start < 10 and r["details"]["holdout"]["MASE"] < 1


def test_forecast_random_walk_stays_simple():
    y = 500 + np.random.default_rng(3).normal(0, 1, 150).cumsum()
    r = solve(type="forecast", series=y.tolist(), horizon=5, methods=["naive", "theta", "ets", "regression"])
    assert r["details"]["method"] in ("naive", "theta", "ets")


def test_forecast_intermittent():
    rng = np.random.default_rng(1)
    y = np.where(rng.random(120) < 0.25, rng.integers(1, 6, 120), 0)
    r = solve(type="forecast", series=y.tolist(), horizon=6)
    assert r["details"]["pattern"] in ("intermittent", "lumpy") and "croston_sba" in {**r["details"]["backtest"]["ranking"], **r["details"]["backtest"]["skipped"]}
    assert all(p["value"] >= 0 for p in r["solution"])
    p = r["solution"][0]
    assert p["low"] == 0 and p["high"] >= 1 and p["value"] == pytest.approx(y.mean(), abs=0.35)


def test_forecast_interval_coverage():
    hits = total = 0
    for k in range(12):
        y = 50 + np.random.default_rng(k).normal(0, 5, 90)
        r = solve(type="forecast", series=y[:80].tolist(), horizon=10, methods=["naive", "moving_average", "theta"])
        hits += sum(p["low"] <= v <= p["high"] for p, v in zip(r["solution"], y[80:]))
        total += 10
    assert 0.65 <= hits / total <= 0.95


def test_forecast_csv_groups_gaps_drivers(tmp_path):
    days = pd.date_range("2025-01-01", periods=120)
    promo = (np.arange(130) % 9 == 0).astype(float)
    df = pd.concat([pd.DataFrame({"day": days, "sku": k, "qty": b + 30 * promo[:120] + np.random.default_rng(5).normal(0, 1, 120), "promo": promo[:120]}) for k, b in (("A", 50), ("B", 90))])
    df = df.drop(df.index[5])
    df.to_csv(tmp_path / "s.csv", index=False)
    ahead = pd.DataFrame({"day": pd.date_range(days[-1] + pd.Timedelta(days=1), periods=10), "promo": promo[120:]})
    ahead.to_csv(tmp_path / "f.csv", index=False)
    base = dict(type="forecast", csv=str(tmp_path / "s.csv"), date="day", value="qty", group="sku", horizon=10, methods=["seasonal_naive", "regression"])
    r = solve(**base, drivers=["promo"], future=str(tmp_path / "f.csv"))
    a = [p["value"] for p in r["solution"]["A"]]
    assert a == pytest.approx((50 + 30 * promo[120:]).tolist(), abs=3) and r["solution"]["A"][0]["period"] == "2025-05-01"
    assert any("missing periods" in w for w in r["warnings"])


def test_timesfm_needs_explicit_licence_choice():
    with pytest.raises(SpecError, match="licences"):
        solve(type="forecast", series=list(range(30)), horizon=3, methods=["timesfm"])


def test_predict_regression_and_classification():
    rng = np.random.default_rng(0)
    x, z, c = rng.normal(size=200), rng.normal(size=200), rng.choice(["a", "b"], 200)
    y = 3 * x + 5 * (c == "a") + rng.normal(0, 0.5, 200)
    r = solve(type="predict", data={"x": x, "z": z, "c": c, "y": y}, target="y", predict={"x": [1.0], "z": [0.0], "c": ["a"]})
    assert r["solution"][0]["prediction"] == pytest.approx(8, abs=0.5) and list(r["details"]["importance"])[-1] == "z"
    r = solve(type="predict", data={"x": x, "z": z, "k": np.where(x + rng.normal(0, 0.3, 200) > 0, "yes", "no")}, target="k")
    assert r["objective"] > 0.95 and r["method"] == "logistic regression"


def test_predict_noise_is_reported():
    rng = np.random.default_rng(2)
    r = solve(type="predict", data={"x": rng.normal(size=100), "y": rng.normal(size=100)}, target="y")
    assert r["method"] == "baseline" and r["warnings"]


def test_cluster_and_anomaly():
    rng = np.random.default_rng(0)
    pts = np.vstack([rng.normal(m, 0.3, (30, 2)) for m in (0, 4, 8)])
    r = solve(type="cluster", data={"x": pts[:, 0], "y": pts[:, 1]}, max_k=6)
    assert len(r["details"]["sizes"]) == 3 and r["details"]["stability"] > 0.95
    r = solve(type="cluster", data={"x": rng.random(80), "y": rng.random(80)}, max_k=4)
    assert "Weak structure" in r["warnings"][0]
    r = solve(type="anomaly", data={"v": [10, 11, 9, 10, 12, 10, 11, 9, 55, 10]})
    assert [x["row"] for x in r["solution"]] == [8]


def test_hypothesis_choices():
    rng = np.random.default_rng(0)
    assert solve(type="hypothesis_test", groups={"a": rng.normal(0, 1, 50), "b": rng.normal(2, 1, 50)})["method"] == "Welch t-test"
    assert solve(type="hypothesis_test", groups={"a": rng.exponential(1, 25) ** 3, "b": rng.exponential(1, 25) ** 3})["method"] == "Mann-Whitney U"
    r = solve(type="hypothesis_test", groups={"a": rng.normal(0, 1, 40), "b": rng.normal(0, 1, 40), "c": rng.normal(2, 1, 40)})
    assert r["solution"]["significant"] and r["details"]["pairwise_p_holm"]["a vs c"] < 0.01
    assert solve(type="hypothesis_test", table=[[3, 1], [1, 4]])["method"] == "Fisher exact"
    assert solve(type="hypothesis_test", x=list(range(20)), y=[np.exp(i) for i in range(20)])["method"].startswith("Spearman")


def test_ab_test():
    assert solve(type="ab_test", baseline=0.05, lift=0.2)["solution"]["visitors_per_group"] == pytest.approx(8158, rel=0.01)
    assert solve(type="ab_test", control=[500, 10000], variant=[600, 8000])["solution"]["verdict"] == "invalid experiment"
    assert solve(type="ab_test", control=[50, 1000], variant=[52, 1000])["solution"]["verdict"] == "inconclusive"


def test_causal_recovers_effect():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    t = (rng.random(2000) < 1 / (1 + np.exp(-x))).astype(int)
    y = 2 * t + 3 * x + rng.normal(size=2000)
    r = solve(type="causal_effect", data={"y": y, "t": t, "x": x}, outcome="y", treatment="t", confounders=["x"])
    low, high = r["solution"]["ci_95"]
    assert low < 2 < high and high - low < 0.5 and r["details"]["naive_difference"] > 4
    with pytest.raises(SpecError, match="confounders"):
        solve(type="causal_effect", data={"y": y, "t": t}, outcome="y", treatment="t")


def test_reinforcement_learning(tmp_path):
    f = tmp_path / "env.py"
    f.write_text("class Walk:\n    def reset(self, rng): return 3\n    def actions(self, s): return ['left', 'right']\n"
                 "    def step(self, a, rng):\n        self.s = getattr(self, 's', 3)\n        return None\n"
                 "class Line:\n    def reset(self, rng):\n        self.s = 3\n        return 3\n    def actions(self, s): return ['left', 'right']\n"
                 "    def step(self, a, rng):\n        self.s += (1 if a == 'right' else -1) * (1 if rng.random() < 0.9 else -1)\n"
                 "        return self.s, (1.0 if self.s == 7 else 0.0), self.s in (0, 7)\n")
    r = solve(type="reinforcement_learning", environment=f"{f}:Line", time_limit=3)
    assert all(r["solution"][str(k)] == "right" for k in range(3, 7)) and r["objective"] > r["details"]["random_policy"]
