"""Decisions under uncertainty: inventory, decision analysis, stochastic and robust programs, MDPs, learning."""
from __future__ import annotations

import math
import time

import numpy as np

from . import expr
from .analytic import DISTRIBUTIONS, Analytic, distribution
from .blackbox import load_python
from .core import TIERS, Problem, Result, SpecError, matrix, need, register, vector
from .linear import Builder, Model, check, diagnose, highs, read_model


@register
class Newsvendor(Analytic):
    name = "newsvendor"
    family = "decisions under uncertainty"
    summary = "One-shot order quantity for uncertain demand (seasonal, perishable, capacity)"
    method = "critical ratio"
    fields = {"price": "sale price", "cost": "unit cost", "salvage": "value of a leftover unit (default 0)", "goodwill": "extra loss per lost sale (default 0)",
              "demand": "{dist: normal, mean, sd} or a list of past demands"}
    example = {"type": "newsvendor", "price": 25, "cost": 10, "salvage": 4, "demand": {"dist": "normal", "mean": 500, "sd": 80}}

    def solve(self, data, budget, seed):
        p, c, s, g = float(need(data, "price")), float(need(data, "cost")), float(data.get("salvage", 0)), float(data.get("goodwill", 0))
        if not p > c > s:
            raise SpecError("Need price > cost > salvage.")
        under, over = p - c + g, c - s
        ratio, dem = under / (under + over), need(data, "demand")
        if isinstance(dem, list):
            x = np.sort(vector(dem, "demand", minimum=0))
            q, mean = float(x[max(0, math.ceil(ratio * len(x) - 1e-12) - 1)]), float(x.mean())
            left, warn = float(np.maximum(q - x, 0).mean()), []
            if len(x) < 30:
                warn = [f"Only {len(x)} past demands: the quantile is rough. Past sales also understate demand when you sold out."]
        else:
            d, warn = distribution(dem), []
            q, mean = float(d.ppf(ratio)), float(d.mean())
            if hasattr(d.dist, "pmf"):
                k = np.arange(0, int(q) + 1)
                left = float(((q - k) * d.pmf(k)).sum())
            else:
                from scipy.integrate import quad

                left = float(quad(d.cdf, max(d.support()[0], d.ppf(1e-13)), q, limit=200)[0])
        short = mean - q + left
        profit = (p - c) * mean - over * left - under * short
        return self.answer({"order": q}, profit, critical_ratio=ratio, expected_leftover=left, expected_lost_sales=short,
                           fill_rate=1 - short / mean if mean else None, objective_meaning="expected profit", warnings=warn)


@register
class Inventory(Analytic):
    name = "inventory"
    family = "decisions under uncertainty"
    summary = "Order quantity and reorder point: EOQ, quantity discounts, finite production rate, safety stock"
    method = "EOQ + service-level reorder point"
    fields = {"demand": "units per year (or any period)", "order_cost": "fixed cost per order", "holding_cost": "per unit per period",
              "holding_rate": "alternative: fraction of the unit price", "unit_cost": "unit price", "discounts": "[[min quantity, unit price], ...]",
              "production_rate": "units per period (EPQ)", "lead_time": "in the same period", "demand_sd": "sd of demand per period",
              "lead_time_sd": "sd of the lead time", "service_level": "P(no stockout in a cycle), default 0.95"}
    example = {"type": "inventory", "demand": 12000, "order_cost": 75, "holding_cost": 2.4, "lead_time": 0.04, "demand_sd": 1500, "service_level": 0.95}

    def solve(self, data, budget, seed):
        from scipy.stats import norm

        D, K = float(need(data, "demand")), float(need(data, "order_cost"))
        rate, price = data.get("holding_rate"), float(data.get("unit_cost", 0))
        if rate is None and data.get("holding_cost") is None:
            raise SpecError("Give holding_cost or holding_rate.")
        hold = lambda c: float(rate) * c if rate is not None else float(data["holding_cost"])  # noqa: E731
        shrink = 1.0
        if data.get("production_rate") is not None:
            if data["production_rate"] <= D:
                raise SpecError("production_rate must exceed demand.")
            shrink = 1 - D / data["production_rate"]
        tiers = sorted(data.get("discounts") or [[0, price]])
        options = []
        for k, (low, c) in enumerate(tiers):
            h = hold(c) * shrink
            if h <= 0:
                raise SpecError("Holding cost must be positive (holding_rate needs unit_cost).")
            top = tiers[k + 1][0] if k + 1 < len(tiers) else math.inf
            q = max(math.sqrt(2 * D * K / h), low)
            if q < top:
                options.append((D * c + D / q * K + q / 2 * h, q, c))
        cost, q, c = min(options)
        sol, details = {"order_quantity": q}, {"orders_per_period": D / q, "cycle_length": q / D, "unit_price": c,
                                               "objective_meaning": "total cost per period" + (" incl. purchasing" if c else "")}
        L = data.get("lead_time")
        if L is not None:
            sd = math.sqrt(L * float(data.get("demand_sd", 0)) ** 2 + (D * float(data.get("lead_time_sd", 0))) ** 2)
            z = float(norm.ppf(float(data.get("service_level", 0.95))))
            sol.update(reorder_point=D * L + z * sd, safety_stock=z * sd)
            cost += z * sd * hold(c)
            if sd:
                details["fill_rate"] = 1 - sd * float(norm.pdf(z) - z * norm.sf(z)) / q
        return self.answer(sol, cost, **details)


@register
class DecisionTable(Analytic):
    name = "decision_table"
    family = "decisions under uncertainty"
    summary = "Pick an action when the state of the world is uncertain, with or without probabilities"
    method = "expected value / regret criteria"
    fields = {"payoffs": "{action: [payoff per state]}", "states": "names", "probabilities": "per state (optional)", "sense": "max (default) | min"}
    example = {"type": "decision_table", "states": ["low", "mid", "high"], "probabilities": [0.3, 0.5, 0.2],
               "payoffs": {"small plant": [40, 50, 55], "big plant": [-20, 60, 140], "outsource": [30, 35, 40]}}

    def solve(self, data, budget, seed):
        pay = need(data, "payoffs")
        names, X = list(pay), matrix(list(pay.values()), "payoffs")
        sign = -1.0 if data.get("sense") == "min" else 1.0
        V = sign * X
        regret = V.max(0) - V
        rules = {"maximin (cautious)": V.min(1), "maximax (optimistic)": V.max(1), "minimax regret": -regret.max(1), "equal likelihood": V.mean(1)}
        picks = {k: names[int(np.argmax(v))] for k, v in rules.items()}
        if data.get("probabilities") is None:
            choice = picks["minimax regret"]
            return self.answer({"choice": choice, "by_rule": picks}, max_regret=dict(zip(names, regret.max(1))),
                               warnings=["No probabilities given: the choice depends on attitude to risk. Minimax regret is the default shown."])
        p = vector(data["probabilities"], "probabilities", X.shape[1], 0)
        if abs(p.sum() - 1) > 1e-6:
            raise SpecError("probabilities must sum to 1.")
        ev, k = V @ p, int(np.argmax(V @ p))
        return self.answer({"choice": names[k], "by_rule": {"expected value": names[k], **picks}}, sign * ev[k], expected=dict(zip(names, sign * ev)),
                           value_of_perfect_information=float(V.max(0) @ p - ev[k]), worst_case=dict(zip(names, sign * V.min(1))))


@register
class DecisionTree(Analytic):
    name = "decision_tree"
    family = "decisions under uncertainty"
    summary = "Sequential decisions and chance events, solved by backward induction"
    method = "rollback"
    fields = {"tree": "node = number | {decision: {option: node}} | {chance: [[probability, node], ...]}; optional 'cost' on any node", "sense": "max (default) | min"}
    example = {"type": "decision_tree", "tree": {"decision": {"launch now": {"chance": [[0.6, 100], [0.4, -50]]},
               "test first": {"cost": 5, "chance": [[0.55, {"decision": {"launch": {"chance": [[0.85, 100], [0.15, -50]]}, "stop": 0}}],
                                                    [0.45, {"decision": {"launch": {"chance": [[0.3, 100], [0.7, -50]]}, "stop": 0}}]]}}}}

    def solve(self, data, budget, seed):
        pick = min if data.get("sense") == "min" else max
        cost_sign = 1 if data.get("sense") == "min" else -1

        def roll(node, path):
            """Return (value, policy, outcome distribution)."""
            if isinstance(node, (int, float)):
                return float(node), {}, [(1.0, float(node))]
            extra = cost_sign * float(node.get("cost", 0))
            if "decision" in node:
                results = {k: roll(v, path + [k]) for k, v in node["decision"].items()}
                k = pick(results, key=lambda k: results[k][0])
                v, pol, dist = results[k]
                pol = {" > ".join(path) or "start": k, **pol}
            elif "chance" in node:
                total = sum(p for p, _ in node["chance"])
                if abs(total - 1) > 1e-6:
                    raise SpecError(f"Chance probabilities at {' > '.join(path) or 'start'} sum to {total:g}, not 1.")
                v, pol, dist = 0.0, {}, []
                for i, (p, child) in enumerate(node["chance"]):
                    cv, cp, cd = roll(child, path + [f"event {i + 1}"])
                    v += p * cv
                    pol.update(cp)
                    dist += [(p * q, x) for q, x in cd]
            else:
                raise SpecError("Every node is a number, {decision: ...} or {chance: ...}.")
            return v + extra, pol, [(q, x + extra) for q, x in dist]

        value, policy, dist = roll(need(data, "tree"), [])
        risk: dict = {}
        for q, x in dist:
            risk[round(x, 9)] = risk.get(round(x, 9), 0) + q
        return self.answer(policy, value, risk_profile=[{"outcome": x, "probability": q} for x, q in sorted(risk.items())])


@register
class StochasticProgram(Problem):
    name = "stochastic_program"
    family = "decisions under uncertainty"
    summary = "Two-stage stochastic LP/MIP: decide now, react after uncertainty resolves; optional CVaR risk aversion"
    fields = {"sense": "min | max", "first_stage": "variables decided now, as in lp", "second_stage": "variables decided per scenario",
              "objective": "text; may use scenario parameters", "constraints": "texts; may use scenario parameters",
              "scenarios": "list of {probability, parameter: value, ...}", "risk": "{cvar_level: 0.95, weight: 0.5}: blend expected value with the worst tail"}
    example = {"type": "stochastic_program", "sense": "max", "first_stage": {"order": {"ub": 1000}}, "second_stage": {"sold": {}, "left": {}},
               "objective": "-10 order + 25 sold + 4 left", "constraints": ["sold <= demand", "sold + left = order"],
               "scenarios": [{"probability": 0.4, "demand": 300}, {"probability": 0.4, "demand": 500}, {"probability": 0.2, "demand": 800}]}

    def load(self, spec):
        sc = need(spec, "scenarios")
        n = len(sc)
        p = np.array([s.get("probability", 1 / n) for s in sc], float)
        if abs(p.sum() - 1) > 1e-6 or (p < 0).any():
            raise SpecError(f"Scenario probabilities must be >= 0 and sum to 1 (sum is {p.sum():g}).")
        params = [{k: float(v) for k, v in s.items() if k not in ("probability", "name")} for s in sc]
        if any(set(q) != set(params[0]) for q in params):
            raise SpecError("Every scenario must define the same parameters.")
        first, second = need(spec, "first_stage"), spec.get("second_stage") or {}
        clash = set(params[0]) & (set(first) | set(second)) or set(first) & set(second)
        if clash:
            raise SpecError(f"Name(s) used twice: {sorted(clash)}.")
        base = {"type": "lp", "sense": spec.get("sense", "min"), "objective": need(spec, "objective"), "constraints": spec.get("constraints", []),
                "variables": {**first, **second}}
        risk = spec.get("risk")
        if risk and not (0 < risk.get("cvar_level", 0.95) < 1 and 0 <= risk.get("weight", 0.5) <= 1):
            raise SpecError("risk needs cvar_level in (0, 1) and weight in [0, 1].")
        return {"p": p, "first": list(first), "models": [read_model(base, q) for q in params],
                "mean": read_model(base, {k: float(p @ [q[k] for q in params]) for k in params[0]}), "risk": risk}

    def profile(self, d):
        m = d["models"][0]
        return {"scenarios": len(d["p"]), "first_stage_variables": len(d["first"]), "variables_total": len(d["first"]) + len(d["p"]) * (len(m.names) - len(d["first"]))}

    def plan(self, d, budget):
        return {"tier": TIERS[2], "steps": [{"method": "deterministic equivalent (HiGHS)", "why": "All scenarios in one model, solved exactly."},
                                            {"method": "VSS and EVPI", "why": "Shows whether modelling uncertainty was worth it."}]}

    def _extensive(self, d, risk=None) -> Model:
        """One copy of the second stage per scenario; first-stage variables are shared."""
        k, m0 = len(d["first"]), d["models"][0]
        b = Builder("min")
        for j in range(k):
            b.var(m0.names[j], m0.lb[j], m0.ub[j], bool(m0.integer[j]))
        weight = risk.get("weight", 0.5) if risk else 0.0
        eta = b.var("_eta", -np.inf, np.inf, cost=weight) if risk else None
        for s, (p, m) in enumerate(zip(d["p"], d["models"])):
            col = list(range(k)) + [b.var(f"{n}|{s}", m.lb[j], m.ub[j], bool(m.integer[j])) for j, n in enumerate(m.names) if j >= k]
            cost = m.sign * m.c
            for j, c in enumerate(cost):
                b.cost[col[j]] += (1 - weight) * p * c
            b.c0 += (1 - weight) * p * m.sign * m.c0
            A = m.A.tocsr()
            for i in range(A.shape[0]):
                r = slice(A.indptr[i], A.indptr[i + 1])
                b.row([(col[j], v) for j, v in zip(A.indices[r], A.data[r])], m.lo[i], m.hi[i], f"{m.labels[i]} | scenario {s + 1}")
            if risk:
                over = b.var(f"_tail{s}", cost=weight * p / (1 - risk.get("cvar_level", 0.95)))
                b.row([(over, 1), (eta, 1)] + [(col[j], -c) for j, c in enumerate(cost)], lo=m.sign * m.c0)
        return b.build()

    def solve(self, d, budget, seed):
        end, sign, k = time.perf_counter() + budget, d["models"][0].sign, len(d["first"])
        left = lambda: max(0.5, end - time.perf_counter())  # noqa: E731
        model = self._extensive(d, d["risk"])
        out, x = highs(model, left() * 0.7)
        if x is None:
            status = "infeasible" if out.infeasible else "unbounded" if out.unbounded else "no_solution"
            return Result(self.name, status, method="deterministic equivalent (HiGHS)", tier=TIERS[2], details={"smallest_fix": diagnose(model)} if out.infeasible else {})
        now, warns, per, bad = x[:k], [], [], []
        width = len(d["models"][0].names) - k
        offset = k + (1 if d["risk"] else 0)
        for s, m in enumerate(d["models"]):
            at = offset + s * (width + (1 if d["risk"] else 0))
            full = np.r_[now, x[at:at + width]]
            bad += check(m, full)
            per.append({"probability": d["p"][s], "value": float(m.c @ full + m.c0), "decisions": dict(zip(m.names[k:], full[k:]))})
        expected = float(d["p"] @ [r["value"] for r in per])
        details = {"by_scenario": per[:50], "worst_case": (max if sign > 0 else min)(r["value"] for r in per)}
        if len(per) > 50:
            details["by_scenario_note"] = f"first 50 of {len(per)}"

        def fixed_value(first):
            """Expected value when the first stage is fixed; None if some scenario becomes infeasible."""
            total = 0.0
            for p, m in zip(d["p"], d["models"]):
                lb, ub = m.lb.copy(), m.ub.copy()
                lb[:k] = ub[:k] = first
                _, y = highs(m, left(), lb, ub)
                if y is None:
                    return None
                total += p * float(m.c @ y + m.c0)
            return total

        if not d["risk"] and out.proven:
            _, mean_x = highs(d["mean"], left())
            if mean_x is not None:
                ev = fixed_value(mean_x[:k])
                details["plan_from_averages"] = dict(zip(d["first"], mean_x[:k]))
                details["value_of_stochastic_solution"] = "infinite: the plan based on averages fails in some scenario" if ev is None else max(0.0, sign * (ev - expected))
            perfect = 0.0
            for p, m in zip(d["p"], d["models"]):
                _, y = highs(m, left())
                perfect = None if y is None or perfect is None else perfect + p * float(m.c @ y + m.c0)
            if perfect is not None:
                details["value_of_perfect_information"] = max(0.0, sign * (expected - perfect))
        details["objective_meaning"] = "expected value over scenarios" + (" (the model also weighed the worst tail)" if d["risk"] else "")
        res = Result(self.name, "optimal" if out.proven and not bad else "feasible", dict(zip(d["first"], now)), expected, "min" if sign > 0 else "max",
                     method="deterministic equivalent (HiGHS)", tier=TIERS[2], details=details, warnings=warns)
        res.verification = {"passed": not bad, "violations": bad[:5], "how": "every scenario recomputed"}
        if len(d["p"]) < 10:
            res.warnings.append("Few scenarios: 'optimal' means optimal for these scenarios. Test the plan on scenarios that were left out.")
        return res


@register
class RobustLP(Problem):
    name = "robust_lp"
    family = "decisions under uncertainty"
    summary = "LP/MIP that stays feasible when up to gamma coefficients per constraint go wrong (Bertsimas-Sim)"
    fields = {"sense": "min | max", "objective": "as in lp", "constraints": "{label: text}", "variables": "as in lp",
              "deviations": "{label: {variable: maximum deviation of its coefficient}}", "gamma": "how many coefficients may deviate at once (0 = nominal)"}
    example = {"type": "robust_lp", "sense": "max", "objective": "5a + 4b", "constraints": {"machine": "6a + 4b <= 240", "labor": "a + 2b <= 60"},
               "variables": {"a": {}, "b": {}}, "deviations": {"machine": {"a": 1, "b": 0.8}}, "gamma": 1}

    def load(self, spec):
        model = read_model({**{k: v for k, v in spec.items() if k in ("sense", "objective", "constraints", "variables")}, "type": "lp"})
        dev = need(spec, "deviations")
        for label, row in dev.items():
            if label not in model.labels:
                raise SpecError(f"deviations refers to an unknown constraint {label!r}.")
            i = model.labels.index(label)
            if np.isfinite(model.lo[i]) and np.isfinite(model.hi[i]):
                raise SpecError(f"{label!r} has two sides; an equality with uncertain coefficients cannot be robust. Use <= or >=.")
            if set(row) - set(model.names):
                raise SpecError(f"Unknown variable in the deviations of {label!r}.")
        return {"m": model, "dev": dev, "gamma": float(spec.get("gamma", 1))}

    def profile(self, d):
        return {"variables": len(d["m"].names), "uncertain_constraints": len(d["dev"]), "gamma": d["gamma"]}

    def plan(self, d, budget):
        return {"tier": TIERS[2], "steps": [{"method": "Bertsimas-Sim robust counterpart (HiGHS)", "why": "Stays linear, so it is solved exactly."}]}

    def _solve(self, d, gamma, limit):
        m, b = d["m"], Builder(d["m"].sense)
        for j, n in enumerate(m.names):
            b.var(n, m.lb[j], m.ub[j], bool(m.integer[j]), m.c[j])
        b.c0 = m.c0
        for i, label in enumerate(m.labels):
            r = slice(m.A.indptr[i], m.A.indptr[i + 1])
            terms = list(zip(m.A.indices[r].tolist(), m.A.data[r]))
            row = {m.names.index(v): abs(x) for v, x in d["dev"].get(label, {}).items()}
            if row and gamma > 0:
                side = 1.0 if np.isfinite(m.hi[i]) else -1.0
                z = b.var(f"_z{i}")
                extra = [(z, side * min(gamma, len(row)))]
                for j, dj in row.items():
                    p, y = b.var(f"_p{i},{j}"), b.var(f"_y{i},{j}")
                    b.row([(z, 1), (p, 1), (y, -dj)], lo=0)
                    b.row([(y, 1), (j, -1)], lo=0)
                    b.row([(y, 1), (j, 1)], lo=0)
                    extra.append((p, side))
                terms += extra
            b.row(terms, m.lo[i], m.hi[i], label)
        model = b.build()
        out, x = highs(model, limit)
        return out, None if x is None else x[: len(m.names)], model

    def solve(self, d, budget, seed):
        m = d["m"]
        out, x, model = self._solve(d, d["gamma"], budget * 0.5)
        if x is None:
            status = "infeasible" if out.infeasible else "unbounded" if out.unbounded else "no_solution"
            return Result(self.name, status, method="Bertsimas-Sim (HiGHS)", tier=TIERS[2], details={"smallest_fix": diagnose(model)} if out.infeasible else {})
        bad = check(m, x)
        for label, row in d["dev"].items():  # recompute the worst case directly
            i = m.labels.index(label)
            hits = np.sort([abs(v * x[m.names.index(n)]) for n, v in row.items()])[::-1]
            whole = int(min(d["gamma"], len(hits)))
            worst = hits[:whole].sum() + (d["gamma"] - whole) * (hits[whole] if whole < len(hits) else 0)
            act = float((m.A[[i]] @ x)[0])
            if act + worst > m.hi[i] + 1e-5 * (1 + abs(m.hi[i])) or act - worst < m.lo[i] - 1e-5 * (1 + abs(m.lo[i])):
                bad.append(f"{label} fails in the worst case")
        value = float(m.c @ x + m.c0)
        _, x0, _ = self._solve(d, 0, budget * 0.25)
        details = {} if x0 is None else {"nominal_objective": float(m.c @ x0 + m.c0), "price_of_robustness": abs(float(m.c @ x0 + m.c0) - value)}
        res = Result(self.name, "optimal" if out.proven and not bad else "feasible", dict(zip(m.names, x)), value, m.sense,
                     method="Bertsimas-Sim (HiGHS)", tier=TIERS[2], details=details)
        res.verification = {"passed": not bad, "violations": bad, "how": "worst case of every uncertain constraint recomputed"}
        return res


@register
class MDP(Problem):
    name = "mdp"
    family = "decisions under uncertainty"
    summary = "Sequential decisions with known transition probabilities (maintenance, replacement, dynamic pricing)"
    fields = {"transitions": "{state: {action: {reward: r, to: {next state: probability}}}}", "discount": "0..1 (default 0.95)", "sense": "max | min",
              "horizon": "optional: number of periods (finite horizon)"}
    example = {"type": "mdp", "discount": 0.9, "transitions": {
        "good": {"run": {"reward": 100, "to": {"good": 0.8, "worn": 0.2}}}, "worn": {"run": {"reward": 60, "to": {"worn": 0.6, "broken": 0.4}},
        "repair": {"reward": -20, "to": {"good": 1}}}, "broken": {"replace": {"reward": -150, "to": {"good": 1}}}}}

    def load(self, spec):
        T = need(spec, "transitions")
        S, g, H = list(T), float(spec.get("discount", 0.95)), spec.get("horizon")
        if H is None and not 0 <= g < 1:
            raise SpecError("discount must be in [0, 1) for an infinite horizon.")
        acts, rows, r, owner = [], [], [], []
        for i, s in enumerate(S):
            if not T[s]:
                raise SpecError(f"State {s} has no action; give terminal states a 'stay' action with reward 0.")
            for a, x in T[s].items():
                p = np.zeros(len(S))
                for t, q in need({"type": f"{s}/{a}", **x}, "to").items():
                    if t not in T:
                        raise SpecError(f"{s}/{a} leads to the undefined state {t!r}.")
                    p[S.index(t)] += q
                if abs(p.sum() - 1) > 1e-6:
                    raise SpecError(f"Probabilities of {s}/{a} sum to {p.sum():g}, not 1.")
                acts.append(a), rows.append(p), r.append(float(x.get("reward", 0))), owner.append(i)
        return {"S": S, "acts": acts, "P": np.array(rows), "r": np.array(r), "own": np.array(owner), "g": g, "H": H, "sign": -1.0 if spec.get("sense") == "min" else 1.0}

    def profile(self, d):
        return {"states": len(d["S"]), "state_action_pairs": len(d["acts"]), "class": "polynomial"}

    def plan(self, d, budget):
        return {"tier": TIERS[1], "steps": [{"method": "backward induction" if d["H"] else "policy iteration", "why": "The model is known, so no learning is needed: exact."}]}

    def solve(self, d, budget, seed):
        n, r, start = len(d["S"]), d["sign"] * d["r"], np.searchsorted(d["own"], np.arange(len(d["S"])))
        ends = np.r_[start[1:], len(d["acts"])]

        def greedy(v, keep=None):
            q = r + d["g"] * d["P"] @ v
            best = np.array([start[s] + int(np.argmax(q[start[s]:ends[s]])) for s in range(n)])
            if keep is not None:
                best = np.where(q[keep] >= q[best] - 1e-10 * (1 + np.abs(q[best])), keep, best)
            return best, q

        if d["H"]:
            v, table = np.zeros(n), []
            for _ in range(int(d["H"])):
                pol, q = greedy(v)
                v = q[pol]
                table.append({s: d["acts"][pol[i]] for i, s in enumerate(d["S"])})
            return Result(self.name, "optimal", {f"period {t + 1}": row for t, row in enumerate(table[::-1])}, method="backward induction", tier=TIERS[1],
                          details={"value": dict(zip(d["S"], d["sign"] * v))})
        pol, it = start.copy(), 0
        while True:
            it += 1
            v = np.linalg.solve(np.eye(n) - d["g"] * d["P"][pol], r[pol])
            new, q = greedy(v, pol)
            if (new == pol).all():
                break
            pol = new
        res = Result(self.name, "optimal", {s: d["acts"][pol[i]] for i, s in enumerate(d["S"])}, method="policy iteration", tier=TIERS[1],
                     details={"value": dict(zip(d["S"], d["sign"] * v)), "iterations": it})
        gap = float(np.abs(np.maximum.reduceat(q, start) - v).max())
        res.verification = {"passed": gap <= 1e-6 * (1 + np.abs(v).max()), "how": "Bellman optimality equation", "residual": gap}
        return res


@register
class Reinforcement(Problem):
    name = "reinforcement_learning"
    family = "decisions under uncertainty"
    summary = "Learn a policy by trial and error when only a simulator exists (tabular Q-learning)"
    fields = {"environment": "'file.py:Class' with reset(rng) -> state, step(action, rng) -> (state, reward, done), actions(state) -> list",
              "discount": "default 0.95", "max_steps": "per episode (default 200)", "sense": "max | min"}
    example = {}

    def load(self, spec):
        env = load_python(need(spec, "environment"))()
        for f in ("reset", "step", "actions"):
            if not hasattr(env, f):
                raise SpecError(f"The environment needs a method {f}().")
        return {"env": env, "g": float(spec.get("discount", 0.95)), "T": int(spec.get("max_steps", 200)), "sign": -1.0 if spec.get("sense") == "min" else 1.0}

    def plan(self, d, budget):
        return {"tier": TIERS[5], "steps": [{"method": "Q-learning", "why": "No transition probabilities, only a simulator. If you know them, use mdp: it is exact."},
                                            {"method": "evaluation on fresh episodes", "why": "Compares the learned policy with random play."}]}

    def solve(self, d, budget, seed):
        rng, env, Q, N, episodes = np.random.default_rng(seed), d["env"], {}, {}, 0
        end = time.perf_counter() + 0.8 * budget

        def qs(s):
            if s not in Q:
                acts = list(env.actions(s))
                Q[s], N[s] = dict.fromkeys(acts, 0.0), dict.fromkeys(acts, 0)
            return Q[s]

        begin = time.perf_counter()
        while time.perf_counter() < end:
            s, done, episodes = env.reset(rng), False, episodes + 1
            eps = max(0.05, 1 - 1.3 * (time.perf_counter() - begin) / (end - begin))
            for _ in range(d["T"]):
                q = qs(s)
                a = list(q)[rng.integers(len(q))] if rng.random() < eps else max(q, key=q.get)
                t, rew, done = env.step(a, rng)
                N[s][a] += 1
                target = d["sign"] * rew + (0.0 if done else d["g"] * max(qs(t).values()))
                q[a] += (target - q[a]) / N[s][a] ** 0.7
                s = t
                if done:
                    break

        def play(policy, runs, seed2):
            r2, out = np.random.default_rng(seed2), []
            for _ in range(runs):
                s, total, k = env.reset(r2), 0.0, 1.0
                for _ in range(d["T"]):
                    s, rew, done = env.step(policy(s, r2), r2)
                    total, k = total + k * rew, k * d["g"]
                    if done:
                        break
                out.append(total)
            return np.array(out)

        def random_play(s, r2):
            acts = list(env.actions(s))
            return acts[r2.integers(len(acts))]

        learned = play(lambda s, _: max(qs(s), key=qs(s).get), 500, seed + 1)
        rand = play(random_play, 500, seed + 1)
        res = Result(self.name, "estimate", {str(s): max(q, key=q.get) for s, q in list(Q.items())[:200]}, float(learned.mean()), "max" if d["sign"] > 0 else "min",
                     method="Q-learning", tier=TIERS[5],
                     details={"episodes": episodes, "states_seen": len(Q), "standard_error": learned.std(ddof=1) / len(learned) ** 0.5, "random_policy": rand.mean(),
                              "objective_meaning": "mean discounted reward over 500 fresh episodes"})
        if d["sign"] * (learned.mean() - rand.mean()) <= 0:
            res.warnings.append("The learned policy is no better than random play: raise time_limit, or simplify the state.")
        return res


@register
class Bandit(Analytic):
    name = "bandit"
    family = "decisions under uncertainty"
    summary = "Split the next trials between options while still learning (ads, prices, suppliers)"
    method = "Thompson sampling (Beta posterior)"
    fields = {"arms": "{name: [successes, trials]}", "value": "{name: payoff per success} (default 1)"}
    example = {"type": "bandit", "arms": {"A": [30, 400], "B": [45, 410], "C": [12, 150]}}

    def solve(self, data, budget, seed):
        arms, rng = need(data, "arms"), np.random.default_rng(seed)
        for k, (s, n) in arms.items():
            if not 0 <= s <= n:
                raise SpecError(f"Arm {k}: need 0 <= successes <= trials.")
        value = {k: float((data.get("value") or {}).get(k, 1)) for k in arms}
        draws = np.array([value[k] * rng.beta(1 + s, 1 + n - s, 50_000) for k, (s, n) in arms.items()])
        share = np.bincount(draws.argmax(0), minlength=len(arms)) / draws.shape[1]
        best = int(np.argmax(draws.mean(1)))
        return self.answer({"next_trials_share": dict(zip(arms, share))}, status="estimate", tier=5, best_so_far=list(arms)[best],
                           expected_regret=float((draws.max(0) - draws[best]).mean()),
                           ranges_95={k: np.quantile(x, [0.025, 0.975]) for k, x in zip(arms, draws)})
