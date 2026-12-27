"""Engineering economics, risk simulation and work measurement."""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import expr
from .analytic import Analytic, distribution
from .core import TIERS, Problem, Result, SpecError, need, register, vector

FAMILY = "economics and work study"


def npv(rate, flows):
    return float(sum(f / (1 + rate) ** t for t, f in enumerate(flows)))


def irr_all(flows):
    """Every internal rate of return above -100 %."""
    roots = np.roots(np.array(flows, float)[::-1]) if np.any(flows) else []
    real = sorted({round(1 / z.real - 1, 10) for z in roots if abs(z.imag) < 1e-7 * max(1, abs(z.real)) and z.real > 1e-9})
    out = []
    for r in real:  # polish and drop spurious roots
        f = lambda x: npv(x, flows)  # noqa: E731
        for _ in range(20):
            step = 1e-6 * max(1e-3, abs(1 + r))
            slope = (f(r + step) - f(r - step)) / (2 * step)
            if slope == 0:
                break
            new = r - f(r) / slope
            if new <= -1 or abs(new - r) < 1e-14:
                break
            r = new
        if abs(f(r)) < 1e-6 * sum(map(abs, flows)) and not any(abs(r - q) < 1e-7 for q in out):
            out.append(r)
    return out


@register
class CashFlow(Analytic):
    name = "cash_flow"
    family = FAMILY
    summary = "Compare investments: net present value (NPV), internal rate of return (IRR), payback, annual equivalent; handles unequal lives, inflation, tax with depreciation, and a budget"
    method = "discounted cash flow"
    fields = {"projects": "{name: [flow at year 0, 1, 2, ...]} or {name: {flows, life}}", "rate": "discount rate per period (nominal), e.g. 0.12",
              "inflation": "if the flows are in today's prices", "repeat": "true: projects are renewed at the end of their life (compare by annual equivalent)",
              "tax": "{rate, depreciation: {project: [per period]}}", "finance_rate": "for MIRR (default: rate)", "reinvest_rate": "for MIRR (default: rate)"}
    example = {"type": "cash_flow", "rate": 0.1, "projects": {"A": [-1000, 400, 400, 400, 400], "B": [-1500, 700, 600, 500, 300]}}

    def solve(self, data, budget, seed):
        rate, rows, warn = float(need(data, "rate")), {}, []
        infl = float(data.get("inflation", 0))
        if rate <= -1:
            raise SpecError("rate must be above -1.")
        tax = data.get("tax") or {}
        flows_of = {}
        for k, v in need(data, "projects").items():
            f = vector(v["flows"] if isinstance(v, dict) else v, f"flows of {k}") * (1 + infl) ** np.arange(len(v["flows"] if isinstance(v, dict) else v))
            if tax:
                dep = vector((tax.get("depreciation") or {}).get(k) or [0], "depreciation")
                dep = np.r_[0, dep, np.zeros(max(0, len(f) - 1 - len(dep)))][:len(f)]
                f = np.r_[f[0], f[1:] - float(tax["rate"]) * (f[1:] - dep[1:])]
            flows_of[k], n = f.tolist(), len(f) - 1
            value = npv(rate, f)
            annuity = value * (rate / (1 - (1 + rate) ** -n) if rate else 1 / n) if n else value
            roots = irr_all(f)
            fin, rein = float(data.get("finance_rate", rate)), float(data.get("reinvest_rate", rate))
            out, inn = -npv(fin, np.minimum(f, 0)), npv(rein, np.maximum(f, 0)) * (1 + rein) ** n
            cum, disc = np.cumsum(f), np.cumsum(f / (1 + rate) ** np.arange(n + 1))

            def payback(c, g):
                hit = np.flatnonzero(c >= 0)
                return None if not len(hit) else float(hit[0]) if hit[0] == 0 else float(hit[0] - c[hit[0]] / g[hit[0]])

            rows[k] = {"npv": value, "annual_equivalent": annuity, "irr": roots[0] if len(roots) == 1 else None, "mirr": (inn / out) ** (1 / n) - 1 if out > 0 and inn > 0 and n else None,
                       "payback": payback(cum, f), "discounted_payback": payback(disc, f / (1 + rate) ** np.arange(n + 1)), "profitability_index": 1 + value / out if out > 0 else None, "life": n}
            if len(roots) > 1:
                rows[k]["irr_candidates"] = roots
                warn.append(f"{k} has {len(roots)} internal rates of return because the cash flow changes sign more than once: decide by NPV.")
        lives = {r["life"] for r in rows.values()}
        key = "annual_equivalent" if data.get("repeat") else "npv"
        if len(lives) > 1 and not data.get("repeat"):
            warn.append("The projects have different lives. If they will be renewed, set repeat: true, which compares the annual equivalent.")
        order = sorted(rows, key=lambda k: -rows[k][key])
        choice = order[0] if rows[order[0]][key] >= 0 else None
        details = {"projects": rows, "ranking": order, "criterion": key}
        if len(order) > 1:
            a, b = flows_of[order[0]], flows_of[order[1]]
            size = max(len(a), len(b))
            cross = irr_all([(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(size)])
            if cross and not data.get("repeat"):
                details["ranking_changes_at_rate"] = cross
        return self.answer({"choose": choice or "none: every project loses value at this rate"}, rows[order[0]][key], warnings=warn, objective_meaning=key, **details)


@register
class Depreciation(Analytic):
    name = "depreciation"
    family = FAMILY
    summary = "Depreciation schedules (straight line, declining balance, sum of years, units), loan plans, and the economic life of equipment"
    method = "schedule formulas"
    fields = {"cost": "purchase price", "salvage": "value at the end (default 0)", "life": "periods", "method": "straight_line | declining | sum_of_years | units", "factor": "declining balance factor (default 2)",
              "units": "units per period (method units)", "loan": "{amount, rate per period, periods}", "resale": "resale value after 1, 2, ... years (economic life)", "operating": "operating cost in year 1, 2, ... (economic life)",
              "rate": "discount rate (economic life)"}
    example = {"type": "depreciation", "cost": 10000, "salvage": 1000, "life": 5, "method": "declining"}

    def solve(self, data, budget, seed):
        if data.get("loan"):
            a, i, n = float(data["loan"]["amount"]), float(data["loan"]["rate"]), int(data["loan"]["periods"])
            pay, left, rows = a * i / (1 - (1 + i) ** -n) if i else a / n, a, []
            for t in range(1, n + 1):
                rows.append({"period": t, "interest": left * i, "principal": pay - left * i, "balance": max(0.0, left := left * (1 + i) - pay)})
            return self.answer({"payment": pay, "total_interest": pay * n - a}, pay, schedule=rows, objective_meaning="payment per period")
        cost = float(need(data, "cost"))
        if data.get("resale") is not None:
            resale, op, r = vector(data["resale"], "resale"), vector(need(data, "operating"), "operating"), float(data.get("rate", 0))
            n = min(len(resale), len(op))
            table = {}
            for t in range(1, n + 1):
                pv = cost - resale[t - 1] / (1 + r) ** t + sum(op[k] / (1 + r) ** (k + 1) for k in range(t))
                table[str(t)] = pv * (r / (1 - (1 + r) ** -t) if r else 1 / t)
            best = min(table, key=table.get)
            return self.answer({"replace_after": int(best)}, table[best], "optimal", "economic life (lowest annual equivalent cost)", annual_equivalent_cost=table, objective_meaning="annual equivalent cost",
                               warnings=["The cost is still falling at the last year given; longer lives may be better."] if int(best) == n else [])
        S, n, kind = float(data.get("salvage", 0)), int(need(data, "life")), data.get("method", "straight_line")
        if kind == "straight_line":
            d = [(cost - S) / n] * n
        elif kind == "sum_of_years":
            d = [(cost - S) * 2 * (n - t) / (n * (n + 1)) for t in range(n)]
        elif kind == "units":
            u = vector(need(data, "units"), "units", None, 0)
            d = ((cost - S) * u / u.sum()).tolist()
        elif kind == "declining":  # switches to straight line when that is larger
            d, book = [], cost
            for t in range(n):
                x = min(book - S, max(book * float(data.get("factor", 2)) / n, (book - S) / (n - t)))
                d.append(max(0.0, x))
                book -= d[-1]
        else:
            raise SpecError(f"Unknown method {kind!r}.")
        return self.answer({"depreciation": d, "book_value": (cost - np.cumsum(d)).tolist()}, sum(d), method=kind.replace("_", " "), objective_meaning="total depreciation")


@register
class RiskAnalysis(Problem):
    name = "risk_analysis"
    family = FAMILY
    summary = "Monte Carlo on a formula with uncertain inputs: distribution of the result, chance of missing a target, and which input matters most"
    fields = {"inputs": "{name: number or {dist: ...} or [observed values]}", "output": "expression, or {name: expression}; npv(rate, a, b, ...) is available",
              "target": "report P(output >= target) for the first output", "correlations": "[[a, b, rank correlation], ...]", "samples": "default 100000"}
    example = {"type": "risk_analysis", "inputs": {"demand": {"dist": "normal", "mean": 1000, "sd": 150}, "price": {"dist": "triangular", "low": 18, "mode": 20, "high": 21}, "cost": {"dist": "uniform", "low": 11, "high": 15},
               "fixed": 4000}, "output": "demand * (price - cost) - fixed", "target": 0}

    def load(self, spec):
        inputs, out = need(spec, "inputs"), need(spec, "output")
        out = out if isinstance(out, dict) else {"result": out}
        fns = {k: expr.function(self.expand(t), list(inputs)) for k, t in out.items()}
        dists = {k: v if isinstance(v, (int, float)) else np.sort(vector(v, k)) if isinstance(v, list) else distribution(v) for k, v in inputs.items()}
        rand = [k for k, v in dists.items() if not isinstance(v, (int, float))]
        if not rand:
            raise SpecError("At least one input must be uncertain.")
        C = np.eye(len(rand))
        for a, b, r in spec.get("correlations") or []:
            if a not in rand or b not in rand:
                raise SpecError(f"Correlation between unknown or fixed inputs: {a}, {b}.")
            C[rand.index(a), rand.index(b)] = C[rand.index(b), rand.index(a)] = 2 * math.sin(math.pi * r / 6)  # rank to normal-copula correlation
        if np.linalg.eigvalsh(C).min() < -1e-9:
            raise SpecError("These correlations contradict each other.")
        return {"d": dists, "rand": rand, "f": fns, "C": C, "target": spec.get("target"), "n": int(spec.get("samples", 100_000))}

    @staticmethod
    def expand(text):
        """npv(r, a, b, c) becomes a + b/(1+r) + c/(1+r)^2."""
        import re

        def sub(m):
            depth, args, cur = 0, [], ""
            for ch in m.group(1):
                if ch == "," and depth == 0:
                    args.append(cur)
                    cur = ""
                else:
                    depth += (ch == "(") - (ch == ")")
                    cur += ch
            args.append(cur)
            return "(" + " + ".join(f"({a})/(1+({args[0]}))**{t}" for t, a in enumerate(args[1:])) + ")"

        return re.sub(r"npv\(((?:[^()]|\([^()]*\))*)\)", sub, str(text))

    def profile(self, d):
        return {"uncertain_inputs": len(d["rand"]), "samples": d["n"]}

    def plan(self, d, budget):
        return {"tier": TIERS[5], "steps": [{"method": "quasi-Monte Carlo (Sobol)", "why": "Covers the input space more evenly than random draws, so the averages converge faster."}]}

    def solve(self, d, budget, seed):
        from scipy.stats import norm, qmc, rankdata

        k, m = len(d["rand"]), int(math.ceil(math.log2(max(256, d["n"]))))
        u = np.clip(qmc.Sobol(k, seed=seed).random_base2(min(m, 20)), 1e-12, 1 - 1e-12)
        if not np.allclose(d["C"], np.eye(k)):
            w, V = np.linalg.eigh(d["C"])
            u = norm.cdf(norm.ppf(u) @ (V * np.sqrt(np.maximum(w, 0))).T)
        x = {n: np.quantile(v, u[:, i], method="inverted_cdf") if isinstance(v, np.ndarray) else v.ppf(u[:, i]) for i, n in enumerate(d["rand"]) for v in [d["d"][n]]}
        x.update({n: v for n, v in d["d"].items() if n not in x})
        with np.errstate(all="ignore"):
            y = {n: np.broadcast_to(np.asarray(f(x), float), (len(u),)) for n, f in d["f"].items()}
        sol, warn = {}, []
        for n, v in y.items():
            ok = np.isfinite(v)
            if not ok.all():
                warn.append(f"{n}: {1 - ok.mean():.2%} of the draws gave no finite value and were left out.")
            v = v[ok]
            q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
            sol[n] = {"mean": v.mean(), "sd": v.std(), "p5": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p95": q[4], "expected_shortfall_5%": v[v <= q[0]].mean()}
        first = next(iter(y))
        if d["target"] is not None:
            sol[first]["P(>=target)"] = float((y[first] >= d["target"]).mean())
        ranks = rankdata(y[first])
        drive = {n: float(np.corrcoef(rankdata(x[n]), ranks)[0, 1]) for n in d["rand"]}
        total = sum(v * v for v in drive.values()) or 1
        return Result(self.name, "estimate", sol, sol[first]["mean"], method="quasi-Monte Carlo (Sobol)", tier=TIERS[5], warnings=warn,
                      details={"drivers": {n: {"rank_correlation": v, "share": v * v / total} for n, v in sorted(drive.items(), key=lambda t: -abs(t[1]))}, "samples": len(u), "objective_meaning": f"mean of {first}"})


@register
class WorkStudy(Analytic):
    name = "work_study"
    family = FAMILY
    summary = "Standard time from a time study, number of observations needed, work sampling, and learning curves"
    method = "work measurement formulas"
    fields = {"observations": "{element: [times]} or [times]", "rating": "performance rating, 1 = normal (number or per element)", "allowance": "share of the working time, e.g. 0.15",
              "precision": "relative half-width (default 0.05)", "confidence": "default 0.95", "sampling": "{busy, observations} work sampling", "learning": "{first_unit, rate (0.8 = 80 %), units} or {times: [unit times]}"}
    example = {"type": "work_study", "observations": {"load": [0.21, 0.19, 0.2, 0.22, 0.2], "machine": [1.02, 1.0, 1.01, 0.99, 1.0], "unload": [0.15, 0.18, 0.16, 0.14, 0.17]}, "rating": {"load": 1.1, "unload": 1.05}, "allowance": 0.12}

    def solve(self, data, budget, seed):
        from scipy.stats import beta, norm, t as student

        conf, eps = float(data.get("confidence", 0.95)), float(data.get("precision", 0.05))
        if data.get("learning"):
            L = data["learning"]
            if L.get("times"):
                y = vector(L["times"], "times", minimum=1e-12)
                b, a = np.polyfit(np.log(np.arange(1, len(y) + 1)), np.log(y), 1)
                first, rate = math.exp(a), 2 ** b
            else:
                first, rate = float(L["first_unit"]), float(L["rate"])
                b = math.log2(rate)
            n = int(L.get("units", 1 if not L.get("times") else len(L["times"]) + 1))
            unit, total = first * n ** b, float((first * np.arange(1, n + 1) ** b).sum())
            return self.answer({"learning_rate": rate, "time_of_unit": unit, "total_time": total, "average_time": total / n}, total, method="Crawford unit learning curve", units=n, objective_meaning="total time")
        if data.get("sampling"):
            k, n = int(data["sampling"]["busy"]), int(data["sampling"]["observations"])
            p, z = k / n, float(norm.ppf(0.5 + conf / 2))
            low, high = float(beta.ppf((1 - conf) / 2, k, n - k + 1)) if k else 0.0, float(beta.ppf(0.5 + conf / 2, k + 1, n - k)) if k < n else 1.0
            return self.answer({"busy_share": p, "interval": [low, high]}, p, "estimate", "work sampling (exact binomial interval)", tier=5, observations_for_precision=math.ceil(z * z * p * (1 - p) / eps ** 2), precision=f"+/- {eps:g} absolute")
        obs = need(data, "observations")
        obs = obs if isinstance(obs, dict) else {"task": obs}
        rate, normal, need_n, rows = data.get("rating", 1), 0.0, 0, {}
        for k, v in obs.items():
            x = vector(v, k, minimum=0)
            r = float(rate.get(k, 1) if isinstance(rate, dict) else rate)
            sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
            n = 2
            while sd and student.ppf(0.5 + conf / 2, n - 1) * sd / math.sqrt(n) > eps * x.mean() and n < 100_000:
                n += 1 + n // 200
            rows[k] = {"mean": x.mean(), "normal_time": x.mean() * r, "observations": len(x), "observations_needed": n}
            normal += x.mean() * r
            need_n = max(need_n, n)
        a = float(data.get("allowance", 0))
        std = normal / (1 - a)
        short = [k for k, r in rows.items() if r["observations"] < r["observations_needed"]]
        return self.answer({"standard_time": std, "normal_time": normal}, std, "estimate", tier=5, elements=rows, observations_needed=need_n, objective_meaning="standard time per unit",
                           allowance_rule="standard = normal / (1 - allowance), allowance as a share of the working day",
                           warnings=[f"More observations are needed for {', '.join(short)} to reach {eps:.0%} at {conf:.0%} confidence."] if short else [])


LIFTS = [0.2, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
FREQUENCY = {1: [1.0, .97, .94, .91, .88, .84, .80, .75, .70, .60, .52, .45, .41, .37, .34, .31, .28], 2: [.95, .92, .88, .84, .79, .72, .60, .50, .42, .35, .30, .26, .23, .21, 0, 0, 0],
             8: [.85, .81, .75, .65, .55, .45, .35, .27, .22, .18, .15, .13, 0, 0, 0, 0, 0]}
LOW_LIMIT = {1: 12, 2: 10, 8: 8}  # hands below 75 cm: no lifting above this frequency


@register
class Lifting(Analytic):
    name = "lifting"
    family = FAMILY
    summary = "Ergonomics of manual lifting: recommended weight limit, lifting index, and which change helps most (revised NIOSH equation)"
    method = "revised NIOSH lifting equation"
    fields = {"load": "kg", "horizontal": "cm from the ankles to the hands", "vertical": "height of the hands at the start in cm", "distance": "vertical travel in cm", "angle": "trunk twist in degrees (default 0)", "per_minute": "lifts per minute", "hours": "duration of the lifting work, up to 8",
              "grip": "good | fair | poor (default good)", "end": "{horizontal, vertical, angle} at the destination if the load must be placed with control"}
    example = {"type": "lifting", "load": 15, "horizontal": 40, "vertical": 30, "distance": 70, "angle": 30, "per_minute": 3, "hours": 1.5, "grip": "fair"}

    def solve(self, data, budget, seed):
        load, dist, rate, hours, grip = float(need(data, "load")), abs(float(need(data, "distance"))), float(need(data, "per_minute")), float(need(data, "hours")), data.get("grip", "good")
        if grip not in ("good", "fair", "poor") or load <= 0 or not 0 < hours <= 8:
            raise SpecError("Need load > 0, 0 < hours <= 8 and grip good, fair or poor.")
        span = 1 if hours <= 1 else 2 if hours <= 2 else 8

        def limit(p):
            H, V, A = float(need({"type": self.name, **p}, "horizontal")), float(need({"type": self.name, **p}, "vertical")), abs(float(p.get("angle", 0)))
            f = 0.0 if rate > 15 or (V < 75 and rate > LOW_LIMIT[span]) else float(np.interp(rate, LIFTS, FREQUENCY[span]))
            m = {"horizontal": 0.0 if H > 63 else 25 / max(H, 25), "vertical": 0.0 if not 0 <= V <= 175 else 1 - 0.003 * abs(V - 75), "distance": 0.0 if dist > 175 else 0.82 + 4.5 / max(dist, 25), "angle": 0.0 if A > 135 else 1 - 0.0032 * A,
                 "frequency": f, "grip": {"good": 1.0, "fair": 0.95 if V < 75 else 1.0, "poor": 0.9}[grip]}
            return 23 * math.prod(m.values()), m

        places = {"start": limit(data), **({"end": limit({**data, **data["end"]})} if data.get("end") else {})}
        where = min(places, key=lambda k: places[k][0])
        rwl, m = places[where]
        index = load / rwl if rwl > 0 else math.inf
        gain = {k: (rwl / v if v > 0 else None) for k, v in sorted(m.items(), key=lambda kv: kv[1]) if v < 1}  # limit if this one factor were ideal
        warn = [] if index <= 1 else [f"The load is {index:.1f} times the recommended limit; improve {next(iter(gain))} first."] if math.isfinite(index) else ["This lift is outside the allowed range of the equation and should be redesigned."]
        return self.answer({"recommended_limit_kg": rwl, "lifting_index": index}, index, "estimate", factors={k: v[1] for k, v in places.items()}, critical_position=where, limit_if_factor_were_ideal=gain, warnings=warn, objective_meaning="lifting index: 1 or less is acceptable for most healthy workers, above 3 is high risk",
                           scope="two-handed, smooth lifting while standing; not for one hand, sitting, carrying, or unstable loads")
