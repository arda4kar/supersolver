"""Quality and reliability: control charts, capability, sampling plans, designed experiments, life data, redundancy, maintenance."""
from __future__ import annotations

import itertools
import math

import numpy as np

from .analytic import Analytic
from .core import TIERS, Problem, Result, SpecError, need, register, vector
from .data import Statistical, read_table
from .linear import Builder, LinearBacked

FAMILY = "quality and reliability"


def c4(n):
    return math.sqrt(2 / (n - 1)) * math.exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))


def range_constants(n):
    """(d2, d3): mean and sd of the range of n standard normal values, by integration (no table needed)."""
    from scipy.stats import norm

    x = np.linspace(-8, 8, 1601)
    dx, F = x[1] - x[0], norm.cdf(x)
    d2 = float((1 - F ** n - (1 - F) ** n).sum() * dx)
    # E[R^2] = 2 * integral over x < y of 1 - F(y)^n - (1-F(x))^n + (F(y)-F(x))^n
    X, Y = np.meshgrid(F, F, indexing="ij")
    inner = 1 - Y ** n - (1 - X) ** n + np.clip(Y - X, 0, 1) ** n
    inner = np.triu(inner, 1) + np.diag(np.diag(inner)) / 2  # half weight on the edge of the triangle
    return d2, math.sqrt(2 * float(inner.sum()) * dx * dx - d2 ** 2)


def run_rules(z):
    """Nelson rules on standardized points; returns {rule: [positions, 1-based]}."""
    z, n, out = np.asarray(z), len(z), {}

    def scan(size, test):
        return [i + size for i in range(n - size + 1) if test(z[i:i + size])]

    rules = {
        "1 point beyond 3 sigma": scan(1, lambda w: abs(w[0]) > 3),
        "9 points on one side": scan(9, lambda w: (w > 0).all() or (w < 0).all()),
        "6 points rising or falling": scan(6, lambda w: (np.diff(w) > 0).all() or (np.diff(w) < 0).all()),
        "2 of 3 beyond 2 sigma": scan(3, lambda w: (w > 2).sum() >= 2 or (w < -2).sum() >= 2),
        "4 of 5 beyond 1 sigma": scan(5, lambda w: (w > 1).sum() >= 4 or (w < -1).sum() >= 4),
        "15 points within 1 sigma": scan(15, lambda w: (abs(w) < 1).all()),
    }
    for k, v in rules.items():
        if v:
            out[k] = v
    return out


@register
class ControlChart(Statistical):
    name = "control_chart"
    family = FAMILY
    summary = "Statistical process control: Xbar-R, Xbar-S, I-MR, p, np, c, u, EWMA and CUSUM charts with out-of-control signals"
    fields = {"data": "measurements: [[subgroup], ...] or [values]; counts for p, np, c, u", "chart": "auto | xbar_r | xbar_s | imr | p | np | c | u | ewma | cusum",
              "sizes": "sample size per point (p, np) or inspected units (u)", "baseline": "number of first points used for the limits (default: all)",
              "target": "known mean", "sigma": "known sd of single values", "weight": "EWMA weight (default 0.2)", "shift": "CUSUM: shift to detect in sd (default 1)"}
    example = {"type": "control_chart", "data": [[10.2, 9.9, 10.1, 10.0], [9.8, 10.1, 10.0, 9.9], [10.0, 10.2, 9.9, 10.1], [10.1, 9.7, 10.0, 10.2], [9.9, 10.0, 10.1, 9.8],
               [10.0, 9.9, 10.2, 10.1], [10.7, 10.6, 10.8, 10.5]], "baseline": 6}
    steps_text = (("control chart chosen from the data type", "Subgroup size and count or measurement decide the chart."), ("Nelson rules", "Look for shifts and trends, not only for points outside the limits."))

    def load(self, spec):
        kind, x = spec.get("chart", "auto"), need(spec, "data")
        grouped = isinstance(x[0], list)
        if kind == "auto":
            kind = ("xbar_r" if len(x[0]) <= 8 else "xbar_s") if grouped else ("p" if spec.get("sizes") else "imr")
        if grouped and len({len(r) for r in x}) > 1:
            raise SpecError("Every subgroup needs the same number of measurements.")
        if kind in ("xbar_r", "xbar_s") and (not grouped or len(x[0]) < 2):
            raise SpecError("Xbar charts need subgroups of 2 or more; use imr for single values.")
        x = np.array(x, float)
        if kind in ("p", "np", "u") and spec.get("sizes") is None:
            raise SpecError(f"The {kind} chart needs sizes.")
        n = spec.get("sizes")
        n = None if n is None else vector(n if isinstance(n, list) else [n] * len(x), "sizes", len(x), 1e-9)
        if kind in ("p", "np") and (x > n).any():
            raise SpecError("More defectives than items inspected.")
        return {"x": x, "kind": kind, "n": n, "base": int(spec.get("baseline") or len(x)), **{k: spec.get(k) for k in ("target", "sigma")},
                "w": float(spec.get("weight", 0.2)), "shift": float(spec.get("shift", 1))}

    def solve(self, d, budget, seed):
        x, kind, b, warn = d["x"], d["kind"], d["base"], []
        spread = None
        if kind in ("xbar_r", "xbar_s"):
            m, mean = x.shape[1], x.mean(1)
            if kind == "xbar_r":
                s, (d2, d3) = np.ptp(x, axis=1), range_constants(m)
                k, up = d2, 1 + 3 * d3 / d2
                name = "R"
            else:
                s, k = x.std(1, ddof=1), c4(m)
                up, name = 1 + 3 * math.sqrt(1 - k * k) / k, "S"
            sigma = float(d["sigma"] or s[:b].mean() / k)
            center = np.full(len(x), d["target"] if d["target"] is not None else mean[:b].mean())
            se = np.full(len(x), sigma / math.sqrt(m))
            points = mean
            spread = {"chart": name, "center": sigma * k, "upper": sigma * k * up, "lower": max(0.0, sigma * k * (2 - up)), "out": [int(i) + 1 for i in np.flatnonzero((s > sigma * k * up) | (s < sigma * k * (2 - up)))]}
        elif kind in ("imr", "ewma", "cusum"):
            points = x.mean(1) if x.ndim == 2 else x
            mr = np.abs(np.diff(points[:b]))
            sigma = float(d["sigma"] / (math.sqrt(x.shape[1]) if x.ndim == 2 else 1) if d["sigma"] else mr.mean() / 1.1283791670955126)
            center = np.full(len(points), d["target"] if d["target"] is not None else points[:b].mean())
            se = np.full(len(points), sigma)
            if kind == "imr":
                lim, all_mr = 3.2665 * sigma * 1.12838, np.abs(np.diff(points))
                spread = {"chart": "MR", "center": sigma * 1.12838, "upper": lim, "out": [int(i) + 2 for i in np.flatnonzero(all_mr > lim)]}
        else:
            n = d["n"] if d["n"] is not None else np.ones(len(x))
            if kind in ("p", "np"):
                p = x[:b].sum() / n[:b].sum()
                center, se, points = (np.full(len(x), p), np.sqrt(p * (1 - p) / n), x / n) if kind == "p" else (n * p, np.sqrt(n * p * (1 - p)), x)
                if (n * min(p, 1 - p)).min() < 5:
                    warn.append("Fewer than 5 expected defectives per sample: the 3-sigma limits are rough.")
            else:
                u = x[:b].sum() / n[:b].sum()
                center, se, points = np.full(len(x), u), np.sqrt(u / n), x / n
        if (se <= 0).any():
            raise SpecError("The data does not vary, so no limits can be computed.")
        lower, upper = center - 3 * se, center + 3 * se
        if kind in ("p", "np", "c", "u"):
            lower = np.maximum(lower, 0)
        if kind == "ewma":
            w, z, prev = d["w"], [], center[0]
            for v in points:
                prev = w * v + (1 - w) * prev
                z.append(prev)
            t = np.arange(1, len(points) + 1)
            half = 2.7 * se * np.sqrt(w / (2 - w) * (1 - (1 - w) ** (2 * t)))
            points, lower, upper = np.array(z), center - half, center + half
            signals = {"outside the EWMA limits": [int(i) + 1 for i in np.flatnonzero((points > upper) | (points < lower))]}
        elif kind == "cusum":
            k, hi, lo, a, c = d["shift"] / 2, [], [], 0.0, 0.0
            for v in (points - center) / se:
                a, c = max(0.0, a + v - k), max(0.0, c - v - k)
                hi.append(a), lo.append(c)
            points, lower, upper = np.array(hi), np.zeros(len(hi)), np.full(len(hi), 5.0)
            signals = {"upward shift": [i + 1 for i, v in enumerate(hi) if v > 5], "downward shift": [i + 1 for i, v in enumerate(lo) if v > 5]}
        else:
            signals = run_rules((points - center) / se)
        signals = {k: v for k, v in signals.items() if v}
        if b < 20:
            warn.append(f"The limits rest on {b} points; 20-25 are recommended.")
        first = min((v[0] for v in signals.values()), default=None)
        stable = not signals and not (spread and spread["out"])
        flat = lambda v: float(v[0]) if np.allclose(v, v[0]) else v  # noqa: E731
        return self.result({"in_control": stable, "signals": signals, "first_signal": first, "center": flat(center), "lower": flat(lower), "upper": flat(upper)}, None,
                           f"{kind} chart", warn, points=points, spread_chart=spread, sigma_within=float(se[0]) if kind in ("imr", "ewma") else float(sigma) if kind.startswith("xbar") else None,
                           meaning="A signal says that something changed, not what. Look for the cause at that point, and recompute the limits only after removing it.")


@register
class Capability(Statistical):
    name = "process_capability"
    family = FAMILY
    summary = "Cp, Cpk, Pp, Ppk with confidence interval and expected defects; checks normality and handles skewed data"
    fields = {"data": "values or [[subgroup], ...]", "lsl": "lower specification limit", "usl": "upper specification limit", "target": "target value (adds Cpm)"}
    example = {"type": "process_capability", "data": [10.1, 9.9, 10.0, 10.2, 9.8, 10.1, 10.0, 9.9, 10.05, 9.95, 10.1, 9.85, 10.15, 10.0, 9.9, 10.05, 10.0, 9.95, 10.1, 9.9, 10.0, 10.2, 9.85, 10.05, 10.0],
               "lsl": 9.6, "usl": 10.4}
    steps_text = (("normality and stability check", "Capability of an unstable process has no meaning."), ("capability indices", "Percentile method if the data is not normal."))

    def load(self, spec):
        x = np.array(need(spec, "data"), float)
        if spec.get("lsl") is None and spec.get("usl") is None:
            raise SpecError("Give lsl, usl or both.")
        if x.size < 10:
            raise SpecError("At least 10 measurements are needed (30 or more are recommended).")
        return {"x": x, "lsl": spec.get("lsl"), "usl": spec.get("usl"), "target": spec.get("target")}

    def solve(self, d, budget, seed):
        from scipy import stats

        x, warn = d["x"], []
        flat, n = x.ravel(), x.size
        mean, total = float(flat.mean()), float(flat.std(ddof=1))
        within = math.sqrt(x.var(1, ddof=1).mean()) if x.ndim == 2 else float(np.abs(np.diff(flat)).mean() / 1.1283791670955126)
        lsl, usl = d["lsl"], d["usl"]
        normal_p = float(stats.shapiro(flat).pvalue) if n <= 5000 else float(stats.jarque_bera(flat).pvalue)

        def index(sd):
            sides = ([(usl - mean) / (3 * sd)] if usl is not None else []) + ([(mean - lsl) / (3 * sd)] if lsl is not None else [])
            return ((usl - lsl) / (6 * sd) if len(sides) == 2 else None), min(sides)

        (cp, cpk), (pp, ppk) = index(within), index(total)
        z = stats.norm(mean, total)
        ppm = 1e6 * ((z.sf(usl) if usl is not None else 0) + (z.cdf(lsl) if lsl is not None else 0))
        half = 1.96 * math.sqrt(1 / (9 * n) + ppk ** 2 / (2 * (n - 1)))
        out, method = {"Cp": cp, "Cpk": cpk, "Pp": pp, "Ppk": ppk, "ppm_expected": ppm}, "normal model"
        if normal_p < 0.05:
            fits = []
            for dist in (stats.lognorm, stats.weibull_min, stats.gamma, stats.johnsonsu):
                try:
                    par = dist.fit(flat)
                    fits.append((2 * len(par) - 2 * float(np.sum(dist.logpdf(flat, *par))), dist, par))
                except Exception:  # a fit may fail to converge; the others remain
                    continue
            fits = [f for f in fits if math.isfinite(f[0])]
            if fits:
                _, dist, par = min(fits, key=lambda f: f[0])
                q = dist(*par)
                lo, mid, hi = (float(q.ppf(p)) for p in (0.00135, 0.5, 0.99865))
                sides = ([(usl - mid) / (hi - mid)] if usl is not None else []) + ([(mid - lsl) / (mid - lo)] if lsl is not None else [])
                out.update(Pp=(usl - lsl) / (hi - lo) if len(sides) == 2 else None, Ppk=min(sides), Cp=None, Cpk=None,
                           ppm_expected=1e6 * ((q.sf(usl) if usl is not None else 0) + (q.cdf(lsl) if lsl is not None else 0)))
                method = f"percentile method, {dist.name} fit"
                warn.append(f"The data is not normal (p = {normal_p:.3g}); Cp and Cpk are not valid here. Use Ppk.")
        if d["target"] is not None and out["Pp"]:
            out["Cpm"] = (usl - lsl) / (6 * math.sqrt(total ** 2 + (mean - d["target"]) ** 2))
        chart = ControlChart().solve(ControlChart().load({"data": x.tolist(), "chart": "xbar_s" if x.ndim == 2 else "imr"}), budget, seed)
        if not chart.solution["in_control"]:
            warn.append(f"The process is not stable ({', '.join(chart.solution['signals']) or 'spread chart'}); fix that before quoting capability.")
        if n < 30:
            warn.append(f"Only {n} values: the interval of Ppk is wide.")
        out["observed_out_of_spec"] = int(((flat > usl) if usl is not None else np.zeros(n, bool)).sum() + ((flat < lsl) if lsl is not None else np.zeros(n, bool)).sum())
        return self.result(out, out["Ppk"], method, warn, Ppk_95_interval=[ppk - half, ppk + half] if method == "normal model" else None, mean=mean, sd_total=total, sd_within=within, normality_p=normal_p,
                           guide="Ppk below 1: not capable; 1.33 or more is the usual minimum; 1.67 for safety-critical features")


@register
class AcceptanceSampling(Analytic):
    name = "acceptance_sampling"
    family = FAMILY
    summary = "Smallest single sampling plan (n, c) for given producer and consumer risks, or the properties of a given plan"
    method = "exact binomial or hypergeometric search"
    fields = {"aql": "defect rate that should be accepted", "ltpd": "defect rate that should be rejected", "alpha": "producer risk (default 0.05)", "beta": "consumer risk (default 0.10)",
              "lot_size": "finite lot: hypergeometric", "n": "evaluate this sample size", "c": "with this acceptance number"}
    example = {"type": "acceptance_sampling", "aql": 0.01, "ltpd": 0.06}

    def solve(self, data, budget, seed):
        from scipy.stats import binom, hypergeom

        N = data.get("lot_size")
        accept = (lambda n, c, p: float(hypergeom.cdf(c, N, math.ceil(p * N - 1e-9), n))) if N else (lambda n, c, p: float(binom.cdf(c, n, p)))
        a, b = float(data.get("alpha", 0.05)), float(data.get("beta", 0.10))
        aql, ltpd = data.get("aql"), data.get("ltpd")
        if data.get("n") is not None:
            n, c = int(data["n"]), int(need(data, "c"))
        else:
            if not 0 <= float(need(data, "aql")) < float(need(data, "ltpd")) <= 1:
                raise SpecError("Need 0 <= aql < ltpd <= 1.")
            top, n, c = int(N or 200_000), 1, 0
            while True:
                low, high = n, top  # smallest n that protects the consumer for this c
                if accept(top, c, ltpd) > b:
                    n = top
                else:
                    while low < high:
                        mid = (low + high) // 2
                        low, high = (low, mid) if accept(mid, c, ltpd) <= b else (mid + 1, high)
                    n = low
                if accept(n, c, aql) >= 1 - a:
                    break
                c += 1
                if n >= top:
                    if N:
                        break
                    raise SpecError("The two quality levels are too close for a practical plan.")
        grid = sorted({p for p in (aql, ltpd) if p is not None} | {round(k * max(ltpd or 0, (c + 1) / n) / 5, 6) for k in range(1, 11)})
        oc = {f"{p:g}": accept(n, c, p) for p in grid if p <= 1}
        ps = np.linspace(1e-4, min(1, 4 * (c + 1) / n), 400)
        aoq = [p * accept(n, c, p) * ((N - n) / N if N else 1) for p in ps]
        sol = {"n": n, "c": c}
        return self.answer(sol, n, "exact" if data.get("n") else "optimal", rule=f"inspect {n} items, accept the lot with {c} or fewer defectives",
                           producer_risk=None if aql is None else 1 - accept(n, c, aql), consumer_risk=None if ltpd is None else accept(n, c, ltpd), acceptance_probability=oc, average_outgoing_quality_limit=max(aoq))


# --- designed experiments ----------------------------------------------------------------------

def fractional(k, p):
    """Two-level 2^(k-p) design with the best resolution among all generator choices. Returns (design, resolution, generators)."""
    q = k - p
    base = np.array(list(itertools.product((-1, 1), repeat=q)))[:, ::-1]
    words = [w for r in range(q, 1, -1) for w in itertools.combinations(range(q), r)]
    best = None
    for pick in itertools.islice(itertools.combinations(words, p), 20_000):
        gens = [frozenset(w) | {q + i} for i, w in enumerate(pick)]
        lengths = []
        for r in range(1, p + 1):
            for sub in itertools.combinations(gens, r):
                word = frozenset()
                for g in sub:
                    word = word ^ g
                lengths.append(len(word))
        score = (min(lengths), -lengths.count(min(lengths)))
        if best is None or score > best[0]:
            best = (score, pick)
    score, pick = best
    design = np.column_stack([base] + [base[:, list(w)].prod(1) for w in pick])
    return design, score[0], pick


def plackett_burman(runs):
    from scipy.linalg import hadamard

    rows = {12: "++-+++---+-", 20: "++--++++-+-+----++-", 24: "+++++-+-++--++--+-+----"}
    if runs in rows:
        g = np.array([1 if ch == "+" else -1 for ch in rows[runs]])
        return np.vstack([[np.roll(g, i) for i in range(runs - 1)], -np.ones(runs - 1)]).astype(int)
    return hadamard(runs)[:, 1:]


def model_matrix(X, order):
    """Columns 1, x_i, x_i x_j, x_i^2 for order 1 (linear), 1.5 (interactions) or 2 (quadratic)."""
    k = X.shape[1]
    cols, names = [np.ones(len(X))] + [X[:, i] for i in range(k)], [()] + [(i,) for i in range(k)]
    if order >= 1.5:
        for i, j in itertools.combinations(range(k), 2):
            cols.append(X[:, i] * X[:, j]), names.append((i, j))
    if order >= 2:
        for i in range(k):
            cols.append(X[:, i] ** 2), names.append((i, i))
    return np.column_stack(cols), names


@register
class ExperimentDesign(Analytic):
    name = "design_experiment"
    family = FAMILY
    summary = "Plan the runs of an experiment: factorial, fractional, screening, response surface, D-optimal or space-filling, in random order"
    method = "design of experiments"
    fields = {"factors": "{name: [low, high] or [list of levels]}", "goal": "screen (which factors matter) | interactions | optimize (curvature) | simulate (computer experiment)",
              "runs": "largest number of runs", "design": "force: full | fractional | plackett_burman | ccd | box_behnken | d_optimal | latin_hypercube",
              "center_points": "extra runs in the middle (default 3 for two-level designs)", "replicates": "repeat the whole design"}
    example = {"type": "design_experiment", "factors": {"temperature": [150, 180], "pressure": [2, 4], "time": [10, 20], "speed": [100, 200]}, "goal": "interactions", "runs": 12}

    def solve(self, data, budget, seed):
        fac = need(data, "factors")
        names, k, goal, cap = list(fac), len(fac), data.get("goal", "interactions"), data.get("runs")
        if goal not in ("screen", "interactions", "optimize", "simulate"):
            raise SpecError("goal must be screen, interactions, optimize or simulate.")
        levels, kind = [fac[n] for n in names], data.get("design")
        rng, note, warn = np.random.default_rng(seed), "", []
        numeric = all(len(v) == 2 and all(isinstance(x, (int, float)) for x in v) for v in levels)
        cap = math.inf if cap is None else int(cap)
        terms = {"screen": k + 1, "interactions": 1 + k + k * (k - 1) // 2, "optimize": (k + 1) * (k + 2) // 2}.get(goal, 0)
        if kind is None:
            if goal == "simulate":
                kind = "latin_hypercube"
            elif not numeric and any(len(v) != 2 for v in levels):
                kind = "full"
            elif goal == "optimize":
                kind = "ccd" if 2 ** k + 2 * k + 3 <= cap else "box_behnken" if k in (3, 4, 5) and 2 * k * (k - 1) + 3 <= cap else "d_optimal"
            elif 2 ** k <= min(cap, 32 if goal == "interactions" else 8):
                kind = "full"
            else:
                kind = "fractional" if goal == "interactions" else "plackett_burman"
        centers = int(data.get("center_points", 3 if numeric and kind in ("full", "fractional", "plackett_burman", "ccd", "box_behnken") else 0))
        if kind == "full":
            grid = list(itertools.product(*[range(len(v)) for v in levels]))
            if len(grid) > 5000:
                raise SpecError("A full factorial needs more than 5000 runs; use fractional or d_optimal.")
            X = np.array([[2 * i / max(1, len(v) - 1) - 1 for i, v in zip(row, levels)] for row in grid], float)
            note = "all combinations: every interaction can be estimated"
        elif kind == "fractional":
            q = next(q for q in range(2, k + 1) if 2 ** q > k)
            want = 5 if goal == "interactions" else 4
            while q < k:
                X, res, gens = fractional(k, k - q)
                if res >= want or 2 ** (q + 1) + centers > cap:
                    break
                q += 1
            else:
                X, res, gens = np.array(list(itertools.product((-1.0, 1.0), repeat=k))), k + 1, ()
            note = f"2^({k}-{k - q}) design, resolution {res}" + ("; " + ", ".join(f"{names[q + i]} = " + "*".join(names[j] for j in w) for i, w in enumerate(gens)) if gens else "")
            if gens and res < 5:
                warn.append("Two-factor interactions are mixed with each other" + (" and with main effects" if res == 3 else "") + "; confirm important ones with extra runs.")
        elif kind == "plackett_burman":
            runs = next((r for r in (8, 12, 16, 20, 24, 32) if r > k), None)
            if runs is None:
                raise SpecError("Plackett-Burman is available for up to 31 factors.")
            X = plackett_burman(runs)[:, :k].astype(float)
            note = f"{runs}-run screening design: main effects only, interactions are spread over them"
        elif kind == "ccd":
            p = max(0, k - 4)
            core = fractional(k, p)[0] if p else np.array(list(itertools.product((-1, 1), repeat=k)))
            X = np.vstack([core, np.repeat(np.eye(k), 2, 0) * np.tile([1, -1], k)[:, None]]).astype(float)
            note = "face-centred central composite design: stays inside the given limits and estimates curvature"
        elif kind == "box_behnken":
            X = np.array([[a if t == i else b if t == j else 0 for t in range(k)] for i, j in itertools.combinations(range(k), 2) for a in (-1, 1) for b in (-1, 1)], float)
            note = "Box-Behnken design: curvature without extreme corners"
        elif kind == "latin_hypercube":
            from scipy.stats import qmc

            n = int(min(cap, 10 * k))
            best = max((qmc.LatinHypercube(k, seed=rng).random(n) for _ in range(200)), key=lambda u: float(np.min(np.linalg.norm(u[:, None] - u[None], axis=2) + 9 * np.eye(n))))
            X, note = 2 * best - 1, "maximin Latin hypercube (best of 200): spreads runs over the whole space, for simulations without noise"
        elif kind == "d_optimal":
            order = {"screen": 1, "interactions": 1.5}.get(goal, 2)
            n = int(min(cap, terms + max(3, terms // 4)))
            if n < terms:
                raise SpecError(f"The model for this goal has {terms} coefficients; at least {terms} runs are needed.")
            X, note = self.d_optimal(k, n, order, rng), f"D-optimal design for {terms} coefficients (coordinate exchange)"
        else:
            raise SpecError(f"Unknown design {kind!r}.")
        if centers:
            X = np.vstack([X, np.zeros((centers, k))])
        X = np.vstack([X] * int(data.get("replicates", 1)))
        if len(X) > cap:
            warn.append(f"This goal needs {len(X)} runs, more than the {cap} you allow.")
        value = lambda j, c: (levels[j][0] + (c + 1) / 2 * (levels[j][1] - levels[j][0])) if len(levels[j]) == 2 and numeric else levels[j][int(round((c + 1) / 2 * (len(levels[j]) - 1)))]  # noqa: E731
        table = [{n: value(j, row[j]) for j, n in enumerate(names)} for row in X[rng.permutation(len(X))]]
        return self.answer({"runs": table}, len(table), "exact", kind.replace("_", " "), design=note, objective_meaning="number of runs", order="randomized: run it in this order",
                           next_step='enter the measured result per run and use the type "analyze_experiment"', warnings=warn)

    @staticmethod
    def d_optimal(k, n, order, rng):
        best, value, levels = None, -math.inf, (-1.0, 0.0, 1.0) if order >= 2 else (-1.0, 1.0)
        for _ in range(20):
            X = rng.choice(levels, (n, k))
            score = lambda X: np.linalg.slogdet((M := model_matrix(X, order)[0]).T @ M + 1e-9 * np.eye(M.shape[1]))[1]  # noqa: E731
            cur, improved = score(X), True
            while improved:
                improved = False
                for i in range(n):
                    for j in range(k):
                        for v in levels:
                            if v != X[i, j]:
                                keep, X[i, j] = X[i, j], v
                                s = score(X)
                                if s > cur + 1e-9:
                                    cur, improved = s, True
                                else:
                                    X[i, j] = keep
            if cur > value:
                best, value = X.copy(), cur
        return best


@register
class ExperimentAnalysis(Statistical):
    name = "analyze_experiment"
    family = FAMILY
    summary = "Analyze a designed experiment: which factors matter, curvature, and the best settings (ANOVA, response surface)"
    fields = {"data": "CSV path or {column: [values]}", "response": "measured column", "factors": "columns (default: all others)", "model": "auto | linear | interactions | quadratic",
              "goal": "max | min | a target value: also returns the best settings", "alpha": "significance level (default 0.05)"}
    example = {"type": "analyze_experiment", "response": "yield", "goal": "max", "data": {"temp": [150, 180, 150, 180, 150, 180, 150, 180, 165, 165, 165], "time": [10, 10, 20, 20, 10, 10, 20, 20, 15, 15, 15],
               "speed": [100, 100, 100, 100, 200, 200, 200, 200, 150, 150, 150], "yield": [60.1, 72.3, 54.2, 68.4, 52.0, 83.1, 45.3, 80.2, 64.0, 64.9, 65.1]}}
    steps_text = (("least squares in coded units", "Effects become comparable between factors."), ("backward elimination with hierarchy", "Keeps a main effect while its interaction matters."))

    def load(self, spec):
        df, y = read_table(need(spec, "data")), need(spec, "response")
        fac = spec.get("factors") or [c for c in df if c != y]
        if y not in df or any(f not in df for f in fac):
            raise SpecError("Unknown column name.")
        df = df[fac + [y]].dropna()
        codes = {}
        for f in fac:
            if not np.issubdtype(df[f].dtype, np.number):
                u = sorted(df[f].unique())
                if len(u) != 2:
                    raise SpecError(f"Text factor {f} needs exactly two levels here; for more, use hypothesis_test or predict.")
                codes[f] = u
                df[f] = (df[f] == u[1]).astype(float)
        return {"X": df[fac].to_numpy(float), "y": df[y].to_numpy(float), "f": fac, "goal": spec.get("goal"), "model": spec.get("model", "auto"), "alpha": float(spec.get("alpha", 0.05)), "codes": codes}

    def solve(self, d, budget, seed):
        from scipy import optimize, stats

        lo, hi = d["X"].min(0), d["X"].max(0)
        if (lo == hi).any():
            raise SpecError(f"Factor {d['f'][int(np.argmax(lo == hi))]} never changes.")
        X, y, n, warn = (2 * d["X"] - lo - hi) / (hi - lo), d["y"], len(d["y"]), []
        order = {"linear": 1, "interactions": 1.5, "quadratic": 2}.get(d["model"])
        if order is None:
            order = next(o for o in (2, 1.5, 1) if o == 1 or ((M := model_matrix(X, o)[0]).shape[1] < n and np.linalg.matrix_rank(M) == M.shape[1]))
        M, terms = model_matrix(X, order)
        if np.linalg.matrix_rank(M) < M.shape[1] or n < M.shape[1]:
            raise SpecError("These runs cannot separate all terms of the model; choose a simpler model or add runs.")
        keep = list(range(len(terms)))

        def fit(cols):
            A = M[:, cols]
            beta, *_ = np.linalg.lstsq(A, y, rcond=None)
            res, dof = y - A @ beta, n - len(cols)
            s2 = float(res @ res) / dof if dof else math.nan
            cov = np.linalg.inv(A.T @ A) * s2
            t = beta / np.sqrt(np.diag(cov))
            return beta, cov, res, dof, s2, 2 * stats.t.sf(np.abs(t), dof) if dof else np.full(len(cols), math.nan)

        full = fit(keep)
        if full[3] == 0:
            warn.append("No runs are left to estimate the noise: effects are shown without a significance test. Add replicates or center points.")
        else:
            while len(keep) > 1:
                p = fit(keep)[5]
                used = {i for c in keep for i in terms[c] if len(terms[c]) > 1}
                free = [(p[a], c) for a, c in enumerate(keep) if terms[c] and not (len(terms[c]) == 1 and terms[c][0] in used)]
                worst = max(free, default=(0, None))
                if worst[0] <= d["alpha"]:
                    break
                keep.remove(worst[1])
        beta, cov, res, dof, s2, p = fit(keep)
        label = lambda t: "constant" if not t else d["f"][t[0]] + "^2" if len(t) == 2 and t[0] == t[1] else "*".join(d["f"][i] for i in t)  # noqa: E731
        effects = sorted(({"term": label(terms[c]), "effect_low_to_high": 2 * b if len(set(terms[c])) == len(terms[c]) else b, "p": q} for c, b, q in zip(keep, beta, p) if terms[c]),
                         key=lambda e: -abs(e["effect_low_to_high"]))
        sst = float(((y - y.mean()) ** 2).sum())
        A = M[:, keep]
        h = np.einsum("ij,jk,ik->i", A, np.linalg.inv(A.T @ A), A)
        details = {"r2": 1 - float(res @ res) / sst, "r2_predicted": 1 - float(((res / np.maximum(1 - h, 1e-9)) ** 2).sum()) / sst, "noise_sd": math.sqrt(s2) if dof else None,
                   "model_coded": {label(terms[c]): b for c, b in zip(keep, beta)}, "coding": {f: {"-1": a, "+1": b} for f, a, b in zip(d["f"], lo, hi)}, "text_levels": d["codes"] or None}
        groups: dict = {}
        for row, v in zip(map(tuple, d["X"]), y):
            groups.setdefault(row, []).append(v)
        pure, pdof = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in groups.values()), sum(len(v) - 1 for v in groups.values())
        if pdof and dof > pdof and pure > 0:
            F = ((float(res @ res) - pure) / (dof - pdof)) / (pure / pdof)
            details["lack_of_fit_p"] = lack = float(stats.f.sf(F, dof - pdof, pdof))
            if lack < 0.05:
                warn.append("The model misses something systematic (lack of fit), most likely curvature: add runs for a quadratic model.")
        if details["r2_predicted"] < 0.5:
            warn.append(f"Predictive R2 is {details['r2_predicted']:.2f}: weak for choosing settings.")
        sol: dict = {"effects": effects}
        if d["goal"] is not None:
            row = lambda x: model_matrix(np.atleast_2d(x), order)[0][0, keep]  # noqa: E731
            f = {"max": lambda x: -row(x) @ beta, "min": lambda x: row(x) @ beta}.get(d["goal"]) or (lambda x: (row(x) @ beta - float(d["goal"])) ** 2)
            k = X.shape[1]
            starts = [np.array(c) for c in itertools.islice(itertools.product((-1.0, 0.0, 1.0), repeat=k), 243)]
            cand = min((optimize.minimize(f, s, bounds=[(-1, 1)] * k) for s in starts), key=lambda r: r.fun)
            x = np.clip(cand.x, -1, 1)
            for j, name in enumerate(d["f"]):
                if name in d["codes"]:
                    x[j] = min((-1.0, 1.0), key=lambda v: f(np.r_[x[:j], v, x[j + 1:]]))
            v, r = float(row(x) @ beta), row(x)
            sol["best_settings"] = {name: (d["codes"][name][int(x[j] > 0)] if name in d["codes"] else lo[j] + (x[j] + 1) / 2 * (hi[j] - lo[j])) for j, name in enumerate(d["f"])}
            sol["predicted"] = v
            if dof:
                half = float(stats.t.ppf(0.975, dof)) * math.sqrt(s2 + r @ cov @ r)
                sol["prediction_interval_95"] = [v - half, v + half]
            warn.append("The best settings are a prediction: confirm them with a few runs.")
            if (np.abs(np.abs(x) - 1) < 1e-6).any() and order >= 1:
                details["at_the_edge"] = [name for j, name in enumerate(d["f"]) if abs(abs(x[j]) - 1) < 1e-6 and any(j in terms[c] for c in keep)]
        return self.result(sol, sol.get("predicted"), {1: "linear", 1.5: "interaction", 2: "quadratic"}[order] + " model, backward elimination", warn, **details)


@register
class GaugeRR(Statistical):
    name = "gauge_rr"
    family = FAMILY
    summary = "Measurement system analysis (gauge R&R): how much of the variation comes from the instrument and the operators"
    fields = {"data": "CSV path or {part: [...], operator: [...], value: [...]}", "tolerance": "usl - lsl (adds % of tolerance)"}
    example = {"type": "gauge_rr", "data": {"part": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5], "operator": ["A", "A", "B", "B"] * 5,
               "value": [2.0, 2.1, 2.0, 2.2, 3.1, 3.0, 3.2, 3.1, 4.0, 4.1, 4.2, 4.1, 1.0, 1.1, 1.2, 1.1, 5.0, 5.1, 5.1, 5.2]}, "tolerance": 6}
    steps_text = (("two-way random effects ANOVA", "Separates part, operator, interaction and repeatability."),)

    def load(self, spec):
        df = read_table(need(spec, "data"))
        if not {"part", "operator", "value"} <= set(df):
            raise SpecError("data needs the columns part, operator and value.")
        size = df.groupby(["part", "operator"]).size().unstack()
        if size.isna().any().any() or size.min().min() != size.max().max() or size.min().min() < 2 or size.shape[1] < 2:
            raise SpecError("Every operator must measure every part the same number of times, at least twice; two operators or more.")
        return {"df": df, "tol": spec.get("tolerance")}

    def solve(self, d, budget, seed):
        from scipy.stats import f as fdist

        t = d["df"].pivot_table(index="part", columns="operator", values="value", aggfunc=list).to_numpy()
        x = np.array([[c for c in row] for row in t], float)
        p, o, r = x.shape
        g, a, b, c = x.mean(), x.mean((1, 2)), x.mean((0, 2)), x.mean(2)
        msp, mso = o * r * ((a - g) ** 2).sum() / (p - 1), p * r * ((b - g) ** 2).sum() / (o - 1)
        ssi, sse = r * ((c - a[:, None] - b + g) ** 2).sum(), ((x - c[..., None]) ** 2).sum()
        dfi, dfe = (p - 1) * (o - 1), p * o * (r - 1)
        msi, mse = ssi / dfi, sse / dfe
        pi = float(fdist.sf(msi / mse, dfi, dfe)) if mse > 0 else 0.0
        if pi > 0.25:  # no interaction: pool it with the repeatability
            mse = msi = (ssi + sse) / (dfi + dfe)
        repeat, inter = mse, max(0.0, (msi - mse) / r)
        oper, part = max(0.0, (mso - msi) / (p * r)), max(0.0, (msp - msi) / (o * r))
        gauge = repeat + inter + oper
        total = gauge + part
        pct = 100 * math.sqrt(gauge / total)
        ndc = int(1.41 * math.sqrt(part / gauge)) if gauge > 0 else 999
        sol = {"percent_grr": pct, "distinct_categories": ndc, "verdict": "acceptable" if pct < 10 else "conditionally acceptable" if pct <= 30 else "not acceptable"}
        if d["tol"]:
            sol["percent_of_tolerance"] = 100 * 6 * math.sqrt(gauge) / float(d["tol"])
        return self.result(sol, pct, "ANOVA method", ["Fewer than 5 distinct categories: the gauge cannot tell parts apart well enough."] if ndc < 5 else [],
                           variance_share={"repeatability": repeat / total, "operator": (oper + inter) / total, "part": part / total}, interaction_p=pi, guide="below 10 % good, 10-30 % depends on the use, above 30 % improve the gauge")


# --- reliability ------------------------------------------------------------------------------

@register
class LifeData(Statistical):
    name = "life_data"
    family = FAMILY
    summary = "Failure-time analysis with items that have not failed yet: Weibull, lognormal or exponential life, B10, MTTF, reliability at a time"
    fields = {"failures": "times of failures", "survivors": "running times of items still working (censored)", "mission_time": "report reliability at this time", "distribution": "auto | weibull | lognormal | exponential"}
    example = {"type": "life_data", "failures": [150, 340, 560, 800, 1130, 1720, 2470, 4210, 5230, 6890], "survivors": [7000, 7000], "mission_time": 1000}
    steps_text = (("maximum likelihood with censoring", "Ignoring unfailed items would make the product look worse than it is."), ("bootstrap intervals", "Few failures mean wide intervals."))

    def load(self, spec):
        f = vector(need(spec, "failures"), "failures", minimum=1e-12)
        if len(f) < 3:
            raise SpecError("At least 3 failures are needed.")
        s = vector(spec.get("survivors") or [], "survivors", minimum=0)
        return {"f": f, "s": s, "t": spec.get("mission_time"), "dist": spec.get("distribution", "auto")}

    @staticmethod
    def fit(f, s, kind):
        from scipy import optimize, stats

        if kind == "exponential":
            scale = (f.sum() + s.sum()) / len(f)
            return stats.expon(scale=scale), {"mean": scale}, 1
        if kind == "weibull":  # profile likelihood in the shape parameter
            both, lf = np.r_[f, s], np.log(f).mean()
            unit = both.max()

            def score(b):
                w = (both / unit) ** b
                return (w @ np.log(np.maximum(both, 1e-300))) / w.sum() - 1 / b - lf

            shape = optimize.brentq(score, 0.02, 200) if score(0.02) * score(200) < 0 else 200.0
            scale = unit * (((both / unit) ** shape).sum() / len(f)) ** (1 / shape)
            return stats.weibull_min(shape, scale=scale), {"shape": shape, "scale": scale}, 2
        nll = lambda p: -(stats.norm.logpdf(np.log(f), p[0], math.exp(p[1])) - np.log(f)).sum() - stats.norm.logsf(np.log(s[s > 0]), p[0], math.exp(p[1])).sum()  # noqa: E731
        r = optimize.minimize(nll, [np.log(f).mean(), math.log(np.log(f).std() + 0.1)], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 2000})
        return stats.lognorm(math.exp(r.x[1]), scale=math.exp(r.x[0])), {"mu": r.x[0], "sigma": math.exp(r.x[1])}, 2

    def solve(self, d, budget, seed):
        f, s = d["f"], d["s"]
        kinds = ["weibull", "lognormal", "exponential"] if d["dist"] == "auto" else [d["dist"]]
        fits = {k: self.fit(f, s, k) for k in kinds}
        aic = {k: 2 * q - 2 * float(m.logpdf(f).sum() + m.logsf(s).sum()) for k, (m, _, q) in fits.items()}
        best = min(aic, key=aic.get)
        m, par, _ = fits[best]
        look = lambda m: {"B10_life": float(m.ppf(0.1)), "median_life": float(m.median()), "MTTF": float(m.mean()), **({"reliability_at_mission_time": float(m.sf(d["t"]))} if d["t"] is not None else {})}  # noqa: E731
        rng, boot, limit = np.random.default_rng(seed), [], s.min() if len(s) else math.inf
        for _ in range(300):  # parametric bootstrap with the same censoring time
            x = m.rvs(len(f) + len(s), random_state=rng)
            bf, bs = x[x <= limit], np.full((x > limit).sum(), limit) if len(s) else np.zeros(0)
            if len(bf) >= 3:
                boot.append({**look(self.fit(bf, bs, best)[0]), **({"shape": self.fit(bf, bs, best)[1]["shape"]} if best == "weibull" else {})})
        sol = {"distribution": best, "parameters": par, **look(m)}
        ci = {k: [float(np.quantile([b[k] for b in boot], q)) for q in (0.025, 0.975)] for k in boot[0]}
        details = {"interval_95": ci, "aic": aic, "failures": len(f), "survivors": len(s)}
        if best == "weibull" or "weibull" in fits:
            b = fits["weibull"][1]["shape"]
            flat = self.fit(f, s, "exponential")[0]
            w = fits["weibull"][0]
            ratio = 2 * float(w.logpdf(f).sum() + w.logsf(s).sum() - flat.logpdf(f).sum() - flat.logsf(s).sum())
            details["failure_rate"] = ("cannot be told apart from constant (random failures); there is no evidence that preventive replacement helps" if ratio < 3.841
                                       else "falling: early failures (burn-in, assembly faults)" if b < 1 else "rising: wear-out; preventive replacement can pay off")
            details["weibull_shape"] = b
        warn = ["Fewer than 10 failures: read the intervals, not only the estimates."] if len(f) < 10 else []
        return self.result(sol, sol["B10_life"], f"{best} maximum likelihood", warn, objective_meaning="B10 life: time by which 10 % have failed", **details)


@register
class SystemReliability(Analytic):
    name = "system_reliability"
    family = FAMILY
    summary = "Reliability or availability of a system from its parts: series, parallel, k-of-n, shared components; finds the weakest part (also for IT uptime)"
    method = "exact structure function"
    fields = {"components": "{name: probability} or {name: {mtbf, mttr}} (availability) or {name: {mtbf, mission_time}}",
              "system": 'nested: "name", {"series": [...]}, {"parallel": [...]}, {"k_of_n": [k, [...]]}; the same name may appear several times', "period_hours": "for downtime (default 8760)"}
    example = {"type": "system_reliability", "components": {"lb": 0.9999, "web": 0.99, "db": {"mtbf": 2000, "mttr": 4}},
               "system": {"series": ["lb", {"parallel": ["web", "web2", "web3"]}, "db"]}, "comment": "web2 and web3 copy web"}

    def solve(self, data, budget, seed):
        comp = {}
        for k, v in need(data, "components").items():
            if isinstance(v, dict):
                m = float(need({"type": self.name, **v}, "mtbf"))
                v = m / (m + float(v["mttr"])) if v.get("mttr") is not None else math.exp(-float(need({"type": self.name, **v}, "mission_time")) / m)
            if not 0 <= float(v) <= 1:
                raise SpecError(f"Probability of {k} must lie in [0, 1].")
            comp[k] = float(v)
        count: dict = {}

        def scan(node):
            if isinstance(node, str):
                if node not in comp:  # web2, web3 ... are independent copies of web
                    base = node.rstrip("0123456789")
                    if base not in comp:
                        raise SpecError(f"Unknown component {node!r}.")
                    comp[node] = comp[base]
                count[node] = count.get(node, 0) + 1
            elif isinstance(node, dict) and len(node) == 1 and next(iter(node)) in ("series", "parallel", "k_of_n"):
                kind, items = next(iter(node.items()))
                for x in items[1] if kind == "k_of_n" else items:
                    scan(x)
            else:
                raise SpecError(f"Cannot read the system part {node!r}.")

        tree = need(data, "system")
        scan(tree)
        shared = [k for k, n in count.items() if n > 1]
        if len(shared) > 16:
            raise SpecError("More than 16 components appear repeatedly; simplify the structure.")

        def value(node, p):
            if isinstance(node, str):
                return p[node]
            kind, items = next(iter(node.items()))
            q = [value(x, p) for x in (items[1] if kind == "k_of_n" else items)]
            if kind == "series":
                return math.prod(q)
            if kind == "parallel":
                return 1 - math.prod(1 - v for v in q)
            dist = np.array([1.0])
            for v in q:
                dist = np.convolve(dist, [1 - v, v])
            return float(dist[int(items[0]):].sum())

        def system(p):
            total = 0.0
            for state in itertools.product((0, 1), repeat=len(shared)):  # condition on the shared parts, which are not independent
                weight = math.prod(p[k] if s else 1 - p[k] for k, s in zip(shared, state))
                if weight:
                    total += weight * value(tree, {**p, **dict(zip(shared, map(float, state)))})
            return total

        R = system(comp)
        importance = {k: system({**comp, k: 1.0}) - system({**comp, k: 0.0}) for k in count}
        gain = {k: system({**comp, k: 1.0}) - R for k in count}
        hours = float(data.get("period_hours", 8760))
        order = sorted(gain, key=gain.get, reverse=True)
        return self.answer({"reliability": R, "weakest_part": order[0]}, R, downtime_hours=(1 - R) * hours, nines=-math.log10(1 - R) if R < 1 else None, birnbaum_importance=importance,
                           gain_if_perfect={k: gain[k] for k in order}, assumption="components fail independently; shared power, network or software faults make the real value lower")


@register
class Redundancy(LinearBacked):
    name = "redundancy"
    family = FAMILY
    summary = "How many parallel copies of each part: cheapest way to an availability target, or best availability within a budget"
    fields = {"stages": "{name: {reliability or [{reliability, cost, weight}, ...] as options, cost, weight, max, needed (k of n, default 1)}}; stages are in series", "target": "required system reliability",
              "budget": "alternative: largest total cost", "max_weight": "limit on total weight"}
    example = {"type": "redundancy", "stages": {"sensor": {"reliability": 0.9, "cost": 30}, "controller": {"reliability": 0.98, "cost": 200}, "pump": {"reliability": 0.93, "cost": 400}}, "target": 0.99}

    def load(self, spec):
        from scipy.stats import binom

        if (spec.get("target") is None) == (spec.get("budget") is None):
            raise SpecError("Give either target or budget.")
        stages = {}
        for k, v in need(spec, "stages").items():
            r = float(need({"type": self.name, **v}, "reliability"))
            if not 0 < r < 1:
                raise SpecError(f"Reliability of {k} must lie strictly between 0 and 1.")
            low, high = int(v.get("needed", 1)), int(v.get("max", 12))
            stages[k] = {n: (float(binom.sf(low - 1, n, r)), n * float(v.get("cost", 0)), n * float(v.get("weight", 0))) for n in range(low, high + 1)}
        return {"st": stages, "target": spec.get("target"), "budget": spec.get("budget"), "w": spec.get("max_weight")}

    def sense_of(self, d):
        return "min" if d["target"] is not None else "max"

    def profile(self, d):
        return {"stages": len(d["st"]), "class": "NP-hard, but small: logarithms make it linear"}

    def to_model(self, d):
        b = Builder(self.sense_of(d))
        rel, cost, wt = [], [], []
        for k, opts in d["st"].items():
            own = []
            for n, (r, c, w) in opts.items():
                j = b.var(f"{k}|{n}", 0, 1, True, c if d["target"] is not None else math.log(r))
                own.append((j, 1)), rel.append((j, math.log(r))), cost.append((j, c)), wt.append((j, w))
            b.row(own, 1, 1, f"copies of {k}")
        if d["target"] is not None:
            b.row(rel, lo=math.log(float(d["target"])), label="reliability target")
        else:
            b.row(cost, hi=float(d["budget"]), label="budget")
        if d["w"] is not None:
            b.row(wt, hi=float(d["w"]), label="weight")
        return b.build()

    def decode(self, d, model, x):
        return {n.rsplit("|", 1)[0]: int(n.rsplit("|", 1)[1]) for n, v in zip(model.names, x) if v > 0.5}

    def evaluate(self, d, sol):
        pick = [d["st"][k][n] for k, n in sol.items()]
        R, c, w = math.prod(p[0] for p in pick), sum(p[1] for p in pick), sum(p[2] for p in pick)
        bad = [t for t, no in (("target missed", d["target"] is not None and R < d["target"] * (1 - 1e-9)), ("budget exceeded", d["budget"] is not None and c > d["budget"] + 1e-6),
                               ("too heavy", d["w"] is not None and w > d["w"] + 1e-6)) if no]
        return (c if d["target"] is not None else math.log(R)), bad

    def finish(self, d, result):
        if result.solution:
            pick = [d["st"][k][n] for k, n in result.solution.items()]
            result.details.update(system_reliability=math.prod(p[0] for p in pick), cost=sum(p[1] for p in pick), stage_reliability={k: d["st"][k][n][0] for k, n in result.solution.items()},
                                  objective_meaning="total cost" if d["target"] is not None else "logarithm of the reliability; see system_reliability")


@register
class Maintenance(Analytic):
    name = "maintenance"
    family = FAMILY
    summary = "Best preventive replacement age or inspection interval from the life distribution and the costs of planned and unplanned stops"
    method = "renewal-reward optimization"
    fields = {"life": "{dist: weibull, shape, scale} (see life_data)", "planned_cost": "cost of a planned replacement", "failure_cost": "cost of a failure including downtime",
              "inspection_cost": "alternative policy: hidden failures found only by inspection", "downtime_cost": "with inspection: cost per time unit while the failure is hidden"}
    example = {"type": "maintenance", "life": {"dist": "weibull", "shape": 2.5, "scale": 1000}, "planned_cost": 100, "failure_cost": 800}

    def solve(self, data, budget, seed):
        from scipy import optimize

        from .analytic import distribution

        life = distribution(need(data, "life"))
        top = float(life.ppf(0.9999))
        t = np.linspace(0, top, 20_001)
        area = np.r_[0, np.cumsum((life.sf(t[1:]) + life.sf(t[:-1])) / 2 * np.diff(t))]
        mttf = float(life.mean())
        up = lambda x: float(np.interp(x, t, area))  # noqa: E731
        if data.get("inspection_cost") is not None:
            ci, cd, cf = float(data["inspection_cost"]), float(need(data, "downtime_cost")), float(data.get("failure_cost", 0))

            def rate(x):  # inspections every x until the failure is found
                n = np.arange(0, int(math.ceil(float(life.ppf(1 - 1e-9)) / x)) + 1)
                checks = float(life.sf(n * x).sum())
                return (ci * checks + cd * (x * checks - mttf) + cf) / (x * checks)

            grid = np.geomspace(top / 2000, top, 300)
            k = int(np.argmin([rate(x) for x in grid]))
            r = optimize.minimize_scalar(rate, bounds=(grid[max(0, k - 1)], grid[min(len(grid) - 1, k + 1)]), method="bounded")
            return self.answer({"inspect_every": float(r.x)}, float(r.fun), "optimal", "inspection interval", objective_meaning="cost per time unit", mttf=mttf)
        cp, cf = float(need(data, "planned_cost")), float(need(data, "failure_cost"))
        if cf <= cp:
            return self.answer({"policy": "run to failure"}, cf / mttf, "optimal", note="A failure costs no more than a planned replacement.", objective_meaning="cost per time unit")
        rate = lambda x: (cp * life.sf(x) + cf * life.cdf(x)) / up(x)  # noqa: E731
        values = (cp * life.sf(t[1:]) + cf * life.cdf(t[1:])) / area[1:]
        k = int(np.argmin(values)) + 1
        never = cf / mttf
        if values[k - 1] >= never * (1 - 1e-4):
            return self.answer({"policy": "run to failure"}, never, "optimal", objective_meaning="cost per time unit", note="Preventive replacement does not pay: the failure rate does not rise enough.")
        r = optimize.minimize_scalar(rate, bounds=(t[max(1, k - 1)], t[min(len(t) - 1, k + 1)]), method="bounded")
        x = float(r.x)
        return self.answer({"policy": "replace at failure or at this age", "age": x}, float(r.fun), "optimal", "age replacement", objective_meaning="cost per time unit", run_to_failure_cost=never,
                           saving=1 - float(r.fun) / never, planned_share=float(life.sf(x)), mttf=mttf,
                           flat_range=[float(v) for v in (t[1:][values <= 1.05 * r.fun][[0, -1]])], flat_range_meaning="ages that cost at most 5 % more than the best")
