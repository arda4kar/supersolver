"""Tier 1: exact mathematics and probability."""
from __future__ import annotations

from . import expr
from .core import TIERS, Problem, Result, SpecError, need, register

DISTRIBUTIONS = {
    "normal": ("mean", "sd"), "lognormal": ("mu", "sigma"), "exponential": ("rate",), "uniform": ("low", "high"),
    "binomial": ("n", "p"), "poisson": ("mean",), "geometric": ("p",), "hypergeometric": ("population", "successes", "draws"),
    "negative_binomial": ("r", "p"), "gamma": ("shape", "scale"), "beta": ("a", "b"), "weibull": ("shape", "scale"),
    "t": ("df",), "chi2": ("df",), "f": ("df1", "df2"), "triangular": ("low", "mode", "high"),
}


def distribution(params: dict):
    """Build a frozen SciPy distribution from {"dist": "normal", "mean": 10, "sd": 2}."""
    from scipy import stats

    name = params.get("dist")
    if name not in DISTRIBUTIONS:
        raise SpecError(f'Unknown distribution {name!r}. Available: {", ".join(DISTRIBUTIONS)}.')
    try:
        a = [float(params[key]) for key in DISTRIBUTIONS[name]]
    except KeyError as err:
        raise SpecError(f'Distribution "{name}" needs {", ".join(DISTRIBUTIONS[name])}.') from err
    import math

    frozen = {
        "normal": lambda: stats.norm(a[0], a[1]), "lognormal": lambda: stats.lognorm(a[1], scale=math.exp(a[0])),
        "exponential": lambda: stats.expon(scale=1 / a[0]), "uniform": lambda: stats.uniform(a[0], a[1] - a[0]),
        "binomial": lambda: stats.binom(a[0], a[1]), "poisson": lambda: stats.poisson(a[0]),
        "geometric": lambda: stats.geom(a[0]), "hypergeometric": lambda: stats.hypergeom(a[0], a[1], a[2]),
        "negative_binomial": lambda: stats.nbinom(a[0], a[1]), "gamma": lambda: stats.gamma(a[0], scale=a[1]),
        "beta": lambda: stats.beta(a[0], a[1]), "weibull": lambda: stats.weibull_min(a[0], scale=a[1]),
        "t": lambda: stats.t(a[0]), "chi2": lambda: stats.chi2(a[0]), "f": lambda: stats.f(a[0], a[1]),
        "triangular": lambda: stats.triang((a[1] - a[0]) / (a[2] - a[0]), a[0], a[2] - a[0]),
    }[name]()
    if not math.isfinite(float(frozen.mean())) and name not in ("t", "f"):
        raise SpecError(f"Invalid parameters for the {name} distribution: {params}.")
    return frozen


class Analytic(Problem):
    """Helper for problems that are answered by a formula."""

    family = "analytic"
    method = "closed form"

    def load(self, spec):
        return spec

    def plan(self, data, budget):
        return {"tier": TIERS[1], "steps": [{"method": self.method, "why": "A formula answers this exactly."}]}

    def answer(self, solution, objective=None, status="exact", method=None, tier=1, **details) -> Result:
        warnings = details.pop("warnings", [])
        return Result(self.name, status, solution, objective, method=method or self.method, tier=TIERS[tier],
                      details=details, warnings=warnings)


@register
class Math(Analytic):
    name = "math"
    summary = "Exact arithmetic, combinatorics, equations, derivatives, integrals, limits, 1-variable optimization"
    method = "SymPy exact algebra"
    fields = {
        "task": "evaluate | solve | diff | integrate | limit | optimize",
        "expression": "text such as 'comb(49,6)' or 'x^3 - 3x'",
        "equations": "list of equations (task solve), e.g. ['x + y = 10', 'x - y = 2']",
        "variable": "variable name (default x)",
        "low": "lower limit (integrate, optimize)", "high": "upper limit (integrate, optimize)",
        "at": "point (diff, limit); 'oo' means infinity", "sense": "min | max (optimize)",
    }
    example = {"type": "math", "task": "solve", "equations": ["x + y = 10", "x - y = 2"]}

    def solve(self, data, budget, seed):
        import sympy as sp

        task = data.get("task", "evaluate")
        symbols: dict = {}
        if task == "solve":
            texts = data.get("equations") or [need(data, "expression")]
            eqs = [expr.symbolic(t, symbols)[0] for t in texts]
            unknowns = sorted(symbols.values(), key=str)
            found = sp.solve(eqs, unknowns, dict=True)
            solutions = [{str(k): str(v) for k, v in s.items()} for s in found]
            checks = [all(sp.simplify(eq.subs(s)) == 0 for eq in eqs) for s in found]
            numeric = [{str(k): float(v) for k, v in s.items() if v.is_number and v.is_real} for s in found]
            res = self.answer({"solutions": solutions, "numeric": numeric}, count=len(found))
            res.verification = {"passed": all(checks), "how": "each root substituted back into the equations"}
            if not found:
                res.warnings.append("No real solution was found.")
            return res

        f, symbols = expr.symbolic(need(data, "expression"), symbols)
        x = symbols.get(data.get("variable", "x")) or sp.Symbol(data.get("variable", "x"), real=True)

        def point(value):
            return {"oo": sp.oo, "-oo": -sp.oo}.get(str(value)) or expr.symbolic(str(value))[0]

        if task == "evaluate":
            value = sp.simplify(f)
        elif task == "diff":
            value = sp.simplify(sp.diff(f, x))
            if data.get("at") is not None:
                value = value.subs(x, point(data["at"]))
        elif task == "integrate":
            has_limits = data.get("low") is not None and data.get("high") is not None
            value = sp.integrate(f, (x, point(data["low"]), point(data["high"])) if has_limits else x)
            if value.has(sp.Integral):
                numeric = float(value.evalf()) if has_limits else None
                return self.answer({"exact": None, "numeric": numeric}, numeric, "estimate", "numerical quadrature",
                                   note="No closed form exists or was found.")
        elif task == "limit":
            value = sp.limit(f, x, point(need(data, "at")))
        elif task == "optimize":
            return self._optimize(data, f, x, point)
        else:
            raise SpecError(f"Unknown math task {task!r}.")
        numeric = float(value) if value.is_number and value.is_real and value.is_finite else None
        return self.answer({"exact": str(value), "numeric": numeric}, numeric)

    def _optimize(self, data, f, x, point):
        import sympy as sp

        sense = data.get("sense", "min")
        low = point(data["low"]) if data.get("low") is not None else -sp.oo
        high = point(data["high"]) if data.get("high") is not None else sp.oo
        try:
            critical = [c for c in sp.solve(sp.diff(f, x), x) if c.is_real and low <= c <= high]
        except NotImplementedError as err:
            raise SpecError('No closed form for the stationary points; use the type "blackbox".') from err
        values = [(c, f.subs(x, c)) for c in critical]
        for end in (low, high):
            values.append((end, sp.limit(f, x, end) if end.is_infinite else f.subs(x, end)))
        values = [(c, v) for c, v in values if v.is_extended_real]
        pick = (min if sense == "min" else max)(values, key=lambda t: float(t[1]))
        if pick[1].is_infinite:
            return Result(self.name, "unbounded", sense=sense, method=self.method, tier=TIERS[1])
        if pick[0].is_infinite:
            return self.answer(None, float(pick[1]), warnings=["The best value is only approached at infinity, not attained."])
        res = self.answer({str(x): str(pick[0]), "numeric": float(pick[0])}, float(pick[1]))
        res.sense = sense
        return res


@register
class Probability(Analytic):
    name = "probability"
    summary = "Probabilities, quantiles and moments of 16 distributions"
    method = "exact distribution function"
    fields = {
        "dist": " | ".join(DISTRIBUTIONS), "at_most": "P(X <= a)", "at_least": "P(X >= a)", "equal": "P(X = a) (discrete)",
        "between": "[a, b] for P(a <= X <= b)", "quantile": "q in (0,1): smallest x with P(X <= x) >= q",
        **{key: f"parameter of {name}" for name, keys in DISTRIBUTIONS.items() for key in keys},
    }
    example = {"type": "probability", "dist": "binomial", "n": 10, "p": 0.5, "at_least": 8}

    def solve(self, data, budget, seed):
        d = distribution(data)
        discrete = hasattr(d.dist, "pmf")
        out = {}

        def below(a):  # P(X < a)
            return d.cdf(a) - (d.pmf(a) if discrete else 0.0)

        if data.get("at_most") is not None:
            out["P(X<=a)"] = d.cdf(data["at_most"])
        if data.get("at_least") is not None:
            out["P(X>=a)"] = d.sf(data["at_least"]) + (d.pmf(data["at_least"]) if discrete else 0.0)
        if data.get("equal") is not None:
            out["P(X=a)"] = d.pmf(data["equal"]) if discrete else 0.0
        if data.get("between") is not None:
            a, b = data["between"]
            out["P(a<=X<=b)"] = d.cdf(b) - below(a)
        if data.get("quantile") is not None:
            out["quantile"] = d.ppf(data["quantile"])
        value = next(iter(out.values())) if len(out) == 1 else None
        return self.answer({**out, "mean": d.mean(), "sd": d.std()}, value)


@register
class Bayes(Analytic):
    name = "bayes"
    summary = "Posterior probabilities from priors and likelihoods (medical tests, fault diagnosis)"
    method = "Bayes' rule"
    fields = {"priors": "{hypothesis: prior}", "likelihoods": "{hypothesis: P(evidence | hypothesis)} or a list per hypothesis "
              "for independent pieces of evidence"}
    example = {"type": "bayes", "priors": {"sick": 0.01, "healthy": 0.99}, "likelihoods": {"sick": 0.99, "healthy": 0.05}}

    def solve(self, data, budget, seed):
        import math

        priors, like = need(data, "priors"), need(data, "likelihoods")
        if set(priors) != set(like):
            raise SpecError("priors and likelihoods must list the same hypotheses.")
        if abs(sum(priors.values()) - 1) > 1e-6:
            raise SpecError(f"Priors must sum to 1, got {sum(priors.values()):g}.")
        joint = {h: p * math.prod(like[h] if isinstance(like[h], list) else [like[h]]) for h, p in priors.items()}
        total = sum(joint.values())
        if total <= 0:
            raise SpecError("The evidence has probability zero under every hypothesis.")
        return self.answer({h: v / total for h, v in joint.items()}, evidence_probability=total)
