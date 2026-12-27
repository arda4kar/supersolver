"""Time-series forecasting: many methods compete in a rolling-origin backtest."""
from __future__ import annotations

import math
import time
import warnings as pywarnings

import numpy as np

from .core import TIERS, Problem, Result, SpecError, need, register

SEASON = {"h": 24, "D": 7, "B": 5, "W": 52, "M": 12, "Q": 4, "Y": 1}


# Model structure (ETS form, ARIMA order) is searched once per series, on the oldest backtest fold, and
# only re-estimated afterwards. That is several times faster and uses no future data.
_CHOSEN: dict = {}


# --- methods: f(y, horizon, season, X_past, X_future) -> forecast ---------------------------

def naive(y, h, m, *_):
    return np.repeat(y[-1], h)


def seasonal_naive(y, h, m, *_):
    return np.tile(y[-m:], h // m + 1)[:h]


def drift(y, h, m, *_):
    return y[-1] + np.arange(1, h + 1) * (y[-1] - y[0]) / (len(y) - 1)


def moving_average(y, h, m, *_):
    return np.repeat(y[-max(3, min(m, len(y) // 2)):].mean(), h)


def _seasonal_index(y, m):
    """Classical decomposition; returns (deseasonalized, index function, multiplicative?)."""
    n = len(y)
    kernel = np.ones(m) / m if m % 2 else np.r_[0.5, np.ones(m - 1), 0.5] / m
    trend = np.convolve(y, kernel, "valid")
    lead = len(kernel) // 2
    mult = bool(y.min() > 0)
    part = y[lead:lead + len(trend)]
    ratio = part / trend if mult else part - trend
    phase = np.arange(lead, lead + len(trend)) % m
    idx = np.array([np.mean(ratio[phase == p]) for p in range(m)])
    idx = idx / idx.mean() if mult else idx - idx.mean()
    full = idx[np.arange(n) % m]
    return (y / full if mult else y - full), idx, mult


def theta(y, h, m, *_):
    """Theta method (winner of the M3 competition), with seasonal adjustment."""
    from scipy.optimize import minimize_scalar

    n, idx, mult = len(y), None, False
    if m > 1 and n >= 2 * m + 1:
        y, idx, mult = _seasonal_index(y, m)
    slope = np.polyfit(np.arange(n), y, 1)[0]

    def ses(a):
        level, err = y[0], 0.0
        for v in y[1:]:
            err += (v - level) ** 2
            level += a * (v - level)
        return err, level

    a = minimize_scalar(lambda a: ses(a)[0], bounds=(0.01, 0.99), method="bounded").x
    f = ses(a)[1] + slope / 2 * (np.arange(h) + (1 - (1 - a) ** n) / a)
    if idx is not None:
        s = idx[(n + np.arange(h)) % m]
        f = f * s if mult else f + s
    return f


def ets(y, h, m, *_):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = y[-max(300, 4 * m):]
    best, options = None, []
    seasonal = [None] + (["add"] + (["mul"] if y.min() > 0 else []) if 1 < m <= 53 and len(y) >= 2 * m + 2 else [])
    for s in seasonal:
        options += [(None, False, s), ("add", True, s)] + ([("add", False, s)] if s is None else [])
    if _CHOSEN.get("ets") in options:
        options = [_CHOSEN["ets"]]
    for trend, damped, s in options:
        try:
            fit = ExponentialSmoothing(y, trend=trend, damped_trend=damped, seasonal=s, seasonal_periods=m if s else None,
                                       initialization_method="estimated").fit()
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fit.aicc) and (best is None or fit.aicc < best.aicc):
            best = fit
            _CHOSEN["ets"] = (trend, damped, s)
    if best is None:
        raise ValueError("no ETS model converged")
    return best.forecast(h)


def arima(y, h, m, X=None, Xf=None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import kpss

    y = y[-400:]
    X = None if X is None else X[-400:]
    seasonal = 1 < m <= 24 and len(y) >= 3 * m
    D, z = 0, y
    if seasonal:
        _, idx, _ = _seasonal_index(y, m)
        spread = np.ptp(idx) if y.min() <= 0 else np.ptp(idx) * y.mean()
        if spread > 0.5 * np.std(np.diff(y)):
            D, z = 1, y[m:] - y[:-m]
    d = 0
    while d < 2 and len(z) > 10 and np.std(z) > 0 and kpss(z, nlags="auto")[1] < 0.05:
        z, d = np.diff(z), d + 1
    best, orders = None, [(0, 1), (1, 0), (1, 1), (2, 1), (2, 0), (0, 2)]
    for p, q in [_CHOSEN["arima"]] if "arima" in _CHOSEN else orders:
        try:
            fit = SARIMAX(y, exog=X, order=(p, d, q), seasonal_order=(0, D, 1, m) if D else (0, 0, 0, 0),
                          trend="c" if d + D == 0 else None, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(fit.aicc) and (best is None or fit.aicc < best.aicc):
            best = fit
            _CHOSEN["arima"] = (p, q)
    if best is None:
        raise ValueError("no ARIMA model converged")
    return best.forecast(h, exog=Xf)


def _calendar(n0, n1, m, n_train):
    t = np.arange(n0, n1)
    cols = [t / n_train]
    for k in range(1, min(4, m // 2) + 1 if m > 1 else 0):
        cols += [np.sin(2 * np.pi * k * t / m), np.cos(2 * np.pi * k * t / m)]
    return np.stack(cols, 1)


def regression(y, h, m, X=None, Xf=None):
    """Trend + Fourier seasonality + external drivers, ridge regularized."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(y)
    A, B = _calendar(0, n, m, n), _calendar(n, n + h, m, n)
    if X is not None:
        A, B = np.hstack([A, X]), np.hstack([B, Xf])
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 13))).fit(A, y).predict(B)


def boosting(y, h, m, X=None, Xf=None):
    """Gradient boosting on lags of the differenced series, applied recursively."""
    base = m if m > 1 and len(y) > 4 * m else 1
    z = y[base:] - y[:-base]
    lags = sorted({1, 2, 3, *([m, m + 1] if m > 1 else []), *([2 * m] if len(z) > 6 * m else [])} & set(range(1, len(z) // 3 + 1)))
    top = max(lags)

    def row(z, i, t):
        w = z[max(0, i - max(4, min(m, 12))):i]
        r = [z[i - k] for k in lags] + [w.mean(), w.std(), t % m]
        return r + (list(X[t]) if X is not None and t < len(X) else list(Xf[t - len(y)]) if X is not None else [])

    A = np.array([row(z, i, i + base) for i in range(top, len(z))])
    try:
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=max(5, len(A) // 40), verbose=-1, n_jobs=4)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=max(5, len(A) // 40))
    model.fit(A, z[top:])
    full, level = z.tolist(), y.tolist()
    for t in range(len(y), len(y) + h):
        nxt = float(model.predict(np.array([row(np.array(full), len(full), t)]))[0])
        full.append(nxt)
        level.append(level[-base] + nxt)
    return np.array(level[-h:])


def _croston(y, h, alpha=0.1, sba=False, tsb=False):
    nz = np.flatnonzero(y)
    if tsb:
        size, prob = y[nz].mean(), len(nz) / len(y)
        for v in y:
            prob += alpha * ((v > 0) - prob)
            if v > 0:
                size += alpha * (v - size)
        return np.repeat(size * prob, h)
    gaps = np.diff(np.r_[-1, nz])
    size, gap = y[nz][0], gaps.mean()
    for v, g in zip(y[nz], gaps):
        size, gap = size + alpha * (v - size), gap + alpha * (g - gap)
    return np.repeat(size / gap * (1 - alpha / 2 if sba else 1), h)


def croston_sba(y, h, m, *_):
    return _croston(y, h, sba=True)


def tsb(y, h, m, *_):
    return _croston(y, h, tsb=True)


_TIMESFM: dict = {}


def timesfm(y, h, m, X=None, Xf=None):
    """Google's pretrained foundation model. Loads local weights only, unless a download was allowed."""
    version = _TIMESFM.get("version", "3.0")
    offline = not _TIMESFM.get("download")
    if version not in _TIMESFM:
        if version == "3.0":
            from timesfm3 import TimesFM3Forecaster

            _TIMESFM[version] = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", local_files_only=offline)
        else:
            from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

            model = TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch", local_files_only=offline)
            model.compile(ForecastConfig(max_context=1024, max_horizon=256, normalize_inputs=True))
            _TIMESFM[version] = model
    model = _TIMESFM[version]
    if version == "3.0":
        extra = {} if X is None else {"past_future_covariates": np.vstack([X, Xf]).T.astype(np.float32)}
        return np.asarray(model.predict(y.astype(np.float32), horizon=h, **extra).forecast, float).ravel()[:h]
    return np.asarray(model.forecast(horizon=h, inputs=[y.astype(np.float32)])[0][0], float)[:h]


METHODS = {"naive": naive, "seasonal_naive": seasonal_naive, "drift": drift, "moving_average": moving_average, "theta": theta, "ets": ets,
           "arima": arima, "regression": regression, "boosting": boosting, "croston_sba": croston_sba, "tsb": tsb, "timesfm": timesfm}
SIMPLE = {"naive", "seasonal_naive", "drift", "moving_average"}
MINIMUM = {"theta": 8, "ets": 10, "arima": 20, "regression": 12, "boosting": 50, "timesfm": 24}


def demand_pattern(y):
    """Syntetos-Boylan classification of demand."""
    nz = y[y != 0]
    if len(nz) < 2 or (y < 0).any():
        return "not applicable", None, None
    adi, cv2 = len(y) / len(nz), (nz.std(ddof=1) / nz.mean()) ** 2
    name = ("smooth" if cv2 < 0.49 else "erratic") if adi < 1.32 else ("intermittent" if cv2 < 0.49 else "lumpy")
    return name, adi, cv2


def candidates(y, m, h, pattern, X, wanted, use_timesfm):
    if wanted:
        unknown = set(wanted) - set(METHODS)
        if unknown:
            raise SpecError(f"Unknown method(s) {sorted(unknown)}. Available: {', '.join(METHODS)}.")
        return list(wanted)
    names = ["naive", "moving_average", "drift", "theta", "ets", "arima", "regression", "boosting"]
    if m > 1:
        names.insert(1, "seasonal_naive")
    if pattern in ("intermittent", "lumpy"):
        names += ["croston_sba", "tsb"]
    if use_timesfm:
        names.append("timesfm")
    return names


@register
class Forecast(Problem):
    name = "forecast"
    family = "forecasting"
    summary = "Predict the next periods of a series (demand, sales, load); methods are chosen by backtest, not by taste"
    fields = {
        "series": "list of numbers (oldest first), or use csv", "csv": "path to a CSV or Excel file", "date": "date column", "value": "value column",
        "group": "column that splits the file into several series", "horizon": "periods to predict", "season": "season length (default: from the dates)",
        "frequency": "h | D | B | W | M | Q | Y (default: inferred)", "missing": "zero | interpolate (default) for absent dates",
        "drivers": "columns with external drivers; needs 'future'", "future": "CSV with the drivers for the forecast periods",
        "methods": "restrict to these methods", "level": "prediction interval level (default 0.8)",
        "timesfm": "false (default) | '2.5' (Apache-2.0 weights) | '3.0' (non-commercial weights)", "allow_download": "true lets TimesFM download its weights",
        "metric": "mae | rmse (default: mae, but rmse for intermittent demand, where mae rewards forecasting zero)", "max_series": "limit on the number of groups (default 200)",
    }
    example = {"type": "forecast", "horizon": 6, "season": 12,
               "series": [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
                          145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194]}

    def load(self, spec):
        h = int(need(spec, "horizon"))
        if h < 1:
            raise SpecError("horizon must be >= 1.")
        tfm = spec.get("timesfm") or None
        if tfm is True:
            tfm = "3.0"
        if tfm not in (None, "2.5", "3.0"):
            raise SpecError("timesfm must be false, '2.5' or '3.0'.")
        d = {"h": h, "tfm": tfm, "download": bool(spec.get("allow_download")), "wanted": spec.get("methods"), "level": float(spec.get("level", 0.8)),
             "metric": spec.get("metric"), "notes": [], "dates": None, "series": {}, "X": {}, "Xf": {}}
        if not 0 < d["level"] < 1 or d["metric"] not in (None, "mae", "rmse"):
            raise SpecError("level must be in (0, 1) and metric must be mae or rmse.")
        if tfm and d["wanted"] and "timesfm" not in d["wanted"]:
            d["wanted"] = [*d["wanted"], "timesfm"]
        if d["wanted"] and "timesfm" in d["wanted"] and not tfm:
            raise SpecError("Set timesfm to '2.5' or '3.0' to use it; the two have different weight licences.")
        if spec.get("csv"):
            freq = self._read(spec, d)
        else:
            y = np.array([np.nan if v is None else v for v in need(spec, "series")], float)
            if np.isnan(y).any():
                d["notes"].append(f"{int(np.isnan(y).sum())} missing values were interpolated.")
                ok = ~np.isnan(y)
                y = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
            d["series"][""], freq = y, spec.get("frequency")
        d["m"] = int(spec.get("season") or SEASON.get(freq, 1))
        short = [k for k, y in d["series"].items() if len(y) < 4]
        if short:
            raise SpecError(f"Series {short[0] or ''} has fewer than 4 observations; that is a judgement call, not a statistical forecast.")
        if not spec.get("season") and not freq:
            d["notes"].append("No season given and no dates to infer it from: seasonality is ignored. Set \"season\" (12 monthly, 7 daily, ...).")
        return d

    def _read(self, spec, d):
        import pandas as pd

        path = str(spec["csv"])
        df = pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
        date, value, group = need(spec, "date"), need(spec, "value"), spec.get("group")
        drivers = spec.get("drivers") or []
        for c in [date, value, *drivers, *([group] if group else [])]:
            if c not in df:
                raise SpecError(f"Column {c!r} not found. Columns: {', '.join(map(str, df.columns))}.")
        df[date] = pd.to_datetime(df[date])
        if drivers:
            fut = pd.read_csv(need(spec, "future"))
            missing = [c for c in [date, *drivers] if c not in fut]
            if missing:
                raise SpecError(f"The future file lacks column(s) {missing}.")
            fut[date] = pd.to_datetime(fut[date])
        freq = spec.get("frequency")
        parts = list(df.groupby(group, sort=True)) if group else [("", df)]
        limit = int(spec.get("max_series", 200))
        if len(parts) > limit:
            d["notes"].append(f"Only the {limit} largest of {len(parts)} series were forecast.")
            parts = sorted(parts, key=lambda p: -p[1][value].abs().sum())[:limit]
        for key, g in parts:
            g = g.sort_values(date)
            if not freq:
                gaps = g[date].drop_duplicates().diff().dropna().dt.total_seconds() / 86400
                step = float(gaps.median()) if len(gaps) else 1.0
                freq = "h" if step < 0.5 else "D" if step < 5 else "W" if step < 20 else "M" if step < 60 else "Q" if step < 200 else "Y"
                if freq == "D" and not (g[date].dt.dayofweek >= 5).any() and len(g) > 10:
                    freq = "B"
            if freq not in SEASON:
                raise SpecError(f"frequency must be one of {', '.join(SEASON)}.")
            # Periods handle month ends and week anchors; duplicated dates are summed.
            period = g[date].dt.to_period(freq) if freq != "W" else g[date].dt.to_period("W")
            y = g.groupby(period)[value].sum(min_count=1)
            if len(y) < len(g):
                d["notes"].append(f"{key}: {len(g) - len(y)} rows share a period and were summed.".lstrip(": "))
            y = y.reindex(pd.period_range(y.index[0], y.index[-1], freq=y.index.freq))
            holes = int(y.isna().sum())
            if holes:
                mode = spec.get("missing", "interpolate")
                y = y.fillna(0) if mode == "zero" else y.interpolate().bfill()
                d["notes"].append(f"{key}: {holes} missing periods filled ({mode}).".lstrip(": ") + ("" if mode == "zero" else
                                  " If a missing row means no demand, set missing: zero."))
            key = str(key)
            d["series"][key] = y.to_numpy(float)
            ahead = pd.period_range(y.index[-1] + 1, periods=d["h"], freq=y.index.freq)
            d["dates"] = {**(d["dates"] or {}), key: [str(p.start_time.date()) if freq != "h" else str(p) for p in ahead]}
            if drivers:
                past = g.groupby(period)[drivers].mean().reindex(y.index).interpolate().bfill()
                fg = fut[fut[group].astype(str) == key] if group and group in fut else fut
                nxt = fg.groupby(fg[date].dt.to_period(y.index.freq))[drivers].mean().reindex(ahead)
                if nxt.isna().any().any():
                    raise SpecError(f"The future file does not cover all {d['h']} forecast periods for {key or 'the series'}.")
                d["X"][key], d["Xf"][key] = past.to_numpy(float), nxt.to_numpy(float)
        return freq

    def profile(self, d):
        n = [len(y) for y in d["series"].values()]
        return {"series": len(n), "shortest": min(n), "longest": max(n), "season": d["m"], "horizon": d["h"], "drivers": bool(d["X"])}

    def plan(self, d, budget):
        key = max(d["series"], key=lambda k: len(d["series"][k]))
        y = d["series"][key]
        pattern = demand_pattern(y)[0]
        names = [n for n in candidates(y, d["m"], d["h"], pattern, None, d["wanted"], d["tfm"]) if len(y) >= MINIMUM.get(n, 4)]
        return {"tier": TIERS[5], "steps": [{"method": "rolling-origin backtest", "why": f"Demand pattern: {pattern}. Candidates: {', '.join(names)}."},
                                            {"method": "refit the winner", "why": "A complex method must beat the naive forecast to be chosen."}]}

    def solve(self, d, budget, seed):
        np.random.seed(seed)
        _TIMESFM.update(version=d["tfm"] or "3.0", download=d["download"])
        start, out, warns = time.perf_counter(), {}, list(dict.fromkeys(d["notes"]))
        if d["tfm"] == "3.0":
            warns.append("TimesFM 3.0 weights are licensed for non-commercial use only. For commercial work use timesfm: '2.5' or none.")
        keys = list(d["series"])
        for i, key in enumerate(keys):
            left = budget - (time.perf_counter() - start)
            out[key] = self._one(d, key, max(0.5, left / (len(keys) - i)))
            warns += [f"{key}: {w}".lstrip(": ") for w in out[key].pop("warnings")]
        if len(warns) > 25:
            warns = warns[:25] + [f"... and {len(warns) - 25} more"]
        if len(keys) == 1:
            only = out[keys[0]]
            solution = only.pop("forecast")
            res = Result(self.name, "estimate", solution, method=only["method"], tier=TIERS[5], details=only, warnings=warns)
        else:
            used: dict = {}
            for r in out.values():
                used[r["method"]] = used.get(r["method"], 0) + 1
            res = Result(self.name, "estimate", {k: r.pop("forecast") for k, r in out.items()}, method="per-series selection", tier=TIERS[5],
                         details={"methods_used": used, "series": {k: {x: r[x] for x in ("method", "holdout", "pattern") if x in r} for k, r in out.items()}},
                         warnings=warns)
        res.seconds = time.perf_counter() - start
        return res

    def _one(self, d, key, budget):
        y, h, m, X, Xf = d["series"][key], d["h"], d["m"], d["X"].get(key), d["Xf"].get(key)
        n, warns, end = len(y), [], time.perf_counter() + budget
        if m > 1 and n < 2 * m:
            warns.append(f"Less than two full seasons ({n} points, season {m}): seasonality cannot be learned and is ignored.")
            m = 1
        pattern, adi, cv2 = demand_pattern(y)
        sparse = pattern in ("intermittent", "lumpy")
        names = candidates(y, m, h, pattern, X, d["wanted"], d["tfm"])
        floor = max(4, m + 1 if m > 1 else 0)
        test = min(h, max(1, (n - floor) // 2))
        folds = int(np.clip((n - max(floor, n // 2)) // test, 1, 6))
        if test < h:
            warns.append(f"History is short for this horizon: accuracy was only measured {test} step(s) ahead.")
        cuts = [n - test * (folds - i) for i in range(folds)]
        nonneg = bool((y >= 0).all())
        errors, preds, skipped = {}, {}, {}
        _CHOSEN.clear()

        def run(name, past, steps, A, B):
            with pywarnings.catch_warnings(), np.errstate(all="ignore"):
                pywarnings.simplefilter("ignore")
                f = np.asarray(METHODS[name](past, steps, m, A, B), float)
            if f.shape != (steps,) or not np.isfinite(f).all() or np.abs(f).max() > 1e3 * (np.abs(past).max() + 1):
                raise ValueError("diverged")
            return np.maximum(f, 0) if nonneg else f

        for name in names:
            if cuts[0] < MINIMUM.get(name, 2):
                skipped[name] = f"needs at least {MINIMUM.get(name, 2)} points per fold"
                continue
            if time.perf_counter() > end and errors:
                skipped[name] = "time budget used up"
                continue
            try:
                rows = []
                for c in cuts:
                    if rows and errors and time.perf_counter() > end:
                        raise TimeoutError("time budget used up")
                    rows.append(run(name, y[:c], test, None if X is None else X[:c], None if X is None else X[c:c + test]))
                preds[name] = np.array(rows)
                errors[name] = np.array([y[c:c + test] for c in cuts]) - preds[name]
            except Exception as err:  # a failing candidate must not stop the competition
                skipped[name] = f"{type(err).__name__}: {err}"[:200]
        if not errors:
            raise SpecError(f"No forecasting method worked: {skipped}")
        if d["tfm"] and "timesfm" in skipped:
            warns.append(f"TimesFM did not run ({skipped['timesfm']}).")

        loss = (lambda e: float(np.abs(e).mean())) if (d["metric"] or ("rmse" if sparse else "mae")) == "mae" else (lambda e: float(np.sqrt((e ** 2).mean())))
        # Choose on all folds but the last; the last one gives an honest error for the choice.
        pick = slice(0, folds - 1) if folds >= 3 else slice(None)
        score = {k: loss(e[pick]) for k, e in errors.items()}
        ranked = sorted(score, key=score.get)
        serious = [k for k in ranked if k not in SIMPLE][:3]
        if len(serious) == 3 and not d["wanted"]:
            truth = np.array([y[c:c + test] for c in cuts])
            errors["ensemble"] = truth - np.median([preds[k] for k in serious], axis=0)
            score["ensemble"] = loss(errors["ensemble"][pick])
        best = min(score, key=score.get)
        base = min((k for k in score if k in ("naive", "seasonal_naive")), key=score.get, default=None)
        if base and best not in SIMPLE and score[best] > 0.98 * score[base]:
            best = base
            warns.append("No method beat the naive forecast by more than 2%: the series is close to unpredictable from its own past.")

        scale = np.abs(y[m:] - y[:-m]).mean() if n > m else 0.0
        metrics = lambda e, t: {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()), "bias": -e.mean(),  # noqa: E731
                                "WAPE": np.abs(e).sum() / np.abs(t).sum() if np.abs(t).sum() else None, "MASE": np.abs(e).mean() / scale if scale else None}
        last = errors[best][-1:]
        report = {"method": best, "pattern": pattern, "holdout": metrics(last, y[cuts[-1]:cuts[-1] + test])}
        if adi:
            report.update(ADI=adi, CV2=cv2)
        if folds >= 3 and base and best != base:
            report["holdout"]["naive_MAE"] = np.abs(errors[base][-1]).mean()
            if np.abs(last).mean() > np.abs(errors[base][-1]).mean():
                warns.append(f"{best} won the earlier folds but lost to {base} on the final holdout: treat its advantage as uncertain.")
        report["holdout_note"] = ("last fold, not used for choosing the method" if folds >= 3 else
                                  "same folds that chose the method (history too short to separate), so it is optimistic")
        report["backtest"] = {"folds": folds, "steps": test, "ranking": {k: score[k] for k in sorted(score, key=score.get)}, "skipped": skipped}

        members = serious if best == "ensemble" else [best]
        f = np.median([run(k, y, h, X, Xf) for k in members], axis=0)
        # Interval: empirical quantile of backtest errors, scaled by how errors grow with the step.
        # Errors usually grow with the level of the series, so old errors are rescaled to today's level.
        width = max(m, 8)
        level = [np.abs(y[max(0, c - width):c]).mean() for c in [*cuts, n]]
        growth = np.array([np.clip(level[-1] / v, 0.5, 3.0) if v > 0 else 1.0 for v in level[:-1]])
        e = np.abs(errors[best]) * growth[:, None]
        rmse = np.maximum.accumulate(np.sqrt((e ** 2).mean(0)))
        grow = np.sqrt(np.arange(1, h + 1))
        shape = np.interp(np.arange(h), np.arange(test), rmse) * np.where(np.arange(h) < test, 1, grow / grow[test - 1])
        ref = np.where(rmse > 0, rmse, 1)
        z = np.sort((e / ref).ravel())
        rank = math.ceil((len(z) + 1) * d["level"])
        q = z[min(rank, len(z)) - 1]
        if rank > len(z) or len(z) < 10:
            warns.append(f"The {d['level']:.0%} interval rests on only {len(z)} backtest errors; treat it as rough.")
        low, high = f - q * shape, f + q * shape
        if nonneg:
            low = np.maximum(low, 0)
        report["interval"] = {"level": d["level"], "backtest_coverage": float((e <= q * rmse).mean())}
        if sparse:  # demand is zero or a lump, never near its mean: use quantiles of demand itself
            tail = (1 - d["level"]) / 2
            lo, hi = np.quantile(y, tail, method="lower"), np.quantile(y, 1 - tail, method="higher")
            low, high = np.repeat(lo, h), np.repeat(hi, h)
            seen = np.array([y[c:c + test] for c in cuts])
            report["interval"] = {"level": d["level"], "backtest_coverage": float(((seen >= lo) & (seen <= hi)).mean())}
            warns = [w for w in warns if "interval rests" not in w]
            warns.append("Intermittent demand: the value is the average per period, not what a single period will look like; low..high is the usual range of one period.")
        dates = (d["dates"] or {}).get(key) or list(range(n + 1, n + h + 1))
        report["forecast"] = [{"period": p, "value": a, "low": lo, "high": hi} for p, a, lo, hi in zip(dates, f, low, high)]
        report["warnings"] = warns
        return report
