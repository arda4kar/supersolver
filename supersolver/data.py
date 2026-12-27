"""Learning from tables: prediction, clustering, anomalies, tests, A/B experiments, causal effects."""
from __future__ import annotations

import math
import warnings as pywarnings

import numpy as np

from .core import TIERS, Problem, Result, SpecError, need, register


def read_table(source):
    import pandas as pd

    if isinstance(source, dict):
        return pd.DataFrame(source)
    if isinstance(source, list):
        return pd.DataFrame(source)
    path = str(source)
    try:
        return pd.read_excel(path) if path.lower().endswith((".xlsx", ".xls")) else pd.read_csv(path)
    except FileNotFoundError as err:
        raise SpecError(f"File not found: {path}") from err


def columns(df, names):
    missing = [c for c in names if c not in df]
    if missing:
        raise SpecError(f"Column(s) {missing} not found. Columns: {', '.join(map(str, df.columns))}.")


class Statistical(Problem):
    family = "data analysis"
    steps_text: tuple = ()

    def plan(self, d, budget):
        return {"tier": TIERS[5], "steps": [{"method": m, "why": w} for m, w in self.steps_text]}

    def result(self, solution, objective=None, method="", warnings=(), **details):
        return Result(self.name, "estimate", solution, objective, method=method, tier=TIERS[5], details=details, warnings=list(warnings))


@register
class Predict(Statistical):
    name = "predict"
    summary = "Classification or regression on a table; models compete in cross-validation against a trivial baseline"
    fields = {"data": "CSV/Excel path, or {column: [values]}", "target": "column to predict", "features": "columns to use (default: all others)",
              "task": "classification | regression (default: inferred)", "time": "date column: validates on later rows only",
              "group": "column whose rows must not be split between training and validation (customer, patient)", "predict": "CSV path or table with new rows",
              "metric": "scikit-learn scorer name (default: roc_auc / f1_macro / neg_mean_absolute_error)"}
    example = {"type": "predict", "target": "price", "data": {"size": [50, 60, 70, 80, 90, 100, 110, 120, 55, 65, 75, 85, 95, 105, 115, 125, 58, 68, 78, 88, 98, 108, 118, 128],
               "age": [10, 5, 20, 8, 3, 15, 2, 12, 7, 9, 1, 14, 6, 11, 4, 18, 13, 16, 19, 17, 2, 5, 9, 12],
               "price": [142, 176, 168, 220, 262, 252, 324, 330, 154, 178, 226, 224, 275, 291, 335, 335, 143, 165, 187, 216, 289, 311, 328, 348]},
               "predict": {"size": [100], "age": [5]}}
    steps_text = (("cross-validated competition", "Baseline, linear model, random forest and gradient boosting are compared on data they have not seen."),
                  ("refit the winner", "Among models within one standard error, the simplest wins."))

    def load(self, spec):
        df, target = read_table(need(spec, "data")), need(spec, "target")
        extra = [c for c in (spec.get("time"), spec.get("group")) if c]
        feats = spec.get("features") or [c for c in df.columns if c != target and c not in extra]
        columns(df, [target, *feats, *extra])
        lost = int(df[target].isna().sum())
        df = df[df[target].notna()]
        if len(df) < 20:
            raise SpecError(f"Only {len(df)} usable rows; at least 20 are needed to validate a model.")
        y = df[target]
        task = spec.get("task") or ("classification" if y.dtype == object or y.dtype.name in ("bool", "category", "str", "string") or y.nunique() == 2 else "regression")
        if spec.get("time"):
            df = df.sort_values(spec["time"])
        new = read_table(spec["predict"]) if spec.get("predict") is not None else None
        if new is not None:
            columns(new, feats)
        return {"df": df, "target": target, "feats": feats, "task": task, "time": spec.get("time"), "group": spec.get("group"), "new": new,
                "metric": spec.get("metric"), "lost": lost}

    def profile(self, d):
        return {"rows": len(d["df"]), "features": len(d["feats"]), "task": d["task"], "missing_cells": int(d["df"][d["feats"]].isna().sum().sum())}

    def solve(self, d, budget, seed):
        import pandas as pd
        from sklearn.compose import ColumnTransformer
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.inspection import permutation_importance
        from sklearn.linear_model import LogisticRegression, RidgeCV
        from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, cross_val_predict, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        df, warns = d["df"], []
        X, y = df[d["feats"]].copy(), df[d["target"]]
        if d["lost"]:
            warns.append(f"{d['lost']} rows without a target were dropped.")
        num = [c for c in X if pd.api.types.is_numeric_dtype(X[c])]
        cat = [c for c in X if c not in num]
        for c in cat:
            if X[c].nunique() > 0.5 * len(X) and len(X) > 30:
                warns.append(f"Column {c!r} is almost unique per row (an ID or free text?) and was ignored.")
        cat = [c for c in cat if not (X[c].nunique() > 0.5 * len(X) and len(X) > 30)]
        if not num and not cat:
            raise SpecError("No usable feature columns.")
        X[cat] = X[cat].astype(object).where(X[cat].notna(), "missing").astype(str)
        prep = lambda: ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),  # noqa: E731
                                          ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30, sparse_output=False), cat)])
        cls = d["task"] == "classification"
        k = 5
        if cls:
            y = y.astype(str)
            small = int(y.value_counts().min())
            if small < 5:
                raise SpecError(f"The rarest class has {small} rows; at least 5 are needed.")
            binary = y.nunique() == 2
            metric = d["metric"] or ("roc_auc" if binary else "f1_macro")
            models = {"baseline": DummyClassifier(strategy="prior"), "logistic regression": LogisticRegression(max_iter=3000, C=1.0),
                      "random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=4),
                      "gradient boosting": HistGradientBoostingClassifier(learning_rate=0.06, early_stopping=False, max_iter=150, random_state=seed)}
            if y.value_counts(normalize=True).min() < 0.1:
                warns.append("Rare class (< 10% of rows): accuracy would mislead, and the decision threshold should follow your costs.")
        else:
            y = y.astype(float)
            metric = d["metric"] or "neg_mean_absolute_error"
            models = {"baseline": DummyRegressor(strategy="median"), "ridge regression": RidgeCV(np.logspace(-3, 3, 13)),
                      "random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=seed, n_jobs=4),
                      "gradient boosting": HistGradientBoostingRegressor(learning_rate=0.06, max_iter=150, early_stopping=False, random_state=seed,
                                                                         min_samples_leaf=min(20, max(3, len(X) // 20)))}
        groups = df[d["group"]] if d["group"] else None
        cv = (TimeSeriesSplit(k) if d["time"] else GroupKFold(k) if d["group"] else StratifiedKFold(k, shuffle=True, random_state=seed) if cls
              else KFold(k, shuffle=True, random_state=seed))
        scores = {}
        with pywarnings.catch_warnings():
            pywarnings.simplefilter("ignore")
            for name, m in models.items():
                scores[name] = cross_val_score(make_pipeline(prep(), m), X, y, cv=cv, scoring=metric, groups=groups)
            means = {n: float(np.mean(s)) for n, s in scores.items()}
            top = max(means, key=means.get)
            se = float(np.std(scores[top], ddof=1) / math.sqrt(k))
            best = next(n for n in models if means[n] >= means[top] - se)  # models are listed simplest first
            model = make_pipeline(prep(), models[best]).fit(X, y)
            imp = permutation_importance(model, X, y, scoring=metric, n_repeats=5, random_state=seed)
            interval = None
            if not cls and not d["time"]:
                interval = float(np.quantile(np.abs(y - cross_val_predict(make_pipeline(prep(), models[best]), X, y, cv=cv, groups=groups)), 0.9))
        if best == "baseline":
            warns.append("No model beats the trivial baseline: these features do not predict the target.")
        drivers = {d["feats"][i]: float(imp.importances_mean[i]) for i in np.argsort(-imp.importances_mean)[:15]}
        perfect = means[best] > 0.995 if cls and metric == "roc_auc" else (not cls and means[best] > 0.02 * means["baseline"] and metric.startswith("neg"))
        if perfect:
            warns.append("Almost perfect score: check for leakage, i.e. a feature that is only known after the target.")
        out = None
        if d["new"] is not None:
            N = d["new"][d["feats"]].copy()
            N[cat] = N[cat].astype(object).where(N[cat].notna(), "missing").astype(str)
            pred = model.predict(N)
            out = [{"prediction": p} for p in pred]
            if cls:
                for row, p in zip(out, model.predict_proba(N)):
                    row["probability"] = float(p.max())
            elif interval is not None:
                for row in out:
                    row.update(low=row["prediction"] - interval, high=row["prediction"] + interval)
        return self.result(out if out is not None else {"best_model": best}, means[best], best, warns, metric=metric, baseline=means["baseline"],
                           cross_validation={n: {"mean": means[n], "sd": float(np.std(s, ddof=1))} for n, s in scores.items()},
                           validation="later rows only" if d["time"] else "whole groups held out" if d["group"] else "random 5-fold",
                           importance=drivers, importance_note="predictive use, not causation",
                           **({"interval": "90% of cross-validated errors fall inside low..high"} if interval is not None else {}))


@register
class Cluster(Statistical):
    name = "cluster"
    summary = "Find natural groups (customer segments, delivery zones) and check whether they are real"
    fields = {"data": "CSV path or table", "features": "numeric columns (default: all numeric)", "k": "number of clusters (default: chosen by silhouette)",
              "max_k": "default 10", "scale": "true (default) standardizes the columns; use false for coordinates"}
    example = {"type": "cluster", "data": {"x": [1, 1.2, 0.8, 1.1, 8, 8.2, 7.9, 8.1, 4, 4.2, 3.9, 4.1], "y": [1, 0.9, 1.1, 1.2, 8, 7.9, 8.2, 8.1, 0, 0.2, 0.1, -0.1]}}
    steps_text = (("k-means and Gaussian mixture", "Compared by silhouette for every k."), ("bootstrap stability", "Real clusters reappear when the data is resampled."))

    def load(self, spec):
        df = read_table(need(spec, "data"))
        feats = spec.get("features") or list(df.select_dtypes("number").columns)
        columns(df, feats)
        X = df[feats].astype(float)
        if len(X) < 6 or not feats:
            raise SpecError("Need at least 6 rows and one numeric column.")
        return {"X": X, "k": spec.get("k"), "max": int(spec.get("max_k", 10)), "scale": spec.get("scale", True)}

    def profile(self, d):
        return {"rows": len(d["X"]), "features": d["X"].shape[1]}

    def solve(self, d, budget, seed):
        from sklearn.cluster import KMeans
        from sklearn.metrics import adjusted_rand_score, silhouette_score
        from sklearn.mixture import GaussianMixture

        raw = d["X"].fillna(d["X"].median())
        Z = raw.to_numpy()
        if d["scale"]:
            Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
        ks = [int(d["k"])] if d["k"] else range(2, min(d["max"], len(Z) // 2) + 1)
        fits, rng, warns = {}, np.random.default_rng(seed), []

        def fit(kind, k, A):
            return (KMeans(k, n_init=10, random_state=seed) if kind == "k-means" else GaussianMixture(k, n_init=2, reg_covar=1e-4, random_state=seed)).fit(A)

        for k in ks:
            for kind in ("k-means", "Gaussian mixture"):
                lab = fit(kind, k, Z).predict(Z)
                if len(set(lab)) > 1:
                    fits[kind, k] = (float(silhouette_score(Z, lab, sample_size=min(len(Z), 5000), random_state=seed)), lab)
        if not fits:
            raise SpecError("The rows are (nearly) identical; there is nothing to cluster.")
        (kind, k), (sil, lab) = max(fits.items(), key=lambda t: t[1][0])
        stab = []
        for _ in range(20):
            i = rng.integers(0, len(Z), len(Z))
            stab.append(adjusted_rand_score(lab, fit(kind, k, Z[i]).predict(Z)))
        stable = float(np.mean(stab))
        if sil < 0.5 or stable < 0.7:
            warns.append("Weak structure: the groups overlap or change when the data is resampled. Treat them as a convenient split, not as real segments.")
        return self.result({"labels": lab, "centers": raw.groupby(lab).mean().round(6).to_dict("index")}, None, f"{kind}, k = {k}", warns, silhouette=sil, stability=stable,
                           sizes=np.bincount(lab), silhouette_by_k={f"{a} {b}": s for (a, b), (s, _) in fits.items()})


@register
class Anomaly(Statistical):
    name = "anomaly"
    summary = "Flag unusual rows (fraud, sensor faults, data errors)"
    fields = {"data": "CSV path or table", "features": "numeric columns", "top": "how many rows to list (default 20)"}
    example = {"type": "anomaly", "data": {"value": [10, 11, 9, 10, 12, 10, 11, 9, 55, 10, 11, 10]}}
    steps_text = (("robust z-score (median/MAD)", "Finds extreme single values."), ("isolation forest", "Finds unusual combinations across columns."))

    def load(self, spec):
        df = read_table(need(spec, "data"))
        feats = spec.get("features") or list(df.select_dtypes("number").columns)
        columns(df, feats)
        if len(df) < 8 or not feats:
            raise SpecError("Need at least 8 rows and one numeric column.")
        return {"X": df[feats].astype(float), "top": int(spec.get("top", 20))}

    def profile(self, d):
        return {"rows": len(d["X"]), "features": d["X"].shape[1]}

    def solve(self, d, budget, seed):
        from sklearn.ensemble import IsolationForest

        X = d["X"].fillna(d["X"].median())
        A = X.to_numpy()
        med = np.median(A, 0)
        mad = 1.4826 * np.median(np.abs(A - med), 0)
        z = np.abs(A - med) / np.where(mad > 0, mad, np.where(A.std(0) > 0, A.std(0), 1))
        iso = -IsolationForest(n_estimators=300, random_state=seed).fit(A).score_samples(A)
        flagged = (z.max(1) > 3.5) | ((iso > 0.6) if A.shape[1] > 1 else False)
        order = [int(i) for i in np.lexsort((-iso, ~flagged)) if flagged[i]][: d["top"]]
        rows = [{"row": i, "reason": X.columns[int(z[i].argmax())] if z[i].max() > 3.5 else "unusual combination", "robust_z": float(z[i].max()),
                 "isolation_score": float(iso[i]), "values": X.iloc[i].to_dict()} for i in order]
        return self.result(rows, None, "robust z-score + isolation forest", ["Unusual is not the same as wrong: check each row before removing it."], flagged=int(flagged.sum()), rows=len(X))


@register
class Hypothesis(Statistical):
    name = "hypothesis_test"
    summary = "Compare groups or test association; the right test is picked from the data"
    fields = {"groups": "{name: [values]} for means", "paired": "true if the rows of two groups belong together", "table": "contingency table of counts",
              "x": "numbers (correlation)", "y": "numbers (correlation)", "alpha": "default 0.05"}
    example = {"type": "hypothesis_test", "groups": {"old": [12.1, 11.8, 12.5, 12.0, 12.3, 11.9, 12.2, 12.4], "new": [11.2, 11.5, 11.1, 11.6, 11.3, 11.7, 11.0, 11.4]}}
    steps_text = (("check assumptions", "Sample size, shape, pairing and table counts decide the test."), ("test + effect size", "A p-value alone does not say whether a difference matters."))

    def load(self, spec):
        if sum(spec.get(k) is not None for k in ("groups", "table", "x")) != 1:
            raise SpecError("Give exactly one of: groups, table, or x and y.")
        g = {k: np.asarray(v, float) for k, v in (spec.get("groups") or {}).items()}
        if g and (len(g) < 2 or any(len(v) < 3 for v in g.values())):
            raise SpecError("Need at least two groups with 3+ values each.")
        return {**spec, "groups": g}

    def solve(self, d, budget, seed):
        from scipy import stats

        alpha, warns, extra = float(d.get("alpha", 0.05)), [], {}
        rng = np.random.default_rng(seed)
        if d["groups"]:
            names, v = list(d["groups"]), list(d["groups"].values())
            skewed = any(len(x) < 30 and np.ptp(x) > 0 and stats.shapiro(x).pvalue < 0.05 for x in v) or any(abs(stats.skew(x)) > 2 for x in v if np.ptp(x) > 0)
            if len(v) == 2:
                a, b = v
                if d.get("paired"):
                    if len(a) != len(b):
                        raise SpecError("Paired groups must have the same length.")
                    diff = a - b
                    skewed = len(diff) < 30 and np.ptp(diff) > 0 and stats.shapiro(diff).pvalue < 0.05
                    test, name = (stats.wilcoxon(a, b), "Wilcoxon signed-rank") if skewed else (stats.ttest_rel(a, b), "paired t-test")
                    boot = rng.choice(diff, (5000, len(diff))).mean(1)
                    effect = diff.mean() / diff.std(ddof=1) if diff.std(ddof=1) else math.inf
                else:
                    test, name = (stats.mannwhitneyu(a, b), "Mann-Whitney U") if skewed else (stats.ttest_ind(a, b, equal_var=False), "Welch t-test")
                    boot = rng.choice(a, (5000, len(a))).mean(1) - rng.choice(b, (5000, len(b))).mean(1)
                    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
                    effect = (a.mean() - b.mean()) / pooled if pooled else math.inf
                extra = {"difference_of_means": a.mean() - b.mean(), "difference_95_ci": np.quantile(boot, [0.025, 0.975]), "cohens_d": effect, "direction": f"{names[0]} minus {names[1]}"}
            else:
                test, name = (stats.kruskal(*v), "Kruskal-Wallis") if skewed else (None, "Welch ANOVA")
                if test is None:
                    from statsmodels.stats.oneway import anova_oneway

                    test = anova_oneway(v, use_var="unequal")
                pairs = [(i, j) for i in range(len(v)) for j in range(i + 1, len(v))]
                raw = [(stats.mannwhitneyu(v[i], v[j]) if skewed else stats.ttest_ind(v[i], v[j], equal_var=False)).pvalue for i, j in pairs]
                order, adj, run = np.argsort(raw), {}, 0.0
                for r, k in enumerate(order):  # Holm correction
                    run = max(run, min(1.0, raw[k] * (len(raw) - r)))
                    adj[f"{names[pairs[k][0]]} vs {names[pairs[k][1]]}"] = run
                extra = {"pairwise_p_holm": adj}
            extra["means"] = {k: x.mean() for k, x in d["groups"].items()}
            if min(map(len, v)) < 10:
                warns.append("Small groups: only large differences can be detected, so 'not significant' is weak evidence of equality.")
        elif d.get("table") is not None:
            T = np.asarray(d["table"], float)
            chi, p, dof, exp = stats.chi2_contingency(T)
            if T.shape == (2, 2) and exp.min() < 5:
                test, name = stats.fisher_exact(T), "Fisher exact"
            else:
                test, name = type("R", (), {"pvalue": p, "statistic": chi})(), "chi-square"
                if exp.min() < 5:
                    warns.append("Some expected counts are below 5: merge rare categories.")
            extra = {"cramers_v": math.sqrt(stats.chi2_contingency(T, correction=False)[0] / T.sum() / (min(T.shape) - 1))}
        else:
            x, y = np.asarray(d["x"], float), np.asarray(need(d, "y"), float)
            if len(x) != len(y) or len(x) < 4:
                raise SpecError("x and y need the same length, at least 4.")
            r, rho = stats.pearsonr(x, y), stats.spearmanr(x, y)
            rank = abs(rho.statistic) > abs(r.statistic) + 0.1
            test, name = (rho, "Spearman rank correlation") if rank else (r, "Pearson correlation")
            extra = {"correlation": test.statistic, "pearson": r.statistic, "spearman": rho.statistic}
            warns.append("Correlation does not show which variable causes the other, or whether a third one drives both.")
        p = float(test.pvalue)
        return self.result({"significant": p < alpha, "p_value": p}, None, name, warns, statistic=float(test.statistic), alpha=alpha, **extra)


@register
class ABTest(Statistical):
    name = "ab_test"
    summary = "Evaluate a conversion experiment, or compute the sample size before running it"
    fields = {"control": "[conversions, visitors]", "variant": "[conversions, visitors]", "split": "planned share of the control group (default 0.5)",
              "baseline": "planning: current conversion rate", "lift": "planning: smallest relative lift worth detecting (0.1 = 10%)",
              "alpha": "default 0.05", "power": "default 0.8"}
    example = {"type": "ab_test", "control": [480, 10000], "variant": [560, 10050]}
    steps_text = (("sample ratio check", "A broken split invalidates everything else."), ("two-proportion test + Bayesian posterior", "Significance and the probability that the variant is better."))

    def load(self, spec):
        if spec.get("control") is None and spec.get("baseline") is None:
            raise SpecError("Give control and variant, or baseline and lift for planning.")
        return spec

    def solve(self, d, budget, seed):
        from scipy.stats import binomtest, norm

        alpha, power = float(d.get("alpha", 0.05)), float(d.get("power", 0.8))
        za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
        if d.get("control") is None:
            p1 = float(d["baseline"])
            p2 = p1 * (1 + float(need(d, "lift")))
            if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2:
                raise SpecError("baseline and baseline x (1 + lift) must be different rates in (0, 1).")
            pb = (p1 + p2) / 2
            n = math.ceil((za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2)
            return self.result({"visitors_per_group": n, "total": 2 * n}, None, "power analysis", ["Fix the sample size before starting; stopping as soon as p < alpha inflates false positives."], alpha=alpha, power=power)
        (x1, n1), (x2, n2) = d["control"], need(d, "variant")
        if not (0 <= x1 <= n1 and 0 <= x2 <= n2 and n1 and n2):
            raise SpecError("Need 0 <= conversions <= visitors.")
        p1, p2, pool, warns = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2), []
        srm = binomtest(int(n1), int(n1 + n2), float(d.get("split", 0.5))).pvalue
        if srm < 0.001:
            warns.append(f"Sample ratio mismatch (p = {srm:.1g}): traffic was not split as planned. Fix the experiment; do not trust the result.")
        se0, se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2)), math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        p = 2 * norm.sf(abs(p2 - p1) / se0) if se0 else 1.0
        rng = np.random.default_rng(seed)
        a, b = rng.beta(1 + x1, 1 + n1 - x1, 200_000), rng.beta(1 + x2, 1 + n2 - x2, 200_000)
        if min(x1, x2, n1 - x1, n2 - x2) < 10:
            warns.append("Fewer than 10 conversions in a group: the normal approximation is poor.")
        verdict = "variant wins" if p < alpha and p2 > p1 else "control wins" if p < alpha else "inconclusive"
        return self.result({"verdict": verdict if srm >= 0.001 else "invalid experiment", "p_value": p, "P(variant better)": float((b > a).mean())}, None, "two-proportion z-test + Beta posterior", warns,
                           rates=[p1, p2], relative_lift=p2 / p1 - 1 if p1 else None, difference_ci=[p2 - p1 - za * se, p2 - p1 + za * se], ci_level=1 - alpha,
                           expected_loss_if_variant_chosen=float(np.maximum(a - b, 0).mean()), sample_ratio_p=srm)


@register
class Causal(Statistical):
    name = "causal_effect"
    summary = "Effect of a treatment from observational data: difference-in-differences or doubly robust adjustment"
    fields = {"data": "CSV path or table", "outcome": "column", "treatment": "0/1 column", "confounders": "columns that influence both treatment and outcome",
              "post": "0/1 column: after the intervention (switches to difference-in-differences)", "cluster": "column for clustered standard errors (DiD)"}
    example = {"type": "causal_effect", "outcome": "sales", "treatment": "treated", "post": "after", "data": {
        "sales": [10, 11, 9, 10, 12, 13, 11, 12, 10, 9, 11, 10, 17, 18, 16, 17], "treated": [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        "after": [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1]}}
    steps_text = (("identification", "Before/after data with a control group: DiD. Otherwise adjust for confounders."), ("AIPW with cross-fitting, or DiD regression", "Doubly robust: right if either the outcome or the treatment model is right."))

    def load(self, spec):
        df = read_table(need(spec, "data"))
        conf = spec.get("confounders") or []
        cols = [need(spec, "outcome"), need(spec, "treatment"), *conf, *[spec[k] for k in ("post", "cluster") if spec.get(k)]]
        columns(df, cols)
        df = df[cols].dropna()
        for c in [spec["treatment"], *([spec["post"]] if spec.get("post") else [])]:
            if set(df[c].astype(float).unique()) != {0.0, 1.0}:
                raise SpecError(f"Column {c!r} must contain both 0 and 1, and nothing else.")
        if not spec.get("post") and not conf:
            raise SpecError("Without 'post' you must list confounders; a raw comparison of groups is not a causal effect. For a randomized trial use hypothesis_test or ab_test.")
        return {"df": df, "y": spec["outcome"], "t": spec["treatment"], "conf": conf, "post": spec.get("post"), "cluster": spec.get("cluster")}

    def profile(self, d):
        return {"rows": len(d["df"]), "treated": int(d["df"][d["t"]].sum()), "design": "difference-in-differences" if d["post"] else "adjustment for confounders"}

    def solve(self, d, budget, seed):
        import pandas as pd

        df = d["df"]
        y, t = df[d["y"]].to_numpy(float), df[d["t"]].to_numpy(float)
        C = pd.get_dummies(df[d["conf"]], drop_first=True).to_numpy(float) if d["conf"] else np.empty((len(df), 0))
        naive = float(y[t == 1].mean() - y[t == 0].mean())
        if d["post"]:
            import statsmodels.api as sm

            post = df[d["post"]].to_numpy(float)
            fit = sm.OLS(y, np.column_stack([np.ones(len(y)), t, post, t * post, C]))
            fit = fit.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[d["cluster"]])[0]}) if d["cluster"] else fit.fit(cov_type="HC1")
            warns = ["Valid only if both groups would have moved in parallel without the treatment. Check the trend over several earlier periods."]
            if not d["cluster"]:
                warns.append("Repeated rows per unit need 'cluster'; otherwise the interval is too narrow.")
            ci = fit.conf_int()[3]
            return self.result({"effect": fit.params[3], "ci_95": ci, "p_value": fit.pvalues[3]}, None, "difference-in-differences", warns, naive_difference=naive)

        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression, RidgeCV
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if min(t.sum(), (1 - t).sum()) < 20:
            raise SpecError("Need at least 20 treated and 20 untreated rows.")
        linear = lambda: make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 3, 7)))  # noqa: E731
        forest = lambda: HistGradientBoostingRegressor(max_iter=100, learning_rate=0.08, min_samples_leaf=20, random_state=seed)  # noqa: E731
        Z = np.column_stack([C, t])
        learner = max((linear, forest), key=lambda m: cross_val_score(m(), Z, y, cv=5, scoring="neg_mean_squared_error").mean())
        e, m0, m1 = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(C, t):  # cross-fitting
            e[b] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(C[a], t[a]).predict_proba(C[b])[:, 1]
            m0[b], m1[b] = (learner().fit(C[a][t[a] == g], y[a][t[a] == g]).predict(C[b]) for g in (0, 1))
        thin = float(((e < 0.05) | (e > 0.95)).mean())
        e = np.clip(e, 0.02, 0.98)
        psi = m1 - m0 + t * (y - m1) / e - (1 - t) * (y - m0) / (1 - e)
        eff, se = float(psi.mean()), float(psi.std(ddof=1) / math.sqrt(len(y)))
        from scipy.stats import norm

        warns = ["Valid only if every important confounder is in the list; no statistic can check that."]
        if thin > 0.05:
            warns.append(f"Poor overlap: {thin:.0%} of rows were almost certain to be (un)treated, so their effect is extrapolated.")
        return self.result({"effect": eff, "ci_95": [eff - 1.96 * se, eff + 1.96 * se], "p_value": 2 * norm.sf(abs(eff) / se) if se else 0.0}, None, "AIPW (doubly robust)", warns,
                           naive_difference=naive, bias_removed=naive - eff, propensity_range=[e.min(), e.max()])
