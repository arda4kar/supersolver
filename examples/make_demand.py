"""Creates demand.csv: two years of synthetic daily demand for two products (no real data)."""
from pathlib import Path

import numpy as np
import pandas as pd

rng, day = np.random.default_rng(42), pd.date_range("2024-01-01", periods=728)
t = np.arange(len(day))
week = np.array([1.0, 0.95, 0.95, 1.0, 1.2, 1.4, 0.7])[day.dayofweek]
steady = rng.poisson((80 + 0.05 * t) * week)
spare = np.where(rng.random(len(t)) < 0.15, rng.integers(1, 6, len(t)), 0)
pd.concat([pd.DataFrame({"date": day, "product": p, "demand": d}) for p, d in (("coffee", steady), ("spare part", spare))]).to_csv(
    Path(__file__).with_name("demand.csv"), index=False)
