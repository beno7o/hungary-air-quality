"""Weather normalisation ("deweathering") and counterfactual excess estimates.

Idea (Grange et al. 2018, ACP 18, 6223-6239): a model learns how concentrations
depend on weather, season and station. Two uses:

1. Counterfactual excess. Train only on seasons before season w, predict season w
   from its actual weather. Observed minus predicted = what the weather and the
   usual seasonal pattern cannot explain. Running the same procedure on earlier,
   "normal" seasons (placebos) shows how large that number is by chance, including
   the bias from a tree model's flat extrapolation of a downward trend: every
   season is predicted the same way, so the bias is shared.

2. Weather-normalised trend. Train one model on everything, with a time index.
   Predict each day many times with weather drawn from other years at the same
   time of year, and average. What remains is the trend with the weather
   variability removed.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import features

BASE_FEATURES = (features.WEATHER_COLS + features.WEATHER_LAG_COLS
                 + features.CALENDAR_COLS + features.STATION_COLS)
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_child_samples=50,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              n_estimators=500, verbose=-1)
CATEGORICAL = ["station_id", "station_type_id", "station_area_id"]


def _available(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Drop feature columns that are missing or empty (e.g. no boundary-layer height)."""
    return [c for c in cols if c in df and df[c].notna().any()]


class LogModel:
    """LightGBM on log(1 + concentration), back-transformed to concentrations.

    Averaging back-transformed log predictions underestimates the mean (they behave
    like geometric means). Duan's smearing factor, the mean of exp(training
    residuals), corrects this so predicted means are comparable to observed means.
    """

    def __init__(self, cols: list[str], seed: int = 0):
        self.cols = cols
        self.model = lgb.LGBMRegressor(**PARAMS, random_state=seed)
        self.smear = 1.0

    def fit(self, train: pd.DataFrame) -> "LogModel":
        y = np.log1p(train["value"])
        self.model.fit(train[self.cols], y, categorical_feature=[c for c in CATEGORICAL if c in self.cols])
        self.smear = float(np.mean(np.exp(y - self.model.predict(train[self.cols]))))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.model.predict(df[self.cols])) * self.smear - 1


def fit(train: pd.DataFrame, cols: list[str], seed: int = 0) -> LogModel:
    return LogModel(cols, seed).fit(train)


def seasonal_excess(df: pd.DataFrame, seasons: list[int], min_train_seasons: int = 3,
                    group_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    """Forward-chaining counterfactual for heating seasons.

    df must contain one pollutant, heating-season rows only, with a 'season' column.
    For each season w in `seasons`: train on seasons < w, predict w.
    Returns one row per season (and per group) with observed and predicted means,
    the excess in ug/m3 and in percent, and log(observed / predicted) (used for DiD).
    """
    cols = _available(df, BASE_FEATURES)
    rows = []
    for w in seasons:
        train = df[df["season"] < w]
        test = df[df["season"] == w].copy()
        if train["season"].nunique() < min_train_seasons or test.empty:
            continue
        model = fit(train, cols)
        test["pred"] = model.predict(test)
        keys = ["season", *group_cols]
        g = test.groupby(keys)
        out = pd.DataFrame({
            "observed": g["value"].mean(),
            "predicted": g["pred"].mean(),
            "station_days": g.size(),
            "stations": g["station"].nunique(),
            "train_seasons": train["season"].nunique(),
        }).reset_index()
        # Log of the ratio of means, not the mean of daily log ratios: the predictions
        # are mean-unbiased (smearing), so daily log ratios average about 5 % below
        # zero (Jensen's inequality) and would not match the observed/predicted means.
        out["log_ratio"] = np.log(out["observed"] / out["predicted"])
        rows.append(out)
    res = pd.concat(rows, ignore_index=True)
    res["excess"] = res["observed"] - res["predicted"]
    res["excess_pct"] = 100 * res["excess"] / res["predicted"]
    return res


def normalised_trend(df: pd.DataFrame, n_draws: int = 50, window_days: int = 15,
                     seed: int = 0) -> pd.DataFrame:
    """Weather-normalised daily series (station-average) using weather resampling."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["t_index"] = (df["date"] - pd.Timestamp("2015-01-01")).dt.days
    cols = _available(df, BASE_FEATURES) + ["t_index"]
    model = fit(df, cols, seed=seed)

    weather_cols = _available(df, features.WEATHER_COLS + features.WEATHER_LAG_COLS)
    # Pool of weather per station and day of year to draw from.
    pool = df[["station", "date"] + weather_cols].copy()
    pool["doy"] = pool["date"].dt.dayofyear
    by_station = {s: g.reset_index(drop=True) for s, g in pool.groupby("station")}

    doy = df["date"].dt.dayofyear.to_numpy()
    stations = df["station"].to_numpy()
    # Candidate pool rows per station and day of year (any year, +- window days).
    plan = []
    for s, g in by_station.items():
        gdoy = g["doy"].to_numpy()
        rows_s = np.where(stations == s)[0]
        for d in np.unique(doy[rows_s]):
            diff = np.abs(((gdoy - d) + 182) % 365 - 182)
            plan.append((s, rows_s[doy[rows_s] == d], np.flatnonzero(diff <= window_days)))

    preds = np.zeros(len(df))
    weather_values = {s: g[weather_cols].to_numpy() for s, g in by_station.items()}
    base = df[cols].copy()
    for _ in range(n_draws):
        sim = base.to_numpy(dtype=float, copy=True)
        wpos = [cols.index(c) for c in weather_cols]
        for s, target_rows, cand in plan:
            pick = rng.choice(cand, size=len(target_rows))
            sim[np.ix_(target_rows, wpos)] = weather_values[s][pick]
        preds += model.predict(pd.DataFrame(sim, columns=cols))
    df["normalised"] = preds / n_draws
    return df[["station", "date", "value", "normalised"]]
