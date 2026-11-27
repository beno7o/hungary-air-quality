"""Forecast verification: error metrics, skill scores and threshold-exceedance scores."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_scores(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def exceedance_scores(y: np.ndarray, pred: np.ndarray, threshold: float) -> dict:
    """Treat 'value above threshold' as an event and score the forecast as a warning.

    POD (probability of detection) = hits / observed events
    FAR (false alarm ratio)        = false alarms / forecast events
    CSI (critical success index)   = hits / (hits + misses + false alarms)
    """
    obs, fc = y > threshold, pred > threshold
    hits = int(np.sum(obs & fc))
    misses = int(np.sum(obs & ~fc))
    false_alarms = int(np.sum(~obs & fc))
    def ratio(a, b):
        return a / b if b else float("nan")
    return {
        "threshold": threshold,
        "events": int(obs.sum()),
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "pod": ratio(hits, hits + misses),
        "far": ratio(false_alarms, hits + false_alarms),
        "csi": ratio(hits, hits + misses + false_alarms),
    }


def skill(mae_model: float, mae_reference: float) -> float:
    """1 = perfect, 0 = no better than the reference, negative = worse."""
    return 1 - mae_model / mae_reference


def climatology(train: pd.DataFrame, target: pd.DataFrame, window: int = 15) -> np.ndarray:
    """Per-station average for the same time of year in the training years (+- `window` days)."""
    t = train[["station", "date", "value"]].copy()
    t["doy"] = t["date"].dt.dayofyear
    table = t.groupby(["station", "doy"])["value"].agg(["sum", "count"]).unstack(fill_value=0)
    out = np.full(len(target), np.nan)
    tgt_doy = target["date"].dt.dayofyear.to_numpy()
    tgt_station = target["station"].to_numpy()
    days = np.arange(1, 367)
    for station in np.unique(tgt_station):
        if station not in table.index:
            continue
        s = table.loc[station, "sum"].reindex(days, fill_value=0).to_numpy()
        c = table.loc[station, "count"].reindex(days, fill_value=0).to_numpy()
        # Circular moving window over the day of year.
        k = np.ones(2 * window + 1)
        s_w = np.convolve(np.concatenate([s[-window:], s, s[:window]]), k, mode="valid")
        c_w = np.convolve(np.concatenate([c[-window:], c, c[:window]]), k, mode="valid")
        clim = np.divide(s_w, c_w, out=np.full_like(s_w, np.nan, dtype=float), where=c_w > 0)
        idx = tgt_station == station
        out[idx] = clim[tgt_doy[idx] - 1]
    return out
