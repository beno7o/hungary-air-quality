"""Daily weather features from Open-Meteo (ERA5 reanalysis and archived forecasts).

ERA5 has a ~0.25 degree grid, so stations are snapped to grid cells and each cell is
downloaded once (Budapest's stations share a few cells). Responses are cached as
Parquet files in data/raw/weather/, so re-runs cost no API calls.

Times are requested in fixed UTC+1 (CET) to match how the EEA reports Central
European stations.

Checked 2026-11-27:
- ERA5 archive: full history, includes boundary-layer height.
- Historical Forecast API (archived weather forecasts): data from ~2017 on,
  no boundary-layer height.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "Etc/GMT-1"  # IANA name for fixed UTC+1

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "shortwave_radiation",
]
GRID = 0.25


def snap(lat: float, lon: float, grid: float = GRID) -> tuple[float, float]:
    """Snap a coordinate to the centre of its weather grid cell."""
    return round(round(lat / grid) * grid, 2), round(round(lon / grid) * grid, 2)


# Open-Meteo free tier: 600 calls/minute, 5,000/hour, 10,000/day. One request with
# up to 10 variables and up to 14 days counts as one call; longer or wider requests
# count proportionally more (13 years at one location is roughly 300 calls).
UNITS_PER_HOUR = 4500  # stay a little under the hourly cap


def call_units(start: str, end: str, n_vars: int) -> float:
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
    return max(1.0, n_vars / 10) * max(1.0, days / 14)


def _get(url: str, params: dict, retries: int = 8, timeout: int = 300) -> dict:
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"    connection error or timeout ({e}), retrying ...")
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code >= 500:  # temporary server problem
            print(f"    server error {r.status_code}, retrying ...")
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code == 429:  # rate limited: back off and retry
            reason = r.json().get("reason", "") if "json" in r.headers.get("content-type", "") else r.text[:200]
            if "Daily" in reason:  # wait until the daily allowance resets (midnight UTC)
                now = pd.Timestamp.now(tz="UTC")
                wait = int((now.normalize() + pd.Timedelta(days=1, minutes=5) - now).total_seconds())
            else:
                wait = 600 if "Hourly" in reason else 60
            print(f"    rate limited ({reason!r}), waiting {wait}s ...")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Gave up after {retries} retries: {url}")


def fetch_hourly(lat: float, lon: float, start: str, end: str, url: str = ERA5_URL,
                 variables: list[str] = HOURLY_VARS, model: str | None = "era5") -> pd.DataFrame:
    """Hourly weather. For the archive, ask for pure ERA5: the default ("best match")
    mixes sources over time (in 2019 its wind is ~10 % higher than ERA5, in 2025 it
    matches), which puts an artificial step into the series."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(variables),
        "timezone": TIMEZONE,
    }
    if model:
        params["models"] = model
    data = _get(url, params)["hourly"]
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    return df


def hourly_to_daily(h: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hourly weather into daily features used by the models."""
    h = h.copy()
    h["date"] = h["time"].dt.normalize()
    rad = np.deg2rad(h["wind_direction_10m"])
    # Wind direction as a vector so that 359 and 1 degrees average correctly.
    h["wind_u"] = -h["wind_speed_10m"] * np.sin(rad)
    h["wind_v"] = -h["wind_speed_10m"] * np.cos(rad)
    g = h.groupby("date")
    d = pd.DataFrame(
        {
            "t_mean": g["temperature_2m"].mean(),
            "t_min": g["temperature_2m"].min(),
            "t_max": g["temperature_2m"].max(),
            "rh_mean": g["relative_humidity_2m"].mean(),
            "precip": g["precipitation"].sum(),
            "pressure": g["surface_pressure"].mean(),
            "wind_mean": g["wind_speed_10m"].mean(),
            "wind_min": g["wind_speed_10m"].min(),
            "wind_u": g["wind_u"].mean(),
            "wind_v": g["wind_v"].mean(),
            "radiation": g["shortwave_radiation"].sum() / 1000.0,  # kWh/m2
        }
    )
    if "boundary_layer_height" in h and h["boundary_layer_height"].notna().any():
        d["blh_mean"] = g["boundary_layer_height"].mean()
        d["blh_min"] = g["boundary_layer_height"].min()
    d["t_range"] = d["t_max"] - d["t_min"]
    # Heating degree days (base 15 C): a proxy for how much people heat.
    d["hdd"] = (15.0 - d["t_mean"]).clip(lower=0)
    return d.reset_index()


def fill_blh_gaps(w: pd.DataFrame) -> pd.DataFrame:
    """Fill missing boundary-layer height from the day's other weather.

    Open-Meteo's ERA5 archive has no boundary-layer height for January-June 2024
    (checked 2026-11-27, all Hungarian cells). A model that never saw missing values
    then treats those days as stagnant air, which inflated predictions for that winter
    by ~35 %. A LightGBM model trained on the complete days predicts the gap instead;
    the rows are flagged in 'blh_imputed'.
    """
    import lightgbm as lgb

    w = w.copy()
    w["blh_imputed"] = w["blh_mean"].isna().astype(int)
    if not w["blh_imputed"].any():
        return w
    doy = w["date"].dt.dayofyear
    w["_doy_sin"], w["_doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    x_cols = ["t_mean", "t_min", "t_max", "t_range", "rh_mean", "precip", "pressure", "wind_mean",
              "wind_min", "wind_u", "wind_v", "radiation", "cell_lat", "cell_lon", "_doy_sin", "_doy_cos"]
    known = w[w["blh_imputed"] == 0].drop_duplicates(["cell_lat", "cell_lon", "date"])
    gap = w["blh_imputed"] == 1
    for target in ["blh_mean", "blh_min"]:
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1)
        m.fit(known[x_cols], np.log1p(known[target]))
        w.loc[gap, target] = np.expm1(m.predict(w.loc[gap, x_cols]))
    return w.drop(columns=["_doy_sin", "_doy_cos"])


def era5_daily_for_cells(cells: list[tuple[float, float]], periods: list[tuple[str, str]],
                         cache: Path) -> pd.DataFrame:
    """Daily ERA5 features for each grid cell and period, cached per cell and period.

    Requests are paced so the total stays under the hourly call budget.
    """
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    todo = [(c, p) for c in cells for p in periods]
    for i, ((lat, lon), (start, end)) in enumerate(todo, 1):
        path = cache / f"era5only_{lat:.2f}_{lon:.2f}_{start}_{end}.parquet"
        if path.exists():
            daily = pd.read_parquet(path)
        else:
            units = call_units(start, end, len(HOURLY_VARS))
            print(f"  [{i}/{len(todo)}] ERA5 {lat:.2f},{lon:.2f} {start}..{end} (~{units:.0f} call units)", flush=True)
            t0 = time.time()
            daily = hourly_to_daily(fetch_hourly(lat, lon, start, end))
            daily.to_parquet(path, index=False)
            pace = units * 3600 / UNITS_PER_HOUR - (time.time() - t0)
            if i < len(todo) and pace > 0:
                time.sleep(pace)
        frames.append(daily.assign(cell_lat=lat, cell_lon=lon))
    return pd.concat(frames, ignore_index=True)
