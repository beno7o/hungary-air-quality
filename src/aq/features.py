"""Model features shared by the forecaster and the weather-normalisation model."""

from __future__ import annotations

import numpy as np
import pandas as pd

WEATHER_COLS = [
    "t_mean", "t_min", "t_max", "t_range", "rh_mean", "precip", "pressure",
    "wind_mean", "wind_min", "wind_u", "wind_v", "radiation", "blh_mean", "blh_min", "hdd",
]
WEATHER_LAG_COLS = ["precip_prev", "wind_mean_prev", "t_mean_change", "hdd_3d"]
CALENDAR_COLS = ["doy_sin", "doy_cos", "dow", "weekend"]
STATION_COLS = ["station_id", "station_type_id", "station_area_id"]
TARGET_LAG_COLS = ["y_lag1", "y_lag2", "y_roll7"]


def heating_season(dates: pd.Series) -> pd.Series:
    """October-March season labelled by its first year (2022 = winter 2022/23); NaN otherwise."""
    m = dates.dt.month
    return (dates.dt.year - (m <= 3)).where(m.isin([10, 11, 12, 1, 2, 3]))


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["dow"] = df["date"].dt.dayofweek
    df["weekend"] = (df["dow"] >= 5).astype(int)
    return df


def add_weather_lags(w: pd.DataFrame) -> pd.DataFrame:
    """Lagged weather per station: yesterday's rain and wind, temperature change, 3-day heating demand."""
    w = w.sort_values(["station", "date"]).copy()
    g = w.groupby("station")
    w["precip_prev"] = g["precip"].shift(1)
    w["wind_mean_prev"] = g["wind_mean"].shift(1)
    w["t_mean_change"] = w["t_mean"] - g["t_mean"].shift(1)
    w["hdd_3d"] = g["hdd"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    return w


def add_target_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Past concentrations (forecaster only). Uses calendar days, so gaps stay gaps."""
    df = df.sort_values(["station", "date"]).copy()
    s = df.set_index("date").groupby("station")["value"]
    lagged = []
    for station, series in s:
        series = series.asfreq("D")
        lagged.append(pd.DataFrame({
            "station": station,
            "date": series.index,
            "y_lag1": series.shift(1).values,
            "y_lag2": series.shift(2).values,
            "y_roll7": series.shift(1).rolling(7, min_periods=4).mean().values,
        }))
    return df.merge(pd.concat(lagged, ignore_index=True), on=["station", "date"], how="left")


def encode_stations(df: pd.DataFrame, codes: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Integer codes for station, type and area (LightGBM treats them as categorical)."""
    codes = codes or {
        col: {v: i for i, v in enumerate(sorted(df[col].dropna().astype(str).unique()))}
        for col in ["station", "station_type", "station_area"]
    }
    for col in ["station", "station_type", "station_area"]:
        df[f"{col}_id"] = df[col].astype(str).map(codes[col]).fillna(-1).astype(int)
    return df, codes


def model_frame(daily: pd.DataFrame, weather: pd.DataFrame, pollutant: str,
                with_target_lags: bool = False) -> pd.DataFrame:
    """Join one pollutant's daily values with weather and calendar features."""
    d = daily[daily["pollutant"] == pollutant].copy()
    w = add_weather_lags(weather)
    d = d.merge(w, on=["station", "date"], how="inner")
    d = add_calendar(d)
    if with_target_lags:
        d = add_target_lags(d)
    d["season"] = heating_season(d["date"])
    return d.reset_index(drop=True)
