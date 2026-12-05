"""Daily live update: latest measurements + forecasts for today and the next two days.

Run by GitHub Actions every morning (see .github/workflows/daily.yml), or locally:
    .venv/Scripts/python scripts/live_forecast.py

1. Downloads this year's up-to-date (unverified) EEA data for Hungary and averages
   it to days (only complete days before today are used).
2. Gets weather for each station's grid cell from the Open-Meteo forecast API
   (past 10 days + 4 forecast days), aggregated exactly like the training data.
3. Forecasts today, tomorrow and the day after with the trained LightGBM models.
   Later days are forecast recursively: the forecast for today becomes
   "yesterday's value" for tomorrow.
4. Explains tomorrow's forecast per station with SHAP. The model works on
   log(1 + concentration), so each SHAP value is a multiplicative effect: a value
   of 0.2 means the feature pushes the forecast up by about 22 %.

Output: docs/data/live.json
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq import eea, features, weather  # noqa: E402

MODELS = ROOT / "models"
DOCS_DATA = ROOT / "docs" / "data"
RAW = ROOT / "data" / "raw"
POLLUTANTS = ["PM10", "PM2.5", "NO2"]
HORIZON = 3  # today, tomorrow, day after
RECENT_DAYS = 45

FEATURE_LABELS = {
    "t_mean": "Mean temperature", "t_min": "Minimum temperature", "t_max": "Maximum temperature",
    "t_range": "Day-night temperature range", "rh_mean": "Humidity", "precip": "Rain",
    "pressure": "Air pressure", "wind_mean": "Mean wind speed", "wind_min": "Calmest hour",
    "wind_u": "Wind from west/east", "wind_v": "Wind from south/north", "radiation": "Sunshine",
    "blh_mean": "Mixing-layer height", "blh_min": "Night-time mixing-layer height",
    "hdd": "Heating demand", "precip_prev": "Rain yesterday", "wind_mean_prev": "Wind yesterday",
    "t_mean_change": "Temperature change since yesterday", "hdd_3d": "Heating demand (3 days)",
    "doy_sin": "Time of year", "doy_cos": "Time of year", "dow": "Day of week", "weekend": "Weekend",
    "station_id": "Station", "station_type_id": "Station type", "station_area_id": "Station area",
    "y_lag1": "Yesterday's level", "y_lag2": "Level 2 days ago", "y_roll7": "Last week's average",
}


def recent_observations(today: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for pollutant in POLLUTANTS:
        urls = eea.list_files("HU", pollutant, "utd", "hour")
        for path in eea.download(urls, RAW / "eea" / "utd", overwrite=True):
            frames.append(eea.to_daily(eea.read_file(path)))
    obs = pd.concat(frames, ignore_index=True)
    obs = obs[obs["date"] < today]
    return obs.groupby(["station", "pollutant", "date"], as_index=False)["value"].mean()


def forecast_weather(stations: pd.DataFrame) -> pd.DataFrame:
    frames = []
    cells = sorted(set(zip(stations["cell_lat"], stations["cell_lon"])))
    for lat, lon in cells:
        params = {"latitude": lat, "longitude": lon, "past_days": 10, "forecast_days": 4,
                  "hourly": ",".join(weather.HOURLY_VARS), "timezone": weather.TIMEZONE}
        h = pd.DataFrame(weather._get(weather.FORECAST_URL, params, retries=4, timeout=60)["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        frames.append(weather.hourly_to_daily(h).assign(cell_lat=lat, cell_lon=lon))
    w = pd.concat(frames, ignore_index=True)
    return stations[["station", "cell_lat", "cell_lon"]].merge(w, on=["cell_lat", "cell_lon"])


def main():
    today = pd.Timestamp.now(tz="Europe/Budapest").tz_localize(None).normalize()
    meta_st = json.loads((DOCS_DATA / "stations.json").read_text(encoding="utf-8"))
    stations = pd.DataFrame(meta_st["stations"])
    stations[["cell_lat", "cell_lon"]] = [weather.snap(a, b) for a, b in zip(stations["lat"], stations["lon"])]

    print("Downloading recent measurements ...")
    obs = recent_observations(today)
    print("Downloading weather forecasts ...")
    wx = features.add_weather_lags(forecast_weather(stations))
    targets = [today + pd.Timedelta(days=k) for k in range(HORIZON)]

    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "today": today.strftime("%Y-%m-%d"), "stations": {}}

    for pollutant in POLLUTANTS:
        if not (MODELS / f"{pollutant}.txt").exists():
            print(f"  no model for {pollutant}, skipped")
            continue
        booster = lgb.Booster(model_file=str(MODELS / f"{pollutant}.txt"))
        meta = json.loads((MODELS / f"{pollutant}_meta.json").read_text())
        feats, codes, band = meta["features"], meta["codes"], meta["band_80"]
        explainer = shap.TreeExplainer(booster)
        o = obs[obs["pollutant"] == pollutant]

        for st in stations.itertuples():
            if st.station not in codes["station"]:
                continue  # no model history for this station and pollutant
            hist = o[o["station"] == st.station].set_index("date")["value"]
            hist = hist.reindex(pd.date_range(today - pd.Timedelta(days=RECENT_DAYS), today - pd.Timedelta(days=1)))
            if hist.iloc[-3:].isna().all():
                continue  # station has not reported recently
            series = hist.copy()
            fc = []
            for target in targets:
                row = wx[(wx["station"] == st.station) & (wx["date"] == target)].copy()
                if row.empty:
                    break
                row = features.add_calendar(row)
                row["station_id"] = codes["station"].get(st.station, -1)
                row["station_type_id"] = codes["station_type"].get(st.station_type, -1)
                row["station_area_id"] = codes["station_area"].get(st.station_area, -1)
                prev = series.reindex(pd.date_range(target - pd.Timedelta(days=7), target - pd.Timedelta(days=1)))
                row["y_lag1"], row["y_lag2"] = prev.iloc[-1], prev.iloc[-2]
                row["y_roll7"] = prev.mean() if prev.notna().sum() >= 4 else np.nan
                x = row[feats].astype(float)
                pred = float(np.expm1(booster.predict(x))[0])
                series.loc[target] = pred
                entry = {"date": target.strftime("%Y-%m-%d"), "value": round(pred, 1),
                         "low": round((1 + pred) * band["q10"] - 1, 1), "high": round((1 + pred) * band["q90"] - 1, 1)}
                if target == targets[1]:  # explain tomorrow's forecast
                    sv = explainer.shap_values(x)[0]
                    effects = {}
                    for f, v in zip(feats, sv):
                        label = FEATURE_LABELS.get(f, f)
                        effects[label] = effects.get(label, 0.0) + float(v)
                    top = sorted(effects.items(), key=lambda kv: -abs(kv[1]))[:6]
                    entry["drivers"] = [{"feature": k, "effect_pct": round(100 * (np.exp(v) - 1), 1)} for k, v in top]
                fc.append(entry)

            rec = out["stations"].setdefault(st.station, {})
            rec[pollutant] = {
                "recent": [{"date": d.strftime("%Y-%m-%d"), "value": None if pd.isna(v) else round(float(v), 1)}
                           for d, v in hist.items()],
                "forecast": fc,
            }

    DOCS_DATA.mkdir(parents=True, exist_ok=True)
    (DOCS_DATA / "live.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    n = sum(len(v) for v in out["stations"].values())
    print(f"Saved docs/data/live.json: {len(out['stations'])} stations, {n} station-pollutant forecasts")


if __name__ == "__main__":
    main()
