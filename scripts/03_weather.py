"""Step 3: daily ERA5 weather for every station's grid cell.

    .venv/Scripts/python scripts/03_weather.py hu          # Hungary, 2015 to a few days ago
    .venv/Scripts/python scripts/03_weather.py neighbours  # AT/SK/CZ background stations, heating seasons only

Output: data/processed/weather_<group>.parquet with one row per station and day.
Downloads are cached per grid cell in data/raw/weather/, so the script can be
stopped and resumed without spending API calls twice.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq import weather  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "raw" / "weather"


HU_END = "2026-11-21"  # last day of ERA5 history used for training
MAX_CELLS_PER_COUNTRY = 22  # keeps the neighbours within one day's free API budget (~7,300 call units)


def stations_for(group: str) -> pd.DataFrame:
    if group == "hu":
        d = pd.read_parquet(PROCESSED / "hu_daily.parquet")
        return d.drop_duplicates("station")[["station", "lat", "lon"]].reset_index(drop=True)
    d = pd.read_parquet(PROCESSED / "eu_daily.parquet")
    d = d[(d["country"] != "HU") & (d["station_type"] == "background") & (d["pollutant"] == "PM10")]
    # Keep the grid cells with the most station-days of data, at most 30 per country.
    st = d.groupby(["country", "station", "lat", "lon"], as_index=False).size()
    st[["cell_lat", "cell_lon"]] = [weather.snap(a, b) for a, b in zip(st["lat"], st["lon"])]
    cell_rank = (st.groupby(["country", "cell_lat", "cell_lon"])["size"].sum().reset_index()
                 .sort_values("size", ascending=False).groupby("country").head(MAX_CELLS_PER_COUNTRY))
    st = st.merge(cell_rank[["cell_lat", "cell_lon"]], on=["cell_lat", "cell_lon"])
    return st[["station", "lat", "lon"]].reset_index(drop=True)


def periods_for(group: str) -> list[tuple[str, str]]:
    if group == "hu":
        # Fixed end date so the training data is reproducible and the per-cell cache
        # stays valid (the live forecast gets recent weather from the forecast API).
        return [("2015-01-01", HU_END)]
    # Heating seasons (October-March) 2015/16 ... 2023/24 for the cross-country comparison.
    return [(f"{y}-10-01", f"{y + 1}-03-31") for y in range(2015, 2023)] + [("2023-10-01", "2023-12-31")]


def main(group: str):
    st = stations_for(group)
    st[["cell_lat", "cell_lon"]] = [weather.snap(a, b) for a, b in zip(st["lat"], st["lon"])]
    cells = sorted(set(zip(st["cell_lat"], st["cell_lon"])))
    periods = periods_for(group)
    total = sum(weather.call_units(s, e, len(weather.HOURLY_VARS)) for s, e in periods) * len(cells)
    print(f"{group}: {len(st)} stations in {len(cells)} grid cells, {len(periods)} period(s), ~{total:,.0f} call units")

    w = weather.era5_daily_for_cells(cells, periods, CACHE)

    # Accuracy check for the boundary-layer-height gap filling: hide Jan-Jun 2023
    # (where the true values exist), fill it, compare.
    test = (w["date"] >= "2023-01-01") & (w["date"] <= "2023-06-30")
    if test.any() and w.loc[test, "blh_mean"].notna().all():
        hidden = w.copy()
        hidden.loc[test, ["blh_mean", "blh_min"]] = np.nan
        filled = weather.fill_blh_gaps(hidden)
        for col in ["blh_mean", "blh_min"]:
            y, p = w.loc[test, col], filled.loc[test, col]
            r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            print(f"  gap-filling check (hidden Jan-Jun 2023): {col} R2 = {r2:.2f}, MAE = {(y - p).abs().mean():.0f} m")
    w = weather.fill_blh_gaps(w)
    print(f"  filled {int(w['blh_imputed'].sum()):,} cell-days of missing boundary-layer height")

    out = st.merge(w, on=["cell_lat", "cell_lon"]).drop(columns=["lat", "lon"])
    path = PROCESSED / f"weather_{group}.parquet"
    out.to_parquet(path, index=False)
    print(f"Saved {len(out):,} rows to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "hu")
