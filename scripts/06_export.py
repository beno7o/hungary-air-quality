"""Step 6: export static summaries for the dashboard.

Output: docs/data/annual.json
    Annual mean per station and pollutant (only years with >= 75 % of days measured),
    plus the national average of stations, for the "distance to the 2030 limits" view.

Run:  .venv/Scripts/python scripts/06_export.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "annual.json"

LIMITS = {  # ug/m3, annual means
    "PM10": {"who_2021": 15, "eu_now": 40, "eu_2030": 20},
    "PM2.5": {"who_2021": 5, "eu_now": 25, "eu_2030": 10},
    "NO2": {"who_2021": 10, "eu_now": 40, "eu_2030": 20},
}


def main():
    d = pd.read_parquet(ROOT / "data" / "processed" / "hu_daily.parquet")
    d = d[(d["source"] == "verified") & (d["date"] >= "2013-01-01")]
    d["year"] = d["date"].dt.year
    g = d.groupby(["pollutant", "station", "year"])["value"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= 274]  # 75 % of days

    out = {"limits": LIMITS, "pollutants": {}}
    for pollutant, gp in g.groupby("pollutant"):
        stations = {
            st: {int(r.year): round(r.mean, 1) for r in gs.itertuples()}
            for st, gs in gp.groupby("station")
        }
        national = gp.groupby("year")["mean"].agg(["mean", "count"]).round(1)
        out["pollutants"][pollutant] = {
            "stations": stations,
            "national": {int(y): {"mean": r["mean"], "stations": int(r["count"])} for y, r in national.iterrows()},
        }
        last = int(gp["year"].max())
        latest = gp[gp["year"] == last]
        over = (latest["mean"] > LIMITS[pollutant]["eu_2030"]).sum()
        print(f"{pollutant}: {last}: {len(latest)} stations, {over} above the 2030 EU annual limit "
              f"({LIMITS[pollutant]['eu_2030']}), {(latest['mean'] > LIMITS[pollutant]['who_2021']).sum()} above WHO")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
