"""Station list for the dashboard: code, readable place name, type, area, coordinates.

Place names come from OpenStreetMap's Nominatim reverse geocoder (one request per
station, at most one per second, as its usage policy asks). The result is committed
as docs/data/stations.json, so this only needs to run once.

Run:  .venv/Scripts/python scripts/00_stations.py
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "stations.json"
NOMINATIM = "https://nominatim.openstreetmap.org/reverse"
HEADERS = {"User-Agent": "hu-air-quality-student-project/0.1"}


def place_name(lat: float, lon: float) -> str:
    # Hungarian place names keep their accents (English mode returns "Gyor" for Győr).
    params = {"lat": lat, "lon": lon, "format": "jsonv2", "zoom": 16, "accept-language": "hu"}
    for attempt in range(4):
        r = requests.get(NOMINATIM, params=params, headers=HEADERS, timeout=60)
        if r.status_code < 500:
            break
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    a = r.json().get("address", {})
    town = a.get("city") or a.get("town") or a.get("village") or a.get("municipality") or a.get("county", "")
    part = a.get("city_district") or a.get("suburb") or a.get("quarter") or a.get("road") or ""
    return f"{town}, {part}" if part and part != town else town


def main():
    d = pd.read_parquet(ROOT / "data" / "processed" / "hu_daily.parquet")
    old = {}
    if OUT.exists():
        old = {s["station"]: s["name"] for s in json.loads(OUT.read_text(encoding="utf-8"))["stations"]}
    rows = []
    for st, g in d.groupby("station"):
        first = g.iloc[0]
        name = old.get(st)
        if not name:
            name = place_name(first["lat"], first["lon"])
            time.sleep(1.1)
        rows.append({
            "station": st, "name": name,
            "station_type": first["station_type"], "station_area": first["station_area"],
            "lat": round(float(first["lat"]), 5), "lon": round(float(first["lon"]), 5),
            "pollutants": sorted(g["pollutant"].unique().tolist()),
            "first": g["date"].min().strftime("%Y-%m-%d"), "last": g["date"].max().strftime("%Y-%m-%d"),
        })
        print(f"{st}: {name} ({first['station_type']}, {first['station_area']})")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": "EEA station metadata; names (c) OpenStreetMap contributors",
                               "stations": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(rows)} stations to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
