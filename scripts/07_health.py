"""Step 7: deaths attributable to PM2.5 by county (EEA / WHO method).

Method (as used by the European Environment Agency):
- Outcome: all-cause deaths at age 30+ (Eurostat demo_r_magec3, by county = NUTS 3).
  The EEA uses natural-cause deaths, so all-cause deaths make this a slight overestimate.
- Exposure: annual mean PM2.5 per county from background stations. Counties without a
  PM2.5 monitor: PM10 x the measured PM2.5/PM10 ratio of that year; without any
  background monitor: the national background mean. The method is recorded per county.
- Risk: RR = 1.08 per 10 ug/m3 above 5 ug/m3 (WHO 2021 guideline level), 95 % CI 1.06-1.09.
  Attributable fraction AF = 1 - 1/RR(C); attributable deaths = AF x deaths.
- Scenarios: every county at most at the 2030 EU limit (10) or at the WHO guideline (5).
- Crisis winter: the weather-adjusted PM10 change of winter 2022/23 (from crisis.json)
  is turned into an annualised PM2.5 change and the deaths it would imply.

Output: docs/data/health.json
Run:    .venv/Scripts/python scripts/07_health.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "data" / "health.json"
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
GISCO = "https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_RG_20M_2021_4326_LEVL_3.geojson"
AGES_30PLUS = ["Y30-34", "Y35-39", "Y40-44", "Y45-49", "Y50-54", "Y55-59", "Y60-64", "Y65-69",
               "Y70-74", "Y75-79", "Y80-84", "Y85-89", "Y_GE90"]
RR = {"central": 1.08, "low": 1.06, "high": 1.09}
CUTOFF = 5.0


def cached(path: Path, url: str, params: dict | None = None) -> dict:
    if not path.exists():
        r = requests.get(url, params=params, timeout=300)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return json.loads(path.read_text(encoding="utf-8"))


def eurostat_by_county(dataset: str, ages: list[str]) -> pd.DataFrame:
    """Sum of the given age groups per Hungarian county and year (JSON-stat -> table)."""
    params = [("format", "JSON"), ("lang", "EN"), ("sex", "T"), ("unit", "NR"), ("sinceTimePeriod", "2018")]
    params += [("age", a) for a in ages]
    j = cached(RAW / "eurostat" / f"{dataset}_30plus.json", EUROSTAT + dataset, params)
    dims = j["id"]
    sizes = j["size"]
    index = {d: {v: k for k, v in j["dimension"][d]["category"]["index"].items()} for d in dims}
    rows = []
    for flat, value in j["value"].items():
        pos, rem = {}, int(flat)
        for d, s in zip(reversed(dims), reversed(sizes)):
            pos[d] = index[d][rem % s]
            rem //= s
        if pos["geo"].startswith("HU") and len(pos["geo"]) == 5 and pos["geo"] != "HUXXX":
            rows.append({"nuts": pos["geo"], "year": int(pos["time"]), "value": value})
    return pd.DataFrame(rows).groupby(["nuts", "year"], as_index=False)["value"].sum()


def point_in_polygon(lon: float, lat: float, rings: list) -> bool:
    inside = False
    for ring in rings:
        n = len(ring)
        for i in range(n):
            x1, y1 = ring[i][0], ring[i][1]
            x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
            if (y1 > lat) != (y2 > lat) and lon < (x2 - x1) * (lat - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside


def county_of(lon: float, lat: float, features: list) -> str | None:
    for f in features:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        if any(point_in_polygon(lon, lat, poly) for poly in polys):
            return f["properties"]["NUTS_ID"]
    return None


def attributable(deaths, conc, rr):
    beta = np.log(rr) / 10
    rel = np.exp(beta * np.clip(np.asarray(conc) - CUTOFF, 0, None))
    return np.asarray(deaths) * (1 - 1 / rel)


def main():
    geo = cached(RAW / "gisco" / "nuts3_2021.geojson", GISCO)
    counties = [f for f in geo["features"] if f["properties"]["CNTR_CODE"] == "HU"]
    names = {f["properties"]["NUTS_ID"]: f["properties"]["NAME_LATN"] for f in counties}

    deaths = eurostat_by_county("demo_r_magec3", AGES_30PLUS).rename(columns={"value": "deaths"})
    pop = eurostat_by_county("demo_r_pjangrp3", AGES_30PLUS).rename(columns={"value": "pop30"})

    # Annual means per background station (>= 75 % of days).
    d = pd.read_parquet(ROOT / "data" / "processed" / "hu_daily.parquet")
    d = d[(d["source"] == "verified") & (d["station_type"] == "background")]
    d["year"] = d["date"].dt.year
    ann = d.groupby(["station", "pollutant", "year"])["value"].agg(["mean", "count"]).reset_index()
    ann = ann[ann["count"] >= 274]
    st = d.drop_duplicates("station")[["station", "lat", "lon"]]
    st["nuts"] = [county_of(lo, la, counties) for lo, la in zip(st["lon"], st["lat"])]
    ann = ann.merge(st[["station", "nuts"]], on="station")

    years = sorted(set(deaths["year"]) & set(ann["year"]))
    rows = []
    for y in years:
        a = ann[ann["year"] == y]
        pm25 = a[a["pollutant"] == "PM2.5"].groupby("nuts")["mean"].mean()
        pm10 = a[a["pollutant"] == "PM10"].groupby("nuts")["mean"].mean()
        both = a.pivot_table(index="station", columns="pollutant", values="mean").dropna(subset=["PM10", "PM2.5"], how="any") \
            if {"PM10", "PM2.5"} <= set(a["pollutant"]) else pd.DataFrame()
        ratio = float((both["PM2.5"] / both["PM10"]).median()) if len(both) else 0.7
        national = float(pd.concat([pm25, pm10 * ratio]).groupby(level=0).first().mean())
        for nuts in names:
            if nuts in pm25:
                conc, how = pm25[nuts], "PM2.5 measured"
            elif nuts in pm10:
                conc, how = pm10[nuts] * ratio, f"PM10 x {ratio:.2f}"
            else:
                conc, how = national, "national background mean"
            rows.append({"nuts": nuts, "county": names[nuts], "year": y, "pm25": conc, "method": how, "ratio": ratio})
    expo = pd.DataFrame(rows).merge(deaths, on=["nuts", "year"]).merge(pop, on=["nuts", "year"], how="left")
    for k, rr in RR.items():
        expo[f"attr_{k}"] = attributable(expo["deaths"], expo["pm25"], rr)
    expo["attr_eu2030"] = attributable(expo["deaths"], np.minimum(expo["pm25"], 10), RR["central"])

    yearly = expo.groupby("year").agg(deaths=("deaths", "sum"), attr=("attr_central", "sum"), low=("attr_low", "sum"),
                                      high=("attr_high", "sum"), attr_eu2030=("attr_eu2030", "sum"))
    yearly["pop_weighted_pm25"] = expo.groupby("year").apply(lambda g: np.average(g["pm25"], weights=g["pop30"]))
    print("Deaths attributable to PM2.5 above 5 ug/m3 (age 30+), Hungary:")
    print(yearly.round(1).to_string())

    last = max(years)
    latest = expo[expo["year"] == last].sort_values("attr_central", ascending=False)
    print(f"\n{last} by county:")
    print(latest[["county", "pm25", "method", "deaths", "attr_central"]].round(1).to_string(index=False))

    # Crisis winter: weather-adjusted change -> annualised PM2.5 change -> deaths.
    crisis_out = None
    cpath = ROOT / "docs" / "data" / "crisis.json"
    if cpath.exists():
        c = json.loads(cpath.read_text())
        test = c.get("did", {}).get("placebo_test") or c["hu_pm10"]["placebo_test"]
        row = next(r for r in c["hu_pm10"]["by_season"] if r["season"] == 2022)
        pred = row["predicted"]
        d_log, sd = test["crisis"] - test["placebo_mean"], test["placebo_sd"]
        ratio_2022 = float(expo.loc[expo["year"] == 2022, "ratio"].iloc[0]) if 2022 in years else 0.7
        deaths_2022 = float(yearly.loc[2022, "deaths"]) if 2022 in yearly.index else float(yearly["deaths"].iloc[-1])
        out = {}
        for k, dl in {"central": d_log, "low": d_log - 1.96 * sd, "high": d_log + 1.96 * sd}.items():
            d_pm10 = pred * (np.exp(dl) - 1)              # winter-mean PM10 change, ug/m3
            d_pm25_year = d_pm10 * ratio_2022 * 182 / 365   # annualised PM2.5 change
            out[k] = {"winter_pm10_change": d_pm10, "annual_pm25_change": d_pm25_year,
                      "deaths": deaths_2022 * (1 - 1 / np.exp(np.log(RR["central"]) / 10 * d_pm25_year))}
        crisis_out = {"source": "difference-in-differences" if c.get("did") else "Hungary placebo test", **out}
        print("\nCrisis winter translated to deaths (central and 95 % range):")
        for k, v in out.items():
            print(f"  {k:7s}: winter PM10 {v['winter_pm10_change']:+.2f}, annual PM2.5 {v['annual_pm25_change']:+.2f}, "
                  f"deaths {v['deaths']:+.0f}")

    result = {
        "method": {"rr": RR, "cutoff": CUTOFF, "outcome": "all-cause deaths, age 30+ (Eurostat demo_r_magec3)"},
        "yearly": {int(y): {k: round(float(v), 1) for k, v in r.items()} for y, r in yearly.iterrows()},
        "latest_year": int(last),
        "counties": json.loads(latest[["nuts", "county", "pm25", "method", "deaths", "pop30", "attr_central",
                                       "attr_low", "attr_high", "attr_eu2030"]].round(1).to_json(orient="records")),
        "crisis": crisis_out,
    }
    OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
