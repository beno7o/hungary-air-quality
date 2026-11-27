"""Step 5: did the 2022 energy-crisis winter make Hungarian air worse?

Analyses (see src/aq/normalise.py for the method):
  A. Hungary: weather-adjusted excess PM10 per heating season (Oct-Mar), forward-chaining.
     Seasons before 2022/23 are placebos; 2022/23 is the crisis winter; later seasons
     show whether anything persisted.
  B. Dose-response: the same split by station area (rural/suburban vs urban).
  C. Negative control: NO2 (mostly traffic) should show no crisis effect.
  D. Difference-in-differences vs Austria, Czechia, Slovakia (background stations),
     if data/processed/weather_neighbours.parquet exists.
  E. Validation (R2): NO2 drop in the spring 2020 COVID lockdown vs the same window
     in earlier years.
  F. Weather-normalised long-term trend (R1) for PM10 and NO2.

Output: docs/data/crisis.json (+ printed tables)
Run:    .venv/Scripts/python scripts/05_crisis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq import features, normalise  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "docs" / "data" / "crisis.json"
CRISIS = 2022
SEASONS = list(range(2018, 2025))  # 2018 = 2018/19 ... 2024 = 2024/25


def frame(daily, weather, pollutant, heating_only=True, background_only=False):
    df = features.model_frame(daily, weather, pollutant)
    if background_only:
        df = df[df["station_type"] == "background"]
    if heating_only:
        df = df[df["season"].notna() & (df["season"] >= 2015)]
    df, _ = features.encode_stations(df.reset_index(drop=True))
    return df


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.round(3).to_json(orient="records"))


def show(title, df, cols=("season", "observed", "predicted", "excess", "excess_pct", "stations")):
    print(f"\n{title}")
    keep = [c for c in df.columns if c in cols or c in ("country", "area_group")]
    print(df[keep].round(2).to_string(index=False))


def placebo_summary(res: pd.DataFrame, value: str = "log_ratio") -> dict:
    pre = res[res["season"] < CRISIS][value]
    crisis = res.loc[res["season"] == CRISIS, value]
    if crisis.empty or len(pre) < 2:
        return {}
    c = float(crisis.iloc[0])
    z = (c - pre.mean()) / pre.std(ddof=1)
    return {"crisis": c, "placebo_mean": float(pre.mean()), "placebo_sd": float(pre.std(ddof=1)),
            "z": float(z), "n_placebo": int(len(pre)),
            "crisis_minus_placebo_pct": float(100 * (np.exp(c - pre.mean()) - 1))}


def main():
    hu = pd.read_parquet(PROCESSED / "hu_daily.parquet")
    w_hu = pd.read_parquet(PROCESSED / "weather_hu.parquet")
    result = {}

    # A. Hungary, all stations.
    pm = frame(hu, w_hu, "PM10")
    a = normalise.seasonal_excess(pm, SEASONS)
    show("A. Hungary PM10, weather-adjusted excess per heating season", a)
    result["hu_pm10"] = {"by_season": records(a), "placebo_test": placebo_summary(a)}
    print("   placebo test:", {k: round(v, 3) for k, v in result["hu_pm10"]["placebo_test"].items()})

    # B. Dose-response by station area.
    pm["area_group"] = np.where(pm["station_area"].str.startswith("urban"), "urban", "suburban/rural")
    b = normalise.seasonal_excess(pm, SEASONS, group_cols=("area_group",))
    show("B. By station area", b)
    result["hu_pm10_by_area"] = {g: {"by_season": records(d), "placebo_test": placebo_summary(d)}
                                 for g, d in b.groupby("area_group")}

    # C. Negative control: NO2.
    no2 = frame(hu, w_hu, "NO2")
    c = normalise.seasonal_excess(no2, SEASONS)
    show("C. Negative control: Hungary NO2", c)
    result["hu_no2"] = {"by_season": records(c), "placebo_test": placebo_summary(c)}

    # B2. Within-Hungary contrast: suburban/rural minus urban, for PM10 and (as control) NO2.
    # Wood heating is more common outside city centres, so a crisis effect should make
    # suburban/rural stations worse relative to urban ones. NO2 should not show this.
    no2["area_group"] = np.where(no2["station_area"].str.startswith("urban"), "urban", "suburban/rural")
    b_no2 = normalise.seasonal_excess(no2, SEASONS, group_cols=("area_group",))
    result["within_hu_contrast"] = {}
    for name, tab in [("PM10", b), ("NO2", b_no2)]:
        piv = tab.pivot(index="season", columns="area_group", values="log_ratio")
        contrast = (piv["suburban/rural"] - piv["urban"]).dropna().rename("log_ratio").reset_index()
        test = placebo_summary(contrast)
        print(f"\nB2. {name}: suburban/rural minus urban (log ratio)")
        print(contrast.round(3).to_string(index=False))
        print("   placebo test:", {k: round(v, 3) for k, v in test.items()})
        result["within_hu_contrast"][name] = {"by_season": records(contrast), "placebo_test": test}

    # B3. Triple difference: the PM10 contrast minus the NO2 contrast. What is left is the
    # part of the suburban/rural-vs-urban shift that is specific to particles (wood smoke),
    # not shared with traffic.
    pm_c = pd.DataFrame(result["within_hu_contrast"]["PM10"]["by_season"]).set_index("season")["log_ratio"]
    no_c = pd.DataFrame(result["within_hu_contrast"]["NO2"]["by_season"]).set_index("season")["log_ratio"]
    triple = (pm_c - no_c).dropna().rename("log_ratio").reset_index()
    t_test = placebo_summary(triple)
    print("\nB3. Triple difference (PM10 contrast minus NO2 contrast)")
    print(triple.round(3).to_string(index=False))
    print("   placebo test:", {k: round(v, 3) for k, v in t_test.items()})
    result["triple_difference"] = {"by_season": records(triple), "placebo_test": t_test}

    # D. Difference-in-differences vs neighbours (background stations).
    wn_path = PROCESSED / "weather_neighbours.parquet"
    if wn_path.exists():
        eu = pd.read_parquet(PROCESSED / "eu_daily.parquet")
        w_nb = pd.read_parquet(wn_path)
        excess = {"HU": normalise.seasonal_excess(frame(hu, w_hu, "PM10", background_only=True), SEASONS)}
        for cc in ["AT", "CZ", "SK"]:
            d = frame(eu[eu["country"] == cc], w_nb, "PM10", background_only=True)
            if d.empty:
                continue
            excess[cc] = normalise.seasonal_excess(d, [s for s in SEASONS if s <= CRISIS])
        table = pd.concat([d.assign(country=cc) for cc, d in excess.items()], ignore_index=True)
        show("D. Background PM10 excess by country", table)
        pivot = table.pivot(index="season", columns="country", values="log_ratio")
        nb = [c for c in pivot.columns if c != "HU"]
        did = (pivot["HU"] - pivot[nb].mean(axis=1)).dropna().rename("log_ratio").reset_index()
        did_test = placebo_summary(did)
        print("\n   DiD (HU minus neighbours, log ratio):")
        print(did.round(3).to_string(index=False))
        print("   placebo test:", {k: round(v, 3) for k, v in did_test.items()})
        result["did"] = {"by_country": records(table), "hu_minus_neighbours": records(did),
                         "placebo_test": did_test, "neighbours": nb}
    else:
        print("\nD. skipped: run scripts/03_weather.py neighbours first")

    # E. COVID lockdown validation: NO2, 16 March - 31 May, each year vs model trained on earlier data.
    no2_all = frame(hu, w_hu, "NO2", heating_only=False)
    cols = normalise._available(no2_all, normalise.BASE_FEATURES)
    rows = []
    for year in [2017, 2018, 2019, 2020, 2021]:
        start, end = pd.Timestamp(f"{year}-03-16"), pd.Timestamp(f"{year}-05-31")
        train = no2_all[no2_all["date"] < start]
        test = no2_all[(no2_all["date"] >= start) & (no2_all["date"] <= end)].copy()
        model = normalise.fit(train, cols)
        test["pred"] = model.predict(test)
        for grp, g in [("all", test), ("traffic", test[test["station_type"] == "traffic"])]:
            rows.append({"year": year, "stations": grp, "observed": g["value"].mean(), "predicted": g["pred"].mean(),
                         "excess_pct": 100 * (g["value"].mean() / g["pred"].mean() - 1)})
    e = pd.DataFrame(rows)
    print("\nE. COVID check: NO2 16 Mar - 31 May vs weather-based expectation (2020 = lockdown)")
    print(e.round(1).to_string(index=False))
    result["covid_no2"] = records(e)

    # F. Weather-normalised trends (all months).
    trends = {}
    for pollutant in ["PM10", "NO2"]:
        df = frame(hu, w_hu, pollutant, heating_only=False)
        df = df[df["date"] < "2026-01-01"]
        n = normalise.normalised_trend(df, n_draws=30)
        yearly = n.groupby(n["date"].dt.year)[["value", "normalised"]].mean().round(2)
        trends[pollutant] = {int(k): v for k, v in yearly.to_dict("index").items()}
        print(f"\nF. {pollutant} yearly mean: raw vs weather-normalised")
        print(yearly.to_string())
    result["trends"] = trends

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
