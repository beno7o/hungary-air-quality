"""Step 2: daily data for Hungary and its comparison countries (2015-2023).

The EEA download API cannot map Austrian and Czech sampling points to stations
(its metadata service was down on 2026-11-27), so the cross-country comparison uses
the Zenodo product "EEA Air Quality In-Situ Measurement Station Data" (v3,
https://zenodo.org/records/17085064): daily means per station with station codes,
type and area. Days with less than 75 % hourly coverage are dropped, so gap-filled
values are not used.

Output: data/processed/eu_daily.parquet
    country, station, station_type, station_area, lat, lon, pollutant, date, value

Run from the project root:  .venv/Scripts/python scripts/02_comparison_data.py
"""

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "zenodo" / "eu_daily_2015_2023.parquet"
OUT = ROOT / "data" / "processed" / "eu_daily.parquet"
HU_EEA = ROOT / "data" / "processed" / "hu_daily.parquet"

COUNTRIES = ["HU", "AT", "SK", "CZ"]
POLLUTANTS = ["PM10", "PM2.5", "NO2"]
MIN_COVERAGE = 0.75


def main():
    cols = ["Air.Quality.Station.EoI.Code", "year", "doy", "Countrycode", "Station.Type",
            "Station.Area", "Longitude", "Latitude"]
    cols += POLLUTANTS + [f"cov.day.{p}" for p in POLLUTANTS]
    t = pq.read_table(SRC, columns=cols, filters=[("Countrycode", "in", COUNTRIES)])
    wide = t.to_pandas()

    wide["date"] = pd.to_datetime(wide["year"].astype(int).astype(str), format="%Y") + pd.to_timedelta(
        wide["doy"].astype(int) - 1, unit="D"
    )
    frames = []
    for p in POLLUTANTS:
        ok = wide[f"cov.day.{p}"] >= MIN_COVERAGE
        f = wide.loc[ok & wide[p].notna(), ["Air.Quality.Station.EoI.Code", "Countrycode", "Station.Type",
                                             "Station.Area", "Longitude", "Latitude", "date", p]]
        frames.append(f.rename(columns={p: "value"}).assign(pollutant=p))
    tidy = pd.concat(frames, ignore_index=True).rename(
        columns={"Air.Quality.Station.EoI.Code": "station", "Countrycode": "country", "Station.Type": "station_type",
                 "Station.Area": "station_area", "Longitude": "lon", "Latitude": "lat"}
    )
    tidy = tidy[["country", "station", "station_type", "station_area", "lat", "lon", "pollutant", "date", "value"]]
    tidy = tidy.sort_values(["country", "station", "pollutant", "date"]).reset_index(drop=True)
    tidy.to_parquet(OUT, index=False)
    print(f"Saved {len(tidy):,} rows to {OUT.relative_to(ROOT)}\n")
    print(tidy.groupby(["country", "pollutant"]).agg(stations=("station", "nunique"),
                                                     first=("date", "min"), last=("date", "max")).to_string())

    # Consistency check: Zenodo (built from unverified data) vs official verified EEA data for Hungary.
    hu = pd.read_parquet(HU_EEA)
    hu = hu[(hu["source"] == "verified") & (hu["date"] <= "2023-12-31")]
    z = tidy[tidy["country"] == "HU"]
    m = z.merge(hu, on=["station", "pollutant", "date"], suffixes=("_zen", "_eea"))
    print("\nZenodo vs verified EEA, Hungary 2015-2023 (matching station-days):")
    for p, g in m.groupby("pollutant"):
        r = g["value_zen"].corr(g["value_eea"])
        bias = (g["value_zen"] - g["value_eea"]).mean()
        print(f"  {p:5s}: {len(g):7,d} days, {g['station'].nunique()} stations, r = {r:.3f}, mean diff = {bias:+.2f} ug/m3")


if __name__ == "__main__":
    main()
