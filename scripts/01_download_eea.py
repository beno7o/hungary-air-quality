"""Step 1: download Hungarian station data from the EEA into one tidy daily table.

Output: data/processed/hu_daily.parquet, one row per station, pollutant and day:
    country, station, station_type, station_area, lat, lon, pollutant, date, value, source

- Verified data (E1a), 2013 to last year: PM10 and PM2.5 are reported as daily
  values, NO2 as hourly values (averaged to days with >= 18 valid hours).
- Up-to-date data (E2a) for the current year, hourly, unverified.
Where both exist for the same day, the verified value wins.

Run from the project root:  .venv/Scripts/python scripts/01_download_eea.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq import eea  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "hu_daily.parquet"
POLLUTANTS = ["PM10", "PM2.5", "NO2"]


def collect(dataset: str) -> list[Path]:
    urls = []
    for pollutant in POLLUTANTS:
        for agg in ("day", "hour"):
            found = eea.list_files("HU", pollutant, dataset, agg)
            if found:
                print(f"  {dataset:8s} {pollutant:5s} {agg:4s}: {len(found)} files")
            urls += found
    return eea.download(sorted(set(urls)), RAW / "eea" / dataset)


def main():
    meta = eea.load_station_meta(RAW / "EEA_stations_meta_table.parquet")

    print("Listing and downloading files ...")
    frames = []
    for dataset in ("verified", "utd"):
        for path in collect(dataset):
            frames.append(eea.to_daily(eea.read_file(path)).assign(source=dataset))
    daily = pd.concat(frames, ignore_index=True)

    # Where verified and up-to-date data overlap, keep the verified value.
    daily["rank"] = daily["source"].map({"verified": 0, "utd": 1})
    daily = (
        daily.sort_values("rank")
        .drop_duplicates(["samplingpoint", "date"], keep="first")
        .drop(columns="rank")
    )
    # A station can run several instruments for one pollutant: average them.
    daily = daily.groupby(["station", "pollutant", "date", "source"], as_index=False)["value"].mean()

    daily = daily.merge(meta, on="station", how="left")
    missing = sorted(daily.loc[daily["country"].isna(), "station"].unique())
    if missing:
        print(f"  warning: {len(missing)} stations without metadata: {missing}")
    daily["country"] = "HU"

    cols = ["country", "station", "station_type", "station_area", "lat", "lon",
            "pollutant", "date", "value", "source"]
    daily = daily[cols].sort_values(["station", "pollutant", "date"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(OUT, index=False)

    print(f"\nSaved {len(daily):,} rows to {OUT.relative_to(ROOT)}")
    summary = daily.groupby(["pollutant", "source"]).agg(
        stations=("station", "nunique"), first=("date", "min"), last=("date", "max"), days=("value", "size")
    )
    print(summary.to_string())
    by_type = daily.drop_duplicates("station").groupby(["station_type", "station_area"], dropna=False).size()
    print("\nStations by type and area:\n" + by_type.to_string())


if __name__ == "__main__":
    main()
