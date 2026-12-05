"""Download station measurements from the EEA Air Quality Download Service.

API docs: https://eeadmz1-downloads-api-appservice.azurewebsites.net/swagger/index.html

How the service works (checked 2026-11-27):
- POST /ParquetFile/urls returns a CSV list of Parquet URLs, one file per sampling point
  (one instrument at one station measuring one pollutant).
- dataset 1 = "up-to-date" (E2a): unverified, current year only, updated hourly.
- dataset 2 = verified (E1a): officially validated data, 2013 to last year.
- Hungary reports verified PM10 and PM2.5 as DAILY values (aggregationType="day");
  NO2 and O3 are hourly. The date filter in the request does not restrict the file
  list, so every file contains the full history of its sampling point.

Validity codes: 1, 2, 3 = valid (2/3 = below detection limit); -1, -99 = not valid.
Verification codes: 1 = verified, 2 = preliminary verified, 3 = not verified.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://eeadmz1-downloads-api-appservice.azurewebsites.net"
POLLUTANT_CODES = {"PM10": 5, "PM2.5": 6001, "NO2": 8, "O3": 7}
CODE_TO_POLLUTANT = {v: k for k, v in POLLUTANT_CODES.items()}
DATASETS = {"utd": 1, "verified": 2}
STATION_META_URL = (
    "https://zenodo.org/api/records/17085064/files/EEA_stations_meta_table.parquet/content"
)

_SPO_RE = re.compile(r"SPO-([A-Z]{2}[0-9A-Z]+?)_(\d{5})_")


def _request(method: str, url: str, attempts: int = 4, timeout: int = 120, **kwargs) -> requests.Response:
    """HTTP request with retries. The EEA service sometimes hangs or returns 5xx for a
    few minutes; without retries one slow answer failed the daily job."""
    for attempt in range(attempts):
        try:
            r = requests.request(method, url, timeout=timeout, **kwargs)
            if r.status_code < 500:
                r.raise_for_status()
                return r
            error: Exception = requests.HTTPError(f"server error {r.status_code}")
        except (requests.ConnectionError, requests.Timeout) as e:
            error = e
        if attempt < attempts - 1:
            wait = 30 * 2 ** attempt
            print(f"    EEA request failed ({error}); retrying in {wait} s ...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"EEA request failed {attempts} times: {url}") from error


def _pollutant_uri(name: str) -> str:
    return f"http://dd.eionet.europa.eu/vocabulary/aq/pollutant/{POLLUTANT_CODES[name]}"


def list_files(country: str, pollutant: str, dataset: str, agg: str) -> list[str]:
    """Return Parquet URLs for one country, pollutant, dataset and aggregation.

    Ask for one pollutant at a time: with several pollutants in one request the
    service returns an incomplete list. Date ranges must stay inside what the
    dataset covers: the up-to-date set only answers for the current year, and a
    verified request that reaches into the current year silently loses files
    (checked 2026-11-27: 24 instead of 32 PM10 files for Hungary).
    """
    today = pd.Timestamp.now(tz="UTC").normalize()
    if dataset == "utd":
        start, end = f"{today.year}-01-01T00:00:00Z", today.strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        start, end = "2013-01-01T00:00:00Z", f"{today.year - 1}-12-31T23:59:59Z"
    body = {
        "countries": [country],
        "cities": [],
        "pollutants": [_pollutant_uri(pollutant)],
        "dataset": DATASETS[dataset],
        "source": "API",
        "dateTimeStart": start,
        "dateTimeEnd": end,
        "aggregationType": agg,
        "email": "",
    }
    r = _request("POST", f"{API}/ParquetFile/urls", json=body)
    text = r.content.decode("utf-8-sig")
    return [line.strip() for line in text.splitlines() if line.startswith("http")]


def station_code(url_or_name: str) -> str:
    """'.../SPO-HU0002R_00005_100.parquet' -> 'HU0002R'.

    Only Hungary (and some other countries) embed the station code in the file
    name; Austria and Czechia use their own sampling-point IDs.
    """
    m = _SPO_RE.search(url_or_name)
    if not m:
        raise ValueError(f"Cannot parse station code from {url_or_name!r}")
    return m.group(1)


def download(urls: list[str], dest: Path, overwrite: bool = False, workers: int = 8) -> list[Path]:
    """Download files in parallel into dest (keeps the original file names)."""
    dest.mkdir(parents=True, exist_ok=True)

    def fetch(url: str) -> Path:
        path = dest / url.rsplit("/", 1)[-1]
        if path.exists() and not overwrite:
            return path
        r = _request("GET", url, timeout=300)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return path

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fetch, urls))


def read_file(path: Path) -> pd.DataFrame:
    """Read one sampling-point file into a tidy frame; invalid values become NaN."""
    d = pd.read_parquet(path)
    value = pd.to_numeric(d["Value"], errors="coerce").astype("float64")
    value = value.where((d["Validity"] > 0) & (value >= 0))
    return pd.DataFrame(
        {
            "samplingpoint": d["Samplingpoint"].astype(str),
            "station": station_code(path.name),
            "pollutant": d["Pollutant"].map(CODE_TO_POLLUTANT),
            "start": pd.to_datetime(d["Start"]),
            "agg": d["AggType"].astype(str),
            "value": value,
            "verification": d["Verification"].astype("int8"),
        }
    )


def to_daily(df: pd.DataFrame, min_hours: int = 18) -> pd.DataFrame:
    """Aggregate a tidy frame to daily means per sampling point.

    Hourly series need at least `min_hours` valid hours (75 % coverage, the usual
    EU rule); rows that are already daily are passed through.
    """
    daily_rows = df[df["agg"] == "day"].assign(date=lambda x: x["start"].dt.normalize())
    daily_rows = daily_rows[["samplingpoint", "station", "pollutant", "date", "value"]]

    hourly = df[df["agg"] == "hour"].assign(date=lambda x: x["start"].dt.normalize())
    g = hourly.groupby(["samplingpoint", "station", "pollutant", "date"], observed=True)["value"]
    agg = g.agg(["mean", "count"]).reset_index()
    agg = agg[agg["count"] >= min_hours].rename(columns={"mean": "value"}).drop(columns="count")

    out = pd.concat([daily_rows, agg], ignore_index=True).dropna(subset=["value"])
    return out


def load_station_meta(path: Path) -> pd.DataFrame:
    """Station metadata (type, area, coordinates), downloaded once from Zenodo."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(STATION_META_URL, timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
    m = pd.read_parquet(path)
    m = m.rename(
        columns={
            "Air.Quality.Station.EoI.Code": "station",
            "Countrycode": "country",
            "Station.Type": "station_type",
            "Station.Area": "station_area",
            "Longitude": "lon",
            "Latitude": "lat",
        }
    )
    for c in ["station", "country", "station_type", "station_area"]:
        m[c] = m[c].astype(str)
    return m


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
