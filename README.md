# Hungary Air Quality: live forecasts and the 2022 energy-crisis winter

Homework #4 for **AI in Practice** (BME MSc, 2026): *Air quality in Hungarian cities*.

**Live dashboard:** https://beno7o.github.io/hungary-air-quality/

The project has two parts:

1. **A live dashboard** of PM10, PM2.5 and NO₂ at Hungary's official monitoring stations, with a
   next-day forecaster (LightGBM) whose forecasts are explained with SHAP. It was updated twice a
   day through GitHub Actions from 28 November to 16 December 2026 (see *Status* below).
2. **A research question.** In summer 2022 Hungary limited its subsidised gas price to average
   consumption, loosened logging rules and encouraged heating with wood. *Did winter 2022/23 air
   get worse once the weather is taken into account?* And what does Hungary's PM2.5 cost in health?

## Status

The course is finished, so the automatic updates were switched off on 16 December 2026. The
dashboard stays online and shows the forecast from that day. To refresh it, run the *Daily
forecast* workflow by hand from the Actions tab. Early in a new year this may fail until the
EEA's up-to-date dataset has a few days of data.

## Results

Final run on 28 November 2026 (numbers from `docs/data/*.json`).

| Question | Result |
| --- | --- |
| Next-day forecast error vs persistence (tomorrow = today), 2019–2025 out of sample | PM10 **−32 %** (MAE 4.3 vs 6.4 µg/m³) · PM2.5 **−29 %** · NO₂ **−40 %** |
| PM10 warnings (> 50 µg/m³): critical success index | model 0.45 vs persistence 0.33 |
| Did winter 2022/23 PM10 rise beyond weather and trend? (Hungary alone) | **No.** Measured was 12 % *below* the weather-based expectation, 8 % below what earlier winters would suggest (z = −1.3) |
| Same, compared with Austria, Czechia and Slovakia (difference-in-differences) | **+2.5 %** relative to the neighbours (z = +0.6): within normal year-to-year variation |
| Did suburban/rural stations fare worse than urban ones in 2022/23? | Yes for PM10 (+10 %, z = +4.0), but also for traffic NO₂ (+7 %, z = +2.6) |
| Wood-smoke-specific part (triple difference: PM10 contrast minus NO₂ contrast) | **+2.7 %** (z = +0.8): no wood-smoke-specific signal |
| Method check: NO₂ during the spring 2020 COVID lockdown | **−21 %** vs expectation (traffic stations −25 %); same weeks 2017–2019: −6 % to +3 % |
| Weather-normalised trend 2015 → 2025 | PM10 26.1 → 18.4 µg/m³ (−29 %) · NO₂ 22.4 → 15.4 µg/m³ (−31 %) |
| Deaths attributable to PM2.5 above the WHO guideline, 2024 (age 30+) | **≈ 6,910** (95 % range 5,269–7,711); ≈ 2,150 avoidable if no county exceeded the 2030 EU limit |
| The crisis-winter estimate in deaths | +239 (95 % range −470 to +998): indistinguishable from zero |
| Stations above the 2030 EU annual limits (2025) | PM2.5: 14 of 15 · PM10: 9 of 24 · NO₂: 5 of 19 |

**In short:** once weather is taken into account, there is no sign that the 2022 energy-crisis
winter made Hungary's air worse, nationally or relative to its neighbours. Suburban and rural
stations did lose ground on urban ones that winter, but NO₂ (which wood burning hardly affects)
shifted the same way, so the shift points to cities getting cleaner (for example less traffic or
gas burning) rather than to more wood smoke. The method passes its check: it finds the known 2020 lockdown
drop in NO₂. The bigger health story is the steady background: about 7,000 deaths a year are
attributable to PM2.5, and almost every PM2.5 station is above the 2030 EU limit.

## How it works

```
EEA Download API ──► 01_download_eea.py ──► hu_daily.parquet ─┐
Zenodo EEA product ─► 02_comparison_data.py ─► eu_daily.parquet ┤
Open-Meteo ERA5 ───► 03_weather.py ──────────► weather_*.parquet ┤
                                                                ├─► 04_forecast.py  ─► models/, forecast_eval.json, shap_*.json
                                                                ├─► 05_crisis.py    ─► crisis.json
                                                                ├─► 06_export.py    ─► annual.json
Eurostat + GISCO ──► 07_health.py ───────────────────────────────┴─► health.json
GitHub Actions (by hand): live_forecast.py ─► live.json ─► docs/ (GitHub Pages)
```

### Forecaster (`scripts/04_forecast.py`)
- One global **LightGBM** model per pollutant for all stations. Inputs: the target day's weather
  (temperature, humidity, rain, pressure, wind, sunshine, mixing-layer height), yesterday's
  weather, calendar, station, and the last days' measurements. Trained on log(1 + concentration)
  with an L1 loss.
- **Rolling-origin validation:** each year from 2019 on is forecast by a model trained only on
  earlier years. Compared with **persistence** (tomorrow = today) and **climatology** (the
  station's usual level for that time of year). Threshold days are scored as warnings with POD,
  FAR and CSI.
- **SHAP** (TreeExplainer) explains every forecast. Because the target is on a log scale, each
  SHAP value is a multiplicative push, shown as a percentage. SHAP explains the model, not causes.
- **Uncertainty:** an 80 % band from the 10th and 90th percentiles of the out-of-sample
  observed/forecast ratio.
- **Caveat:** training uses observed (ERA5) weather, while the live forecast uses weather
  forecasts, so live accuracy is somewhat lower than the validation scores.

### Energy-crisis study (`scripts/05_crisis.py`, `src/aq/normalise.py`)
- **Weather normalisation** (Grange et al., 2018, *ACP* 18, 6223–6239): a model learns
  concentrations from weather, season and station.
- **Forward-chaining counterfactual:** for each heating season (Oct–Mar), train on earlier seasons
  only, predict the season from its actual weather; excess = measured vs predicted.
- **Placebo winters** (2018/19–2021/22) show how large that excess is by chance. They are
  predicted the same way, so a tree model's flat extrapolation of the downward trend biases them
  in the same direction as the crisis winter.
- **Difference-in-differences** against Austria, Czechia and Slovakia (background stations).
- **Negative control:** NO₂, which comes mostly from traffic, should not respond to wood burning.
- **Dose-response:** a real effect should be larger at suburban and rural stations. A **triple
  difference** (rural−urban gap for PM10 minus the same gap for NO₂) separates wood smoke from
  anything that shifts all pollutants at rural stations.
- **Method check:** the same approach must detect the known NO₂ drop in the spring 2020 lockdown.
- **Back-transformation:** predictions on the log scale are corrected with Duan's smearing
  estimator, so predicted means are not biased low.

### Health impact (`scripts/07_health.py`)
- The EEA / WHO method: all-cause deaths at age 30+ (Eurostat, by county), relative risk 1.08 per
  10 µg/m³ PM2.5 above 5 µg/m³ (95 % CI 1.06–1.09).
- Exposure comes from background stations. Counties without a PM2.5 monitor use PM10 × the
  measured PM2.5/PM10 ratio; counties without any background monitor use the national background
  mean. The method is shown for each county.
- Scenarios: every county at the 2030 EU limit (10 µg/m³).

## Data sources

| Data | Source | Notes |
| --- | --- | --- |
| Hungarian measurements | [EEA Air Quality Download Service](https://eeadmz1-downloads-webapp.azurewebsites.net/) | Verified daily PM 2013–2025, hourly NO₂; up-to-date data for the current year |
| Neighbouring countries | [EEA in-situ station data, Zenodo 17085064](https://zenodo.org/records/17085064) | Daily, 2015–2023; also the station metadata (type, area, coordinates) |
| Weather | [Open-Meteo](https://open-meteo.com/) (ERA5 reanalysis, forecast API) | Per 0.25° grid cell |
| Deaths and population | [Eurostat](https://ec.europa.eu/eurostat) `demo_r_magec3`, `demo_r_pjangrp3` | Age 30+, by county (NUTS 3) |
| County boundaries | [GISCO NUTS 2021](https://gisco-services.ec.europa.eu/distribution/v2/nuts/) | |
| Station names | [OpenStreetMap Nominatim](https://nominatim.openstreetmap.org/) | © OpenStreetMap contributors |
| Thresholds | WHO 2021 Air Quality Guidelines; Directive (EU) 2024/2881 | Hungarian smog-alert levels for PM10: 75 / 100 µg/m³ |

## Reproduce

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows; use .venv/bin/python elsewhere
.venv/Scripts/python scripts/01_download_eea.py
.venv/Scripts/python scripts/02_comparison_data.py
.venv/Scripts/python scripts/03_weather.py hu
.venv/Scripts/python scripts/03_weather.py neighbours
.venv/Scripts/python scripts/00_stations.py
.venv/Scripts/python scripts/04_forecast.py
.venv/Scripts/python scripts/05_crisis.py
.venv/Scripts/python scripts/06_export.py
.venv/Scripts/python scripts/07_health.py
.venv/Scripts/python scripts/live_forecast.py
.venv/Scripts/python -m http.server 8765 --directory docs   # then open http://localhost:8765
```

Weather downloads are throttled to stay within Open-Meteo's free tier and cached per grid cell,
so they can be stopped and resumed. The neighbouring countries need a second day's budget.
The weather history ends on a fixed date (`HU_END` in `scripts/03_weather.py`) so the cache stays
valid from one day to the next; the live forecast takes recent weather from the forecast API.

## Limitations

- Weather normalisation removes the weather, not every other change in winter 2022/23 (traffic
  after COVID, gas saving, other countries' own crises). The placebo winters, the comparison
  countries and the NO₂ control address this partly, not completely.
- The comparison countries come from a product built on unverified data (it agrees with
  Hungary's verified data at r = 0.98–1.00, but that check covers Hungary only).
- The health estimate uses all-cause deaths (the EEA uses natural-cause deaths) and few PM2.5
  monitors; seven counties have no background monitor. 2020–2021 include COVID-19 deaths.
- The live forecast uses unverified measurements and weather forecasts.
- Only four placebo winters (2018/19–2021/22) estimate the chance variation, so the z-values
  are rough guides, not exact p-values (with 3 degrees of freedom, |t| > 3.2 would be needed
  for p < 0.05).

## Experiences and lessons learned

### Tools
- **Claude Code** (desktop app, agent mode) for brainstorming the topic, exploring the data
  APIs, writing the pipeline and the dashboard, and debugging. Planning notes were kept in Notion.

### Key prompts
- Collecting and ranking homework ideas against my research background (ecology, health), then
  "Let's do #4 – tell me what directions we can go".
- Choosing the *Research* package (energy-crisis winter + health impact) over the alternatives
  (smog warning, ragweed/ecology, spatial exposure).
- "Keep working, what's next" – letting the agent check data access before writing any model code.

### What went wrong and had to be fixed
- **The EEA API returns incomplete file lists** if several pollutants are requested at once, or
  if a verified-data request reaches into the current year (24 instead of 32 PM10 stations).
  Found by comparing file counts across request variants.
- **Hungary reports verified PM10/PM2.5 as daily values**, so hourly requests returned nothing.
- **Austrian and Czech files can't be matched to stations** through the API, and the EEA's
  metadata site was down; the comparison countries switched to the Zenodo copy, which was first
  checked against the verified Hungarian data.
- **Open-Meteo's free-tier limits** (10,000 call units per day) meant throttled, cached downloads
  and spreading the neighbours over a second day.
- **A fake "−38 %" winter.** The first full run showed winter 2023/24 far cleaner than its weather
  predicted, for PM10 *and* NO₂ alike, which pointed to the inputs, not the air. Two causes:
  Open-Meteo's ERA5 archive has no mixing-layer height for January–June 2024 (the model then
  learned from rows where it was missing), and the default archive endpoint silently mixes
  ERA5 with other reanalyses. Fixed by requesting `models=era5` only, re-downloading everything,
  and filling the gap with a model trained on the other weather variables (checked on a hidden
  half-year: R² 0.85). Lesson: when two unrelated pollutants move together, suspect the data.
- **Back-transformation bias:** averaging predictions from a log-scale model underestimated the
  means; fixed with Duan's smearing factor.
- **A chart that disagreed with its own table.** The crisis chart showed winter 2018/19 at −2.5 %
  while the table said +3.8 %. The chart used the mean of *daily* log ratios, which sits about
  5 % below the ratio of the means (Jensen's inequality). The tests were unaffected (every winter
  is shifted alike), but the labels were wrong; switched to log(mean measured / mean expected).
- **The daily job failed now and then.** Two of the first six scheduled runs failed after about
  six minutes: one slow answer from the EEA or Open-Meteo server hit the 5-minute timeout, and
  the EEA calls had no retry. Fixed with retries and backoff on every download, plus a second
  daily run as a backup.
- **Small things:** a helper script named `inspect.py` shadowed Python's built-in module; the
  Windows console could not print Hungarian characters; the browser kept an old `app.js`
  (fixed with versioned asset URLs); the dot-plot axis lost its station labels because the ticks
  fell on half-steps.

### Personal reflection
- **What I did by hand:** I set the goal at the start, mapped out the possible directions and
  chose the one that interested me most. Most of my time went into this, and into working out
  how to bring in the class material.
- I enjoyed building an application with AI around an environmental question, and seeing it end
  up as a fully interactive site. Even though it is simple, it shows how easily an application
  like this can be built today.
- I liked how the project brought together the API integrations and other elements we learned
  in class.
