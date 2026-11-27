"""Step 4: next-day forecaster with rolling-origin validation, baselines and SHAP.

For each test year Y (2019 ... last full year) the model is trained only on years
before Y and evaluated on Y, so it never sees the future. It is compared with two
baselines: persistence ("tomorrow = today") and climatology (station average for
that time of year).

Inputs on the target day use ERA5 *observed* weather ("perfect prognosis"); the
operational forecaster uses weather *forecasts* instead (see the README for the
effect on accuracy).

Outputs:
    data/processed/forecast_cv_<pollutant>.parquet   out-of-sample predictions
    docs/data/forecast_eval.json                     metrics for the dashboard
    models/<pollutant>.txt                           final LightGBM model (all data)
    models/<pollutant>_meta.json                     feature list and station codes
    docs/data/shap_<pollutant>.json                  global feature importance (mean |SHAP|)

Run:  .venv/Scripts/python scripts/04_forecast.py
"""

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aq import evaluate, features  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
DOCS_DATA = ROOT / "docs" / "data"

POLLUTANTS = {"PM10": [50, 75], "PM2.5": [15, 25], "NO2": [25, 50]}  # thresholds for warning scores
FEATURES = (features.WEATHER_COLS + features.WEATHER_LAG_COLS + features.CALENDAR_COLS
            + features.STATION_COLS + features.TARGET_LAG_COLS)
PARAMS = dict(objective="regression_l1", learning_rate=0.05, num_leaves=63, min_child_samples=40,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              n_estimators=600, verbose=-1)


def fit(train: pd.DataFrame) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(**PARAMS)
    # Train on log(1 + y): pollution is right-skewed, errors are closer to multiplicative.
    model.fit(train[FEATURES], np.log1p(train["value"]),
              categorical_feature=["station_id", "station_type_id", "station_area_id"])
    return model


def predict(model, df: pd.DataFrame) -> np.ndarray:
    return np.expm1(model.predict(df[FEATURES]))


def main():
    daily = pd.read_parquet(PROCESSED / "hu_daily.parquet")
    weather = pd.read_parquet(PROCESSED / "weather_hu.parquet")
    MODELS.mkdir(exist_ok=True)
    report = {}

    for pollutant, thresholds in POLLUTANTS.items():
        df = features.model_frame(daily, weather, pollutant, with_target_lags=True)
        df, codes = features.encode_stations(df)
        df = df.dropna(subset=["y_lag1"]).reset_index(drop=True)
        df["year"] = df["date"].dt.year
        last_full_year = int(df.loc[df["date"].dt.month == 12, "year"].max())
        test_years = [y for y in range(2019, last_full_year + 1) if (df["year"] < y).sum() > 5000]
        print(f"\n{pollutant}: {len(df):,} station-days, {df['station'].nunique()} stations, test years {test_years}")
        if not test_years:
            print("  skipped: not enough history for rolling-origin validation")
            continue

        cv = []
        for year in test_years:
            train, test = df[df["year"] < year], df[df["year"] == year].copy()
            model = fit(train)
            test["pred_model"] = predict(model, test)
            test["pred_persistence"] = test["y_lag1"]
            test["pred_climatology"] = evaluate.climatology(train, test)
            cv.append(test)
        cv = pd.concat(cv, ignore_index=True).dropna(subset=["pred_climatology"])
        cv[["station", "date", "value", "pred_model", "pred_persistence", "pred_climatology"]].to_parquet(
            PROCESSED / f"forecast_cv_{pollutant}.parquet", index=False)

        y = cv["value"].to_numpy()
        scores = {name: evaluate.regression_scores(y, cv[f"pred_{name}"].to_numpy())
                  for name in ["model", "persistence", "climatology"]}
        for name in ["persistence", "climatology"]:
            scores["model"][f"skill_vs_{name}"] = evaluate.skill(scores["model"]["mae"], scores[name]["mae"])
        warn = {name: [evaluate.exceedance_scores(y, cv[f"pred_{name}"].to_numpy(), t) for t in thresholds]
                for name in ["model", "persistence"]}
        by_year = (cv.assign(err_m=(cv.pred_model - cv.value).abs(), err_p=(cv.pred_persistence - cv.value).abs())
                   .groupby(cv["date"].dt.year)[["err_m", "err_p"]].mean().round(2))
        report[pollutant] = {"scores": scores, "warnings": warn,
                             "mae_by_year": {int(k): v for k, v in by_year.to_dict("index").items()}}

        print(pd.DataFrame(scores).T[["n", "mae", "rmse", "bias", "r2"]].round(3).to_string())
        print(f"  skill vs persistence: {scores['model']['skill_vs_persistence']:.3f}, "
              f"vs climatology: {scores['model']['skill_vs_climatology']:.3f}")
        for t in warn["model"]:
            p = next(w for w in warn["persistence"] if w["threshold"] == t["threshold"])
            print(f"  > {t['threshold']}: events {t['events']}, model POD {t['pod']:.2f} FAR {t['far']:.2f} "
                  f"CSI {t['csi']:.2f} | persistence CSI {p['csi']:.2f}")

        # Final model on all data, plus global SHAP importance on a sample.
        final = fit(df)
        final.booster_.save_model(str(MODELS / f"{pollutant}.txt"))
        # 80 % prediction band from out-of-sample errors: observed/predicted ratio quantiles.
        ratio = (1 + cv["value"]) / (1 + cv["pred_model"])
        band = {"q10": float(ratio.quantile(0.10)), "q90": float(ratio.quantile(0.90))}
        report[pollutant]["band_80"] = band
        (MODELS / f"{pollutant}_meta.json").write_text(json.dumps(
            {"features": FEATURES, "codes": codes, "band_80": band}, indent=2))
        sample = df.sample(min(5000, len(df)), random_state=0)
        sv = shap.TreeExplainer(final.booster_).shap_values(sample[FEATURES])
        imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
        DOCS_DATA.mkdir(parents=True, exist_ok=True)
        (DOCS_DATA / f"shap_{pollutant}.json").write_text(json.dumps(
            {"pollutant": pollutant, "unit": "log(1+ug/m3)", "mean_abs_shap": imp.round(4).to_dict()}, indent=2))
        print("  top SHAP features:", ", ".join(imp.index[:6]))

    (DOCS_DATA / "forecast_eval.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved metrics to {(DOCS_DATA / 'forecast_eval.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
