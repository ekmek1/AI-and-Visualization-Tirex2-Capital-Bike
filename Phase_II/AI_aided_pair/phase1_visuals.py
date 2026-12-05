#!/usr/bin/env python3
"""
Phase I hourly profiles used by the article.

Inputs
  artifacts/phase2_deep/daily/daily_forecasts.parquet
  capital_hourly.csv   (holiday/weekend/weather-regime labels)

Outputs (artifacts/phase2_deep/insights/)
  phase1_hourly.csv          hour, all days
  phase1_hour_daytype.csv    day_type x hour
  phase1_dow.csv             day of week
  phase1_daytype.csv         weekday / weekend / holiday
  phase1_regime.csv          dry / rain / heavy rain / snow
  phase1_decile.csv          legacy actual-demand decile
  phase1_forecast_decile.csv forecast-decile calibration

This is a derived Phase I artifact, not a model run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("artifacts/phase2_deep/insights")
OUT.mkdir(parents=True, exist_ok=True)


def metrics(g: pd.DataFrame) -> pd.Series:
    actual = g["actual"].to_numpy(dtype=float)
    p50 = g["p50"].to_numpy(dtype=float)
    p10 = g["p10"].to_numpy(dtype=float)
    p90 = g["p90"].to_numpy(dtype=float)
    covered = (actual >= p10) & (actual <= p90)
    return pd.Series({
        "n": int(len(g)),
        "actual_mean": float(np.mean(actual)),
        "forecast_mean": float(np.mean(p50)),
        "bias": float(np.mean(actual - p50)),
        "mae": float(np.mean(np.abs(actual - p50))),
        "wape": float(np.sum(np.abs(actual - p50)) / max(1.0, np.sum(actual))),
        "coverage": float(np.mean(covered)),
    })


def main() -> None:
    fc = pd.read_parquet(
        "artifacts/phase2_deep/daily/daily_forecasts.parquet",
        columns=["timestamp", "hour", "dow", "actual", "p50", "p10", "p90"],
    )
    labels = pd.read_csv(
        "capital_hourly.csv",
        usecols=["timestamp", "is_holiday", "is_weekend", "weather_regime"],
    )
    df = fc.merge(labels, on="timestamp", how="left", validate="many_to_one")
    if len(df) != 55_440:
        raise ValueError(f"Expected 55,440 forecast rows, found {len(df)}")
    if df[["is_holiday", "is_weekend", "weather_regime"]].isna().any().any():
        raise ValueError("Phase I label merge produced missing values")
    if df["timestamp"].duplicated().any():
        raise ValueError("Phase I forecast timestamps are not unique")
    df["day_type"] = np.select(
        [df["is_holiday"] == 1, df["is_weekend"] == 1],
        ["holiday", "weekend"],
        default="weekday",
    )

    hourly = df.groupby("hour", as_index=False).apply(metrics, include_groups=False)
    hourly.to_csv(OUT / "phase1_hourly.csv", index=False)

    hour_day = (
        df.groupby(["day_type", "hour"], as_index=False)
        .apply(metrics, include_groups=False)
    )
    hour_day.to_csv(OUT / "phase1_hour_daytype.csv", index=False)

    dow = df.groupby("dow", as_index=False).apply(metrics, include_groups=False)
    dow["dow_name"] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow.to_csv(OUT / "phase1_dow.csv", index=False)

    daytype = df.groupby("day_type", as_index=False).apply(metrics, include_groups=False)
    daytype.to_csv(OUT / "phase1_daytype.csv", index=False)

    regime = df.groupby("weather_regime", as_index=False).apply(metrics, include_groups=False)
    regime.to_csv(OUT / "phase1_regime.csv", index=False)

    # Calibration by forecast decile: if the model were perfectly calibrated,
    # mean actual would equal mean forecast in every bin. Binning on actual
    # demand induces regression to the mean, so it is kept only as a legacy
    # diagnostic and is not the calibration panel in the article.
    df["forecast_decile"] = pd.qcut(df["p50"], 10, labels=False, duplicates="drop") + 1
    if df["forecast_decile"].nunique() != 10:
        raise ValueError("Forecast deciles did not produce 10 bins")
    fdec = (
        df.groupby("forecast_decile", as_index=False)
        .apply(metrics, include_groups=False)
    )
    fdec.to_csv(OUT / "phase1_forecast_decile.csv", index=False)

    df["demand_decile"] = pd.qcut(df["actual"], 10, labels=False, duplicates="drop") + 1
    if df["demand_decile"].nunique() != 10:
        raise ValueError("Actual-demand deciles did not produce 10 bins")
    dec = (
        df.groupby("demand_decile", as_index=False)
        .apply(metrics, include_groups=False)
    )
    dec.to_csv(OUT / "phase1_decile.csv", index=False)

    print("wrote Phase I profiles to", OUT)
    print(daytype[["day_type", "n", "wape", "bias", "coverage"]].round(3).to_string(index=False))
    print(regime[["weather_regime", "n", "wape", "bias", "coverage"]].round(3).to_string(index=False))
    print(dec[["demand_decile", "actual_mean", "forecast_mean", "bias", "coverage"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
