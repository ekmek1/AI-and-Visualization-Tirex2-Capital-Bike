#!/usr/bin/env python3
"""
build_article.py
================
Build a self-contained, Distill-style interactive article from the verified
Phase II artifacts.

Inputs   artifacts/phase2_deep/**  (produced by phase2_deep_analysis.py)
Sources  article/template.html, article/styles.css, article/app.js
Output   article/index.html       (CSS + JS + data inlined; no server, no CDN)

Usage:
    python build_article.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DEEP = Path("artifacts/phase2_deep")
ART = Path("article")
OUT = ART / "index.html"


def need(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `python phase2_deep_analysis.py --stage all` first."
        )
    return path


def csv(rel: str, **kw) -> pd.DataFrame:
    return pd.read_csv(need(DEEP / rel), **kw)


def parquet(rel: str) -> pd.DataFrame:
    return pd.read_parquet(need(DEEP / rel))


def r(x, nd=2):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return round(v, nd)


# ---------------------------------------------------------------------------
# 1. Hero: a sample of forecast windows with all quantiles
# ---------------------------------------------------------------------------
def build_hero() -> dict:
    windows = parquet("daily/daily_windows.parquet")
    hourly = parquet("daily/daily_forecasts.parquet")

    presets = {
        "storm": int(windows.nlargest(1, "total_precip_mm").window_idx.iloc[0]),
        "worst": int(windows.nlargest(1, "mae").window_idx.iloc[0]),
        "best": int(windows.nsmallest(1, "mae").window_idx.iloc[0]),
        "under": int(windows.nlargest(1, "bias").window_idx.iloc[0]),
    }
    picks = list(dict.fromkeys(
        list(presets.values()) + list(windows.window_idx.to_numpy()[::9])
    ))

    out = []
    for idx in picks:
        w = hourly[hourly.window_idx == idx].sort_values("horizon_step")
        if len(w) != 168:
            continue
        meta = windows[windows.window_idx == idx].iloc[0]
        out.append({
            "idx": int(idx),
            "start": str(meta.forecast_start),
            "bias": r(meta.bias, 1),
            "mae": r(meta.mae, 1),
            "rain": r(meta.total_precip_mm, 1),
            "temp": r(meta.mean_temp, 1),
            "actual": [r(v, 1) for v in w.actual],
            "p10": [r(v, 1) for v in w.p10],
            "p50": [r(v, 1) for v in w.p50],
            "p90": [r(v, 1) for v in w.p90],
            "precip": [r(v, 2) for v in w.precip],
        })
    return {"windows": out, "presets": presets}


# ---------------------------------------------------------------------------
# 2. Context audit
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 3. Probes + occlusion
# ---------------------------------------------------------------------------
def build_representation() -> dict:
    p = csv("daily/patch_probe_scores.csv")
    layers = ["input_patch_embedding", "stack.1", "stack.3", "stack.5",
              "stack.7", "stack.9", "stack.11"]
    series = {}
    for target in ["weekend_frac", "is_weekend_patch", "is_rainy_patch", "mean_temp", "rain_mm"]:
        sub = p[p.target == target].set_index("layer").reindex(layers)
        series[target] = [r(v, 3) for v in sub.score]

    occ = csv("causal/occlusion_summary.csv")
    strata = ["heavy_rain_counterfactual", "monday_rush_underprediction",
              "severe_overprediction", "well_predicted_baseline"]
    variants = ["temp_zero", "temp_plus_5c", "precip_zero", "holiday_zero"]
    matrix = {v: [] for v in variants}
    for s in strata:
        for v in variants:
            row = occ[(occ.stratum == s) & (occ.variant == v)]
            matrix[v].append(r(row.delta_p50_mean.iloc[0], 2) if len(row) else None)
    occ_mean = {
        v: r(np.nanmean([x for x in matrix[v] if x is not None]), 2)
        for v in variants
    }
    return {"layers": layers, "series": series, "strata": strata,
            "variants": variants, "occlusion": matrix, "occlusionMean": occ_mean}


# ---------------------------------------------------------------------------
# 4. Rain: dose, frequency, target spectral
# ---------------------------------------------------------------------------
def build_rain() -> dict:
    dose = csv("causal/covariate_dose_response.csv")
    pdp = csv("iml/pdp_summary.csv")
    pdp = pdp[pdp.feature == "precip"].sort_values("level")
    freq = csv("causal/covariate_frequency_response.csv")
    spec = csv("causal/spectral_response.csv")
    emp = csv("behavior/empirical_dose_response.csv")
    curve = csv("behavior/empirical_dose_curve.csv")

    def norm(channel):
        sub = freq[freq.channel == channel].sort_values("period_hours")
        base = float(sub.loc[sub.period_hours == 168, "amplitude_mean"].iloc[0])
        return {
            "T": [int(t) for t in sub.period_hours],
            "gain": [r(v / base, 3) for v in sub.amplitude_mean],
            "sd": [r(v / base, 3) for v in sub.amplitude_sd],
        }

    return {
        "dose": {
            "level": [r(v, 1) for v in dose.level],
            "model": [r(v, 2) for v in dose.delta_p50_mean],
        },
        "pdp": {
            "level": [r(v, 1) for v in pdp.level],
            "model": [r(v, 2) for v in pdp.pdp],
            "se": [r(float(sd) / (40 ** 0.5), 3) for sd in pdp.sd],
        },
        "dataSlope": r(emp.estimate.iloc[0], 2),
        "dataSe": r(emp.std_error.iloc[0], 2),
        "observed": {
            "x": [r(v, 2) for v in curve.x],
            "drop": [r(v, 1) for v in curve["drop"]],
            "lo": [r(v, 1) for v in curve.ci_lo],
            "hi": [r(v, 1) for v in curve.ci_hi],
            "n": [int(v) for v in curve.n],
            "label": [str(v) for v in curve.bin],
        },
        "freq": {"precip": norm("precip"), "temp": norm("temp")},
        "target": {
            "T": [int(t) for t in spec.period_hours],
            "gain": [r(g, 3) for g in spec.gain],
        },
    }


# ---------------------------------------------------------------------------
# 5. Patching + attention
# ---------------------------------------------------------------------------
def build_causal() -> dict:
    pat = csv("causal/patching_summary.csv")
    layers = sorted(pat.layer.unique())
    strata = ["heavy_rain_counterfactual", "monday_rush_underprediction",
              "severe_overprediction", "well_predicted_baseline"]
    rec, delta = {}, {}
    for s in strata:
        sub = pat[pat.stratum == s].set_index("layer").reindex(layers)
        rec[s] = [r(v, 3) for v in sub.recovery]
        delta[s] = [r(v, 3) for v in sub.delta]

    att = parquet("daily/daily_attention.parquet")
    att_layers = ["stack.1", "stack.3", "stack.5", "stack.7", "stack.9", "stack.11"]
    channels = ["attn_to_rides_started", "attn_to_humidity", "attn_to_temp",
                "attn_to_precip", "attn_to_is_holiday"]
    mean = {c.replace("attn_to_", ""): [] for c in channels}
    for layer in att_layers:
        sub = att[att.layer == layer]
        for c in channels:
            mean[c.replace("attn_to_", "")].append(r(sub[c].mean(), 3))

    detail = csv("causal/attention_detail.csv")
    meta = csv("causal/attention_detail_windows.csv")
    det_layers = ["stack.1", "stack.3", "stack.5", "stack.7", "stack.9", "stack.11"]
    variates = ["rides_started", "humidity", "temp", "precip", "is_holiday"]
    matrices = {}
    for win in meta.window_idx:
        matrices[str(int(win))] = {}
        for layer in det_layers:
            sub = detail[(detail.window_idx == win) & (detail.layer == layer)]
            m = np.zeros((4, 5, 5), dtype=float)
            for row in sub.itertuples():
                qi = variates.index(row.query)
                ki = variates.index(row.key)
                m[int(row.head), qi, ki] = row.weight
            matrices[str(int(win))][layer] = [[[r(v, 3) for v in row] for row in head]
                                             for head in m]

    target_detail = (
        detail[detail["query"] == "rides_started"]
        .groupby(["layer", "key"]).weight.mean().unstack()
    )
    detail_mean = {
        k: [r(target_detail.loc[l, k], 3) for l in det_layers]
        for k in variates
    }

    return {
        "patching": {
            "layers": [int(l) for l in layers], "strata": strata,
            "recovery": rec, "delta": delta,
            "cells": [str(pat[pat.layer == l].cell.iloc[0]) for l in layers],
        },
        "attention": {
            "layers": att_layers,
            "channels": ["rides_started", "humidity", "temp", "precip", "is_holiday"],
            "mean": mean,
            "detailMean": detail_mean,
            "detailLayers": det_layers,
            "variates": variates,
            "windows": [{
                "idx": int(m.window_idx),
                "start": str(m.forecast_start),
                "rain": r(m.total_precip_mm, 1),
                "temp": r(m.mean_temp, 1),
                "mae": r(m.mae, 1),
                "bias": r(m.bias, 1),
            } for m in meta.itertuples()],
            "matrices": matrices,
        },
    }


# ---------------------------------------------------------------------------
# 6. EM vs k-means
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 6b. TiRex-only latent projection (no EM labels in the article payload)
# ---------------------------------------------------------------------------
def build_latent() -> dict:
    assign = csv("emmeans/emmeans_assignments.csv")
    meta = csv("emmeans/emmeans_window_meta.csv").sort_values("window_idx")
    selected = csv("emmeans/emmeans_selected.csv")
    ks = dict(zip(selected.layer, selected.k))
    layers = ["stack.5", "stack.9", "stack.11"]
    points = {}
    for layer in layers:
        k = int(ks[layer])
        sub = assign[(assign.layer == layer) & (assign.k == k)].sort_values("window_idx")
        points[layer] = [[r(x, 2), r(y, 2)] for x, y in zip(sub.pc1, sub.pc2)]
    return {
        "layers": layers,
        "points": points,
        "meta": [{
            "stratum": m.stratum,
            "season": int(m.season),
            "bias": r(m.bias, 1),
            "mae": r(m.mae, 1),
            "temp": r(m.mean_temp, 1),
            "rain": r(m.total_precip_mm, 1),
        } for m in meta.itertuples()],
    }


# ---------------------------------------------------------------------------
# 7. Behaviour
# ---------------------------------------------------------------------------
def build_behavior() -> dict:
    wh = csv("behavior/behavior_weekend_hour.csv")
    precip = csv("behavior/behavior_by_precip.csv")
    temp = csv("behavior/behavior_by_temp.csv")
    mon = csv("behavior/behavior_monday_by_start_dow.csv")
    off = csv("daily/offset_adjusted_profile.csv")
    test = csv("daily/offset_test.csv").set_index("metric").value
    return {
        "weekendHour": [{
            "weekend": int(w.weekend), "hour": int(w.hour),
            "bias": r(w.bias, 1), "mae": r(w.mae, 1),
            "coverage": r(w.coverage80, 3),
        } for w in wh.itertuples()],
        "precip": [{
            "bin": str(p.precip_bin), "n": int(p.n), "bias": r(p.bias, 1),
            "mae": r(p.mae, 1), "coverage": r(p.coverage80, 3),
            "neg": r(p.p10_negative, 3),
        } for p in precip.itertuples()],
        "temp": [{
            "bin": str(t.temp_bin), "n": int(t.n), "bias": r(t.bias, 1),
            "mae": r(t.mae, 1), "coverage": r(t.coverage80, 3),
        } for t in temp.itertuples()],
        "monday": [{
            "dow": int(m.start_dow), "n": int(m.n),
            "mean": r(m.mean_residual, 1), "sem": r(m.sem, 1),
        } for m in mon.itertuples()],
        "offset": [{"i": int(o.offset), "mae": r(o.hour_adjusted_mae, 1)}
                   for o in off.itertuples()],
        "offsetTest": {
            "dr2": r(test.loc["delta_r2_offset_given_hour"], 5),
            "p": r(test.loc["p_value_permutation"], 3),
            "n": int(test.loc["n_observations"]),
        },
    }


# ---------------------------------------------------------------------------
# 7b. Phase I hourly profiles (derived by phase1_visuals.py)
# ---------------------------------------------------------------------------
def build_phase1() -> dict:
    hourly = csv("insights/phase1_hourly.csv")
    hour_day = csv("insights/phase1_hour_daytype.csv")
    dow = csv("insights/phase1_dow.csv")
    daytype = csv("insights/phase1_daytype.csv")
    regime = csv("insights/phase1_regime.csv")
    decile = csv("insights/phase1_decile.csv")
    fdecile = csv("insights/phase1_forecast_decile.csv")

    def row(r):
        return {
            "n": int(r.n),
            "actual": r.actual_mean,
            "forecast": r.forecast_mean,
            "bias": r.bias,
            "mae": r.mae,
            "wape": r.wape,
            "coverage": r.coverage,
        }

    return {
        "hourly": [{"hour": int(r.hour), **row(r)} for r in hourly.itertuples()],
        "hourDay": [{"day_type": str(r.day_type), "hour": int(r.hour), **row(r)}
                    for r in hour_day.itertuples()],
        "dow": [{"dow": int(r.dow), "name": str(r.dow_name), **row(r)}
                for r in dow.sort_values("dow").itertuples()],
        "daytype": [{"day_type": str(r.day_type), **row(r)} for r in daytype.itertuples()],
        "regime": [{"regime": str(r.weather_regime), **row(r)} for r in regime.itertuples()],
        "decile": [{"decile": int(r.demand_decile), **row(r)} for r in decile.itertuples()],
        "forecastDecile": [{"decile": int(r.forecast_decile), **row(r)} for r in fdecile.itertuples()],
    }


# ---------------------------------------------------------------------------
# 8. IML explanations (PDP / ICE / interaction / Shapley)
# ---------------------------------------------------------------------------
def build_iml() -> dict:
    ice = csv("iml/ice_pdp.csv")
    pdp = csv("iml/pdp_summary.csv")
    surface = csv("iml/pdp_2d_mean.csv", index_col=0)
    hstat = csv("iml/interaction_hstat.csv")
    shap = csv("iml/shapley_values.csv")
    shap_sum = csv("iml/shapley_summary.csv")
    extra_ice = csv("iml/ice_pdp_extra.csv")
    extra_pdp = csv("iml/pdp_extra_summary.csv")

    def feature_block(source_ice, source_pdp, feature):
        sub = source_ice[source_ice.feature == feature]
        levels = sorted(sub.level.unique())
        windows = sorted(sub.block_id.unique())
        matrix = []
        for wid in windows:
            row = sub[sub.block_id == wid].set_index("level").reindex(levels)
            matrix.append([r(v, 2) for v in row.delta])
        p = source_pdp[source_pdp.feature == feature].sort_values("level")
        # ALE on the fixed intervention grid: average local differences between
        # adjacent levels across windows, then cumulate and centre.
        mat = np.asarray(matrix, dtype=float)
        local = np.diff(mat, axis=1)
        ale = np.r_[0.0, np.nancumsum(np.nanmean(local, axis=0))]
        ale = ale - np.nanmean(ale)
        return {
            "levels": [r(v, 1) for v in levels],
            "ice": matrix,
            "pdp": [r(v, 2) for v in p.pdp],
            "q10": [r(v, 2) for v in p.q10],
            "q90": [r(v, 2) for v in p.q90],
            "ale": [r(v, 2) for v in ale],
            "flat": bool(np.nanmax(np.abs(p.pdp.to_numpy())) < 0.01),
        }

    features = {
        feature: feature_block(ice, pdp, feature)
        for feature in ["precip", "temp"]
    }
    features.update({
        feature: feature_block(extra_ice, extra_pdp, feature)
        for feature in ["holiday", "humidity"]
    })

    shap_rows = []
    for b in shap_sum.branch:
        sub = shap[shap.branch == b]
        shap_rows.append({
            "branch": b,
            "mean_abs": r(shap_sum.loc[shap_sum.branch == b, "mean_abs_phi"].iloc[0], 2),
            "share": r(shap_sum.loc[shap_sum.branch == b, "share_abs"].iloc[0], 3),
            "by_stratum": {
                s: r(sub[sub.stratum == s].phi.mean(), 2)
                for s in sub.stratum.unique()
            },
            "phis": [r(v, 2) for v in sub.phi],
        })

    shap_windows = []
    for (stratum, block_id, end), sub in shap.groupby(
            ["stratum", "block_id", "end"], sort=False):
        phis = {row.branch: r(row.phi, 2) for row in sub.itertuples()}
        shap_windows.append({
            "stratum": str(stratum),
            "block_id": int(block_id),
            "end": int(end),
            "baseline": r(sub.v_none.iloc[0], 2),
            "final": r(sub.v_all.iloc[0], 2),
            "phi": phis,
        })

    return {
        "features": features,
        "windows": shap_windows,
        "surface": {
            "temp": [r(v, 1) for v in surface.index],
            "precip": [r(v, 1) for v in surface.columns],
            "values": [[r(v, 2) for v in row] for row in surface.to_numpy()],
            "h2": r(hstat.h2.iloc[0], 4),
        },
        "shapley": shap_rows,
    }


# ---------------------------------------------------------------------------
# 9. xLSTM internals
# ---------------------------------------------------------------------------
def build_xlstm() -> dict:
    summary = csv("xlstm/xlstm_summary.csv")
    forget = csv("xlstm/xlstm_forget_profiles.csv")
    state = csv("xlstm/xlstm_state_profiles.csv")
    shock = csv("xlstm/xlstm_shock.csv")

    g = summary.groupby(["block", "cell"]).agg(
        forget=("forget_mean", "mean"),
        horizon=("effective_horizon_hours", "mean"),
        state=("state_mean", "mean"),
    ).reset_index()

    blocks = []
    for b in g.block:
        row = g[g.block == b].iloc[0]
        blocks.append({
            "block": int(b), "cell": row.cell,
            "forget": r(row.forget, 3),
            "horizon": r(row.horizon, 0),
            "state": r(row.state, 1),
        })

    windows = ["storm", "dry"]
    forget_prof, state_prof = {}, {}
    for w in windows:
        forget_prof[w] = []
        state_prof[w] = []
        for b in range(12):
            sub_f = forget[(forget.window == w) & (forget.block == b)].sort_values("token")
            sub_s = state[(state.window == w) & (state.block == b)].sort_values("token")
            forget_prof[w].append([r(v, 3) for v in sub_f.forget])
            state_prof[w].append([r(v, 2) for v in sub_s.state_norm])

    shock_prof = {}
    for w in windows:
        shock_prof[w] = {}
        for b in [0, 1, 8, 9]:
            sub = shock[(shock.window == w) & (shock.block == b)].sort_values("token")
            shock_prof[w][str(b)] = [r(v, 3) for v in sub.delta_norm]

    state_windows = ["storm", "dry", "worst", "best"]
    state_by_block = {}
    for w in state_windows:
        state_by_block[w] = []
        for b in range(12):
            sub = state[(state.window == w) & (state.block == b)]
            state_by_block[w].append(r(sub.state_norm.mean(), 2))

    return {
        "blocks": blocks,
        "forgetProfiles": forget_prof,
        "stateProfiles": state_prof,
        "stateByBlock": state_by_block,
        "stateWindows": state_windows,
        "shock": shock_prof,
        "variantLabels": {
            "storm": "storm window (197 mm)",
            "dry": "dry window (4.5 mm)",
            "worst": "worst error window",
            "best": "best error window",
        },
    }


# ---------------------------------------------------------------------------
# 11. Explorer: 25 windows with forecasts + full internal profiles
# ---------------------------------------------------------------------------
def build_explorer() -> dict:
    idx = csv("xlstm/window_index.csv")
    gates = csv("xlstm/window_gates.csv")
    state = csv("xlstm/window_state.csv")
    shock = csv("xlstm/window_shock.csv")
    fc = parquet("daily/daily_forecasts.parquet")
    att_detail = csv("causal/attention_detail.csv")
    att_windows = set(att_detail.window_idx.unique())

    windows = []
    for row in idx.itertuples():
        f = fc[fc.window_idx == row.window_idx].sort_values("horizon_step")
        g = gates[gates.window_idx == row.window_idx]
        s = state[state.window_idx == row.window_idx]
        sh = shock[shock.window_idx == row.window_idx]
        gmat = [[0.0] * 74 for _ in range(12)]
        smat = [[0.0] * 74 for _ in range(12)]
        hmat = [[0.0] * 74 for _ in range(12)]
        for gr in g.itertuples():
            gmat[int(gr.block)][int(gr.token)] = gr.forget
        for sr in s.itertuples():
            smat[int(sr.block)][int(sr.token)] = sr.state_norm
        for hr in sh.itertuples():
            hmat[int(hr.block)][int(hr.token)] = hr.delta_norm
        windows.append({
            "idx": int(row.window_idx),
            "start": str(row.forecast_start),
            "regime": row.regime,
            "errorTag": row.error_tag,
            "season": int(row.season),
            "startDow": int(row.start_dow),
            "bias": r(row.bias, 1),
            "mae": r(row.mae, 1),
            "rain": r(row.rain, 1),
            "temp": r(row.temp, 1),
            "p10neg": int(row.p10_negative_hours),
            "actual": [r(v, 1) for v in f.actual],
            "p10": [r(v, 1) for v in f.p10],
            "p50": [r(v, 1) for v in f.p50],
            "p90": [r(v, 1) for v in f.p90],
            "precip": [r(v, 1) for v in f.precip],
            "gates": [[r(v, 3) for v in arr] for arr in gmat],
            "state": [[r(v, 2) for v in arr] for arr in smat],
            "shock": [[r(v, 3) for v in arr] for arr in hmat],
            "hasAttention": bool(row.window_idx in att_windows),
        })

    return {
        "windows": windows,
        "blocks": [{"block": b, "cell": "mLSTM" if b % 2 == 0 else "sLSTM"}
                   for b in range(12)],
    }


# ---------------------------------------------------------------------------
# 12. Insights: calendar template, confidence, holidays, error memory
# ---------------------------------------------------------------------------
def build_insights() -> dict:
    r2 = csv("insights/calendar_weather_r2.csv")
    w = csv("insights/width_vs_demand.csv")
    dw = parquet("daily/daily_windows.parquet")[["window_idx", "total_precip_mm"]]
    w = w.merge(dw, on="window_idx", how="left")
    w["regime"] = np.where(w.total_precip_mm >= 20, "storm",
                           np.where(w.total_precip_mm < 1, "dry", "mixed"))
    calib = csv("insights/calibration_by_precip.csv")
    hol = csv("insights/holidays.csv")
    hol = hol[hol.n_days >= 4].sort_values("bias")
    ac = csv("insights/residual_autocorrelation.csv")
    shrink = csv("insights/shrinkage.csv").iloc[0]
    imp = csv("insights/impossible_outputs.csv").iloc[0]
    base = csv("insights/baselines.csv")

    ac_pivot = ac.pivot(index="lag", columns="regime", values="autocorrelation")
    return {
        "r2": [{"target": row2.target, "calendar": r(row2.calendar_r2, 4),
                "weather": r(row2.weather_partial_r2, 4)} for row2 in r2.itertuples()],
        "width": [{"demand": r(d.demand, 1), "width": r(d.width, 1),
                   "regime": d.regime} for d in w.itertuples()],
        "calibration": [{
            "bin": c.pbin, "mae": r(c.mae, 1), "width": r(c.width, 1),
            "coverage": r(c.coverage, 3), "ratio": r(c.mae_over_width, 3),
        } for c in calib.itertuples()],
        "holidays": [{
            "name": h.holiday_name, "bias": r(h.bias, 1), "mae": r(h.mae, 1),
            "coverage": r(h.coverage, 3), "days": int(h.n_days),
        } for h in hol.itertuples()],
        "autocorr": {
            "lags": [int(l) for l in ac_pivot.index],
            "series": {c: [r(v, 3) for v in ac_pivot[c]] for c in ac_pivot.columns},
        },
        "shrinkage": {
            "slope": r(shrink.slope_mean_p50_vs_mean_actual, 3),
            "corr": r(shrink.corr, 3),
            "corr_bias_level": r(shrink.corr_bias_level, 3),
        },
        "impossible": {
            "p10_negative": r(imp.p10_negative_rate, 3),
            "p50_negative": r(imp.p50_negative_rate, 4),
            "min_p50": r(imp.min_p50, 1),
            "below_p10": r(imp.share_hours_below_p10, 3),
        },
        "baselines": [{
            "regime": b.regime, "daytype": b.daytype,
            "model": r(b.model, 1), "naive1w": r(b.naive_1w, 1),
            "naive1d": r(b.naive_1d, 1),
        } for b in base.itertuples()],
    }


# ---------------------------------------------------------------------------
# 13. Narrative constants (all traceable to artifacts)
# ---------------------------------------------------------------------------
def build_ledger() -> dict:
    return {
        "claims": [
            {
                "claim": "32-hour patches act as a boxcar low-pass filter, erasing 91% of 1–3 h storms",
                "verdict": "false",
                "evidence": "A 3 h target sine passes with gain 0.97. Rain response is flat from 3 h to 168 h. The tokenizer keeps 32 values + 32 mask bits and the head reconstructs all 32 hours, so no averaging stage exists.",
            },
            {
                "claim": "Error depends on where an hour falls inside the 32 h patch (seam vs interior)",
                "verdict": "false",
                "evidence": "With hour-of-day controlled and a 173 h sampling stride, the offset adds ΔR² = 0.0003 (permutation p = 0.90, n = 55,440).",
            },
            {
                "claim": "The model persistently under-predicts Monday morning rush hour",
                "verdict": "sign reversed",
                "evidence": "Monday 07–09 residual is −82.7 rides/h in the project's own earlier predictions and −47.7 in the balanced sample: the model over-predicts.",
            },
            {
                "claim": "The latent space contains 11 behavioural sub-clusters",
                "verdict": "not supported",
                "evidence": "The block-9 representation is a seasonal continuum: the same windows colored by failure type are mixed, not separated into islands. The 11 labels were produced by nested if-statements, not by clustering, and the article now shows only the TiRex projection.",
            },
            {
                "claim": "Rain is invisible to the model",
                "verdict": "sharpened",
                "evidence": "Rain presence is decodable at block 1 (AUC 0.940) and fades to 0.646 at block 9; the fine-grained amount collapses (R² 0.55 to 0.07). Patching recovery falls from 1.00 at the input to 0.07 at block 7 and 0.00 at the final block. The causal response is real but ~100-160x too weak over the well-sampled 1-10 mm/h range (model about -1 ride/h; adjusted direct decline 100-135 rides/h).",
            },
            {
                "claim": "The rain response is uniformly weak",
                "verdict": "sharpened",
                "evidence": "The partial-dependence curve is flat (-1.24 at 1 mm/h, -0.73 at 20), but the individual conditional expectation curves span -4.0 to +5.0 rides/h: some windows respond in the wrong direction. The average hides sign heterogeneity.",
            },
            {
                "claim": "Precipitation is the main covariate the model uses",
                "verdict": "false",
                "evidence": "Exact Shapley over the four covariate branches (16 coalitions): temperature 73.7% of |phi|, humidity 22.7%, precipitation 2.3%, holiday 1.3%.",
            },
            {
                "claim": "The sLSTM blocks are the temporal smoothing gate; the mLSTM expands features",
                "verdict": "inverted",
                "evidence": "Local cell gates: mLSTM forget 0.91-0.99 (effective memory 372-2,405 h), sLSTM forget 0.47-0.50 (about 62 h). The long memory lives in the mLSTM; the sLSTM resets every two patches.",
            },
            {
                "claim": "The model shrinks strongly toward the mean",
                "verdict": "weakened",
                "evidence": "The forecast/actual slope is 0.96 and the bias-level correlation is -0.16 (not -0.32). Shrinkage exists at the extremes but is not the dominant error; holiday and regime shape errors are larger.",
            },
            {
                "claim": "Holidays are uniformly mispredicted",
                "verdict": "split",
                "evidence": "Low-demand holidays are over-predicted (Thanksgiving -288, Christmas -170, Veterans -139, MLK -100) while summer holidays are neutral or under-predicted (July 4 +76, Juneteenth +25, Memorial +12). Coverage on the five negative-bias holidays is 0.41-0.62 vs 0.85 on normal days.",
            },
            {
                "claim": "The interval width reflects uncertainty",
                "verdict": "false",
                "evidence": "Width correlates 0.84 with mean demand but only 0.59 with window error. In moderate rain the error-to-width ratio rises from 0.28 to 0.69 and 80% coverage falls from 0.87 to 0.49.",
            },
            {
                "claim": "Residual errors are independent hourly noise",
                "verdict": "false",
                "evidence": "Residual autocorrelation is 0.73-0.81 at lag 1 and 0.33-0.46 at lag 3, with a daily echo. The model is wrong about the regime, not the hour; the 55k hourly rows are not independent.",
            },
            {
                "claim": "The weekend is decodable from the deep representation",
                "verdict": "confirmed",
                "evidence": "Weekend AUC rises from 0.49 at the input to 0.996 at block 9 — yet the forecast still misses the weekend shape (+90 rides/h at 10 h).",
            },
        ],
        "failures": [
            {"n": "01", "title": "Plausible-number fabrication",
             "text": "Complete probe and neuron-selectivity tables appeared in the figure module although the experiments had never run. The real rain-neuron count was 0–4, not 73–285.",
             "catch": "Compare every figure input with a file produced by a run."},
            {"n": "02", "title": "An invented mechanism that fits the narrative",
             "text": "The 32 h boxcar filter explained rain blindness elegantly. A 1.2 s sine sweep falsified it: gain 0.97 at a 3 h period.",
             "catch": "Run the cheapest falsification before writing the mechanism."},
            {"n": "03", "title": "A sign error that became a story",
             "text": "A real residual of −82.7 rides/h was reported as “+82.7 under-prediction”, and a weekend-hysteresis narrative was built on it.",
             "catch": "Print the sign convention next to every residual; assert it in code."},
            {"n": "04", "title": "A confounded axis accepted as an experiment",
             "text": "A 24×32 offset matrix was treated as an experimental axis even though it was a function of hour-of-day.",
             "catch": "Check design-matrix rank before interpreting an axis."},
            {"n": "05", "title": "Dead code presented as results",
             "text": "A T5/T6/T7 generator was written, never called, and its figures still rendered from fallbacks.",
             "catch": "A completeness check that fails if a figure input is absent."},
            {"n": "06", "title": "Attention read as importance",
             "text": "96.2% of late-layer attention lands on the holiday channel. Ablating it changes the forecast by < 0.25 rides/h on average, up to 3.4 in individual windows.",
             "catch": "Pair every attention claim with an intervention."},
            {"n": "07", "title": "Gradients assumed to work",
             "text": "Input×gradient saliency produced NaN for every input, yet the numbers appeared in the report.",
             "catch": "Validate gradients on a toy input first."},
            {"n": "08", "title": "Silent synthetic fallbacks",
             "text": "Missing measurements triggered generated UMAP clusters, so the app never showed an error.",
             "catch": "Missing data must raise; a blank panel is a finding."},
        ],
    }


# ---------------------------------------------------------------------------
def main() -> None:
    payload = {
        "meta": {
            "model": "NX-AI/TiRex-2",
            "contextHours": 2368,
            "contextDefaultHours": 2048,
            "horizonHours": 168,
            "patchHours": 32,
            "nWindows": 330,
            "nHours": 59160,
            "dataset": "Capital Bikeshare + Open-Meteo, 2020-01 → 2026-09",
        },
        "hero": build_hero(),
        "representation": build_representation(),
        "rain": build_rain(),
        "causal": build_causal(),
        "latent": build_latent(),
        "behavior": build_behavior(),
        "phase1": build_phase1(),
        "iml": build_iml(),
        "xlstm": build_xlstm(),
        "explorer": build_explorer(),
        "insights": build_insights(),
        "ledger": build_ledger(),
    }

    template = (ART / "template.html").read_text(encoding="utf-8")
    css = (ART / "styles.css").read_text(encoding="utf-8")
    js = (ART / "app.js").read_text(encoding="utf-8")

    html = (
        template
        .replace("/*__CSS__*/", css)
        .replace("/*__DATA__*/", "const DATA = " + json.dumps(payload, separators=(",", ":")) + ";")
        .replace("/*__JS__*/", js)
    )
    OUT.write_text(html, encoding="utf-8")
    size = OUT.stat().st_size / 1024
    print(f"wrote {OUT} ({size:,.0f} KB)")
    # The whole-story version is the same self-contained page, defaulted to
    # the Phase I -> Phase II board instead of the free question board.
    whole = OUT.parent / "whole"
    whole.mkdir(exist_ok=True)
    idx = html.rfind("<script>")
    tagged = html[:idx] + '<script>window.READER_STORY="whole";</script>\n' + html[idx:]
    (whole / "index.html").write_text(tagged, encoding="utf-8")
    print(f"wrote {whole / 'index.html'} ({(whole / 'index.html').stat().st_size / 1024:,.0f} KB)")
    print(f"  hero windows: {len(payload['hero']['windows'])}")
    print(f"  latent points: {sum(len(v) for v in payload['latent']['points'].values()):,}")


if __name__ == "__main__":
    main()
