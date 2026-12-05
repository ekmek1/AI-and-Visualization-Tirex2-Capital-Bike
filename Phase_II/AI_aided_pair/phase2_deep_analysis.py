#!/usr/bin/env python3
"""
phase2_deep_analysis.py
=======================
Real, reproducible Phase II measurements for NX-AI/TiRex-2, meant to replace
every hard-coded number that is currently baked into phase2_visualizations.py.

Nothing here is simulated. Each stage either reads an existing artifact or runs
the frozen model and writes a CSV/parquet that a figure can consume.

Stages
------
audit       How much context does the model actually see? Is the Phase I
            "context length" axis identifiable? Which start weekdays occur?
probes      Layer-wise linear probes (ridge / logistic, 5-fold CV + bootstrap CI)
            on frozen representations from stage3_frozen_embeddings_300.npz.
emmeans     "E-means" = expectation-maximisation (Gaussian mixture) clustering,
            compared against k-means: BIC / AIC / silhouette / bootstrap
            stability / agreement with Phase I behavioural strata.
daily       Sampled windows on an 8-day stride (so every start weekday occurs)
            with per-patch hidden states + the model's REAL variate attention.
            Enables honest weekend/rain probes and the patch-offset analysis
            without the hour-of-day confound.
occlusion   Causal channel occlusion (zero / permute future covariates).
patching    Activation patching: graft the dry-run precip token into the factual
            run at every block and measure how much of the forecast shift is
            recovered.
spectral    Measured frequency response: sinusoidal targets of period T, the
            amplitude gain of the forecast.
attentiondetail  Full per-head 5x5 variate-attention matrices for a handful of
            contrasting windows (used by the article).
iml         PDP + ICE for rain, temperature, past humidity and holiday,
            2-D temperature x rain PDP with H-statistic, and exact Shapley
            values over the four covariate branches.
xlstm       Local forget-gate and state-norm profiles for four windows. The
            cells are called directly, not through the forecast API.
xlstmshock  Reverse-cell response to a localized perturbation at future hour 96.
xlstmwindows  Full internals for 25 windows (gates, states, shock) for the
            article's drill-down explorer.
insights    Cross-cutting diagnostics: calendar-vs-weather R2, width vs demand,
            holiday sub-clusters, residual autocorrelation, baselines, and
            impossible outputs.

Usage
-----
    python phase2_deep_analysis.py --stage all
    python phase2_deep_analysis.py --stage audit probes emmeans
    python phase2_deep_analysis.py --stage daily       # ~5-8 min on CPU

Requires the same env as the rest of the project (tirex-2, torch, sklearn).
Set TORCHDYNAMO_DISABLE=1 on Windows without an MSVC compiler.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from flashrnn import flashrnn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import (
    adjusted_rand_score,
    r2_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Configuration (all values verified against model-config.yaml / the loader)
# --------------------------------------------------------------------------
SEED = 33
MODEL_ID = "NX-AI/TiRex-2"

# TiRex-2 hard limits, read from model-config.yaml and confirmed at runtime:
#   context_len = 2048 h, future_len = 320 h, input_patch_size = 32 h
MODEL_CONTEXT = 2048
MODEL_FUTURE = 320
PATCH = 32
HORIZON = 168                      # 1 week, what Phase I evaluates
FORECAST_TOKENS = int(np.ceil(HORIZON / PATCH))  # 6 tokens cover the reported horizon
N_CONTEXT_TOKENS = MODEL_CONTEXT // PATCH   # 64
N_FUTURE_TOKENS = MODEL_FUTURE // PATCH     # 10

VARIATE_NAMES = ["rides_started", "humidity", "temp", "precip", "is_holiday"]
_DEVICE = torch.device("cpu")

# layers whose hidden states we keep (cheap but covers shallow -> deep)
REPR_LAYERS = {
    "input_patch_embedding": 0,
    "stack.1": 2,
    "stack.3": 4,
    "stack.5": 6,
    "stack.7": 8,
    "stack.9": 10,
    "stack.11": 12,
}
DAILY_STRIDE_H = 173       # coprime-ish stride: hours shift by 5, weekdays by 5
                           # -> both hour-of-day and start weekday are fully covered,
                           #    which decouples hour-of-day from intra-patch offset
N_BOOT = 300


# ==========================================================================
# I/O helpers
# ==========================================================================
def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "audit": root / "audit",
        "probes": root / "probes",
        "emmeans": root / "emmeans",
        "daily": root / "daily",
        "causal": root / "causal",
        "behavior": root / "behavior",
        "iml": root / "iml",
        "xlstm": root / "xlstm",
        "insights": root / "insights",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def fmt_secs(t0: float) -> str:
    return f"{time.perf_counter() - t0:,.1f}s"


# ==========================================================================
# Data / model
# ==========================================================================
class BikeData:
    """Column arrays plus the covariate configuration used by Phase I."""

    def __init__(self, csv_path: Path):
        df = pd.read_csv(csv_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        self.df = df
        self.n = len(df)
        self.timestamps = df["timestamp"]
        self.arrays = {
            c: torch.tensor(df[c].to_numpy(dtype=np.float32))
            for c in [
                "rides_started", "member_rides", "casual_rides",
                "temp", "precip", "is_holiday", "humidity",
            ]
        }

    def window(self, end: int, context: int = MODEL_CONTEXT) -> Tuple[int, int, int]:
        p_end = int(end)
        p_start = p_end - HORIZON
        c_start = p_start - context
        if c_start < 0:
            raise ValueError(
                f"Window end={end} leaves only {p_start} h before the horizon; "
                f"{context} h of context are required."
            )
        return c_start, p_start, p_end


def load_inner(model_id: str = MODEL_ID, device: str = "cpu"):
    from tirex2 import load_model  # local import keeps the module importable

    wrapper = load_model(model_id, device=device)
    inner = wrapper.model
    inner.eval()
    return wrapper, inner


def make_ts(
    data: BikeData,
    end: int,
    context: int = MODEL_CONTEXT,
    dry: bool = False,
    zero_channel: Optional[str] = None,
    temp_offset: float = 0.0,
):
    """Build one TimeseriesType in the Phase I covariate configuration."""
    from tirex2 import TimeseriesType

    c_start, p_start, p_end = data.window(end, context)
    a = data.arrays
    target = a["rides_started"][c_start:p_start].unsqueeze(0)
    past = a["humidity"][c_start:p_start].unsqueeze(0)
    future = torch.stack([
        a["temp"][c_start:p_end],
        a["precip"][c_start:p_end],
        a["is_holiday"][c_start:p_end],
    ])
    if dry:
        future = future.clone()
        future[1, context:] = 0.0
    if temp_offset:
        future = future.clone()
        future[0, context:] = future[0, context:] + temp_offset
    if zero_channel is not None:
        channel = {"temp": 0, "precip": 1, "is_holiday": 2}[zero_channel]
        future = future.clone()
        future[channel, context:] = 0.0
    return TimeseriesType(target=target, past_covariates=past, future_covariates=future)


@torch.no_grad()
def forecast_p50(inner, ts, pred: int = HORIZON, **kw) -> np.ndarray:
    """Return the median forecast (H,) for one window."""
    out = inner.predict([ts], pred, **kw)[0]
    return out[0, 4].cpu().numpy()


@torch.no_grad()
def forecast_all(inner, ts, pred: int = HORIZON, **kw) -> np.ndarray:
    """Return all 9 quantiles (9, H) for one window."""
    out = inner.predict([ts], pred, **kw)[0]
    return out[0].cpu().numpy()


# ==========================================================================
# STAGE: AUDIT
# ==========================================================================
def stage_audit(data: BikeData, inner, out: Path) -> None:
    """Prove what the model actually consumes and what Phase I's axes mean."""
    t0 = time.perf_counter()
    print("\n[AUDIT] effective context and evaluation geometry")

    # 1) Are 90d / 180d / 365d the same model input?
    ends = [
        data.n - 1,
        data.n - 1 - 300 * 24,
        data.n - 1 - 800 * 24,
    ]
    rows = []
    contexts = [14, 30, 90, 180, 365]
    for end in ends:
        fc = {}
        for days in contexts:
            ts = make_ts(data, end, days * 24)
            fc[days] = forecast_all(inner, ts)
        for a in contexts:
            for b in contexts:
                if a >= b:
                    continue
                rows.append({
                    "window_end": str(data.timestamps.iloc[end]),
                    "context_a_days": a,
                    "context_b_days": b,
                    "max_abs_forecast_diff": float(
                        np.abs(fc[a] - fc[b]).max()
                    ),
                })
    audit_ctx = pd.DataFrame(rows)
    audit_ctx.to_csv(out / "audit_context_identity.csv", index=False)

    # 2) Effective context: sweep requested context and record the first
    #    context at which the forecast stops changing.
    end = data.n - 1
    ref = forecast_all(inner, make_ts(data, end, MODEL_CONTEXT))
    sweep = []
    for hours in [168, 336, 720, 1024, 1536, 2048, 2368, 3072, 4320, 8760]:
        if hours + HORIZON > end:
            continue
        got = forecast_all(inner, make_ts(data, end, hours))
        sweep.append({
            "requested_context_hours": hours,
            "requested_context_days": round(hours / 24, 2),
            "max_abs_diff_vs_2048h": float(np.abs(got - ref).max()),
            "identical_to_2048h": bool(np.allclose(got, ref, atol=1e-5)),
        })
    pd.DataFrame(sweep).to_csv(out / "audit_context_sweep.csv", index=False)

    # 2b) The recurrent architecture is designed for streaming to arbitrary
    #     lengths, but this release exposes only full-context inference. Verify
    #     that neither longer arrays nor pad_context=False bypass the cap.
    pad_rows = []
    for end in [data.n - 1, data.n - 1 - 500 * 24]:
        ref = forecast_all(inner, make_ts(data, end, MODEL_CONTEXT))
        for hours in [2368, 3072, 4320, 8192]:
            for pad in [True, False]:
                got = forecast_all(inner, make_ts(data, end, hours), pad_context=pad)
                pad_rows.append({
                    "window_end": str(data.timestamps.iloc[end]),
                    "requested_context_hours": hours,
                    "pad_context": pad,
                    "max_abs_diff_vs_2048h": float(np.abs(got - ref).max()),
                    "identical_to_2048h": bool(np.allclose(got, ref, atol=1e-6)),
                })
    pd.DataFrame(pad_rows).to_csv(out / "audit_pad_context.csv", index=False)

    # 3) What does the patch grid look like, and which tokens are used?
    grid = pd.DataFrame({
        "token_index": np.arange(N_CONTEXT_TOKENS + N_FUTURE_TOKENS),
        "patch_start_hour_rel_forecast": (
            np.arange(N_CONTEXT_TOKENS + N_FUTURE_TOKENS) - N_CONTEXT_TOKENS
        ) * PATCH,
        "role": ["context"] * N_CONTEXT_TOKENS + ["future"] * N_FUTURE_TOKENS,
    })
    grid["used_in_reported_horizon"] = grid["patch_start_hour_rel_forecast"].between(
        0, HORIZON - 1
    )
    grid.to_csv(out / "audit_patch_grid.csv", index=False)

    # 4) Which start weekdays does the Phase I rolling loop actually visit?
    #    NB: the manifest stores block_id, not timestamps. block_id is counted
    #    from the newest week backwards, so the forecast start is derivable.
    man = pd.read_parquet(
        Path("artifacts/stage1/stratified_300_windows.parquet")
    )
    blocks = man["block_id"].astype(int).to_numpy()
    start_idx = data.n - (blocks - 1) * HORIZON - HORIZON
    start_dow = data.timestamps.iloc[start_idx].dt.dayofweek
    pd.DataFrame({
        "start_dow": start_dow.value_counts().sort_index().index,
        "n_windows": start_dow.value_counts().sort_index().values,
        "weekday_name": [
            ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d]
            for d in start_dow.value_counts().sort_index().index
        ],
    }).to_csv(out / "audit_start_dow_coverage.csv", index=False)

    write_json(out / "audit_summary.json", {
        "model_context_hours": MODEL_CONTEXT,
        "model_future_hours": MODEL_FUTURE,
        "patch_hours": PATCH,
        "context_token_count": N_CONTEXT_TOKENS,
        "future_token_count": N_FUTURE_TOKENS,
        "forecast_starts_at_token": N_CONTEXT_TOKENS,
        "reported_horizon_tokens": FORECAST_TOKENS,
        "contexts_identical": "90/180/365 d and any context >= 2048 h",
        "streaming_note": (
            "The recurrent architecture is designed for streaming to arbitrary "
            "lengths, but streaming is PRO-only. The open-source release only "
            "offers full-context inference and truncates to context_len + "
            "future_len = 2368 h; verified with 8192 h and pad_context=False."
        ),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    })
    print(f"[AUDIT] done in {fmt_secs(t0)} -> {out}")


# ==========================================================================
# STAGE: PROBES
# ==========================================================================
def _cv_regression(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> np.ndarray:
    kf = KFold(5, shuffle=True, random_state=seed)
    model = make_pipeline(
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-2, 3, 20)),
    )
    return cross_val_predict(model, X, y, cv=kf)


def _cv_classification(X: np.ndarray, y: np.ndarray, seed: int = SEED) -> np.ndarray:
    n_min = int(np.bincount(y.astype(int)).min())
    n_splits = max(2, min(5, n_min))
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegressionCV(Cs=10, max_iter=3000, cv=3),
    )
    return cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1]


def _bootstrap_ci(y: np.ndarray, p: np.ndarray, metric: str,
                  n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(
            r2_score(y[idx], p[idx]) if metric == "r2"
            else roc_auc_score(y[idx], p[idx])
        )
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.percentile(vals, [2.5, 97.5]))


def stage_probes(npz_path: Path, meta_path: Path, out: Path) -> None:
    """Layer-wise probes on the existing 300-window embeddings."""
    t0 = time.perf_counter()
    print("\n[PROBES] layer-wise linear probes (5-fold CV)")

    z = np.load(npz_path)
    meta = pd.read_parquet(meta_path)
    ts = pd.to_datetime(meta["start_timestamp"])
    meta = meta.copy()
    meta["season"] = ts.dt.month % 12 // 3
    meta["year"] = ts.dt.year
    # window-level targets that are well defined for a 168 h horizon
    meta["is_storm"] = (meta["total_precip_mm"] >= 10).astype(int)
    meta["high_member"] = (meta["member_share"] >= meta["member_share"].median()).astype(int)

    targets = {
        "member_share": ("r2", "reg"),
        "mean_temp": ("r2", "reg"),
        "total_precip_mm": ("r2", "reg"),
        "is_storm": ("auc", "clf"),
        "high_member": ("auc", "clf"),
    }
    layers = ["input_patch_embedding"] + [f"stack.{i}" for i in range(12)]

    rows = []
    for rep in ["cov", "nocov", "dry"]:
        for layer in layers:
            key = f"{rep}_{layer}"
            if key not in z:
                continue
            X = z[key].astype(np.float64)
            for name, (metric, kind) in targets.items():
                y = meta[name].to_numpy().astype(float)
                if kind == "reg":
                    pred = _cv_regression(X, y)
                    score = r2_score(y, pred)
                else:
                    if len(np.unique(y)) < 2:
                        continue
                    pred = _cv_classification(X, y)
                    score = roc_auc_score(y, pred)
                lo, hi = _bootstrap_ci(y, pred, metric)
                rows.append({
                    "representation": rep,
                    "layer": layer,
                    "layer_idx": layers.index(layer),
                    "target": name,
                    "metric": metric,
                    "score": float(score),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "n": int(len(y)),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "probe_scores.csv", index=False)

    # layer-to-layer representational drift (relative L2 of the window means)
    drift = []
    for rep in ["cov", "nocov"]:
        prev = None
        for layer in layers:
            key = f"{rep}_{layer}"
            if key not in z:
                continue
            cur = z[key].astype(np.float64)
            if prev is not None:
                num = np.linalg.norm(cur - prev, axis=1).mean()
                den = np.linalg.norm(prev, axis=1).mean()
                drift.append({"representation": rep, "layer": layer,
                              "relative_drift_vs_prev": float(num / max(den, 1e-9))})
            prev = cur
    pd.DataFrame(drift).to_csv(out / "representation_drift.csv", index=False)

    print(f"[PROBES] {len(df)} rows in {fmt_secs(t0)} -> {out}")


# ==========================================================================
# STAGE: E-MEANS (Gaussian mixture / EM) vs K-MEANS
# ==========================================================================
def _cluster_bootstrap(
    Z: np.ndarray, labels: np.ndarray, method: str, k: int,
    n_boot: int = 25, seed: int = SEED,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    scores = []
    for b in range(n_boot):
        idx = rng.integers(0, len(Z), len(Z))
        if len(np.unique(labels[idx])) < 2:
            continue
        if method == "kmeans":
            new = KMeans(k, n_init=10, random_state=b).fit_predict(Z[idx])
        else:
            new = GaussianMixture(
                k, covariance_type="diag", n_init=3,
                random_state=b, reg_covar=1e-3,
            ).fit_predict(Z[idx])
        scores.append(adjusted_rand_score(labels[idx], new))
    if not scores:
        return (np.nan, np.nan)
    return float(np.mean(scores)), float(np.std(scores))


def stage_emmeans(npz_path: Path, meta_path: Path, preds_path: Path,
                  out: Path) -> None:
    """
    Compare EM (Gaussian mixture) clustering against k-means on the same
    standardised latent space.

    Why this matters: k-means imposes Voronoi cells on a continuous manifold.
    If the partition is not identifiable, bootstrap re-runs will disagree. An
    EM mixture gives a likelihood, a BIC-selected number of components and soft
    memberships, which is the correct tool for asking "are there sub-clusters?".
    """
    t0 = time.perf_counter()
    print("\n[E-MEANS] Gaussian mixture (EM) vs k-means")

    z = np.load(npz_path)
    meta = pd.read_parquet(meta_path).copy()
    preds = pd.read_parquet(preds_path)
    base = preds[
        (preds["config"] == "baseline_4cov")
        & (preds["context_length_days"] == 180)
    ]
    per_block = base.groupby("block_id").agg(
        bias=("residual", "mean"),
        mae=("residual", lambda s: s.abs().mean()),
    )
    meta = meta.merge(per_block, on="block_id", how="left")
    start = pd.to_datetime(meta["start_timestamp"])
    meta["season"] = start.dt.month % 12 // 3
    meta["error_quartile"] = pd.qcut(
        meta["mae"], 4, labels=False, duplicates="drop"
    )

    rows_sel, rows_stab, rows_prof = [], [], []
    rows_assign = []
    for layer in ["stack.5", "stack.9", "stack.11"]:
        key = f"cov_{layer}"
        if key not in z:
            continue
        X = StandardScaler().fit_transform(z[key].astype(np.float64))
        Z = PCA(n_components=20, random_state=SEED).fit_transform(X)

        # ---- model selection
        for k in range(1, 9):
            gm = GaussianMixture(
                k, covariance_type="diag", n_init=5,
                random_state=SEED, reg_covar=1e-3,
            ).fit(Z)
            lab = gm.predict(Z) if k > 1 else np.zeros(len(Z), dtype=int)
            post = gm.predict_proba(Z)
            if k > 1:
                for i in range(len(Z)):
                    rows_assign.append({
                        "layer": layer,
                        "k": k,
                        "window_idx": int(meta.iloc[i]["window_idx"]),
                        "cluster": int(lab[i]),
                        "posterior_max": float(post[i].max()),
                        "pc1": float(Z[i, 0]),
                        "pc2": float(Z[i, 1]),
                    })
            rows_sel.append({
                "layer": layer,
                "method": "gmm_diag",
                "k": k,
                "bic": float(gm.bic(Z)),
                "aic": float(gm.aic(Z)),
                "silhouette": float(silhouette_score(Z, lab)) if k > 1 else np.nan,
                "ari_vs_stratum": float(adjusted_rand_score(meta["stratum"], lab)) if k > 1 else np.nan,
                "ari_vs_season": float(adjusted_rand_score(meta["season"], lab)) if k > 1 else np.nan,
                "ari_vs_error_quartile": float(adjusted_rand_score(meta["error_quartile"], lab)) if k > 1 else np.nan,
                "mean_posterior_entropy": float(
                    (-(gm.predict_proba(Z)[:, :k] * np.log(gm.predict_proba(Z)[:, :k] + 1e-12)).sum(1)
                     / np.log(k)).mean()
                ) if k > 1 else np.nan,
            })
        for k in range(2, 9):
            km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
            rows_sel.append({
                "layer": layer,
                "method": "kmeans",
                "k": k,
                "bic": np.nan,
                "aic": np.nan,
                "silhouette": float(silhouette_score(Z, km.labels_)),
                "ari_vs_stratum": float(adjusted_rand_score(meta["stratum"], km.labels_)),
                "ari_vs_season": float(adjusted_rand_score(meta["season"], km.labels_)),
                "ari_vs_error_quartile": float(adjusted_rand_score(meta["error_quartile"], km.labels_)),
                "mean_posterior_entropy": np.nan,
            })

        # ---- pick k by BIC, then measure stability + profile
        bics = {
            r["k"]: r["bic"] for r in rows_sel
            if r["layer"] == layer and r["method"] == "gmm_diag"
        }
        k_star = int(min(bics, key=bics.get))
        gm = GaussianMixture(
            k_star, covariance_type="diag", n_init=10,
            random_state=SEED, reg_covar=1e-3,
        ).fit(Z)
        lab_gmm = gm.predict(Z)
        km = KMeans(k_star, n_init=20, random_state=SEED).fit(Z)
        lab_km = km.labels_

        for method, lab in [("gmm_em", lab_gmm), ("kmeans", lab_km)]:
            mu, sd = _cluster_bootstrap(Z, lab, "kmeans" if method == "kmeans" else "gmm", k_star)
            rows_stab.append({
                "layer": layer, "method": method, "k": k_star,
                "bootstrap_ari_mean": mu,
                "bootstrap_ari_sd": sd,
                "ari_gmm_vs_kmeans": float(adjusted_rand_score(lab_gmm, lab_km)),
                "silhouette": float(silhouette_score(Z, lab)),
                "ari_vs_stratum": float(adjusted_rand_score(meta["stratum"], lab)),
                "ari_vs_season": float(adjusted_rand_score(meta["season"], lab)),
            })

        df = meta.copy()
        df["cluster"] = lab_gmm
        df["posterior_max"] = gm.predict_proba(Z).max(1)
        for c, grp in df.groupby("cluster"):
            rows_prof.append({
                "layer": layer,
                "cluster": int(c),
                "n_windows": int(len(grp)),
                "mean_bias": float(grp["bias"].mean()),
                "mean_mae": float(grp["mae"].mean()),
                "mean_temp_c": float(grp["mean_temp"].mean()),
                "mean_precip_mm": float(grp["total_precip_mm"].mean()),
                "mean_member_share": float(grp["member_share"].mean()),
                "mean_posterior_max": float(grp["posterior_max"].mean()),
                "top_stratum": grp["stratum"].value_counts().idxmax(),
                "stratum_purity": float(grp["stratum"].value_counts(normalize=True).iloc[0]),
            })

    sel = pd.DataFrame(rows_sel)
    sel.to_csv(out / "emmeans_model_selection.csv", index=False)
    pd.DataFrame(rows_assign).to_csv(out / "emmeans_assignments.csv", index=False)
    meta[[
        "window_idx", "stratum", "season", "bias", "mae",
        "mean_temp", "member_share", "total_precip_mm",
    ]].to_csv(out / "emmeans_window_meta.csv", index=False)
    pd.DataFrame(rows_stab).to_csv(out / "emmeans_stability.csv", index=False)
    pd.DataFrame(rows_prof).to_csv(out / "emmeans_cluster_profiles.csv", index=False)

    best = sel[(sel.method == "gmm_diag")].sort_values("bic").groupby("layer").head(1)
    best.to_csv(out / "emmeans_selected.csv", index=False)
    print(best[["layer", "k", "bic", "ari_vs_stratum", "ari_vs_season"]].to_string(index=False))
    print(f"[E-MEANS] done in {fmt_secs(t0)} -> {out}")


# ==========================================================================
# STAGE: DAILY WINDOWS  (representations, real attention, patch offsets)
# ==========================================================================
def _attention_math(module, x, group_vector, target_mask):
    """Recompute the exact attention that AttentionLayer computes."""
    L = x.shape[1]

    def unpack(t):
        return t.reshape(t.shape[0], L, module.n_heads, module.kv_proj_dim).permute(0, 2, 1, 3)

    def rms(t):
        return torch.nn.functional.rms_norm(t, (t.size(-1),))

    q = rms(unpack(module.WQ(x)))
    k = rms(unpack(module.WK(x)))
    scores = (q @ k.transpose(-1, -2)) * module.scale
    g = group_vector.squeeze(-1) if group_vector is not None and group_vector.ndim == 2 else group_vector
    tm = target_mask.squeeze(-1) if target_mask is not None and target_mask.ndim == 2 else target_mask
    mask = (g.unsqueeze(0) == g.unsqueeze(1)) if g is not None else torch.ones(L, L, dtype=torch.bool)
    if tm is not None:
        mask = mask & ~((~tm.bool()).unsqueeze(1) & tm.bool().unsqueeze(0))
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    return torch.softmax(scores, dim=-1)


def stage_daily(data: BikeData, inner, out: Path) -> None:
    """
    Sample windows every 8 days so that every start weekday occurs, then keep
      * target-row and precip-row hidden states for the 6 forecast patches
      * the real variate attention (target query -> 5 keys), per layer
      * the full 9-quantile forecast
    """
    t0 = time.perf_counter()
    print("\n[DAILY] sampled windows + per-patch representations + real attention")

    ends = list(range(
        MODEL_CONTEXT + HORIZON + 24,
        data.n - 1,
        DAILY_STRIDE_H,
    ))
    print(f"[DAILY] {len(ends)} windows on a {DAILY_STRIDE_H} h stride")

    layers = list(REPR_LAYERS.keys())
    store = {
        f"{v}_{layer}": [] for v in ["target", "precip"] for layer in layers
    }
    attn_rows, window_rows, hourly_rows = [], [], []
    attn_patch_rows = []

    for wi, end in enumerate(ends):
        ts = make_ts(data, end)
        c_start, p_start, p_end = data.window(end)

        captured: Dict[str, np.ndarray] = {}
        handles = []

        for layer in layers:
            mod = dict(inner.named_modules())[layer]
            def pre(mod, args, layer=layer):
                x = args[0]
                if x.ndim == 3 and x.shape[1] == N_CONTEXT_TOKENS + N_FUTURE_TOKENS:
                    # rows: [target, humidity, temp, precip, holiday]
                    sl = slice(N_CONTEXT_TOKENS, N_CONTEXT_TOKENS + FORECAST_TOKENS)
                    captured[f"target_{layer}"] = x[0, sl, :].detach().cpu().numpy().astype(np.float16)
                    captured[f"precip_{layer}"] = x[3, sl, :].detach().cpu().numpy().astype(np.float16)
            handles.append(mod.register_forward_pre_hook(pre))

        def attn_hook(mod, args, kwargs, layer=None):
            x = args[0]
            if x.shape[1] != len(VARIATE_NAMES):
                return
            a = _attention_math(
                mod, x,
                kwargs.get("group_vector"),
                kwargs.get("target_mask"),
            ).detach().cpu()
            # a: [n_patches, heads, V, V]; query row 0 = rides_started
            a_mean = a[:, :, 0, :].mean(dim=1)  # [n_patches, V]
            patch_ids = np.arange(a.shape[0])
            fc_mask = (patch_ids >= N_CONTEXT_TOKENS) & (
                patch_ids < N_CONTEXT_TOKENS + FORECAST_TOKENS
            )
            row = {"window_idx": wi, "layer": layer}
            for j, name in enumerate(VARIATE_NAMES):
                row[f"attn_to_{name}"] = float(a_mean[fc_mask, j].mean())
                row[f"attn_ctx_to_{name}"] = float(a_mean[:N_CONTEXT_TOKENS, j].mean())
            attn_rows.append(row)
            if wi < 40:
                for p in range(a.shape[0]):
                    attn_patch_rows.append({
                        "window_idx": wi, "layer": layer, "patch": int(p),
                        "is_forecast": bool(fc_mask[p]),
                        **{f"to_{n}": float(a_mean[p, j]) for j, n in enumerate(VARIATE_NAMES)},
                    })

        for layer in layers:
            mod = dict(inner.named_modules())[f"{layer}.variate_mixer.attn"] \
                if layer != "input_patch_embedding" else None
            if mod is not None:
                handles.append(mod.register_forward_pre_hook(
                    lambda m, a, kw, layer=layer: attn_hook(m, a, kw, layer),
                    with_kwargs=True,
                ))

        q = forecast_all(inner, ts)
        if wi == 0:
            print(f"[DAILY] captured arrays: {sorted(captured)[:4]} ...")
        for key, arr in captured.items():
            if key in store:
                store[key].append(arr)
        for h in handles:
            h.remove()

        actual = data.arrays["rides_started"][p_start:p_end].numpy()
        precip = data.arrays["precip"][p_start:p_end].numpy()
        temp = data.arrays["temp"][p_start:p_end].numpy()
        hours = data.timestamps.iloc[p_start:p_end].dt.hour.to_numpy()
        dow = data.timestamps.iloc[p_start:p_end].dt.dayofweek.to_numpy()
        res = actual - q[4]
        window_rows.append({
            "window_idx": wi,
            "window_end": str(data.timestamps.iloc[end - 1]),
            "forecast_start": str(data.timestamps.iloc[p_start]),
            "start_dow": int(data.timestamps.iloc[p_start].dayofweek),
            "season": int((data.timestamps.iloc[p_start].month % 12) // 3),
            "actual_sum": float(actual.sum()),
            "forecast_sum": float(q[4].sum()),
            "bias": float(res.mean()),
            "mae": float(np.abs(res).mean()),
            "total_precip_mm": float(precip.sum()),
            "mean_temp": float(temp.mean()),
            "weekend_hours": int((dow >= 5).sum()),
            "p10_negative_hours": int((q[0] < 0).sum()),
            "width80_mean": float((q[8] - q[0]).mean()),
        })
        if wi < len(ends):
            for h in range(HORIZON):
                hourly_rows.append({
                    "window_idx": wi,
                    "timestamp": str(data.timestamps.iloc[p_start + h]),
                    "horizon_step": h,
                    "hour": int(hours[h]),
                    "dow": int(dow[h]),
                    "actual": float(actual[h]),
                    "p50": float(q[4, h]),
                    "p10": float(q[0, h]),
                    "p90": float(q[8, h]),
                    "residual": float(res[h]),
                    "precip": float(precip[h]),
                    "temp": float(temp[h]),
                    "patch_offset": int(h % PATCH),
                })
        if (wi + 1) % 25 == 0 or wi == len(ends) - 1:
            print(f"  {wi + 1}/{len(ends)} ({fmt_secs(t0)})")

    np.savez_compressed(
        out / "daily_patch_reprs.npz",
        **{k: np.stack(v, axis=0) for k, v in store.items() if v},
    )
    pd.DataFrame(window_rows).to_parquet(out / "daily_windows.parquet", index=False)
    pd.DataFrame(attn_rows).to_parquet(out / "daily_attention.parquet", index=False)
    pd.DataFrame(attn_patch_rows).to_parquet(out / "daily_attention_by_patch.parquet", index=False)
    pd.DataFrame(hourly_rows).to_parquet(out / "daily_forecasts.parquet", index=False)
    print(f"[DAILY] done in {fmt_secs(t0)} -> {out}")


# ==========================================================================
# STAGE: PER-PATCH PROBES (honest weekend / rain decodability)
# ==========================================================================
def stage_patch_probes(daily_dir: Path, out: Path) -> None:
    """
    Probe the target-channel representation of each 32 h future patch for
    properties of the hours it covers.

    This is the honest version of the "weekend probe" in the current report:
    the Phase I rolling design always starts on Thursday, so it contains no
    weekend/weekday contrast at window level. Here each window contributes six
    future patches with varying weekday composition, and cross-validation is
    grouped by window so patches from the same window cannot leak.
    """
    t0 = time.perf_counter()
    print("\n[PATCH PROBES] weekend / rain / temperature from 32 h future patches")

    z = np.load(daily_dir / "daily_patch_reprs.npz")
    w = pd.read_parquet(daily_dir / "daily_windows.parquet")
    n_win = len(w)
    n_patch = FORECAST_TOKENS

    rows_meta = []
    for _, rec in w.iterrows():
        start = pd.Timestamp(rec["forecast_start"])
        for p in range(n_patch):
            lo = p * PATCH
            hi = min((p + 1) * PATCH, HORIZON)
            idx = pd.date_range(start + pd.Timedelta(hours=lo),
                                periods=hi - lo, freq="h")
            rows_meta.append({
                "window_idx": int(rec["window_idx"]),
                "patch": p,
                "n_hours": hi - lo,
                "weekend_frac": float((idx.dayofweek >= 5).mean()),
                "rain_mm": float("nan"),  # filled from the hourly file below
                "start_dow": int(rec["start_dow"]),
            })
    pm = pd.DataFrame(rows_meta)

    # real per-patch rain / temperature from the hourly file
    hf = pd.read_parquet(daily_dir / "daily_forecasts.parquet")
    hf["ts"] = pd.to_datetime(hf["timestamp"])
    starts = w.set_index("window_idx")["forecast_start"]
    hf["window_idx"] = hf["window_idx"].astype(int)
    hf["patch"] = hf["horizon_step"] // PATCH
    agg = hf.groupby(["window_idx", "patch"]).agg(
        rain_mm=("precip", "mean"),
        mean_temp=("temp", "mean"),
    ).reset_index()
    agg = agg[agg["patch"] < n_patch]
    pm = pm.drop(columns=["rain_mm"]).merge(agg, on=["window_idx", "patch"], how="left")
    pm["is_weekend_patch"] = (pm["weekend_frac"] >= 0.5).astype(int)
    pm["is_rainy_patch"] = (pm["rain_mm"] > 0.2).astype(int)
    pm.to_csv(out / "patch_probe_labels.csv", index=False)

    layers = [k.replace("target_", "") for k in z if k.startswith("target_")]
    rows = []
    for layer in layers:
        rep = z[f"target_{layer}"]           # [n_win, n_patch, 512]
        X = rep.reshape(-1, rep.shape[-1]).astype(np.float64)
        groups = pm["window_idx"].to_numpy()
        for target, kind in [
            ("weekend_frac", "reg"),
            ("mean_temp", "reg"),
            ("rain_mm", "reg"),
            ("is_weekend_patch", "clf"),
            ("is_rainy_patch", "clf"),
        ]:
            y = pm[target].to_numpy().astype(float)
            if kind == "clf" and len(np.unique(y)) < 2:
                continue
            n_splits = min(5, len(np.unique(groups)))
            from sklearn.model_selection import GroupKFold
            gkf = GroupKFold(n_splits=n_splits)
            if kind == "reg":
                pred = cross_val_predict(
                    make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
                    X, y, cv=gkf, groups=groups,
                )
                score = r2_score(y, pred)
            else:
                pred = cross_val_predict(
                    make_pipeline(StandardScaler(),
                                  LogisticRegressionCV(Cs=10, max_iter=2000, cv=3)),
                    X, y, cv=gkf, groups=groups, method="predict_proba",
                )[:, 1]
                score = roc_auc_score(y, pred)
            rows.append({
                "layer": layer,
                "layer_idx": list(REPR_LAYERS).index(layer),
                "target": target,
                "kind": kind,
                "score": float(score),
                "n": int(len(y)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "patch_probe_scores.csv", index=False)
    print(df.pivot_table(index="layer_idx", columns="target", values="score").round(3).to_string())
    print(f"[PATCH PROBES] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: BEHAVIOUR FROM THE HONEST SAMPLE + EMPIRICAL DOSE-RESPONSE
# ==========================================================================
def stage_behavior(data: BikeData, daily_dir: Path, out: Path) -> None:
    """
    Phase I style behaviour estimates computed on the 330-window sample whose
    start weekday and start hour are both balanced.

    Also fits the *data-side* dose-response so the model's measured gain
    (~1-2 rides per mm/h) can be compared with reality.
    """
    t0 = time.perf_counter()
    print("\n[BEHAVIOUR] residuals by calendar/weather + empirical dose-response")

    f = pd.read_parquet(daily_dir / "daily_forecasts.parquet")
    f["ts"] = pd.to_datetime(f["timestamp"])
    f["weekend"] = (f["ts"].dt.dayofweek >= 5).astype(int)
    f["hour"] = f["ts"].dt.hour
    f["month"] = f["ts"].dt.month
    f["cover80"] = ((f["actual"] >= f["p10"]) & (f["actual"] <= f["p90"])).astype(float)
    f["abs_err"] = f["residual"].abs()

    f.groupby(["weekend", "hour"]).agg(
        n=("residual", "size"),
        bias=("residual", "mean"),
        mae=("abs_err", "mean"),
        coverage80=("cover80", "mean"),
    ).reset_index().to_csv(out / "behavior_weekend_hour.csv", index=False)

    f["precip_bin"] = pd.cut(f["precip"], [-0.001, 0.0, 1.0, 5.0, np.inf],
                             labels=["none", "light", "moderate", "heavy"])
    f.groupby("precip_bin", observed=True).agg(
        n=("residual", "size"),
        bias=("residual", "mean"),
        mae=("abs_err", "mean"),
        coverage80=("cover80", "mean"),
        p10_negative=("p10", lambda s: float((s < 0).mean())),
    ).reset_index().to_csv(out / "behavior_by_precip.csv", index=False)

    f["temp_bin"] = pd.cut(f["temp"], [-30, 0, 10, 20, 30, 50],
                           labels=["freezing", "cold", "mild", "warm", "hot"])
    f.groupby("temp_bin", observed=True).agg(
        n=("residual", "size"),
        bias=("residual", "mean"),
        mae=("abs_err", "mean"),
        coverage80=("cover80", "mean"),
        p10_negative=("p10", lambda s: float((s < 0).mean())),
    ).reset_index().to_csv(out / "behavior_by_temp.csv", index=False)

    mon = f[(f["ts"].dt.dayofweek == 0) & (f["hour"].between(7, 9))]
    mon.groupby("window_idx").agg(mon_am_residual=("residual", "mean")).reset_index().merge(
        pd.read_parquet(daily_dir / "daily_windows.parquet")[["window_idx", "start_dow"]],
        on="window_idx",
    ).groupby("start_dow").agg(
        n=("mon_am_residual", "size"),
        mean_residual=("mon_am_residual", "mean"),
        sem=("mon_am_residual", lambda s: s.std() / np.sqrt(len(s))),
    ).reset_index().to_csv(out / "behavior_monday_by_start_dow.csv", index=False)

    # ---- data-side direct association
    # Calendar fixed effects plus year, temperature, humidity and holiday. The
    # model intervention changes precipitation while holding the other weather
    # covariates at their factual values, so the comparable data estimand is a
    # direct association, not a calendar-only total association.
    df = data.df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["dow"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["year"] = df["timestamp"].dt.year
    y = df["rides_started"].to_numpy(dtype=float)
    temp = df["temp"].to_numpy(dtype=float)
    humidity = df["humidity"].to_numpy(dtype=float)
    holiday = df["is_holiday"].to_numpy(dtype=float)
    X = np.column_stack([
        np.ones(len(df)),
        df["precip"].to_numpy(dtype=float),
        _dummy(df["hour"].to_numpy()),
        _dummy(df["dow"].to_numpy()),
        _dummy(df["month"].to_numpy()),
        _dummy(df["year"].to_numpy()),
        temp, temp ** 2, humidity, holiday,
    ])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    se = float(np.sqrt(np.sum(resid ** 2) / (len(y) - X.shape[1]) *
                       np.linalg.pinv(X.T @ X)[1, 1]))
    pd.DataFrame({
        "coefficient": ["rides_per_mm_per_hour"],
        "estimate": [float(beta[1])],
        "std_error": [se],
        "n": [len(df)],
        "controls": ["hour + weekday + month + year fixed effects; temperature, temperature^2, humidity, holiday"],
    }).to_csv(out / "empirical_dose_response.csv", index=False)

    # Binned direct association. The single linear coefficient above is a
    # summary slope; it is not a linearity test. The bins show the shape used by
    # Figure 2: steep at low rain, then a plateau. The 10+ bin is sparse and is
    # shown with its interval rather than used as a precise high-rain anchor.
    precip = df["precip"].to_numpy(dtype=float)
    X_fe = np.delete(X, 1, axis=1)          # all controls except precip
    beta_fe, *_ = np.linalg.lstsq(X_fe, y, rcond=None)
    resid_fe = y - X_fe @ beta_fe
    dry = resid_fe[precip <= 0]
    dry_mean = float(dry.mean())
    dry_se = float(dry.std(ddof=1) / np.sqrt(len(dry)))
    edges = [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, np.inf]
    labels = ["dry", "0-0.1", "0.1-0.5", "0.5-1", "1-2", "2-5", "5-10", "10+"]
    rows = [{
        "bin": "dry", "x": 0.0, "n": int(len(dry)), "mean_precip": 0.0,
        "drop": 0.0, "se": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
    }]
    for lo, hi, label in zip(edges[:-1], edges[1:], labels[1:]):
        if np.isfinite(hi):
            m = (precip > lo) & (precip <= hi)
            center = 0.5 * (lo + hi)
        else:
            m = precip > lo
            center = 20.0
        vals = resid_fe[m]
        if len(vals) == 0:
            continue
        bin_se = float(vals.std(ddof=1) / np.sqrt(len(vals)))
        drop = float(vals.mean() - dry_mean)
        half = 1.96 * float(np.sqrt(bin_se ** 2 + dry_se ** 2))
        rows.append({
            "bin": label, "x": float(center), "n": int(len(vals)),
            "mean_precip": float(precip[m].mean()), "drop": drop,
            "se": bin_se, "ci_lo": drop - half, "ci_hi": drop + half,
        })
    pd.DataFrame(rows).to_csv(out / "empirical_dose_curve.csv", index=False)

    print(f"  empirical dose-response: {beta[1]:+.2f} +/- {se:.2f} rides per mm/h")
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    print(pd.read_csv(out / "behavior_by_precip.csv").round(2).to_string(index=False))
    print(f"[BEHAVIOUR] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: IML  (PDP / ICE / 2-D interaction / exact covariate Shapley)
# ==========================================================================
def _forecast_mean(inner, ts) -> float:
    """Mean p50 over the 168-hour horizon (local predict path)."""
    with torch.no_grad():
        out = inner.predict([ts], HORIZON, tta_diff=False)[0][0].detach().cpu().numpy()
    return float(out[4].mean())


def _iml_ts(data: BikeData, end: int,
            precip_level: Optional[float] = None,
            temp_offset: float = 0.0,
            humidity_level: Optional[float] = None,
            holiday_level: Optional[float] = None):
    """Window with one or more controlled covariate branches."""
    from tirex2 import TimeseriesType

    c_start, p_start, p_end = data.window(end)
    a = data.arrays
    target = a["rides_started"][c_start:p_start].unsqueeze(0)
    hum = a["humidity"][c_start:p_start].clone()
    temp = a["temp"][c_start:p_end].clone()
    precip = a["precip"][c_start:p_end].clone()
    hol = a["is_holiday"][c_start:p_end].clone()
    if humidity_level is not None:
        hum[:] = float(humidity_level)
    if precip_level is not None:
        precip[MODEL_CONTEXT:] = float(precip_level)
    if temp_offset:
        temp[MODEL_CONTEXT:] = temp[MODEL_CONTEXT:] + float(temp_offset)
    if holiday_level is not None:
        hol[MODEL_CONTEXT:] = float(holiday_level)
    return TimeseriesType(
        target=target.to(_DEVICE),
        past_covariates=hum.unsqueeze(0).to(_DEVICE),
        future_covariates=torch.stack([temp, precip, hol]).to(_DEVICE),
    )


def _shapley_ts(data: BikeData, end: int, active: set):
    """Window with all covariates neutralised except the active branches."""
    from tirex2 import TimeseriesType

    c_start, p_start, p_end = data.window(end)
    a = data.arrays
    target = a["rides_started"][c_start:p_start].unsqueeze(0)
    hum = a["humidity"][c_start:p_start].clone()
    temp = a["temp"][c_start:p_end].clone()
    precip = a["precip"][c_start:p_end].clone()
    hol = a["is_holiday"][c_start:p_end].clone()
    if "humidity" not in active:
        hum[:] = hum.mean()
    if "temp" not in active:
        temp[MODEL_CONTEXT:] = temp[MODEL_CONTEXT:].mean()
    if "precip" not in active:
        precip[MODEL_CONTEXT:] = 0.0
    if "holiday" not in active:
        hol[MODEL_CONTEXT:] = 0.0
    return TimeseriesType(
        target=target.to(_DEVICE),
        past_covariates=hum.unsqueeze(0).to(_DEVICE),
        future_covariates=torch.stack([temp, precip, hol]).to(_DEVICE),
    )


def _manifest_windows(data: BikeData, per_stratum: int) -> List[dict]:
    man = pd.read_parquet("artifacts/stage1/stratified_300_windows.parquet")
    out = []
    for stratum, grp in man.groupby("stratum"):
        for rec in grp.head(per_stratum).itertuples():
            block = int(rec.block_id)
            out.append({
                "stratum": stratum,
                "block_id": block,
                "end": data.n - (block - 1) * HORIZON,
            })
    return out


def stage_iml(data: BikeData, inner, out: Path,
              n_ice: int = 10, n_surface: int = 6) -> None:
    """
    Interpretable-ML explanations following Molnar's IML book:
    PDP + ICE (one feature), a 2-D PDP (interaction / H-statistic), and exact
    Shapley values over the four covariate branches.
    """
    t0 = time.perf_counter()
    print("\n[IML] PDP / ICE / 2-D interaction / exact Shapley")

    ice_windows = _manifest_windows(data, n_ice)
    surf_windows = _manifest_windows(data, n_surface)

    # ---- 1. PDP + ICE -----------------------------------------------------
    ice_rows = []
    precip_levels = [0.0, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0]
    temp_offsets = [-10.0, -5.0, 0.0, 5.0, 10.0]
    for w in ice_windows:
        for level in precip_levels:
            m = _forecast_mean(inner, _iml_ts(data, w["end"], precip_level=level))
            ice_rows.append({**w, "feature": "precip", "level": level, "forecast_mean": m})
        for off in temp_offsets:
            m = _forecast_mean(inner, _iml_ts(data, w["end"], temp_offset=off))
            ice_rows.append({**w, "feature": "temp", "level": off, "forecast_mean": m})
    ice = pd.DataFrame(ice_rows)
    base = ice[ice["level"] == 0.0][["block_id", "feature", "forecast_mean"]] \
        .rename(columns={"forecast_mean": "baseline"})
    ice = ice.merge(base, on=["block_id", "feature"], how="left")
    ice["delta"] = ice["forecast_mean"] - ice["baseline"]
    ice.to_csv(out / "ice_pdp.csv", index=False)

    pdp = ice.groupby(["feature", "level"]).agg(
        pdp=("delta", "mean"),
        sd=("delta", "std"),
        q10=("delta", lambda s: s.quantile(0.10)),
        q90=("delta", lambda s: s.quantile(0.90)),
        n=("delta", "size"),
    ).reset_index()
    pdp.to_csv(out / "pdp_summary.csv", index=False)

    # ---- 1b. extra PDP / ICE: past humidity and holiday flag -------------
    # Kept here rather than in a separate script, so `--stage all` produces the
    # complete IML artifact set in one run.
    hum_levels = [30.0, 45.0, 60.0, 75.0, 90.0]
    hol_levels = [0.0, 1.0]
    hum_ref, hol_ref = 60.0, 0.0
    extra_rows = []
    for w in ice_windows:
        hum_base = _forecast_mean(inner, _iml_ts(data, w["end"], humidity_level=hum_ref))
        hol_base = _forecast_mean(inner, _iml_ts(data, w["end"], holiday_level=hol_ref))
        for level in hum_levels:
            m = _forecast_mean(inner, _iml_ts(data, w["end"], humidity_level=level))
            extra_rows.append({
                "stratum": w["stratum"], "block_id": w["block_id"], "end": w["end"],
                "feature": "humidity", "level": level,
                "forecast_mean": m, "baseline": hum_base, "delta": m - hum_base,
            })
        for level in hol_levels:
            m = _forecast_mean(inner, _iml_ts(data, w["end"], holiday_level=level))
            extra_rows.append({
                "stratum": w["stratum"], "block_id": w["block_id"], "end": w["end"],
                "feature": "holiday", "level": level,
                "forecast_mean": m, "baseline": hol_base, "delta": m - hol_base,
            })
    extra_ice = pd.DataFrame(extra_rows)
    extra_ice.to_csv(out / "ice_pdp_extra.csv", index=False)
    extra_pdp = extra_ice.groupby(["feature", "level"]).agg(
        pdp=("delta", "mean"),
        sd=("delta", "std"),
        q10=("delta", lambda s: s.quantile(0.10)),
        q90=("delta", lambda s: s.quantile(0.90)),
        n=("delta", "size"),
    ).reset_index()
    extra_pdp.to_csv(out / "pdp_extra_summary.csv", index=False)
    print("  extra humidity/holiday ICE rows:", len(extra_ice))

    # ---- 2. two-dimensional PDP + H-statistic -----------------------------
    grid_t = [-8.0, 0.0, 8.0]
    grid_p = [0.0, 5.0, 15.0]
    surf_rows = []
    for w in surf_windows:
        for t_off in grid_t:
            for p_lvl in grid_p:
                m = _forecast_mean(inner, _iml_ts(
                    data, w["end"], precip_level=p_lvl, temp_offset=t_off))
                surf_rows.append({**w, "temp_offset": t_off,
                                  "precip": p_lvl, "forecast_mean": m})
    surf = pd.DataFrame(surf_rows)
    zero = surf[(surf.temp_offset == 0.0) & (surf.precip == 0.0)][
        ["block_id", "forecast_mean"]].rename(columns={"forecast_mean": "baseline"})
    surf = surf.merge(zero, on="block_id", how="left")
    surf["delta"] = surf["forecast_mean"] - surf["baseline"]
    surf.to_csv(out / "pdp_2d_raw.csv", index=False)

    mean_surface = surf.groupby(["temp_offset", "precip"])["delta"].mean().unstack()
    # H-statistic on the 3x3 mean surface
    f = mean_surface.to_numpy()
    grand = f.mean()
    row = f.mean(axis=1, keepdims=True)
    col = f.mean(axis=0, keepdims=True)
    inter = f - row - col + grand
    h2 = float((inter ** 2).sum() / max(((f - grand) ** 2).sum(), 1e-12))
    mean_surface.to_csv(out / "pdp_2d_mean.csv")
    pd.DataFrame([{
        "h2": h2,
        "n_windows": len(surf_windows),
        "grid_temp": str(grid_t),
        "grid_precip": str(grid_p),
    }]).to_csv(out / "interaction_hstat.csv", index=False)

    # ---- 3. exact Shapley over four covariate branches --------------------
    branches = ["humidity", "temp", "precip", "holiday"]
    n = len(branches)
    from math import factorial
    shap_rows = []
    for w in surf_windows:
        v = {}
        for mask in range(1 << n):
            active = {branches[i] for i in range(n) if (mask >> i) & 1}
            v[mask] = _forecast_mean(inner, _shapley_ts(data, w["end"], active))
        for i, branch in enumerate(branches):
            phi = 0.0
            for mask in range(1 << n):
                if (mask >> i) & 1:
                    continue
                size = bin(mask).count("1")
                weight = factorial(size) * factorial(n - size - 1) / factorial(n)
                phi += weight * (v[mask | (1 << i)] - v[mask])
            shap_rows.append({
                **w,
                "branch": branch,
                "phi": phi,
                "v_none": v[0],
                "v_all": v[(1 << n) - 1],
            })
    shap = pd.DataFrame(shap_rows)
    shap.to_csv(out / "shapley_values.csv", index=False)
    summary = shap.groupby("branch").agg(
        mean_phi=("phi", "mean"),
        mean_abs_phi=("phi", lambda s: s.abs().mean()),
        share_abs=("phi", lambda s: s.abs().mean()),
    ).reset_index()
    summary["share_abs"] = summary["share_abs"] / summary["share_abs"].sum()
    summary.to_csv(out / "shapley_summary.csv", index=False)

    print("  PDP (rain):", pdp[pdp.feature == "precip"][["level", "pdp"]].round(2).to_dict("records"))
    print(f"  interaction H2 = {h2:.3f}")
    print(summary.round(3).to_string(index=False))
    print(f"[IML] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: xLSTM INTERNALS  (local cells, no forecast API)
# ==========================================================================
def _local_inputs(inner, ts):
    """Run the local stack and return the input to every block.

    This bypasses `forecast`/`predict` entirely: the postprocessor, scaler,
    tokenizer and embedding are called locally, then each block is called
    directly on its input tensor.
    """
    batch, _args, _kwargs = inner.postprocessor.transform_input(
        [ts.target], HORIZON,
        past_covariates=[ts.past_covariates],
        past_future_covariates=[ts.future_covariates],
        tta_diff=False,
    )
    batch["x"] = inner._fix_context_size(HORIZON, batch["x"], True)
    x, gv, tm, kcm, _ss, _tok = inner._prepare_forward(batch)
    inputs = []
    with torch.no_grad():
        for blk in inner.stack:
            inputs.append(x.detach().clone())
            x, _ = blk(x, group_vector=gv, target_mask=tm,
                       known_covariate_mask=kcm, state=None)
    return inputs, gv, tm, kcm


def _gate_and_state(cell, xn):
    """Forget-gate mean (target row) and hidden-state norm per token."""
    V, T, _ = xn.shape
    if hasattr(cell, "fgate"):  # sLSTM
        fg = cell.fgate(xn)
        ig = cell.igate(xn)
        zg = cell.zgate(xn)
        og = cell.ogate(xn)
        wx = torch.stack([fg, ig, zg, og], dim=2)
        wx = wx.reshape(*wx.shape[:-1], cell.config.num_heads, -1)
        y, _ = flashrnn(Wx=wx, R=cell.get_R(), b=cell.get_bias(),
                        config=cell.config)
        state = y[0][0].norm(dim=-1).mean(dim=-1)
        forget = torch.sigmoid(fg[0]).mean(dim=-1)
        return forget, state
    # mLSTM
    cap = float(cell.config.gate_soft_cap)
    fp = cap * torch.tanh(cell.fgate_preact(xn) / cap)
    ip = cap * torch.tanh(cell.igate_preact(xn) / cap)
    q = cell.q(xn).reshape(V, T, cell.config.num_heads, -1).transpose(1, 2)
    k = cell.k(xn).reshape(V, T, cell.config.num_heads, -1).transpose(1, 2)
    v = cell.v(xn).reshape(V, T, cell.config.num_heads, -1).transpose(1, 2)
    h = cell.mlstm_backend(q=q, k=k, v=v,
                           i=ip.transpose(1, 2), f=fp.transpose(1, 2))
    state = h[0].norm(dim=-1).mean(dim=0)
    forget = torch.sigmoid(fp[0]).mean(dim=-1)
    return forget, state


def stage_xlstm(data: BikeData, inner, out: Path) -> None:
    """Forget-gate and state profiles for storm/dry/worst/best windows."""
    t0 = time.perf_counter()
    print("\n[xLSTM] local gate and state profiles")

    daily = Path("artifacts/phase2_deep/daily")
    w = pd.read_parquet(daily / "daily_windows.parquet")
    picks = [
        ("storm", w.nlargest(1, "total_precip_mm").iloc[0]),
        ("dry", w.nsmallest(1, "total_precip_mm").iloc[0]),
        ("worst", w.nlargest(1, "mae").iloc[0]),
        ("best", w.nsmallest(1, "mae").iloc[0]),
    ]

    forget_rows, state_rows, summary_rows = [], [], []
    for label, rec in picks:
        start = pd.Timestamp(rec["forecast_start"])
        end = int(data.df.index[data.df["timestamp"] == start][0]) + HORIZON
        ts = make_ts(data, end)
        inputs, _gv, _tm, _kcm = _local_inputs(inner, ts)
        for i, blk in enumerate(inner.stack):
            mixer = blk.time_mixer
            cell = mixer.fwd_cell
            xn = mixer.norm_lstm(inputs[i])
            with torch.no_grad():
                forget, state = _gate_and_state(cell, xn)
            cell_type = "mLSTM" if i % 2 == 0 else "sLSTM"
            for t in range(state.shape[0]):
                forget_rows.append({"window": label, "block": i, "cell": cell_type,
                                    "token": t, "forget": float(forget[t])})
                state_rows.append({"window": label, "block": i, "cell": cell_type,
                                   "token": t, "state_norm": float(state[t])})
            fmean = float(forget.mean())
            summary_rows.append({
                "window": label, "block": i, "cell": cell_type,
                "forget_mean": fmean,
                "forget_sd": float(forget.std()),
                "state_mean": float(state.mean()),
                "effective_horizon_patches": float(1.0 / max(1e-3, 1.0 - fmean)),
                "effective_horizon_hours": float(PATCH / max(1e-3, 1.0 - fmean)),
            })
        print(f"  {label}: done")

    pd.DataFrame(forget_rows).to_csv(out / "xlstm_forget_profiles.csv", index=False)
    pd.DataFrame(state_rows).to_csv(out / "xlstm_state_profiles.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(out / "xlstm_summary.csv", index=False)
    print(f"[xLSTM] done in {fmt_secs(t0)}")


def stage_xlstm_shock(data: BikeData, inner, out: Path) -> None:
    """
    Localised perturbation at token 67 (future hour 96) applied to the
    precipitation row of a block input, then run the *reverse* cell directly.
    This isolates the backward propagation of the bidirectional time mixer.
    """
    t0 = time.perf_counter()
    print("\n[xLSTM] reverse-cell shock propagation")

    daily = Path("artifacts/phase2_deep/daily")
    w = pd.read_parquet(daily / "daily_windows.parquet")
    picks = [
        ("storm", w.nlargest(1, "total_precip_mm").iloc[0]),
        ("dry", w.nsmallest(1, "total_precip_mm").iloc[0]),
    ]
    rows = []
    for label, rec in picks:
        start = pd.Timestamp(rec["forecast_start"])
        end = int(data.df.index[data.df["timestamp"] == start][0]) + HORIZON
        ts = make_ts(data, end)
        inputs, _gv, tm, kcm = _local_inputs(inner, ts)
        for bi in [0, 1, 8, 9]:
            mixer = inner.stack[bi].time_mixer
            cell = mixer.fwd_cell
            xn = mixer.norm_lstm(inputs[bi])
            _fwd, x_rev, _fidx, ridx = mixer._split(xn, tm, kcm)
            row = int((ridx == 3).nonzero(as_tuple=True)[0].item())  # precip
            xr = x_rev.clone()
            xr[row, 67] += 5.0
            with torch.no_grad():
                rb = torch.flip(cell(torch.flip(x_rev, dims=(1,))), dims=(1,))
                rm = torch.flip(cell(torch.flip(xr, dims=(1,))), dims=(1,))
            delta = (rm[row] - rb[row]).norm(dim=-1)
            base = rb[row].norm(dim=-1)
            for t in range(delta.shape[0]):
                rows.append({
                    "window": label, "block": bi,
                    "cell": "mLSTM" if bi % 2 == 0 else "sLSTM",
                    "token": t, "delta_norm": float(delta[t]),
                    "base_norm": float(base[t]),
                })
        print(f"  {label}: done")
    df = pd.DataFrame(rows)
    df.to_csv(out / "xlstm_shock.csv", index=False)

    summary = df.groupby(["window", "block", "cell"]).agg(
        peak_token=("delta_norm", lambda s: int(s.reset_index(drop=True).idxmax())),
        peak_delta=("delta_norm", "max"),
        last_nonzero=("delta_norm", lambda s: int(np.where(s.to_numpy() > 1e-4)[0].max())),
        total_delta=("delta_norm", "sum"),
    ).reset_index()
    summary.to_csv(out / "xlstm_shock_summary.csv", index=False)
    print(summary.round(2).to_string(index=False))
    print(f"[xLSTM] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: xLSTM WINDOW BANK  (24 windows with full internals for the explorer)
# ==========================================================================
def stage_xlstm_windows(data: BikeData, inner, out: Path) -> None:
    """
    Compute gates, state norms and reverse-cell shock profiles for a curated
    set of windows. Used by the article's drill-down explorer.
    """
    t0 = time.perf_counter()
    print("\n[xLSTM] window bank for the explorer")

    daily = Path("artifacts/phase2_deep/daily")
    w = pd.read_parquet(daily / "daily_windows.parquet")
    step = max(1, len(w) // 20)
    picks = w.iloc[::step].copy()
    extremes = pd.concat([
        w.nlargest(1, "total_precip_mm"),
        w.nsmallest(1, "total_precip_mm"),
        w.nlargest(1, "mae"),
        w.nsmallest(1, "mae"),
    ])
    picks = pd.concat([picks, extremes]).drop_duplicates("window_idx")
    picks = picks.sort_values("forecast_start").reset_index(drop=True)
    print(f"  selected {len(picks)} windows")

    index_rows, gate_rows, state_rows, shock_rows = [], [], [], []
    for rec in picks.itertuples():
        start = pd.Timestamp(rec.forecast_start)
        end = int(data.df.index[data.df["timestamp"] == start][0]) + HORIZON
        ts = make_ts(data, end)
        inputs, _gv, tm, kcm = _local_inputs(inner, ts)

        regime = "storm" if rec.total_precip_mm >= 20 else "dry" if rec.total_precip_mm < 1 else "mixed"
        error_tag = "high" if rec.mae >= 150 else "low" if rec.mae <= 50 else "mid"
        index_rows.append({
            "window_idx": int(rec.window_idx),
            "forecast_start": str(start),
            "season": int(rec.season),
            "start_dow": int(rec.start_dow),
            "bias": float(rec.bias),
            "mae": float(rec.mae),
            "rain": float(rec.total_precip_mm),
            "temp": float(rec.mean_temp),
            "p10_negative_hours": int(rec.p10_negative_hours),
            "width80_mean": float(rec.width80_mean),
            "regime": regime,
            "error_tag": error_tag,
        })

        for bi, blk in enumerate(inner.stack):
            mixer = blk.time_mixer
            cell = mixer.fwd_cell
            cell_type = "mLSTM" if bi % 2 == 0 else "sLSTM"
            xn = mixer.norm_lstm(inputs[bi])
            with torch.no_grad():
                forget, state = _gate_and_state(cell, xn)
                _fwd, x_rev, _fidx, ridx = mixer._split(xn, tm, kcm)
                row = int((ridx == 3).nonzero(as_tuple=True)[0].item())
                xr = x_rev.clone()
                xr[row, 67] += 5.0
                rb = torch.flip(cell(torch.flip(x_rev, dims=(1,))), dims=(1,))
                rm = torch.flip(cell(torch.flip(xr, dims=(1,))), dims=(1,))
                shock = (rm[row] - rb[row]).norm(dim=-1)
            for t in range(74):
                gate_rows.append({"window_idx": int(rec.window_idx), "block": bi,
                                  "cell": cell_type, "token": t,
                                  "forget": float(forget[t])})
                state_rows.append({"window_idx": int(rec.window_idx), "block": bi,
                                   "cell": cell_type, "token": t,
                                   "state_norm": float(state[t])})
                shock_rows.append({"window_idx": int(rec.window_idx), "block": bi,
                                   "cell": cell_type, "token": t,
                                   "delta_norm": float(shock[t])})
        if (len(index_rows)) % 5 == 0:
            print(f"  {len(index_rows)}/{len(picks)} ({fmt_secs(t0)})")

    pd.DataFrame(index_rows).to_csv(out / "window_index.csv", index=False)
    pd.DataFrame(gate_rows).to_csv(out / "window_gates.csv", index=False)
    pd.DataFrame(state_rows).to_csv(out / "window_state.csv", index=False)
    pd.DataFrame(shock_rows).to_csv(out / "window_shock.csv", index=False)
    print(f"[xLSTM] window bank done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: NEW INSIGHTS  (calendar template, confidence band, holidays, memory)
# ==========================================================================
def _r2_dummies(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return 1.0 - float((resid ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def stage_insights(data: BikeData, out: Path) -> None:
    """
    Four diagnostics that cut across the earlier sections:
      * how much of the forecast is calendar vs weather,
      * whether the interval width tracks difficulty or demand,
      * holiday sub-clusters,
      * residual autocorrelation (are mistakes hourly noise or regime errors?).
    Also records impossible outputs and the seasonal-naive baseline.
    """
    t0 = time.perf_counter()
    print("\n[INSIGHTS] calendar template, confidence, holidays, error memory")
    import holidays as holidays_pkg

    f = pd.read_parquet(Path("artifacts/phase2_deep/daily/daily_forecasts.parquet"))
    f["ts"] = pd.to_datetime(f["timestamp"])
    h = data.df.set_index("timestamp")
    f = f.merge(h[["precip", "temp", "is_holiday"]], left_on="ts",
                right_index=True, how="left", suffixes=("", "_gt"))
    f["date"] = f.ts.dt.date
    f["width"] = f.p90 - f.p10
    f["cover"] = ((f.actual >= f.p10) & (f.actual <= f.p90)).astype(float)
    wmeta = pd.read_parquet(Path("artifacts/phase2_deep/daily/daily_windows.parquet"))[
        ["window_idx", "total_precip_mm"]]
    f = f.merge(wmeta, on="window_idx", how="left")
    f["regime_w"] = np.where(f.total_precip_mm >= 20, "storm",
                             np.where(f.total_precip_mm < 1, "dry", "mixed"))

    # ---- 1. calendar vs weather ------------------------------------------
    cal = np.column_stack([
        _dummy(f.hour.to_numpy()),
        _dummy(f.dow.to_numpy()),
        _dummy(f.ts.dt.month.to_numpy()),
        f.is_holiday.to_numpy(),
    ])
    wx = np.column_stack([f.temp_gt.to_numpy(), f.precip_gt.to_numpy()])
    rows = []
    for name, y in [("p50", f.p50.to_numpy()), ("actual", f.actual.to_numpy())]:
        r_cal = _r2_dummies(cal, y)
        r_all = _r2_dummies(np.column_stack([cal, wx]), y)
        rows.append({"target": name, "calendar_r2": r_cal,
                     "calendar_plus_weather_r2": r_all,
                     "weather_partial_r2": r_all - r_cal})
    pd.DataFrame(rows).to_csv(out / "calendar_weather_r2.csv", index=False)

    # ---- 2. width vs demand / calibration --------------------------------
    w = f.groupby("window_idx").agg(
        demand=("actual", "mean"), width=("width", "mean"),
        mae=("residual", lambda s: s.abs().mean()),
    ).reset_index()
    w.to_csv(out / "width_vs_demand.csv", index=False)

    f["pbin"] = pd.cut(f.precip, [-0.01, 0.0, 1.0, 5.0, np.inf],
                       labels=["none", "light", "moderate", "heavy"])
    calib = f.groupby("pbin", observed=True).agg(
        hours=("residual", "size"),
        mae=("residual", lambda s: s.abs().mean()),
        width=("width", "mean"),
        coverage=("cover", "mean"),
    ).reset_index()
    calib["mae_over_width"] = calib.mae / calib.width
    calib.to_csv(out / "calibration_by_precip.csv", index=False)

    # ---- 3. holiday sub-clusters -----------------------------------------
    us = holidays_pkg.US(years=range(f.ts.dt.year.min(), f.ts.dt.year.max() + 1))
    f["holiday_name"] = f.date.map(us.get)
    f["holiday_name"] = f["holiday_name"].str.replace(" (observed)", "", regex=False)
    hol = f[f.holiday_name.notna()].groupby("holiday_name").agg(
        n_days=("date", "nunique"),
        hours=("residual", "size"),
        bias=("residual", "mean"),
        mae=("residual", lambda s: s.abs().mean()),
        coverage=("cover", "mean"),
    ).reset_index()
    hol.to_csv(out / "holidays.csv", index=False)

    base = f[f.holiday_name.isna()]
    pd.DataFrame([{
        "reference": "non-holiday",
        "bias": base.residual.mean(),
        "mae": base.residual.abs().mean(),
        "coverage": base.cover.mean(),
    }]).to_csv(out / "holiday_reference.csv", index=False)

    # ---- 4. residual autocorrelation -------------------------------------
    def ac(s, lag):
        s = s - s.mean()
        return float((s.values[:-lag] * s.values[lag:]).sum() / (s.values * s.values).sum())

    f["regime"] = f["regime_w"]
    rows = []
    for reg, g in f.groupby("regime"):
        for lag in [1, 2, 3, 6, 12, 24]:
            vals = [ac(x.residual, lag) for _, x in g.groupby("window_idx") if len(x) == 168]
            rows.append({"regime": reg, "lag": lag,
                         "autocorrelation": float(np.mean(vals)) if vals else np.nan})
    pd.DataFrame(rows).to_csv(out / "residual_autocorrelation.csv", index=False)

    # ---- 5. baselines and shrinkage --------------------------------------
    hh = h.copy()
    hh["naive168"] = hh.rides_started.shift(168)
    hh["naive24"] = hh.rides_started.shift(24)
    f = f.merge(hh[["naive168", "naive24"]], left_on="ts", right_index=True, how="left")
    base_rows = []
    for (reg, dt), g in f.groupby(["regime_w", f.dow.isin([5, 6]).map({True: "weekend", False: "weekday"})]):
        base_rows.append({
            "regime": reg, "daytype": dt,
            "model": float(g.residual.abs().mean()),
            "naive_1w": float((g.naive168 - g.actual).abs().mean()),
            "naive_1d": float((g.naive24 - g.actual).abs().mean()),
        })
    pd.DataFrame(base_rows).to_csv(out / "baselines.csv", index=False)

    ww = f.groupby("window_idx").agg(act=("actual", "mean"), pred=("p50", "mean")).reset_index()
    slope = float(np.polyfit(ww.act, ww.pred, 1)[0])
    pd.DataFrame([{
        "slope_mean_p50_vs_mean_actual": slope,
        "corr": float(ww.act.corr(ww.pred)),
        "corr_bias_level": float(ww.act.corr(ww.pred - ww.act)),
    }]).to_csv(out / "shrinkage.csv", index=False)

    # ---- 6. impossible outputs -------------------------------------------
    pd.DataFrame([{
        "p10_negative_rate": float((f.p10 < 0).mean()),
        "p50_negative_rate": float((f.p50 < 0).mean()),
        "min_p10": float(f.p10.min()),
        "min_p50": float(f.p50.min()),
        "share_hours_below_p10": float((f.actual < f.p10).mean()),
    }]).to_csv(out / "impossible_outputs.csv", index=False)

    print("  calendar/weather partial R2:",
          pd.read_csv(out / "calendar_weather_r2.csv").to_dict("records"))
    print("  holidays:",
          pd.read_csv(out / "holidays.csv").sort_values("bias")[["holiday_name", "bias"]].head(3).to_dict("records"))
    print(f"[INSIGHTS] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: PATCH-OFFSET TEST (two-way fixed effects + permutation null)
# ==========================================================================
def _ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float((resid ** 2).sum()) / max(ss_tot, 1e-12)


def _dummy(values: np.ndarray, drop_first: bool = True) -> np.ndarray:
    levels = np.unique(values)
    if drop_first:
        levels = levels[1:]
    return np.stack([(values == lv).astype(float) for lv in levels], axis=1)


def stage_offsets(daily_dir: Path, out: Path, n_perm: int = 200) -> None:
    """
    Is TiRex-2's error sensitive to where an hour falls inside a 32 h patch?

    With the 173 h sampling stride, hour-of-day and intra-patch offset are no
    longer collinear, so the offset effect can be estimated while controlling
    for hour-of-day. We fit |residual| ~ hour dummies (+ offset dummies) and
    compare against a permutation null in which offsets are shuffled *within*
    each hour (preserving the hour marginal, destroying the offset link).
    """
    t0 = time.perf_counter()
    print("\n[OFFSETS] intra-patch offset effect with hour-of-day controlled")

    f = pd.read_parquet(daily_dir / "daily_forecasts.parquet")
    f["hour"] = pd.to_datetime(f["timestamp"]).dt.hour
    y = f["residual"].abs().to_numpy()
    hour = f["hour"].to_numpy()
    offset = f["patch_offset"].to_numpy()
    window = f["window_idx"].to_numpy()

    X_hour = np.column_stack([np.ones(len(f)), _dummy(hour)])
    X_off = _dummy(offset)
    r2_hour = _ols_r2(X_hour, y)
    r2_both = _ols_r2(np.column_stack([X_hour, X_off]), y)
    delta_r2 = r2_both - r2_hour

    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(n_perm):
        perm = offset.copy()
        for h in np.unique(hour):
            idx = np.where(hour == h)[0]
            perm[idx] = rng.permutation(perm[idx])
        null.append(_ols_r2(np.column_stack([X_hour, _dummy(perm)]), y) - r2_hour)
    null = np.asarray(null)
    p_value = float((null >= delta_r2).mean())

    # adjusted offset profile: remove hour means (two-way additive fit)
    df = pd.DataFrame({"hour": hour, "offset": offset, "abs_err": y,
                       "window": window, "residual": f["residual"].to_numpy()})
    hour_mean = df.groupby("hour")["abs_err"].transform("mean")
    df["adj_abs_err"] = df["abs_err"] - hour_mean + df["abs_err"].mean()
    prof = df.groupby("offset")["adj_abs_err"].mean().rename("hour_adjusted_mae").reset_index()
    prof.to_csv(out / "offset_adjusted_profile.csv", index=False)

    mat = df.pivot_table(index="hour", columns="offset", values="adj_abs_err", aggfunc="mean")
    mat.to_csv(out / "offset_adjusted_matrix.csv")

    # same for signed residual (bias)
    df["adj_residual"] = df["residual"] - df.groupby("hour")["residual"].transform("mean")
    df.groupby("offset")["adj_residual"].mean().rename("hour_adjusted_bias").reset_index().to_csv(
        out / "offset_adjusted_bias.csv", index=False
    )

    pd.DataFrame({
        "metric": ["delta_r2_offset_given_hour", "p_value_permutation",
                   "r2_hour_only", "r2_hour_plus_offset", "n_observations"],
        "value": [delta_r2, p_value, r2_hour, r2_both, len(f)],
    }).to_csv(out / "offset_test.csv", index=False)

    print(f"  delta R2 (offset | hour) = {delta_r2:.5f} | permutation p = {p_value:.4f}")
    print(prof.round(2).to_string(index=False))
    print(f"[OFFSETS] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: COVARIATE SPECTRAL RESPONSE + RAIN DOSE-RESPONSE
# ==========================================================================
def stage_covariate_response(data: BikeData, inner, out: Path) -> None:
    """
    Push a known future-covariate signal and measure how much of it reaches the
    median forecast. Two experiments:

    dose   constant future precipitation of 0, 1, 5, 10, 20 mm/h
    sweep  sinusoidal future precipitation / temperature with period T

    This is the covariate analogue of stage_spectral: if TiRex-2 "ignores rain",
    the dose slope and the sweep gain should both be ~0, and any claim about a
    32 h boxcar filter must show up as a frequency-dependent gain.
    """
    t0 = time.perf_counter()
    print("\n[COVARIATE RESPONSE] dose-response and frequency response of rain/temp")
    from tirex2 import TimeseriesType

    ends = [data.n - 1, data.n - 1 - 400 * 24, data.n - 1 - 800 * 24]

    def future_curve(kind: str, level_or_amp: float, period: Optional[float], end: int):
        c_start, p_start, p_end = data.window(end)
        a = data.arrays
        temp = a["temp"][c_start:p_end].clone()
        precip = a["precip"][c_start:p_end].clone()
        hol = a["is_holiday"][c_start:p_end].clone()
        h = torch.arange(HORIZON, dtype=torch.float32)
        if kind == "precip_const":
            precip[MODEL_CONTEXT:] = float(level_or_amp)
        elif kind == "precip_sin":
            precip[MODEL_CONTEXT:] = float(level_or_amp) * (
                1.0 + torch.sin(2 * np.pi * h / period)
            )
        elif kind == "temp_sin":
            base = float(temp[MODEL_CONTEXT:].mean())
            temp[MODEL_CONTEXT:] = base + float(level_or_amp) * torch.sin(
                2 * np.pi * h / period
            )
        return TimeseriesType(
            target=a["rides_started"][c_start:p_start].unsqueeze(0),
            past_covariates=a["humidity"][c_start:p_start].unsqueeze(0),
            future_covariates=torch.stack([temp, precip, hol]),
        )

    rows = []
    for end in ends:
        c_start, p_start, p_end = data.window(end)
        base = forecast_p50(inner, future_curve("precip_const", 0.0, None, end))
        for level in [0.0, 1.0, 5.0, 10.0, 20.0]:
            fc = forecast_p50(inner, future_curve("precip_const", level, None, end))
            rows.append({
                "experiment": "dose", "channel": "precip", "level": level,
                "period_hours": np.nan, "window_end": str(data.timestamps.iloc[end]),
                "delta_p50_mean": float((fc - base).mean()),
                "delta_p50_p10": float(np.percentile(fc - base, 10)),
                "delta_p50_p90": float(np.percentile(fc - base, 90)),
            })
        for channel in ["precip", "temp"]:
            for period in [3, 6, 12, 24, 48, 96, 168]:
                amp = 5.0 if channel == "precip" else 5.0
                fc = forecast_p50(
                    inner, future_curve(f"{channel}_sin", amp, period, end)
                )
                d = fc - base
                rows.append({
                    "experiment": "sweep", "channel": channel, "level": amp,
                    "period_hours": period,
                    "window_end": str(data.timestamps.iloc[end]),
                    "delta_p50_mean": float(d.mean()),
                    "delta_p50_amplitude": float((d.max() - d.min()) / 2.0),
                    "delta_p50_p10": float(np.percentile(d, 10)),
                    "delta_p50_p90": float(np.percentile(d, 90)),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "covariate_response_raw.csv", index=False)
    dose = df[df.experiment == "dose"].groupby("level")[
        ["delta_p50_mean", "delta_p50_amplitude"]
    ].mean().reset_index()
    dose.to_csv(out / "covariate_dose_response.csv", index=False)
    sweep = df[df.experiment == "sweep"].groupby(["channel", "period_hours"])[
        ["delta_p50_amplitude", "delta_p50_mean"]
    ].agg(["mean", "std"]).reset_index()
    sweep.columns = ["channel", "period_hours", "amplitude_mean", "amplitude_sd",
                     "mean_mean", "mean_sd"]
    sweep.to_csv(out / "covariate_frequency_response.csv", index=False)
    print(dose.round(2).to_string(index=False))
    print(sweep.round(2).to_string(index=False))
    print(f"[COVARIATE RESPONSE] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: ATTENTION DETAIL (per-head 5x5 matrices for the article)
# ==========================================================================
def stage_attention_detail(data: BikeData, inner, out: Path, n_windows: int = 6) -> None:
    """
    Capture the full per-head variate-attention matrix for a handful of
    contrasting windows. Used by the article's attention explorer.
    """
    t0 = time.perf_counter()
    print("\n[ATTENTION DETAIL] per-head 5x5 matrices")

    daily = Path("artifacts/phase2_deep/daily")
    windows = pd.read_parquet(daily / "daily_windows.parquet")
    picks = pd.concat([
        windows.nlargest(2, "total_precip_mm"),
        windows.nlargest(2, "mae"),
        windows.nsmallest(1, "mae"),
        windows.nlargest(1, "bias"),
    ]).drop_duplicates("window_idx").head(n_windows)

    layers = ["stack.1", "stack.3", "stack.5", "stack.7", "stack.9", "stack.11"]
    rows, meta = [], []

    for _, rec in picks.iterrows():
        start = pd.Timestamp(rec["forecast_start"])
        idx = int(data.df.index[data.df["timestamp"] == start][0])
        end = idx + HORIZON
        ts = make_ts(data, end)

        captured = {}
        handles = []
        for layer in layers:
            block = int(layer.split(".")[1])
            mod = inner.stack[block].variate_mixer.attn

            def hook(m, args, kwargs, layer=layer):
                captured[layer] = _attention_math(
                    m, args[0], kwargs.get("group_vector"), kwargs.get("target_mask")
                ).detach().cpu().numpy()

            handles.append(mod.register_forward_pre_hook(hook, with_kwargs=True))
        with torch.no_grad():
            inner.predict([ts], HORIZON)
        for h in handles:
            h.remove()

        for layer, a in captured.items():
            a_fc = a[N_CONTEXT_TOKENS:N_CONTEXT_TOKENS + FORECAST_TOKENS].mean(axis=0)
            for head in range(a_fc.shape[0]):
                for qi, q in enumerate(VARIATE_NAMES):
                    for ki, k in enumerate(VARIATE_NAMES):
                        rows.append({
                            "window_idx": int(rec["window_idx"]),
                            "layer": layer,
                            "head": head,
                            "query": q,
                            "key": k,
                            "weight": float(a_fc[head, qi, ki]),
                        })
        meta.append({
            "window_idx": int(rec["window_idx"]),
            "forecast_start": str(start),
            "total_precip_mm": float(rec["total_precip_mm"]),
            "mean_temp": float(rec["mean_temp"]),
            "mae": float(rec["mae"]),
            "bias": float(rec["bias"]),
        })

    pd.DataFrame(rows).to_csv(out / "attention_detail.csv", index=False)
    pd.DataFrame(meta).to_csv(out / "attention_detail_windows.csv", index=False)
    print(f"[ATTENTION DETAIL] {len(rows)} weights for {len(meta)} windows "
          f"in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: OCCLUSION  (real channel importance, replaces gradient saliency)
# ==========================================================================
def stage_occlusion(data: BikeData, inner, out: Path, n_per_stratum: int = 25) -> None:
    t0 = time.perf_counter()
    print("\n[OCCLUSION] zero / permute future channels")

    man = pd.read_parquet("artifacts/stage1/stratified_300_windows.parquet")
    rows = []
    rng = np.random.default_rng(SEED)

    for stratum, grp in man.groupby("stratum"):
        for _, rec in grp.head(n_per_stratum).iterrows():
            block = int(rec["block_id"])
            end = data.n - (block - 1) * HORIZON
            base = forecast_all(inner, make_ts(data, end))
            variants = {
                "precip_zero": make_ts(data, end, dry=True),
                "temp_zero": make_ts(data, end, zero_channel="temp"),
                "holiday_zero": make_ts(data, end, zero_channel="is_holiday"),
                "temp_plus_5c": make_ts(data, end, temp_offset=5.0),
            }
            for name, ts in variants.items():
                alt = forecast_all(inner, ts)
                rows.append({
                    "stratum": stratum,
                    "block_id": block,
                    "variant": name,
                    "delta_p50_mean": float((alt[4] - base[4]).mean()),
                    "delta_p50_rain_hours": float(
                        (alt[4] - base[4])[
                            data.arrays["precip"][
                                data.window(end)[1]:data.window(end)[2]
                            ].numpy() > 0.1
                        ].mean()
                    ) if (data.arrays["precip"][
                        data.window(end)[1]:data.window(end)[2]
                    ].numpy() > 0.1).any() else np.nan,
                    "delta_width80_mean": float(((alt[8] - alt[0]) - (base[8] - base[0])).mean()),
                    "delta_bias_vs_actual": float((
                        (data.arrays["rides_started"][data.window(end)[1]:data.window(end)[2]].numpy() - alt[4]).mean()
                        - (data.arrays["rides_started"][data.window(end)[1]:data.window(end)[2]].numpy() - base[4]).mean()
                    )),
                })
    df = pd.DataFrame(rows)
    df.to_csv(out / "occlusion_channels.csv", index=False)
    summary = (
        df.groupby(["stratum", "variant"])[
            ["delta_p50_mean", "delta_p50_rain_hours", "delta_width80_mean", "delta_bias_vs_actual"]
        ].mean().reset_index()
    )
    summary.to_csv(out / "occlusion_summary.csv", index=False)
    print(summary.round(2).to_string(index=False))
    print(f"[OCCLUSION] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: ACTIVATION PATCHING
# ==========================================================================
def _capture_block_inputs(inner, ts) -> Dict[int, torch.Tensor]:
    store: Dict[int, torch.Tensor] = {}
    handles = []
    for i, blk in enumerate(inner.stack):
        handles.append(blk.register_forward_pre_hook(
            lambda mod, args, i=i: store.__setitem__(i, args[0].detach().clone())
        ))
    with torch.no_grad():
        f = inner.predict([ts], HORIZON)[0]
    for h in handles:
        h.remove()
    store["forecast"] = f[0].detach()
    return store


def stage_patching(data: BikeData, inner, out: Path, n_per_stratum: int = 12) -> None:
    t0 = time.perf_counter()
    print("\n[PATCHING] graft dry precip token into factual run, layer by layer")

    man = pd.read_parquet("artifacts/stage1/stratified_300_windows.parquet")
    rows = []

    for stratum, grp in man.groupby("stratum"):
        for _, rec in grp.head(n_per_stratum).iterrows():
            block = int(rec["block_id"])
            end = data.n - (block - 1) * HORIZON
            fact = _capture_block_inputs(inner, make_ts(data, end))
            dry = _capture_block_inputs(inner, make_ts(data, end, dry=True))
            f_fact = fact["forecast"].numpy()
            f_dry = dry["forecast"].numpy()
            denom = np.linalg.norm(f_fact - f_dry)
            if denom < 1e-6:
                continue

            for layer in range(len(inner.stack)):
                src = dry[layer]

                def patch(mod, args, src=src):
                    x = args[0].clone()
                    x[3] = src[3]
                    return (x,)

                h = inner.stack[layer].register_forward_pre_hook(patch)
                with torch.no_grad():
                    f_patch = inner.predict([make_ts(data, end)], HORIZON)[0][0].numpy()
                h.remove()

                rows.append({
                    "stratum": stratum,
                    "block_id": block,
                    "layer": layer,
                    "cell": "mLSTM" if layer % 2 == 0 else "sLSTM",
                    "factual_vs_dry_norm": float(denom),
                    "patch_shift_norm": float(np.linalg.norm(f_patch - f_fact)),
                    "recovery_toward_dry": float(
                        1.0 - np.linalg.norm(f_patch - f_dry) / denom
                    ),
                    "delta_p50_mean": float((f_patch - f_fact)[4].mean()),
                })
        print(f"  stratum {stratum}: {len(rows)} rows ({fmt_secs(t0)})")

    df = pd.DataFrame(rows)
    df.to_csv(out / "patching_curve.csv", index=False)
    summary = df.groupby(["stratum", "layer", "cell"]).agg(
        recovery=("recovery_toward_dry", "mean"),
        delta=("delta_p50_mean", "mean"),
        n=("block_id", "size"),
    ).reset_index()
    summary.to_csv(out / "patching_summary.csv", index=False)
    print(summary[summary.stratum == "heavy_rain_counterfactual"].round(3).to_string(index=False))
    print(f"[PATCHING] done in {fmt_secs(t0)}")


# ==========================================================================
# STAGE: SPECTRAL RESPONSE
# ==========================================================================
def stage_spectral(inner, out: Path) -> None:
    """Measure the model's amplitude response to a pure sinusoid."""
    t0 = time.perf_counter()
    print("\n[SPECTRAL] measured frequency response (pure sinusoids)")
    from tirex2 import TimeseriesType

    periods = [3, 4, 6, 8, 12, 16, 24, 32, 36, 48, 72, 96, 168, 336]
    rows = []
    for T in periods:
        t = torch.arange(MODEL_CONTEXT + HORIZON, dtype=torch.float32)
        y = 200.0 + 80.0 * torch.sin(2 * np.pi * t / T)
        ts = TimeseriesType(
            target=y[:MODEL_CONTEXT].unsqueeze(0),
            past_covariates=None,
            future_covariates=None,
        )
        with torch.no_grad():
            fc_all = inner.predict([ts], HORIZON, tta_diff=False)[0][0].numpy()
        fc = fc_all[4]
        # amplitude of the last 4 full cycles of the input and of the forecast
        cyc_in = y[-min(len(y), int(4 * T)):].numpy()
        amp_in = (cyc_in.max() - cyc_in.min()) / 2
        cyc_out = fc[-min(len(fc), int(4 * T)):]
        amp_out = (cyc_out.max() - cyc_out.min()) / 2
        # phase lag via cross-correlation at the known period
        grid = np.arange(0, HORIZON)
        ref = np.sin(2 * np.pi * (np.arange(HORIZON)) / T)
        cc = [np.corrcoef(np.roll(ref, s), fc)[0, 1] for s in range(min(T, HORIZON))]
        lag = int(np.nanargmax(cc))
        rows.append({
            "period_hours": T,
            "input_amplitude": float(amp_in),
            "forecast_amplitude": float(amp_out),
            "gain": float(amp_out / max(amp_in, 1e-9)),
            "phase_lag_hours": lag,
            "forecast_mean": float(fc.mean()),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out / "spectral_response.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(f"[SPECTRAL] done in {fmt_secs(t0)}")


# ==========================================================================
# MAIN
# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage", nargs="+", default=["all"],
        choices=["all", "audit", "probes", "emmeans", "daily", "patchprobes",
                 "behavior", "offsets", "occlusion", "patching", "spectral",
                 "covariate", "attentiondetail", "iml", "xlstm", "xlstmshock",
                 "xlstmwindows", "insights"],
    )
    ap.add_argument("--data-csv", default="capital_hourly.csv")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--artifact-dir", default="artifacts")
    ap.add_argument("--out-dir", default="artifacts/phase2_deep")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    global _DEVICE
    _DEVICE = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    dirs = ensure_dirs(Path(args.out_dir))
    stages = args.stage
    need_model = any(s in stages for s in ["all", "audit", "daily", "occlusion",
                                           "patching", "spectral", "covariate",
                                           "attentiondetail", "iml", "xlstm",
                                           "xlstmshock", "xlstmwindows"])

    data = BikeData(Path(args.data_csv))
    inner = None
    if need_model:
        _, inner = load_inner(device=str(_DEVICE))

    art = Path(args.artifact_dir)
    npz = art / "stage3" / "stage3_frozen_embeddings_300.npz"
    meta = art / "stage3" / "stage3_window_metadata_300.parquet"
    preds = art / "stage1" / "tirex2_predictions.parquet"

    if "all" in stages or "audit" in stages:
        stage_audit(data, inner, dirs["audit"])
    if "all" in stages or "probes" in stages:
        stage_probes(npz, meta, dirs["probes"])
    if "all" in stages or "emmeans" in stages:
        stage_emmeans(npz, meta, preds, dirs["emmeans"])
    if "all" in stages or "daily" in stages:
        stage_daily(data, inner, dirs["daily"])
    if "all" in stages or "patchprobes" in stages:
        stage_patch_probes(dirs["daily"], dirs["daily"])
    if "all" in stages or "behavior" in stages:
        stage_behavior(data, dirs["daily"], dirs["behavior"])
    if "all" in stages or "offsets" in stages:
        stage_offsets(dirs["daily"], dirs["daily"])
    if "all" in stages or "occlusion" in stages:
        stage_occlusion(data, inner, dirs["causal"])
    if "all" in stages or "patching" in stages:
        stage_patching(data, inner, dirs["causal"])
    if "all" in stages or "spectral" in stages:
        stage_spectral(inner, dirs["causal"])
    if "all" in stages or "covariate" in stages:
        stage_covariate_response(data, inner, dirs["causal"])
    if "all" in stages or "attentiondetail" in stages:
        stage_attention_detail(data, inner, dirs["causal"])
    if "all" in stages or "iml" in stages:
        stage_iml(data, inner, dirs["iml"])
    if "all" in stages or "xlstm" in stages:
        stage_xlstm(data, inner, dirs["xlstm"])
    if "all" in stages or "xlstmshock" in stages:
        stage_xlstm_shock(data, inner, dirs["xlstm"])
    if "all" in stages or "xlstmwindows" in stages:
        stage_xlstm_windows(data, inner, dirs["xlstm"])
    if "all" in stages or "insights" in stages:
        stage_insights(data, dirs["insights"])


if __name__ == "__main__":
    main()
