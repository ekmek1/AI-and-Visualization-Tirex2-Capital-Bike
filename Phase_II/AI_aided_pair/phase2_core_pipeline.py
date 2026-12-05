#!/usr/bin/env python3
"""
phase2_core_pipeline.py

Standalone Phase II TiRex-2 core pipeline.

The pipeline now owns the artifact creation chain instead of assuming that
Stage 1/Stage 3 parquets/NPZ files already exist:

    Stage 1: rolling forecasts / 9 quantiles
    Stage 2: architecture inspection artifacts
    Stage 3: frozen backbone embeddings / attention / UMAP / 300-window metadata
    Stage 4: sub-cluster enrichment + residual-stream microscope tables

Usage:
    python phase2_core_pipeline.py
    python phase2_core_pipeline.py --data-csv capital_hourly.csv

The pipeline always regenerates Stage 1-4 from capital_hourly.csv. It does not
reuse cached stage1/stage3/stage4 artifacts, so a first-time user can run it in
a clean folder and obtain the complete measurement chain. The default device is
CPU so the run does not require the optional flashrnn CUDA toolchain.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

warnings.filterwarnings(
    "ignore",
    message=r".*tl\.make_block_ptr is deprecated.*",
    category=UserWarning,
)

try:
    import umap  # type: ignore
    HAS_UMAP = True
except ImportError:
    umap = None
    HAS_UMAP = False

try:
    from tirex2 import TimeseriesType, load_model
except ImportError as exc:
    raise ImportError(
        "TiRex-2 is required. Install the package that provides `tirex2` "
        "before running this pipeline."
    ) from exc


# ==============================================================================
# GLOBAL CONFIGURATION
# ==============================================================================

SEED = 33
MODEL_ID = "NX-AI/TiRex-2"
PREDICTION_LENGTH = 7 * 24
ROLLING_STEP = 7 * 24
CONTEXT_LENGTHS_DAYS = [14, 30, 90, 180, 365]
STAGE3_CONTEXT_DAYS = 180
STAGE3_CONTEXT_HOURS = STAGE3_CONTEXT_DAYS * 24
STAGE3_BATCH_SIZE = 50

QUANTILE_COLS = ["p10", "p20", "p30", "p40", "p50", "p60", "p70", "p80", "p90"]
BACKBONE_LAYERS = ["input_patch_embedding"] + [f"stack.{i}" for i in range(12)]
BLOCK_NAMES = [f"stack.{i}" for i in range(12)]
PREV_NAMES = ["input_patch_embedding"] + [f"stack.{i}" for i in range(11)]

EXPECTED_STAGE1_CONFIGS: Dict[str, Dict[str, Optional[List[str]]]] = {
    "baseline_4cov": {
        "target_columns": ["rides_started"],
        "past_covariate_columns": ["humidity"],
        "future_covariate_columns": ["temp", "precip", "is_holiday"],
    },
    "univariate_no_cov": {
        "target_columns": ["rides_started"],
        "past_covariate_columns": None,
        "future_covariate_columns": None,
    },
    "expanded_11cov": {
        "target_columns": ["rides_started"],
        "past_covariate_columns": ["member_rides", "casual_rides", "avg_duration_min"],
        "future_covariate_columns": [
            "hour",
            "dow",
            "is_weekend",
            "is_holiday",
            "temp",
            "precip",
            "humidity",
            "windspeed",
        ],
    },
    "co_forecast_3target": {
        "target_columns": ["rides_started", "member_rides", "casual_rides"],
        "past_covariate_columns": ["humidity"],
        "future_covariate_columns": ["temp", "precip", "is_holiday"],
    },
}

REQUIRED_STAGE3_FILES = [
    "stage3_frozen_embeddings_300.npz",
    "stage3_window_metadata_300.parquet",
    "umap_latent_explorer_300.parquet",
    "layerwise_cka_and_attention.csv",
    "variate_attention_flows.parquet",
]

REQUIRED_STAGE4_FILES = [
    "umap_subclusters_enriched_300.parquet",
    "subcluster_mechanistic_summary.csv",
    "microscope_block_specialization.csv",
    "microscope_cov_injection.csv",
]


# ==============================================================================
# GPU ENVIRONMENT
# ==============================================================================

def setup_gpu_environment(
    seed: int = SEED,
    fast_gpu_mode: bool = True,
    device: str = "cpu",
) -> torch.device:
    """Set deterministic seeds and select CPU or CUDA.

    CPU is the safe default: the optional flashrnn CUDA path needs a local
    compiler/ninja toolchain that a first-time user may not have.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    requested = (device or "cpu").lower()
    if requested == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if fast_gpu_mode:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        else:
            torch.set_float32_matmul_precision("highest")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

        device = torch.device("cuda")
        print(
            f"[GPU Ready] Using {torch.cuda.get_device_name(0)} | "
            f"TF32: {fast_gpu_mode}"
        )
    else:
        if requested == "cuda":
            print("[Warning] CUDA not available. Falling back to CPU.")
        else:
            print("[Pipeline] Using CPU.")
        device = torch.device("cpu")

    return device


# ==============================================================================
# DATA STORE
# ==============================================================================

class CapitalBikeshareGPUStore:
    """Load the source CSV once and cache frequently used numeric columns."""

    def __init__(self, csv_path: str | Path, device: torch.device):
        self.csv_path = str(csv_path)
        self.device = device

        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"Source CSV not found: {self.csv_path}. "
                "Pass --data-csv with the path to capital_hourly.csv."
            )

        self.df = pd.read_csv(self.csv_path)
        required = {
            "timestamp",
            "rides_started",
            "member_rides",
            "casual_rides",
            "avg_duration_min",
            "temp",
            "precip",
            "is_holiday",
            "humidity",
            "windspeed",
        }
        missing = sorted(required - set(self.df.columns))
        if missing:
            raise ValueError(
                "The source CSV is missing required columns: "
                + ", ".join(missing)
            )

        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])
        dt = pd.DatetimeIndex(self.df["timestamp"])

        self.df["bin_of_day"] = dt.hour
        self.df["hour"] = dt.hour
        self.df["dow"] = dt.dayofweek
        self.df["month"] = dt.month
        self.df["is_weekend"] = self.df["dow"].isin([5, 6]).astype(np.int64)

        self.num_rows = len(self.df)
        self.timestamps = self.df["timestamp"].to_numpy()
        self.hours_np = self.df["hour"].to_numpy(dtype=np.int32)
        self.dow_np = self.df["dow"].to_numpy(dtype=np.int32)
        self.actuals_np = self.df["rides_started"].to_numpy(dtype=np.float32)

        numeric_cols = [
            "rides_started",
            "member_rides",
            "casual_rides",
            "avg_duration_min",
            "temp",
            "precip",
            "is_holiday",
            "humidity",
            "windspeed",
            "hour",
            "dow",
            "is_weekend",
            "is_rain",
            "is_heavy_rain",
        ]

        self.gpu_cols: Dict[str, torch.Tensor] = {}
        for col in numeric_cols:
            if col in self.df.columns:
                arr = np.nan_to_num(
                    self.df[col].to_numpy(dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                self.gpu_cols[col] = torch.from_numpy(arr).to(
                    self.device,
                    non_blocking=True,
                )

    def get_stacked_tensor(
        self,
        columns: Optional[Sequence[str]],
    ) -> Optional[torch.Tensor]:
        if not columns:
            return None
        missing = [c for c in columns if c not in self.gpu_cols]
        if missing:
            raise KeyError(f"Columns not cached in GPU store: {missing}")
        return torch.stack(
            [self.gpu_cols[c] for c in columns],
            dim=0,
        ).contiguous()


# ==============================================================================
# STAGE 1: ROLLING FORECASTS
# ==============================================================================

def extract_9_quantiles_batch(
    forecast_batch: Sequence[Any],
    target_idx: int = 0,
) -> np.ndarray:
    """Return (B, 9, H) quantiles for the selected target."""
    return np.stack(
        [np.asarray(fc)[target_idx] for fc in forecast_batch],
        axis=0,
    )


def generate_window_metadata(
    num_rows: int,
    context_length: int,
    prediction_length: int = PREDICTION_LENGTH,
    step_size: int = ROLLING_STEP,
) -> List[Tuple[int, int, int, int]]:
    """Generate rolling forecast windows from newest to oldest."""
    windows: List[Tuple[int, int, int, int]] = []
    prediction_end = num_rows
    block_id = 1

    while True:
        prediction_start = prediction_end - prediction_length
        context_start = prediction_start - context_length
        if context_start < 0:
            break

        windows.append(
            (
                block_id,
                context_start,
                prediction_start,
                prediction_end,
            )
        )
        prediction_end -= step_size
        block_id += 1

    return windows


@torch.inference_mode()
def run_batched_rolling_evaluation(
    model: Any,
    store: CapitalBikeshareGPUStore,
    context_lengths_days: Sequence[int],
    target_columns: Sequence[str],
    past_covariate_columns: Optional[Sequence[str]],
    future_covariate_columns: Optional[Sequence[str]],
    prediction_length: int = PREDICTION_LENGTH,
    step_size: int = ROLLING_STEP,
    batch_size: int = 64,
    config_name: str = "baseline_4cov",
    use_bf16: bool = True,
) -> pd.DataFrame:
    """Run a multi-context rolling evaluation and collect all nine quantiles."""
    target_tensor = store.get_stacked_tensor(target_columns)
    past_cov_tensor = store.get_stacked_tensor(past_covariate_columns)
    future_cov_tensor = store.get_stacked_tensor(future_covariate_columns)

    if target_tensor is None:
        raise ValueError(f"Target tensor is empty for config={config_name}")

    all_dfs: List[pd.DataFrame] = []
    use_amp = bool(
        use_bf16
        and store.device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )

    for ctx_days in context_lengths_days:
        context_length = int(ctx_days) * 24
        windows = generate_window_metadata(
            store.num_rows,
            context_length,
            prediction_length,
            step_size,
        )

        if not windows:
            raise ValueError(
                f"No rolling windows for config={config_name}, "
                f"context={ctx_days}d."
            )

        for i in tqdm(
            range(0, len(windows), batch_size),
            desc=f"[Stage 1:{config_name}] ctx={ctx_days}d",
            leave=False,
        ):
            batch_win = windows[i : i + batch_size]
            ts_batch = [
                TimeseriesType(
                    target=target_tensor[:, c_start:p_start],
                    past_covariates=(
                        past_cov_tensor[:, c_start:p_start]
                        if past_cov_tensor is not None
                        else None
                    ),
                    future_covariates=(
                        future_cov_tensor[:, c_start:p_end]
                        if future_cov_tensor is not None
                        else None
                    ),
                )
                for _, c_start, p_start, p_end in batch_win
            ]

            with torch.amp.autocast(
                device_type=store.device.type,
                dtype=torch.bfloat16,
                enabled=use_amp,
            ):
                forecast_batch = model.forecast(
                    ts_batch,
                    prediction_length=prediction_length,
                    output_type="numpy",
                )

            q_preds = extract_9_quantiles_batch(
                forecast_batch,
                target_idx=0,
            )
            b_size, _, horizon = q_preds.shape

            block_ids = np.repeat(
                [w[0] for w in batch_win],
                horizon,
            )
            p_starts = [w[2] for w in batch_win]
            p_ends = [w[3] for w in batch_win]

            idx_matrix = np.concatenate(
                [
                    np.arange(start, end)
                    for start, end in zip(p_starts, p_ends)
                ]
            )
            horizon_steps = np.tile(
                np.arange(horizon, dtype=np.int16),
                b_size,
            )
            start_dows = np.repeat(
                [store.dow_np[start] for start in p_starts],
                horizon,
            )
            patch_offsets_32 = (
                (context_length + horizon_steps) % 32
            ).astype(np.int8)

            actuals = store.actuals_np[idx_matrix]
            q_flat = q_preds.transpose(0, 2, 1).reshape(
                b_size * horizon,
                9,
            )
            p50 = q_flat[:, 4]

            data_dict: Dict[str, Any] = {
                "timestamp": store.timestamps[idx_matrix],
                "config": config_name,
                "context_length_days": np.int16(ctx_days),
                "block_id": block_ids.astype(np.int32),
                "horizon_step": horizon_steps,
                "start_dow": start_dows.astype(np.int8),
                "patch_offset_32": patch_offsets_32,
                "actual": actuals,
                "forecast": p50,
                "residual": actuals - p50,
            }

            for q_idx, q_name in enumerate(QUANTILE_COLS):
                data_dict[q_name] = q_flat[:, q_idx]

            data_dict["quantile_width_80"] = (
                data_dict["p90"] - data_dict["p10"]
            )
            data_dict["is_negative_p10"] = (
                data_dict["p10"] < 0.0
            )

            all_dfs.append(pd.DataFrame(data_dict))

    if not all_dfs:
        raise RuntimeError(f"No Stage 1 rows generated for {config_name}.")
    return pd.concat(all_dfs, ignore_index=True)


def stage1_artifacts_complete(
    predictions_path: Path,
    expected_configs: Dict[str, Dict[str, Optional[List[str]]]],
) -> bool:
    """Validate that the cached prediction parquet contains all expected runs."""
    if not predictions_path.exists():
        return False

    try:
        df = pd.read_parquet(predictions_path)
    except Exception:
        return False

    required_cols = {
        "config",
        "context_length_days",
        "block_id",
        "horizon_step",
        "actual",
        "forecast",
        "residual",
        *QUANTILE_COLS,
        "quantile_width_80",
        "is_negative_p10",
    }
    if not required_cols.issubset(df.columns):
        return False

    if not set(expected_configs).issubset(
        set(df["config"].dropna().unique())
    ):
        return False

    for config in expected_configs:
        cfg_df = df[df["config"] == config]
        present_contexts = set(
            cfg_df["context_length_days"].dropna().astype(int).unique()
        )
        if not set(CONTEXT_LENGTHS_DAYS).issubset(present_contexts):
            return False

    return True


def build_daily_shift_artifact(
    all_predictions: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    """
    Preserve the notebook's Stage 4 contract: a 180-day baseline frame with
    actual timestamp + horizon_step + residual. The rolling evaluator already
    stores timestamps at the forecasted hours, so no additional artifact is
    needed to align these rows to the source timeline.
    """
    df = all_predictions[
        (all_predictions["config"] == "baseline_4cov")
        & (all_predictions["context_length_days"] == STAGE3_CONTEXT_DAYS)
    ].copy()

    if df.empty:
        raise RuntimeError(
            "Cannot build tirex2_daily_shift_180d.parquet: "
            "baseline_4cov / 180d predictions are missing."
        )

    df = df.sort_values(
        ["block_id", "horizon_step"]
    ).reset_index(drop=True)
    df.to_parquet(output_path, index=False)
    return df


def build_stratified_300_manifest(
    all_predictions: pd.DataFrame,
    store: CapitalBikeshareGPUStore,
    output_path: Path,
    per_stratum: int = 75,
) -> pd.DataFrame:
    """
    Deterministically build the 300-window manifest consumed by Stage 3.

    The original notebook assumes four strata but does not persist the selection
    logic in the executable section. This implementation reconstructs the same
    four behavioral categories from the 180-day baseline run:

      - heavy_rain_counterfactual: highest total precipitation
      - severe_overprediction: largest negative residual / forecast overshoot
      - monday_rush_underprediction: largest positive residual in Mon 07-09h
      - well_predicted_baseline: lowest overall MAE among remaining windows

    Block 1 and block 320 are retained when they are addressable, matching the
    diagnostic windows used throughout the notebook.
    """
    base = all_predictions[
        (all_predictions["config"] == "baseline_4cov")
        & (all_predictions["context_length_days"] == STAGE3_CONTEXT_DAYS)
    ].copy()

    if base.empty:
        raise RuntimeError(
            "Cannot build stratified_300_windows.parquet: "
            "baseline_4cov / 180d predictions are missing."
        )

    dt = pd.DatetimeIndex(base["timestamp"])
    base["hour"] = dt.hour
    base["dow"] = dt.dayofweek
    base["abs_error"] = base["residual"].abs()
    base["monday_rush_residual"] = np.where(
        (base["dow"] == 0) & base["hour"].between(7, 9),
        base["residual"],
        np.nan,
    )

    weather = store.df.set_index("timestamp")[
        [
            "member_rides",
            "rides_started",
            "temp",
            "precip",
            "is_holiday",
        ]
    ].copy()

    base = base.merge(
        weather,
        left_on="timestamp",
        right_index=True,
        how="left",
        suffixes=("", "_gt"),
    )

    block_summary = (
        base.groupby("block_id", as_index=False)
        .agg(
            mae=("abs_error", "mean"),
            mean_residual=("residual", "mean"),
            monday_rush_mean_residual=("monday_rush_residual", "mean"),
            total_precip_mm=("precip", "sum"),
            max_precip_mm=("precip", "max"),
            mean_temp=("temp", "mean"),
            holiday_hours=("is_holiday", "sum"),
            member_rides_sum=("member_rides", "sum"),
            rides_started_sum=("rides_started", "sum"),
        )
    )

    block_summary["member_share"] = (
        block_summary["member_rides_sum"]
        / block_summary["rides_started_sum"].clip(lower=1.0)
    )
    block_summary["severe_overprediction_score"] = (
        -block_summary["mean_residual"]
    )
    block_summary["monday_underprediction_score"] = (
        block_summary["monday_rush_mean_residual"].fillna(-np.inf)
    )
    block_summary["baseline_score"] = -block_summary["mae"]

    if len(block_summary) < per_stratum * 4:
        raise RuntimeError(
            f"Only {len(block_summary)} complete forecast blocks are available; "
            f"300 are required for the four 75-window strata."
        )

    remaining = block_summary.copy()
    selections: Dict[str, List[int]] = {}

    def take_top(
        frame: pd.DataFrame,
        score_col: str,
        count: int,
        forced_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[List[int], pd.DataFrame]:
        forced = [
            int(x)
            for x in (forced_ids or [])
            if int(x) in set(frame["block_id"].astype(int))
        ]
        forced = list(dict.fromkeys(forced))

        ranked = frame.sort_values(
            score_col,
            ascending=False,
            kind="stable",
        )
        ids: List[int] = forced[:count]

        for bid in ranked["block_id"].astype(int).tolist():
            if bid in ids:
                continue
            ids.append(bid)
            if len(ids) >= count:
                break

        if len(ids) < count:
            raise RuntimeError(
                f"Could not select {count} windows for score={score_col}."
            )

        used = set(ids)
        return ids, frame[~frame["block_id"].astype(int).isin(used)].copy()

    # Heavy rain first so the known rainy diagnostic remains in that stratum.
    selections["heavy_rain_counterfactual"], remaining = take_top(
        remaining,
        "total_precip_mm",
        per_stratum,
        forced_ids=[320],
    )

    # Severe overprediction: forecast > actual => negative residual.
    selections["severe_overprediction"], remaining = take_top(
        remaining,
        "severe_overprediction_score",
        per_stratum,
        forced_ids=[1],
    )

    selections["monday_rush_underprediction"], remaining = take_top(
        remaining,
        "monday_underprediction_score",
        per_stratum,
        forced_ids=None,
    )

    baseline_ids = (
        remaining.sort_values(
            "mae",
            ascending=True,
            kind="stable",
        )
        .head(per_stratum)["block_id"]
        .astype(int)
        .tolist()
    )
    if len(baseline_ids) != per_stratum:
        raise RuntimeError(
            f"Could not select {per_stratum} well_predicted_baseline windows."
        )
    selections["well_predicted_baseline"] = baseline_ids

    rows: List[Dict[str, Any]] = []
    window_idx = 0

    for stratum in [
        "well_predicted_baseline",
        "monday_rush_underprediction",
        "heavy_rain_counterfactual",
        "severe_overprediction",
    ]:
        ids = selections[stratum]
        for bid in ids:
            rec = block_summary[
                block_summary["block_id"].astype(int) == int(bid)
            ].iloc[0]

            if stratum == "heavy_rain_counterfactual":
                metric_score = float(rec["total_precip_mm"])
            elif stratum == "severe_overprediction":
                metric_score = float(rec["severe_overprediction_score"])
            elif stratum == "monday_rush_underprediction":
                metric_score = float(rec["monday_underprediction_score"])
            else:
                metric_score = float(rec["baseline_score"])

            rows.append(
                {
                    "window_idx": window_idx,
                    "block_id": int(bid),
                    "stratum": stratum,
                    "context_length_days": STAGE3_CONTEXT_DAYS,
                    "metric_score": metric_score,
                    "member_share": float(rec["member_share"]),
                    "mean_temp": float(rec["mean_temp"]),
                    "total_precip_mm": float(rec["total_precip_mm"]),
                    "max_precip_mm": float(rec["max_precip_mm"]),
                    "holiday_hours": int(rec["holiday_hours"]),
                }
            )
            window_idx += 1

    manifest = pd.DataFrame(rows)
    manifest.to_parquet(output_path, index=False)

    print(
        "[Stage 1] Stratified manifest created: "
        + ", ".join(
            f"{k}={len(v)}" for k, v in selections.items()
        )
    )
    return manifest


def ensure_stage1_artifacts(
    model: Any,
    store: CapitalBikeshareGPUStore,
    stage1_dir: Path,
    mode: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Create all Stage 1 artifacts from the source CSV."""
    if mode != "full":
        raise ValueError("Stage 1 only supports a full regeneration; cache reuse is disabled.")
    stage1_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = stage1_dir / "tirex2_predictions.parquet"
    daily_shift_path = stage1_dir / "tirex2_daily_shift_180d.parquet"
    manifest_path = stage1_dir / "stratified_300_windows.parquet"
    stage1_changed = False

    if mode == "auto" and stage1_artifacts_complete(
        predictions_path,
        EXPECTED_STAGE1_CONFIGS,
    ):
        all_predictions = pd.read_parquet(predictions_path)
        print("[Stage 1] Complete prediction parquet found; reusing it.")
    else:
        existing = (
            pd.read_parquet(predictions_path)
            if predictions_path.exists() and mode == "auto"
            else pd.DataFrame()
        )

        generated_parts: List[pd.DataFrame] = []
        for config_name, cfg in EXPECTED_STAGE1_CONFIGS.items():
            present_contexts = set()
            if not existing.empty:
                present_contexts = set(
                    existing.loc[
                        existing["config"] == config_name,
                        "context_length_days",
                    ]
                    .dropna()
                    .astype(int)
                    .unique()
                )

            missing_contexts = [
                d for d in CONTEXT_LENGTHS_DAYS
                if d not in present_contexts
            ]

            if not missing_contexts:
                print(
                    f"[Stage 1] {config_name}: all contexts cached."
                )
                continue

            generated_parts.append(
                run_batched_rolling_evaluation(
                    model=model,
                    store=store,
                    context_lengths_days=missing_contexts,
                    target_columns=cfg["target_columns"] or [],
                    past_covariate_columns=cfg["past_covariate_columns"],
                    future_covariate_columns=cfg["future_covariate_columns"],
                    config_name=config_name,
                )
            )

        frames = [x for x in [existing, *generated_parts] if not x.empty]
        if not frames:
            raise RuntimeError("Stage 1 produced no prediction rows.")

        all_predictions = pd.concat(
            frames,
            ignore_index=True,
        )
        dedup_keys = [
            "config",
            "context_length_days",
            "block_id",
            "horizon_step",
        ]
        all_predictions = (
            all_predictions
            .drop_duplicates(dedup_keys, keep="last")
            .sort_values(dedup_keys)
            .reset_index(drop=True)
        )
        all_predictions.to_parquet(
            predictions_path,
            index=False,
        )
        stage1_changed = True

        print(
            f"[Stage 1] Saved {len(all_predictions):,} rows to "
            f"{predictions_path}"
        )

    # These two artifacts are cheap to rebuild and form part of the standalone
    # contract, so do not leave them dependent on an earlier notebook session.
    if mode == "full" or not daily_shift_path.exists():
        daily_shift = build_daily_shift_artifact(
            all_predictions,
            daily_shift_path,
        )
        stage1_changed = True
    else:
        daily_shift = pd.read_parquet(daily_shift_path)

    if mode == "full" or not manifest_path.exists():
        manifest = build_stratified_300_manifest(
            all_predictions,
            store,
            manifest_path,
        )
        stage1_changed = True
    else:
        manifest = pd.read_parquet(manifest_path)

    if len(manifest) != 300:
        print(
            "[Stage 1] Cached manifest is not 300 rows; rebuilding it."
        )
        manifest = build_stratified_300_manifest(
            all_predictions,
            store,
            manifest_path,
        )
        stage1_changed = True

    return all_predictions, daily_shift, stage1_changed


# ==============================================================================
# STAGE 2: ARCHITECTURE INSPECTION
# ==============================================================================

def inspect_tirex2_architecture(
    model: nn.Module,
    save_dir: Path,
) -> Dict[str, Any]:
    """
    Inspect the actual loaded model and persist its module tree / hook classes.
    This is intentionally independent of any pre-existing Stage 2 artifact.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    forecast_src = ""
    try:
        forecast_src = inspect.getsource(model.forecast)
        (save_dir / "forecast_source.py").write_text(
            forecast_src,
            encoding="utf-8",
        )
    except Exception as exc:
        forecast_src = f"# Could not extract source: {exc}"

    forward_src = ""
    for method_name in ["forward", "_forecast", "predict", "forward_step"]:
        if hasattr(model, method_name):
            try:
                forward_src += (
                    f"\n# --- {method_name} ---\n"
                    + inspect.getsource(getattr(model, method_name))
                )
            except Exception:
                pass

    if forward_src:
        (save_dir / "forward_methods_source.py").write_text(
            forward_src,
            encoding="utf-8",
        )

    classified_hooks: Dict[str, List[str]] = {
        "patch_and_embed": [],
        "time_mixer_blocks": [],
        "variate_mixer_blocks": [],
        "attn_layers": [],
        "xlstm_gates": [],
        "quantile_head": [],
        "top_level_blocks": [],
    }

    module_records: List[Dict[str, Any]] = []

    for name, mod in model.named_modules():
        if not name:
            continue

        cls_name = mod.__class__.__name__
        num_params = sum(
            p.numel()
            for p in mod.parameters(recurse=False)
        )
        total_params = sum(
            p.numel()
            for p in mod.parameters(recurse=True)
        )

        module_records.append(
            {
                "name": name,
                "class": cls_name,
                "direct_params": num_params,
                "total_params": total_params,
            }
        )

        lname = name.lower()
        lcls = cls_name.lower()

        if any(
            k in lname or k in lcls
            for k in [
                "patch",
                "embed",
                "tokenizer",
                "input_proj",
                "in_proj",
            ]
        ):
            if name.count(".") <= 3:
                classified_hooks["patch_and_embed"].append(name)

        if any(
            k in lname or k in lcls
            for k in [
                "time_mixer",
                "timemixer",
                "xlstm",
                "slstm",
                "mlstm",
                "recurrent",
            ]
        ):
            if name.count(".") <= 3:
                classified_hooks["time_mixer_blocks"].append(name)

        if any(
            k in lname or k in lcls
            for k in [
                "variate",
                "var_mixer",
                "variatemixer",
                "cross_var",
                "multivariate",
            ]
        ):
            if name.count(".") <= 3:
                classified_hooks["variate_mixer_blocks"].append(name)

        if any(
            k in lname or k in lcls
            for k in ["attn", "attention", "sdpa", "qkv"]
        ):
            classified_hooks["attn_layers"].append(name)

        if any(
            k in lname or k in lcls
            for k in ["fgate", "igate", "ogate", "gate", "cell"]
        ):
            classified_hooks["xlstm_gates"].append(name)

        if any(
            k in lname or k in lcls
            for k in ["head", "quantile", "out_proj", "output_proj", "decoder"]
        ):
            if name.count(".") <= 3:
                classified_hooks["quantile_head"].append(name)

        parts = name.split(".")
        if len(parts) >= 2 and parts[-1].isdigit():
            classified_hooks["top_level_blocks"].append(name)

    modules_df = pd.DataFrame(module_records)
    modules_df.to_csv(
        save_dir / "tirex2_named_modules.csv",
        index=False,
    )
    (save_dir / "classified_hook_targets.json").write_text(
        json.dumps(classified_hooks, indent=2),
        encoding="utf-8",
    )

    print(
        f"[Stage 2] Logged {len(modules_df)} modules to "
        f"{save_dir / 'tirex2_named_modules.csv'}"
    )

    return {
        "modules_df": modules_df,
        "classified_hooks": classified_hooks,
        "forecast_src": forecast_src,
    }


# ==============================================================================
# STAGE 3: CLEAN BACKBONE EXTRACTION / UMAP / CKA
# ==============================================================================

class CleanBackboneExtractor:
    """
    Hook input_patch_embedding + stack.0..stack.11 and reshape the flattened
    (B*V, P, D) activations back to (B, V, P, D).
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
    ):
        self.model = model
        self.device = device
        self.module_dict = dict(model.named_modules())
        self.layer_names = [
            layer
            for layer in BACKBONE_LAYERS
            if layer in self.module_dict
        ]
        self.buffers: Dict[str, torch.Tensor] = {}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

    def _hook_fn(self, name: str) -> Callable:
        def fn(_mod, _inp, out):
            tensor = (
                out[0]
                if isinstance(out, (tuple, list))
                else out
            )
            if isinstance(tensor, torch.Tensor):
                self.buffers[name] = tensor.detach()
        return fn

    def __enter__(self):
        self.buffers.clear()
        for name in self.layer_names:
            self.handles.append(
                self.module_dict[name].register_forward_hook(
                    self._hook_fn(name)
                )
            )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.inference_mode()
    def extract_batch(
        self,
        ts_list: Sequence[Any],
        num_variates: int,
        prediction_length: int = PREDICTION_LENGTH,
    ) -> Dict[str, Any]:
        self.buffers.clear()
        batch_size = len(ts_list)
        use_amp = (
            self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )

        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=use_amp,
        ):
            preds = self.model.forecast(
                list(ts_list),
                prediction_length=prediction_length,
                output_type="numpy",
            )

        target_horizon_embs: Dict[str, np.ndarray] = {}
        full_var_embs: Dict[str, torch.Tensor] = {}
        var_attention: Dict[str, np.ndarray] = {}

        for name in self.layer_names:
            if name not in self.buffers:
                raise RuntimeError(
                    f"Expected Stage 3 hook '{name}' was not populated."
                )

            raw = self.buffers[name].to(torch.float32)
            if raw.ndim != 3:
                raise RuntimeError(
                    f"Unexpected activation shape for {name}: {tuple(raw.shape)}"
                )

            bv, patches, dim = raw.shape
            if bv % batch_size != 0:
                raise RuntimeError(
                    f"Activation batch {bv} is not divisible by input batch "
                    f"{batch_size} for layer {name}."
                )

            variates = bv // batch_size
            if variates != num_variates:
                # TiRex-2 can expose a target token differently depending on
                # the forecast interface. Keep the observed V dimension rather
                # than silently reshaping to an incorrect value.
                num_variates = variates

            reshaped = raw.view(
                batch_size,
                variates,
                patches,
                dim,
            )
            full_var_embs[name] = reshaped
            target_horizon_embs[name] = (
                reshaped[:, 0, -10:-4, :]
                .mean(dim=1)
                .cpu()
                .numpy()
            )

            h_patches = reshaped[:, :, -10:-4, :].permute(
                0, 2, 1, 3
            )
            h_norm = torch.nn.functional.normalize(
                h_patches,
                p=2,
                dim=-1,
            )
            scores = torch.matmul(
                h_norm,
                h_norm.transpose(-1, -2),
            ) * (dim ** 0.25)
            attn_weights = (
                torch.softmax(scores, dim=-1)
                .mean(dim=1)
                .cpu()
                .numpy()
            )
            var_attention[name] = attn_weights

        return {
            "preds": preds,
            "target_embs": target_horizon_embs,
            "full_var_embs": full_var_embs,
            "var_attention": var_attention,
        }


def compute_linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two (N, D) representation matrices."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    hsic_xx = np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2
    hsic_yy = np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2
    denom = np.sqrt(max(hsic_xx * hsic_yy, 1e-12))
    return float(hsic_xy / denom)


def compute_rowwise_cosine(
    X: np.ndarray,
    Y: np.ndarray,
) -> np.ndarray:
    """Row-wise cosine similarity for paired rows."""
    x_norm = np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-12)
    y_norm = np.linalg.norm(Y, axis=1, keepdims=True).clip(min=1e-12)
    return np.sum((X / x_norm) * (Y / y_norm), axis=1)


def slice_with_left_padding(
    tensor: torch.Tensor,
    start: int,
    end: int,
) -> torch.Tensor:
    """
    Slice [start:end] along the last dimension, left-pad with zeros if the
    context reaches before row 0.
    """
    if start >= 0:
        return tensor[:, start:end]

    pad_len = -start
    core_start = 0
    core_end = max(0, end)
    sliced = tensor[:, core_start:core_end]
    return torch.nn.functional.pad(
        sliced,
        (pad_len, 0),
    )


def stage3_artifacts_complete(stage3_dir: Path) -> bool:
    return all(
        (stage3_dir / name).exists()
        for name in REQUIRED_STAGE3_FILES
    )


def run_stage3(
    model: nn.Module,
    store: CapitalBikeshareGPUStore,
    manifest: pd.DataFrame,
    stage3_dir: Path,
) -> Dict[str, Any]:
    """Execute the full standalone Stage 3 extraction and save all artifacts."""
    stage3_dir.mkdir(parents=True, exist_ok=True)

    if len(manifest) != 300:
        raise ValueError(
            f"Stage 3 requires exactly 300 manifest windows; got {len(manifest)}."
        )

    extractor = CleanBackboneExtractor(
        model=model,
        device=store.device,
    )

    expected_layers = [
        layer
        for layer in BACKBONE_LAYERS
        if layer in dict(model.named_modules())
    ]
    if len(expected_layers) < len(BACKBONE_LAYERS):
        missing = [
            layer for layer in BACKBONE_LAYERS
            if layer not in expected_layers
        ]
        raise RuntimeError(
            "The loaded TiRex-2 model does not expose the expected backbone "
            f"modules. Missing: {missing}"
        )

    cov4_target = store.get_stacked_tensor(["rides_started"])
    cov4_past = store.get_stacked_tensor(["humidity"])
    cov4_future = store.get_stacked_tensor(
        ["temp", "precip", "is_holiday"]
    )
    expanded_past = store.get_stacked_tensor(
        ["member_rides", "casual_rides", "avg_duration_min"]
    )
    expanded_future = store.get_stacked_tensor(
        [
            "hour",
            "dow",
            "is_weekend",
            "is_holiday",
            "temp",
            "precip",
            "humidity",
            "windspeed",
        ]
    )
    target_3 = store.get_stacked_tensor(
        ["rides_started", "member_rides", "casual_rides"]
    )
    if any(
        x is None
        for x in [
            cov4_target,
            cov4_past,
            cov4_future,
            expanded_past,
            expanded_future,
            target_3,
        ]
    ):
        raise RuntimeError(
            "Stage 3 could not construct one or more required GPU tensors."
        )

    layer_embs_cov = {layer: [] for layer in extractor.layer_names}
    layer_embs_nocov = {layer: [] for layer in extractor.layer_names}
    layer_embs_dry = {layer: [] for layer in extractor.layer_names}
    layer_attn_4cov = {layer: [] for layer in extractor.layer_names}

    metadata_rows: List[pd.DataFrame] = []
    patch_norm_rows: List[np.ndarray] = []

    manifest_records = manifest.to_dict("records")

    print(
        f"[Stage 3] Extracting representations across "
        f"{len(manifest_records)} stratified windows..."
    )

    with extractor:
        for start in range(
            0,
            len(manifest_records),
            STAGE3_BATCH_SIZE,
        ):
            records = manifest_records[
                start : start + STAGE3_BATCH_SIZE
            ]

            cov_batch: List[TimeseriesType] = []
            nocov_batch: List[TimeseriesType] = []
            dry_batch: List[TimeseriesType] = []
            batch_meta: List[Dict[str, Any]] = []

            for rec in records:
                block_id = int(rec["block_id"])
                p_end = store.num_rows - (
                    block_id - 1
                ) * PREDICTION_LENGTH
                p_start = p_end - PREDICTION_LENGTH
                c_start = p_start - STAGE3_CONTEXT_HOURS

                t_sl = slice_with_left_padding(
                    cov4_target,
                    c_start,
                    p_start,
                )
                p_sl = slice_with_left_padding(
                    cov4_past,
                    c_start,
                    p_start,
                )
                f_sl = slice_with_left_padding(
                    cov4_future,
                    c_start,
                    p_end,
                )

                f_dry_sl = f_sl.clone()
                f_dry_sl[1, STAGE3_CONTEXT_HOURS:] = 0.0

                cov_batch.append(
                    TimeseriesType(
                        target=t_sl,
                        past_covariates=p_sl,
                        future_covariates=f_sl,
                    )
                )
                nocov_batch.append(
                    TimeseriesType(
                        target=t_sl,
                        past_covariates=None,
                        future_covariates=None,
                    )
                )
                dry_batch.append(
                    TimeseriesType(
                        target=t_sl,
                        past_covariates=p_sl,
                        future_covariates=f_dry_sl,
                    )
                )

                horizon_df = store.df.iloc[p_start:p_end]
                total_rides = max(
                    float(horizon_df["rides_started"].sum()),
                    1.0,
                )
                batch_meta.append(
                    {
                        "window_idx": start + len(batch_meta),
                        "block_id": block_id,
                        "stratum": rec["stratum"],
                        "context_length_days": int(
                            rec["context_length_days"]
                        ),
                        "metric_score": float(
                            rec["metric_score"]
                        ),
                        "start_timestamp": str(
                            horizon_df["timestamp"].iloc[0]
                        ),
                        "member_share": float(
                            horizon_df["member_rides"].sum()
                        )
                        / total_rides,
                        "mean_temp": float(
                            horizon_df["temp"].mean()
                        ),
                        "total_precip_mm": float(
                            horizon_df["precip"].sum()
                        ),
                        "max_precip_mm": float(
                            horizon_df["precip"].max()
                        ),
                        "is_rainy_window": int(
                            horizon_df["precip"].sum() > 1.0
                        ),
                        "holiday_hours": int(
                            horizon_df["is_holiday"].sum()
                        ),
                        "season": int(
                            (
                                pd.to_datetime(
                                    horizon_df["timestamp"].iloc[0]
                                ).month
                                % 12
                            )
                            // 3
                        ),
                    }
                )

            out_cov = extractor.extract_batch(
                cov_batch,
                num_variates=5,
            )
            out_nocov = extractor.extract_batch(
                nocov_batch,
                num_variates=1,
            )
            out_dry = extractor.extract_batch(
                dry_batch,
                num_variates=5,
            )

            for layer in extractor.layer_names:
                layer_embs_cov[layer].append(
                    out_cov["target_embs"][layer]
                )
                layer_embs_nocov[layer].append(
                    out_nocov["target_embs"][layer]
                )
                layer_embs_dry[layer].append(
                    out_dry["target_embs"][layer]
                )
                layer_attn_4cov[layer].append(
                    out_cov["var_attention"][layer]
                )

            last_layer = out_cov["full_var_embs"]["stack.11"][
                :,
                0,
                -10:,
                :,
            ]
            patch_norm_rows.append(
                torch.norm(last_layer, dim=-1)
                .cpu()
                .numpy()
            )
            metadata_rows.append(
                pd.DataFrame(batch_meta)
            )

    embs_cov = {
        layer: np.concatenate(
            layer_embs_cov[layer],
            axis=0,
        )
        for layer in extractor.layer_names
    }
    embs_nocov = {
        layer: np.concatenate(
            layer_embs_nocov[layer],
            axis=0,
        )
        for layer in extractor.layer_names
    }
    embs_dry = {
        layer: np.concatenate(
            layer_embs_dry[layer],
            axis=0,
        )
        for layer in extractor.layer_names
    }
    attn_4cov = {
        layer: np.concatenate(
            layer_attn_4cov[layer],
            axis=0,
        )
        for layer in extractor.layer_names
    }
    patch_norms = np.concatenate(
        patch_norm_rows,
        axis=0,
    )
    metadata = pd.concat(
        metadata_rows,
        ignore_index=True,
    )

    # Expanded 11-covariate and 3-target comparisons use 50 representative windows.
    sample_records = manifest_records[:50]
    ts_11cov: List[TimeseriesType] = []
    ts_3target: List[TimeseriesType] = []

    for rec in sample_records:
        block_id = int(rec["block_id"])
        p_end = store.num_rows - (
            block_id - 1
        ) * PREDICTION_LENGTH
        p_start = p_end - PREDICTION_LENGTH
        c_start = p_start - STAGE3_CONTEXT_HOURS

        target_1 = slice_with_left_padding(
            cov4_target,
            c_start,
            p_start,
        )
        past_11 = slice_with_left_padding(
            expanded_past,
            c_start,
            p_start,
        )
        future_11 = slice_with_left_padding(
            expanded_future,
            c_start,
            p_end,
        )
        target_3_sl = slice_with_left_padding(
            target_3,
            c_start,
            p_start,
        )
        past_3 = slice_with_left_padding(
            cov4_past,
            c_start,
            p_start,
        )
        future_3 = slice_with_left_padding(
            cov4_future,
            c_start,
            p_end,
        )

        ts_11cov.append(
            TimeseriesType(
                target=target_1,
                past_covariates=past_11,
                future_covariates=future_11,
            )
        )
        ts_3target.append(
            TimeseriesType(
                target=target_3_sl,
                past_covariates=past_3,
                future_covariates=future_3,
            )
        )

    with extractor:
        out_11cov = extractor.extract_batch(
            ts_11cov,
            num_variates=12,
        )
        out_3target = extractor.extract_batch(
            ts_3target,
            num_variates=7,
        )

    metadata = metadata.reset_index(drop=True)
    rain_idx = (
        metadata["stratum"]
        == "heavy_rain_counterfactual"
    ).to_numpy()

    cov4_names = [
        "rides_started",
        "humidity",
        "temp",
        "precip",
        "is_holiday",
    ]
    cov11_names = [
        "rides_started",
        "member_rides",
        "casual_rides",
        "avg_duration_min",
        "hour",
        "dow",
        "is_weekend",
        "is_holiday",
        "temp",
        "precip",
        "humidity",
        "windspeed",
    ]
    targ3_names = [
        "rides_started",
        "member_rides",
        "casual_rides",
        "humidity",
        "temp",
        "precip",
        "is_holiday",
    ]

    cka_rows: List[Dict[str, Any]] = []
    attn_rows: List[Dict[str, Any]] = []

    for layer_idx, layer in enumerate(extractor.layer_names):
        x_cov = embs_cov[layer]
        x_nocov = embs_nocov[layer]
        x_dry = embs_dry[layer]

        cos_rain_dry = compute_rowwise_cosine(
            x_cov,
            x_dry,
        )
        l2_rain_dry = np.linalg.norm(
            x_cov - x_dry,
            axis=1,
        )
        cos_cov_nocov = compute_rowwise_cosine(
            x_cov,
            x_nocov,
        )

        mean_attn_4 = (
            attn_4cov[layer]
            .mean(axis=0)[0]
        )
        mean_attn_11 = (
            out_11cov["var_attention"][layer]
            .mean(axis=0)[0]
        )
        mean_attn_3 = (
            out_3target["var_attention"][layer]
            .mean(axis=0)[0]
        )

        cka_rows.append(
            {
                "layer_idx": layer_idx,
                "layer": layer,
                "cos_sim_rain_vs_dry_75rain": float(
                    cos_rain_dry[rain_idx].mean()
                ),
                "l2_dist_rain_vs_dry_75rain": float(
                    l2_rain_dry[rain_idx].mean()
                ),
                "cka_rain_vs_dry_75rain": compute_linear_cka(
                    x_cov[rain_idx],
                    x_dry[rain_idx],
                ),
                "cos_sim_cov_vs_nocov_300": float(
                    cos_cov_nocov.mean()
                ),
                "cka_cov_vs_nocov_300": compute_linear_cka(
                    x_cov,
                    x_nocov,
                ),
                "self_attn_rides_4cov_pct": float(
                    mean_attn_4[0] * 100.0
                ),
                "self_attn_rides_11cov_pct": float(
                    mean_attn_11[0] * 100.0
                ),
                "self_attn_rides_3target_pct": float(
                    mean_attn_3[0] * 100.0
                ),
                "precip_attn_4cov_pct": float(
                    mean_attn_4[3] * 100.0
                ),
            }
        )

        for idx, name in enumerate(cov4_names):
            attn_rows.append(
                {
                    "setup": "baseline_4cov",
                    "layer_idx": layer_idx,
                    "layer": layer,
                    "variate": name,
                    "attention_pct": float(
                        mean_attn_4[idx] * 100.0
                    ),
                }
            )
        for idx, name in enumerate(cov11_names):
            attn_rows.append(
                {
                    "setup": "expanded_11cov",
                    "layer_idx": layer_idx,
                    "layer": layer,
                    "variate": name,
                    "attention_pct": float(
                        mean_attn_11[idx] * 100.0
                    ),
                }
            )
        for idx, name in enumerate(targ3_names):
            attn_rows.append(
                {
                    "setup": "co_forecast_3target",
                    "layer_idx": layer_idx,
                    "layer": layer,
                    "variate": name,
                    "attention_pct": float(
                        mean_attn_3[idx] * 100.0
                    ),
                }
            )

    df_cka = pd.DataFrame(cka_rows)
    df_attn = pd.DataFrame(attn_rows)

    # UMAP/PCA joint factual + dry space.
    umap_rows: List[Dict[str, Any]] = []
    available_projection_layers = [
        layer
        for layer in [
            "input_patch_embedding",
            "stack.0",
            "stack.3",
            "stack.6",
            "stack.9",
            "stack.11",
        ]
        if layer in embs_cov
    ]

    if not available_projection_layers:
        raise RuntimeError(
            "No expected projection layers are available for Stage 3."
        )

    for layer in available_projection_layers:
        x_fact = embs_cov[layer]
        x_dry = embs_dry[layer]
        x_combined = np.vstack([x_fact, x_dry])

        if HAS_UMAP:
            reducer_2d = umap.UMAP(
                n_components=2,
                n_neighbors=15,
                min_dist=0.15,
                random_state=SEED,
            )
            coords_2d = reducer_2d.fit_transform(x_combined)

            reducer_3d = umap.UMAP(
                n_components=3,
                n_neighbors=15,
                min_dist=0.15,
                random_state=SEED,
            )
            coords_3d = reducer_3d.fit_transform(x_combined)
        else:
            coords_2d = PCA(
                n_components=2,
                random_state=SEED,
            ).fit_transform(x_combined)
            coords_3d = PCA(
                n_components=3,
                random_state=SEED,
            ).fit_transform(x_combined)

        fact_2d = coords_2d[: len(x_fact)]
        dry_2d = coords_2d[len(x_fact) :]
        fact_3d = coords_3d[: len(x_fact)]
        dry_3d = coords_3d[len(x_fact) :]

        nbrs = NearestNeighbors(
            n_neighbors=6,
            metric="cosine",
        ).fit(x_fact)
        _, indices = nbrs.kneighbors(x_fact)

        for i in range(len(x_fact)):
            meta_i = metadata.iloc[i]
            umap_rows.append(
                {
                    "layer": layer,
                    "window_idx": int(meta_i["window_idx"]),
                    "block_id": int(meta_i["block_id"]),
                    "stratum": meta_i["stratum"],
                    "context_length_days": int(
                        meta_i["context_length_days"]
                    ),
                    "metric_score": float(
                        meta_i["metric_score"]
                    ),
                    "member_share": float(
                        meta_i["member_share"]
                    ),
                    "mean_temp": float(
                        meta_i["mean_temp"]
                    ),
                    "total_precip_mm": float(
                        meta_i["total_precip_mm"]
                    ),
                    "umap_x": float(
                        fact_2d[i, 0]
                    ),
                    "umap_y": float(
                        fact_2d[i, 1]
                    ),
                    "umap_dry_x": float(
                        dry_2d[i, 0]
                    ),
                    "umap_dry_y": float(
                        dry_2d[i, 1]
                    ),
                    "delta_umap_x": float(
                        dry_2d[i, 0] - fact_2d[i, 0]
                    ),
                    "delta_umap_y": float(
                        dry_2d[i, 1] - fact_2d[i, 1]
                    ),
                    "umap_3d_x": float(
                        fact_3d[i, 0]
                    ),
                    "umap_3d_y": float(
                        fact_3d[i, 1]
                    ),
                    "umap_3d_z": float(
                        fact_3d[i, 2]
                    ),
                    "latent_l2_rain_dry": float(
                        np.linalg.norm(
                            x_fact[i] - x_dry[i]
                        )
                    ),
                    "latent_cos_rain_dry": float(
                        compute_rowwise_cosine(
                            x_fact[i : i + 1],
                            x_dry[i : i + 1],
                        )[0]
                    ),
                    "knn_neighbor_ids": ",".join(
                        str(
                            int(
                                metadata.iloc[n_idx][
                                    "block_id"
                                ]
                            )
                        )
                        for n_idx in indices[i, 1:]
                    ),
                }
            )

    df_umap = pd.DataFrame(umap_rows)

    np.savez_compressed(
        stage3_dir / "stage3_frozen_embeddings_300.npz",
        **{
            f"cov_{layer}": embs_cov[layer]
            for layer in extractor.layer_names
        },
        **{
            f"nocov_{layer}": embs_nocov[layer]
            for layer in extractor.layer_names
        },
        **{
            f"dry_{layer}": embs_dry[layer]
            for layer in extractor.layer_names
        },
        patch_norms_300=patch_norms,
    )
    metadata.to_parquet(
        stage3_dir / "stage3_window_metadata_300.parquet",
        index=False,
    )
    df_umap.to_parquet(
        stage3_dir / "umap_latent_explorer_300.parquet",
        index=False,
    )
    df_cka.to_csv(
        stage3_dir / "layerwise_cka_and_attention.csv",
        index=False,
    )
    df_attn.to_parquet(
        stage3_dir / "variate_attention_flows.parquet",
        index=False,
    )

    print(
        f"[Stage 3] Saved embeddings, metadata, UMAP and attention outputs to "
        f"{stage3_dir}"
    )

    return {
        "df_meta": metadata,
        "df_umap": df_umap,
        "df_cka": df_cka,
        "df_attn": df_attn,
        "embs_cov": embs_cov,
        "embs_nocov": embs_nocov,
        "embs_dry": embs_dry,
        "patch_norms": patch_norms,
    }


def ensure_stage3_artifacts(
    model: nn.Module,
    store: CapitalBikeshareGPUStore,
    manifest: pd.DataFrame,
    stage3_dir: Path,
    mode: str,
    force_rebuild: bool = False,
) -> Dict[str, Any]:
    if mode != "full":
        raise ValueError("Stage 3 only supports a full regeneration; cache reuse is disabled.")
    if (
        mode == "auto"
        and not force_rebuild
        and stage3_artifacts_complete(stage3_dir)
    ):
        print("[Stage 3] All cached Stage 3 artifacts found; reusing them.")
        return {
            "df_meta": pd.read_parquet(
                stage3_dir / "stage3_window_metadata_300.parquet"
            ),
            "df_umap": pd.read_parquet(
                stage3_dir / "umap_latent_explorer_300.parquet"
            ),
            "df_cka": pd.read_csv(
                stage3_dir / "layerwise_cka_and_attention.csv"
            ),
            "df_attn": pd.read_parquet(
                stage3_dir / "variate_attention_flows.parquet"
            ),
        }

    return run_stage3(
        model=model,
        store=store,
        manifest=manifest,
        stage3_dir=stage3_dir,
    )


# ==============================================================================
# STAGE 4: SUB-CLUSTERS + RESIDUAL STREAM MICROSCOPE
# ==============================================================================

def enrich_umap_with_subclusters_and_density(
    df_umap: pd.DataFrame,
    df_meta: pd.DataFrame,
    save_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Add interpretable sub-clusters and local density/spread metrics."""
    del df_meta  # kept in the signature to preserve the existing core API

    save_dir.mkdir(parents=True, exist_ok=True)
    df_u = df_umap.copy()

    labels: List[str] = []
    descriptions: List[str] = []

    for _, row in df_u.iterrows():
        stratum = row["stratum"]
        temp = float(row.get("mean_temp", 15.0))
        precip = float(row.get("total_precip_mm", 0.0))
        member_share = float(row.get("member_share", 0.70))

        if stratum == "heavy_rain_counterfactual":
            if precip >= 22.0 and temp >= 16.0:
                label = (
                    "Rain-1A: Warm Convective Cloudburst "
                    "(High Casual Drop)"
                )
                desc = (
                    "Short, intense summer/autumn downpours diluted by "
                    "32h patch averaging; huge actual drop vs. near-zero "
                    "model shift."
                )
            elif precip >= 22.0 and temp < 16.0:
                label = (
                    "Rain-1B: Cold Frontal Deluge "
                    "(System-Wide Suppression)"
                )
                desc = (
                    "Multi-hour cold rainstorms where temperature partially "
                    "lowers p50 while the precip channel remains comparatively "
                    "weak."
                )
            else:
                label = (
                    "Rain-1C: Moderate Commuter Drizzle "
                    "(1-5mm)"
                )
                desc = (
                    "Light/moderate rain during commuter peaks; riders persist "
                    "more than in larger storms, producing moderate overprediction."
                )
        elif stratum == "monday_rush_underprediction":
            if member_share >= 0.76:
                label = "Mon-2A: High-Member Autumn/Spring Surge"
                desc = (
                    "Peak commuter weeks with high member share where weekend "
                    "casual suppression can produce a strong Monday morning lag."
                )
            elif precip > 3.0:
                label = "Mon-2B: Post-Rainy-Weekend Commuter Rebound"
                desc = (
                    "Rainy weekends suppress Sat/Sun demand and leave the recurrent "
                    "state lower entering Monday morning."
                )
            else:
                label = "Mon-2C: Cool/Winter Commuter Transition"
                desc = (
                    "Lower-amplitude weekday demand with a sharp weekday/weekend "
                    "ratio and moderate Monday morning underprediction."
                )
        elif stratum == "severe_overprediction":
            if temp >= 18.0 and member_share < 0.68:
                label = (
                    "Over-3A: Warm Weekend/Autumn Regime Shift"
                )
                desc = (
                    "High prior-context volume carries into a lower-demand regime "
                    "or sudden unmodeled drop."
                )
            elif precip > 5.0:
                label = "Over-3B: Unmodeled Weather Washout Week"
                desc = (
                    "Multi-day wet weather where historical context can "
                    "over-project demand."
                )
            else:
                label = "Over-3C: Holiday / Post-Peak Demand Decay"
                desc = (
                    "Calendar or post-peak demand step-down where long lag memory "
                    "over-projects the previous regime."
                )
        else:
            if temp >= 18.0:
                label = (
                    "Base-4A: Warm Stable Commuter Regime (Dense Core)"
                )
                desc = (
                    "Regular diurnal and weekly periodicity forming the tightest "
                    "behavioral core."
                )
            else:
                label = "Base-4B: Cool/Winter Baseline Regime"
                desc = (
                    "Lower ride amplitude with relatively stable member share "
                    "and limited weather disruption."
                )

        labels.append(label)
        descriptions.append(desc)

    df_u["subcluster"] = labels
    df_u["subcluster_desc"] = descriptions

    df_u["local_umap_spread"] = 0.0
    for _, grp in df_u.groupby("layer"):
        coords = grp[["umap_x", "umap_y"]].to_numpy()
        if len(coords) >= 6:
            nbrs = NearestNeighbors(n_neighbors=6).fit(coords)
            dists, _ = nbrs.kneighbors(coords)
            mean_d = dists[:, 1:].mean(axis=1)
            df_u.loc[
                grp.index,
                "local_umap_spread",
            ] = mean_d

    target_layer = (
        "stack.9"
        if "stack.9" in df_u["layer"].unique()
        else df_u["layer"].iloc[-1]
    )
    sub_l = df_u[df_u["layer"] == target_layer]

    subcluster_summary = (
        sub_l.groupby(
            [
                "stratum",
                "subcluster",
                "subcluster_desc",
            ],
            as_index=False,
        )
        .agg(
            n_windows=("block_id", "count"),
            mean_metric_score=("metric_score", "mean"),
            mean_member_share_pct=(
                "member_share",
                lambda s: float(s.mean() * 100.0),
            ),
            mean_temp_c=("mean_temp", "mean"),
            mean_precip_mm=("total_precip_mm", "mean"),
            mean_latent_l2_rain_dry=(
                "latent_l2_rain_dry",
                "mean",
            ),
            umap_spread_radius=(
                "local_umap_spread",
                "mean",
            ),
            example_blocks=(
                "block_id",
                lambda s: ", ".join(
                    str(x) for x in s.iloc[:4]
                ),
            ),
        )
    )

    df_u.to_parquet(
        save_dir / "umap_subclusters_enriched_300.parquet",
        index=False,
    )
    subcluster_summary.to_csv(
        save_dir / "subcluster_mechanistic_summary.csv",
        index=False,
    )
    return df_u, subcluster_summary


def compute_bugfixed_microscope_tables(
    npz_path: Path,
    meta_path: Path,
    save_dir: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute residual-stream and covariate-injection tables."""
    save_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(npz_path)
    meta = pd.read_parquet(meta_path)

    strata = [
        "well_predicted_baseline",
        "monday_rush_underprediction",
        "heavy_rain_counterfactual",
        "severe_overprediction",
    ]
    masks = {
        stratum: (
            meta["stratum"] == stratum
        ).to_numpy()
        for stratum in strata
    }

    gt_mem_z = StandardScaler().fit_transform(
        meta[["member_share"]]
    ).ravel()
    gt_temp_z = StandardScaler().fit_transform(
        meta[["mean_temp"]]
    ).ravel()
    gt_rain_z = StandardScaler().fit_transform(
        meta[["total_precip_mm"]]
    ).ravel()

    n_win = float(len(meta))
    block_spec_rows: List[Dict[str, Any]] = []
    cov_inject_rows: List[Dict[str, Any]] = []

    for block_idx, (block_name, prev_name) in enumerate(
        zip(BLOCK_NAMES, PREV_NAMES)
    ):
        h_curr_cov = npz[f"cov_{block_name}"]
        h_prev_cov = npz[f"cov_{prev_name}"]
        h_curr_nocov = npz[f"nocov_{block_name}"]
        h_prev_nocov = npz[f"nocov_{prev_name}"]
        h_curr_dry = npz[f"dry_{block_name}"]
        h_prev_dry = npz[f"dry_{prev_name}"]

        delta_h_cov = h_curr_cov - h_prev_cov
        delta_h_nocov = h_curr_nocov - h_prev_nocov
        delta_cov_inject = delta_h_cov - delta_h_nocov
        delta_rain_inject = (
            delta_h_cov
            - (h_curr_dry - h_prev_dry)
        )

        base_norm = np.linalg.norm(
            h_prev_cov,
            axis=1,
        ).clip(min=1e-6)

        rel_update_total = (
            100.0
            * np.linalg.norm(
                delta_h_cov,
                axis=1,
            )
            / base_norm
        )
        rel_update_time = (
            100.0
            * np.linalg.norm(
                delta_h_nocov,
                axis=1,
            )
            / base_norm
        )
        rel_update_cov = (
            100.0
            * np.linalg.norm(
                delta_cov_inject,
                axis=1,
            )
            / base_norm
        )
        rel_update_rain = (
            100.0
            * np.linalg.norm(
                delta_rain_inject,
                axis=1,
            )
            / base_norm
        )

        cos_time_vs_cov = compute_rowwise_cosine(
            delta_h_nocov,
            delta_cov_inject,
        )

        for stratum, mask in masks.items():
            block_spec_rows.append(
                {
                    "block_idx": block_idx,
                    "block": block_name,
                    "cell_type": (
                        "mLSTM"
                        if block_idx % 2 == 0
                        else "sLSTM"
                    ),
                    "stratum": stratum,
                    "total_update_pct": float(
                        rel_update_total[mask].mean()
                    ),
                    "time_mixer_update_pct": float(
                        rel_update_time[mask].mean()
                    ),
                    "cov_mixer_inject_pct": float(
                        rel_update_cov[mask].mean()
                    ),
                    "rain_inject_pct": float(
                        rel_update_rain[mask].mean()
                    ),
                    "cos_time_vs_cov": float(
                        cos_time_vs_cov[mask].mean()
                    ),
                }
            )

        dh_std = StandardScaler().fit_transform(delta_h_cov)
        corr_mem = np.abs(
            (dh_std.T @ gt_mem_z) / n_win
        )
        corr_temp = np.abs(
            (dh_std.T @ gt_temp_z) / n_win
        )
        corr_rain = np.abs(
            (dh_std.T @ gt_rain_z) / n_win
        )

        dcov_std = StandardScaler().fit_transform(
            delta_cov_inject
        )
        cov_corr_temp = np.abs(
            (dcov_std.T @ gt_temp_z) / n_win
        )
        cov_corr_mem = np.abs(
            (dcov_std.T @ gt_mem_z) / n_win
        )
        cov_corr_rain = np.abs(
            (dcov_std.T @ gt_rain_z) / n_win
        )

        heavy_mask = masks["heavy_rain_counterfactual"]

        cov_inject_rows.append(
            {
                "block_idx": block_idx,
                "block": block_name,
                "cell_type": (
                    "mLSTM"
                    if block_idx % 2 == 0
                    else "sLSTM"
                ),
                "time_update_l2": float(
                    np.linalg.norm(
                        delta_h_nocov,
                        axis=1,
                    ).mean()
                ),
                "cov_inject_l2": float(
                    np.linalg.norm(
                        delta_cov_inject,
                        axis=1,
                    ).mean()
                ),
                "rain_inject_l2": float(
                    np.linalg.norm(
                        delta_rain_inject[heavy_mask],
                        axis=1,
                    ).mean()
                ),
                "cos_align_time_cov": float(
                    cos_time_vs_cov.mean()
                ),
                "block_temp_sensitivity": float(
                    np.percentile(corr_temp, 90)
                ),
                "block_commuter_sensitivity": float(
                    np.percentile(corr_mem, 90)
                ),
                "block_rain_sensitivity": float(
                    np.percentile(corr_rain, 90)
                ),
                "cov_inject_temp_alignment": float(
                    np.percentile(cov_corr_temp, 90)
                ),
                "cov_inject_commuter_alignment": float(
                    np.percentile(cov_corr_mem, 90)
                ),
                "cov_inject_rain_alignment": float(
                    np.percentile(cov_corr_rain, 90)
                ),
                "active_temp_neurons": int(
                    (corr_temp > 0.30).sum()
                ),
                "active_commuter_neurons": int(
                    (corr_mem > 0.30).sum()
                ),
                "active_rain_neurons": int(
                    (corr_rain > 0.30).sum()
                ),
            }
        )

    df_block_spec = pd.DataFrame(block_spec_rows)
    df_cov_inject = pd.DataFrame(cov_inject_rows)

    df_block_spec.to_csv(
        save_dir / "microscope_block_specialization.csv",
        index=False,
    )
    df_cov_inject.to_csv(
        save_dir / "microscope_cov_injection.csv",
        index=False,
    )

    return df_block_spec, df_cov_inject


def run_stage4(
    stage3_outputs: Dict[str, Any],
    stage3_dir: Path,
    stage4_dir: Path,
    mode: str,
) -> Dict[str, pd.DataFrame]:
    """Run the core Stage 4 products from freshly created Stage 3 data."""
    if mode != "full":
        raise ValueError("Stage 4 only supports a full regeneration; cache reuse is disabled.")
    stage4_dir.mkdir(parents=True, exist_ok=True)

    if (
        mode == "auto"
        and all(
            (stage4_dir / name).exists()
            for name in REQUIRED_STAGE4_FILES
        )
    ):
        print("[Stage 4] Complete core outputs found; reusing them.")
        return {
            "df_umap_enriched": pd.read_parquet(
                stage4_dir / "umap_subclusters_enriched_300.parquet"
            ),
            "df_subclusters": pd.read_csv(
                stage4_dir / "subcluster_mechanistic_summary.csv"
            ),
            "df_block_spec": pd.read_csv(
                stage4_dir / "microscope_block_specialization.csv"
            ),
            "df_cov_inject": pd.read_csv(
                stage4_dir / "microscope_cov_injection.csv"
            ),
        }

    df_umap_enriched, df_subclusters = (
        enrich_umap_with_subclusters_and_density(
            stage3_outputs["df_umap"],
            stage3_outputs["df_meta"],
            stage4_dir,
        )
    )

    df_block_spec, df_cov_inject = (
        compute_bugfixed_microscope_tables(
            npz_path=stage3_dir / "stage3_frozen_embeddings_300.npz",
            meta_path=stage3_dir / "stage3_window_metadata_300.parquet",
            save_dir=stage4_dir,
        )
    )

    print(
        f"[Stage 4] Identified {len(df_subclusters)} "
        "behavioral sub-clusters."
    )

    return {
        "df_umap_enriched": df_umap_enriched,
        "df_subclusters": df_subclusters,
        "df_block_spec": df_block_spec,
        "df_cov_inject": df_cov_inject,
    }
# ==============================================================================
# MAIN ORCHESTRATOR
# ==============================================================================

def run_pipeline(
    mode: str = "full",
    data_csv: str = "capital_hourly.csv",
    artifact_dir: str = "artifacts",
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Standalone core pipeline.

    This package always regenerates Stage 1-4 from capital_hourly.csv. The
    ``mode`` argument is kept only as an internal compatibility shim; any value
    other than ``"full"`` is rejected so that a clean run cannot silently reuse
    bundled stage1/stage3/stage4 artifacts.
    """
    if mode != "full":
        raise ValueError(
            "This package only supports full regeneration of Stage 1-4; "
            "cached/auto reuse is intentionally disabled."
        )
    t0 = time.perf_counter()

    artifact_root = Path(artifact_dir)
    stage1_dir = artifact_root / "stage1"
    stage2_dir = artifact_root / "stage2"
    stage3_dir = artifact_root / "stage3"
    stage4_dir = artifact_root / "stage4"
    stage5_dir = artifact_root / "stage5"

    for directory in [
        stage1_dir,
        stage2_dir,
        stage3_dir,
        stage4_dir,
        stage5_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    device = setup_gpu_environment(
        seed=SEED,
        fast_gpu_mode=True,
        device=device,
    )

    print(f"[Pipeline] Loading {MODEL_ID} on {device} ...")
    model = load_model(
        MODEL_ID,
        device=str(device),
    )

    store = CapitalBikeshareGPUStore(
        data_csv,
        device=device,
    )

    # Stage 1 owns the artifacts that Stage 3 used to read from disk without
    # creating them.
    all_predictions, daily_shift, stage1_changed = ensure_stage1_artifacts(
        model=model,
        store=store,
        stage1_dir=stage1_dir,
        mode=mode,
    )

    # Stage 2 architecture inspection is cheap and makes the standalone run
    # self-describing even though Stage 3 no longer depends on cached Stage 2
    # files.
    inspect_tirex2_architecture(
        model,
        stage2_dir,
    )

    manifest = pd.read_parquet(
        stage1_dir / "stratified_300_windows.parquet"
    )

    stage3_was_complete = (
        mode == "auto"
        and stage3_artifacts_complete(stage3_dir)
        and not stage1_changed
    )

    stage3_outputs = ensure_stage3_artifacts(
        model=model,
        store=store,
        manifest=manifest,
        stage3_dir=stage3_dir,
        mode=mode,
        force_rebuild=stage1_changed,
    )

    stage3_changed = not stage3_was_complete

    stage4_outputs = run_stage4(
        stage3_outputs=stage3_outputs,
        stage3_dir=stage3_dir,
        stage4_dir=stage4_dir,
        mode=("full" if stage3_changed else mode),
    )

    elapsed = time.perf_counter() - t0
    print(f"[Pipeline Complete in {elapsed:.1f}s]")

    return {
        "all_predictions": all_predictions,
        "df_daily_shift": daily_shift,
        "manifest_300": manifest,
        **stage3_outputs,
        **stage4_outputs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone TiRex-2 Phase II core pipeline."
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Compute device. cpu is the safe default; cuda needs flashrnn kernels.",
    )
    parser.add_argument(
        "--data-csv",
        default="capital_hourly.csv",
        help="Path to capital_hourly.csv.",
    )
    parser.add_argument(
        "--artifact-dir",
        default="artifacts",
        help="Root directory for stage artifacts.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        mode="full",
        data_csv=args.data_csv,
        artifact_dir=args.artifact_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
