#!/usr/bin/env python3
"""End-to-end reproducible LightGBM+text ranking pipeline for Avito search ranking."""

from __future__ import annotations

import os

import argparse
import base64
import csv
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
from lightgbm import LGBMRanker

# ---------------------------------------------------------------------------
# Constants & Configuration (GEMINI.md + reference/03_lgbm_ranker.ipynb)
# ---------------------------------------------------------------------------

DEFAULT_RUN_ID = "20261215_1757_lgbm_text"
WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
DATA_DIR = WORK_ROOT / "data"
DRIVE_RUNS_ROOT = Path(os.environ.get("AVITO_BACKUP_ROOT", "/content/drive/MyDrive/ranking_agent/runs"))

CANDIDATE_KEY = ["search_id", "item_id"]
RANDOM_STATE = 42
TIME_BUDGET_SEC = 80 * 60  # Conservative 80m guard within 90m budget
RESERVE_FOR_FINAL_SEC = 25 * 60

NUM_FEATURES = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
CAT_FEATURES = ["category"]
TEXT_FEATURES = [
    "text_overlap",
    "text_query_coverage",
    "text_title_coverage",
    "text_jaccard",
    "text_query_tokens",
    "text_title_tokens",
    "text_phrase_match",
]
FEATURES_TEXT = NUM_FEATURES + CAT_FEATURES + TEXT_FEATURES

TARGET_MAP = {0: 0, 1: 1, 3: 2}
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)

LGBM_PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "n_estimators": 1500,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "label_gain": [0, 1, 3],
    "lambdarank_truncation_level": 10,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
}

# Reference numbers from GEMINI.md & reference/03_lgbm_ranker.ipynb
REF_PCTR_DAY3 = 0.262061
REF_PCTR_DAY3_GROUPS = 5938
REF_PCTR_DAY4 = 0.263564
REF_PCTR_DAY4_GROUPS = 6397
REF_TEXT_CONTROL_DAY3 = 0.286407


class RunLogger:
    """Writes timestamped progress with RSS usage to stdout and a log file."""

    def __init__(self, log_path: Path, start_time: float) -> None:
        self.log_path = log_path
        self.start_time = start_time
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = psutil.Process(os.getpid())

    def log(self, msg: str) -> None:
        elapsed = time.monotonic() - self.start_time
        rss_gb = self._proc.memory_info().rss / (1024**3)
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
        line = f"[{ts} | +{elapsed:7.1f}s | RSS {rss_gb:4.2f}G] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------------------
# Official External Metric (independent of LightGBM)
# ---------------------------------------------------------------------------

def evaluate_ndcg_at_k(
    df: pd.DataFrame,
    score_col: str,
    k: int = 10,
    group_col: str = "search_id",
    item_col: str = "item_id",
    target_col: str = "target",
) -> tuple[float, int]:
    """Compute official mean NDCG@k over active searches (max target > 0)."""
    work = df[[group_col, item_col, target_col, score_col]].copy()
    work[group_col] = work[group_col].astype("string")
    work[item_col] = work[item_col].astype("string")
    work[target_col] = work[target_col].to_numpy(dtype=np.float64)
    work[score_col] = work[score_col].to_numpy(dtype=np.float64)

    if not np.isfinite(work[score_col].to_numpy()).all():
        raise ValueError(f"Non-finite values in '{score_col}'")
    if (work[target_col] < 0).any():
        raise ValueError(f"Negative values in '{target_col}'")

    ideal = work[[group_col, item_col, target_col]].sort_values(
        [group_col, target_col, item_col],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ideal_pos = ideal.groupby(group_col, sort=False).cumcount().to_numpy() + 1
    ideal_contrib = np.where(
        ideal_pos <= k,
        ideal[target_col].to_numpy() / np.log2(ideal_pos + 1.0),
        0.0,
    )
    idcg = pd.Series(ideal_contrib, index=ideal.index).groupby(ideal[group_col], sort=False).sum()
    active_idcg = idcg[idcg > 0.0]
    if active_idcg.empty:
        raise ValueError("No searches with positive target found")

    ranked = work.sort_values(
        [group_col, score_col, item_col],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ranked_pos = ranked.groupby(group_col, sort=False).cumcount().to_numpy() + 1
    ranked_contrib = np.where(
        ranked_pos <= k,
        ranked[target_col].to_numpy() / np.log2(ranked_pos + 1.0),
        0.0,
    )
    dcg = pd.Series(ranked_contrib, index=ranked.index).groupby(ranked[group_col], sort=False).sum()

    per_search = dcg.reindex(active_idcg.index, fill_value=0.0) / active_idcg
    return float(per_search.mean()), int(len(active_idcg))


def run_metric_unit_tests(logger: RunLogger) -> None:
    """Verify official NDCG@10 on ties, ideal order, short groups, and zero-action groups."""
    # 1. Ties: positive candidate ("z") behind 10 tied negatives ("a0".."a9") -> 0.0
    rows_lose = [{"search_id": "s1", "item_id": f"a{i}", "target": 0, "score": 0.5} for i in range(10)]
    rows_lose.append({"search_id": "s1", "item_id": "z", "target": 3, "score": 0.5})
    s_lose, n_lose = evaluate_ndcg_at_k(pd.DataFrame(rows_lose), "score", k=10)
    assert n_lose == 1 and s_lose == 0.0, f"Tie-lose test failed: {s_lose}"

    rows_win = [{"search_id": "s1", "item_id": f"b{i}", "target": 0, "score": 0.5} for i in range(10)]
    rows_win.append({"search_id": "s1", "item_id": "a", "target": 3, "score": 0.5})
    s_win, _ = evaluate_ndcg_at_k(pd.DataFrame(rows_win), "score", k=10)
    assert math.isclose(s_win, 1.0, abs_tol=1e-12), f"Tie-win test failed: {s_win}"

    # 2. Ideal order -> 1.0
    df_ideal = pd.DataFrame([
        {"search_id": "s1", "item_id": "i1", "target": 3, "score": 10.0},
        {"search_id": "s1", "item_id": "i2", "target": 1, "score": 5.0},
        {"search_id": "s1", "item_id": "i3", "target": 1, "score": 4.0},
        {"search_id": "s1", "item_id": "i4", "target": 0, "score": 1.0},
    ])
    s_ideal, _ = evaluate_ndcg_at_k(df_ideal, "score", k=10)
    assert math.isclose(s_ideal, 1.0, abs_tol=1e-12), f"Ideal order test failed: {s_ideal}"

    # 3. Short group (<10) with weights 1 and 3
    df_short = pd.DataFrame([
        {"search_id": "s_short", "item_id": "i1", "target": 1, "score": 0.9},
        {"search_id": "s_short", "item_id": "i2", "target": 3, "score": 0.8},
        {"search_id": "s_short", "item_id": "i3", "target": 0, "score": 0.1},
    ])
    expected_short = (1.0 / math.log2(2.0) + 3.0 / math.log2(3.0)) / (
        3.0 / math.log2(2.0) + 1.0 / math.log2(3.0)
    )
    s_short, _ = evaluate_ndcg_at_k(df_short, "score", k=10)
    assert math.isclose(s_short, expected_short, abs_tol=1e-12), f"Short group failed: {s_short}"

    # 4. Zero-action group excluded from average
    df_mixed = pd.DataFrame([
        {"search_id": "s_zero", "item_id": "a", "target": 0, "score": 1.0},
        {"search_id": "s_zero", "item_id": "b", "target": 0, "score": 0.5},
        {"search_id": "s_act", "item_id": "c", "target": 3, "score": 0.9},
        {"search_id": "s_act", "item_id": "d", "target": 0, "score": 0.1},
    ])
    s_mix, n_mix = evaluate_ndcg_at_k(df_mixed, "score", k=10)
    assert n_mix == 1 and math.isclose(s_mix, 1.0, abs_tol=1e-12), f"Zero-action exclusion failed: {s_mix}"

    # 5. Lexicographic item_id ordering ("10" < "2")
    df_lex = pd.DataFrame([
        {"search_id": "s1", "item_id": "2", "target": 0, "score": 1.0},
        {"search_id": "s1", "item_id": "10", "target": 3, "score": 1.0},
    ])
    s_lex, _ = evaluate_ndcg_at_k(df_lex, "score", k=10)
    assert math.isclose(s_lex, 1.0, abs_tol=1e-12), f"Lexicographic item_id failed: {s_lex}"

    logger.log("Metric unit tests PASSED (ties, ideal, short group 1&3, zero-action exclusion, lex tie-break).")


# ---------------------------------------------------------------------------
# Feature Extraction (chunked, compact types, matches 03_lgbm_ranker.ipynb)
# ---------------------------------------------------------------------------

def compute_text_features_chunk(queries: pd.Series, titles: pd.Series) -> np.ndarray:
    """Compute 7 lexical features in float32 for a chunk of rows."""
    q_arr = queries.fillna("").astype(str).to_numpy()
    t_arr = titles.fillna("").astype(str).to_numpy()
    n = len(q_arr)
    out = np.empty((n, len(TEXT_FEATURES)), dtype=np.float32)
    findall = TOKEN_RE.findall

    for i, (qi, ti) in enumerate(zip(q_arr, t_arr)):
        q_words = findall(qi.lower())
        t_words = findall(ti.lower())
        q_tokens = set(q_words)
        t_tokens = set(t_words)
        overlap = len(q_tokens & t_tokens)
        union_len = len(q_tokens | t_tokens)

        q_phrase = " ".join(q_words)
        t_phrase = " ".join(t_words)
        phrase_match = 1.0 if (q_phrase and f" {q_phrase} " in f" {t_phrase} ") else 0.0

        out[i, 0] = overlap
        out[i, 1] = overlap / len(q_tokens) if q_tokens else 0.0
        out[i, 2] = overlap / len(t_tokens) if t_tokens else 0.0
        out[i, 3] = overlap / union_len if union_len else 0.0
        out[i, 4] = len(q_words)
        out[i, 5] = len(t_words)
        out[i, 6] = phrase_match

    return out


def prepare_chunked_parquet(
    csv_path: Path,
    parquet_path: Path,
    is_train: bool,
    logger: RunLogger,
    chunksize: int = 250_000,
) -> None:
    """Read raw gzip CSV in chunks, derive text features, drop raw text & location_id, write Parquet."""
    usecols = CANDIDATE_KEY + ["day", "query", "title"] + NUM_FEATURES + CAT_FEATURES
    if is_train:
        usecols.append("target")

    dtypes: dict[str, Any] = {"search_id": "string", "item_id": "string", "day": "int8"}
    if is_train:
        dtypes["target"] = "int8"

    parts: list[pd.DataFrame] = []
    total_rows = 0
    t0 = time.monotonic()

    for idx, chunk in enumerate(
        pd.read_csv(csv_path, usecols=usecols, dtype=dtypes, chunksize=chunksize),
        start=1,
    ):
        if chunk["search_id"].isna().any() or chunk["item_id"].isna().any():
            raise ValueError(f"Missing keys in {csv_path} chunk {idx}")
        if chunk["search_id"].eq("").any() or chunk["item_id"].eq("").any():
            raise ValueError(f"Empty keys in {csv_path} chunk {idx}")

        text_vals = compute_text_features_chunk(chunk["query"], chunk["title"])
        chunk = chunk.drop(columns=["query", "title"])
        for col_i, col_name in enumerate(TEXT_FEATURES):
            chunk[col_name] = text_vals[:, col_i]
        del text_vals

        # Compact integer representation for category (nullable Int32 supports unseen/missing safely)
        chunk["category"] = chunk["category"].astype("Int32")
        for col in NUM_FEATURES:
            if col not in ("pctr", "price"):
                chunk[col] = chunk[col].astype("float32")

        parts.append(chunk)
        total_rows += len(chunk)
        if idx % 2 == 0 or not is_train:
            logger.log(f"  Chunk {idx}: processed {total_rows:,} rows from {csv_path.name}")

    full_df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_parquet(parquet_path, index=False)
    del full_df
    gc.collect()
    logger.log(
        f"Saved {parquet_path.name} ({total_rows:,} rows, {parquet_path.stat().st_size / 1e6:.1f} MB) "
        f"in {time.monotonic() - t0:.1f}s"
    )


# ---------------------------------------------------------------------------
# Grouping, Disjointness, Category Encoding & Training Helpers
# ---------------------------------------------------------------------------

def assert_contiguous_groups(df: pd.DataFrame, name: str) -> np.ndarray:
    """Verify every search_id forms a single contiguous block and return group sizes."""
    sids = df["search_id"].to_numpy()
    if len(sids) == 0:
        raise ValueError(f"{name}: empty DataFrame")
    # Count transitions where search_id changes
    changes = sids[1:] != sids[:-1]
    n_runs = int(changes.sum()) + 1
    n_unique = int(df["search_id"].nunique())
    if n_runs != n_unique:
        raise AssertionError(f"{name}: groups are not contiguous (runs={n_runs}, unique={n_unique})")
    group_sizes = df.groupby("search_id", sort=False).size().to_numpy()
    assert int(group_sizes.sum()) == len(df)
    return group_sizes


def encode_categories(
    train_series: pd.Series,
    other_series_list: list[pd.Series],
    logger: RunLogger,
    split_label: str,
) -> tuple[pd.Categorical, list[pd.Categorical], list[Any]]:
    """Fit category vocabulary on training split only; map unseen to NaN."""
    tr_obj = train_series.astype("object")
    categories = pd.Index(tr_obj.dropna().unique())
    tr_cat = pd.Categorical(tr_obj, categories=categories)

    encoded_others: list[pd.Categorical] = []
    for idx, ser in enumerate(other_series_list):
        val_obj = ser.astype("object")
        unseen = val_obj.notna() & ~val_obj.isin(categories)
        n_unseen = int(unseen.sum())
        if n_unseen > 0:
            logger.log(f"  [{split_label}] unseen categories in target split #{idx}: {n_unseen} -> NaN")
            val_obj = val_obj.mask(unseen)
        encoded_others.append(pd.Categorical(val_obj, categories=categories))

    return tr_cat, encoded_others, [int(x) if isinstance(x, (np.integer, int)) else x for x in categories.tolist()]


def assert_disjoint_searches(train_df: pd.DataFrame, val_df: pd.DataFrame, label: str) -> None:
    """Assert search_id sets are completely disjoint between train and validation."""
    tr_ids = set(train_df["search_id"].unique())
    va_ids = set(val_df["search_id"].unique())
    overlap = tr_ids & va_ids
    if overlap:
        raise AssertionError(f"[{label}] Found {len(overlap)} overlapping search_ids between train and val!")


def save_keyed_predictions(df_keys: pd.DataFrame, scores: np.ndarray, out_path: Path) -> None:
    """Save predictions with exact columns search_id,item_id,score."""
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite prediction scores detected before saving {out_path}")
    out_df = pd.DataFrame({
        "search_id": df_keys["search_id"].astype("string"),
        "item_id": df_keys["item_id"].astype("string"),
        "score": np.asarray(scores, dtype=np.float64),
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


def append_experiment_row(csv_path: Path, row: dict[str, Any]) -> None:
    """Append a row to experiments.csv, creating header if needed."""
    fieldnames = [
        "run_id",
        "experiment_id",
        "hypothesis",
        "model_features",
        "settings",
        "seed",
        "best_iteration",
        "day",
        "ndcg10",
        "delta_vs_text_control",
        "elapsed_sec",
        "artifact_path",
    ]
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# Drive Sync & State Tracking
# ---------------------------------------------------------------------------

def sync_checkpoint_to_drive(
    run_dir: Path,
    drive_dir: Path,
    run_id: str,
    completed_stages: list[str],
    metrics_summary: dict[str, Any],
    next_command: str,
    logger: RunLogger,
) -> None:
    """Copy runnable scripts, logs, configs, models, and predictions (excluding cache/) to Drive,
    verify sizes, update STATE.md, and copy STATE.md to Drive.
    """
    drive_dir.mkdir(parents=True, exist_ok=True)

    # Copy top-level run script too so Drive has runnable code
    files_to_sync: list[tuple[Path, Path]] = [
        (WORK_ROOT / "run_ranking.py", drive_dir / "run_ranking.py"),
    ]

    for rel_item in sorted(run_dir.rglob("*")):
        if rel_item.is_dir():
            continue
        rel = rel_item.relative_to(run_dir)
        # Skip bulky local caches and STATE.md (STATE.md written after artifact verification)
        if rel.parts[0] == "cache" or rel.name == "STATE.md":
            continue
        files_to_sync.append((rel_item, drive_dir / rel))

    verified_files: list[str] = []
    for src, dst in files_to_sync:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        src_size = src.stat().st_size
        dst_size = dst.stat().st_size
        if src_size != dst_size:
            raise IOError(f"Drive copy size mismatch for {dst}: src={src_size} vs dst={dst_size}")
        verified_files.append(f"{dst.relative_to(drive_dir)} ({dst_size:,} B)")

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    state_lines = [
        f"# Run State — {run_id}",
        "",
        f"- **Updated (UTC):** {now_utc}",
        f"- **Local run dir:** `{run_dir}`",
        f"- **Confirmed Drive checkpoint:** `{drive_dir}`",
        f"- **Completed stages:** {', '.join(completed_stages)}",
        f"- **Next command:** `{next_command}`",
        "",
        "## Metrics Summary",
        "```json",
        json.dumps(metrics_summary, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Verified Drive Files",
    ] + [f"- `{entry}`" for entry in verified_files] + [""]

    state_local = run_dir / "STATE.md"
    state_local.write_text("\n".join(state_lines), encoding="utf-8")
    state_drive = drive_dir / "STATE.md"
    shutil.copy2(state_local, state_drive)
    assert state_local.stat().st_size == state_drive.stat().st_size
    logger.log(f"Drive checkpoint verified ({len(verified_files) + 1} files synced to {drive_dir}).")


# ---------------------------------------------------------------------------
# Smoke Test & Training Stages
# ---------------------------------------------------------------------------

def run_smoke_test(train_df: pd.DataFrame, logger: RunLogger) -> None:
    """Brief smoke test on complete groups from days 0-2 and active groups from day 3."""
    t0 = time.monotonic()
    tr_sub = train_df[train_df["day"] < 3].copy()
    val_sub = train_df[train_df["day"] == 3].copy()

    tr_keep_sids = tr_sub["search_id"].unique()[:500]
    va_active_sids = val_sub.groupby("search_id")["target"].max()
    va_keep_sids = va_active_sids[va_active_sids > 0].index[:200]

    tr_smoke = tr_sub[tr_sub["search_id"].isin(tr_keep_sids)].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    va_smoke = val_sub[val_sub["search_id"].isin(va_keep_sids)].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    assert_disjoint_searches(tr_smoke, va_smoke, "smoke")

    tr_group = assert_contiguous_groups(tr_smoke, "smoke_train")
    va_group = assert_contiguous_groups(va_smoke, "smoke_val")

    tr_cat, [va_cat], _ = encode_categories(tr_smoke["category"], [va_smoke["category"]], logger, "smoke")
    tr_smoke["category"] = tr_cat
    va_smoke["category"] = va_cat

    X_tr = tr_smoke[FEATURES_TEXT]
    y_tr = tr_smoke["target"].map(TARGET_MAP).astype("int8")
    X_va = va_smoke[FEATURES_TEXT]
    y_va = va_smoke["target"].map(TARGET_MAP).astype("int8")

    smoke_params = dict(LGBM_PARAMS)
    smoke_params["n_estimators"] = 20
    model = LGBMRanker(**smoke_params)
    model.fit(
        X_tr, y_tr,
        group=tr_group,
        eval_set=[(X_va, y_va)],
        eval_group=[va_group],
        eval_at=[10],
        categorical_feature=CAT_FEATURES,
    )
    preds = model.predict(X_va)
    va_smoke["smoke_score"] = preds
    score, n_grp = evaluate_ndcg_at_k(va_smoke, "smoke_score", k=10)
    assert np.isfinite(score) and n_grp == len(va_keep_sids)
    logger.log(f"Smoke test PASSED in {time.monotonic() - t0:.1f}s (20 trees, {n_grp} active groups, NDCG@10={score:.6f}).")


def train_val_day3(
    train_df: pd.DataFrame,
    run_dir: Path,
    run_id: str,
    logger: RunLogger,
) -> tuple[int, float, float]:
    """Train LightGBM+text on days 0-2, early stop & evaluate on day 3."""
    t0 = time.monotonic()
    logger.log("Stage 3: Preparing days 0-2 train and day 3 validation...")

    tr = train_df[train_df["day"] < 3].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    va = train_df[train_df["day"] == 3].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    assert_disjoint_searches(tr, va, "day0-2_vs_day3")

    # Save exact row keys before feature operations to verify row alignment
    va_keys_expected = va[CANDIDATE_KEY].reset_index(drop=True)

    tr_cat, [va_cat], _ = encode_categories(tr["category"], [va["category"]], logger, "day0-2_to_day3")
    tr["category"] = tr_cat
    va["category"] = va_cat

    pos_mask = va.groupby("search_id", sort=False)["target"].transform("max") > 0
    va_eval = va.loc[pos_mask].copy()

    tr_group = assert_contiguous_groups(tr, "train_day0_2")
    va_eval_group = assert_contiguous_groups(va_eval, "val_day3_active")

    X_tr = tr[FEATURES_TEXT]
    y_tr = tr["target"].map(TARGET_MAP).astype("int8")
    X_va_eval = va_eval[FEATURES_TEXT]
    y_va_eval = va_eval["target"].map(TARGET_MAP).astype("int8")

    logger.log(
        f"Fitting LGBMRanker on days 0-2: rows={len(X_tr):,}, groups={len(tr_group):,}; "
        f"val3 active rows={len(X_va_eval):,}, active groups={len(va_eval_group):,}"
    )

    ranker = LGBMRanker(**LGBM_PARAMS)
    ranker.fit(
        X_tr,
        y_tr,
        group=tr_group,
        eval_set=[(X_va_eval, y_va_eval)],
        eval_group=[va_eval_group],
        eval_at=[10],
        categorical_feature=CAT_FEATURES,
        callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(50)],
    )
    best_iter = int(ranker.best_iteration_)
    logger.log(f"Day 3 early stopping finished: best_iteration={best_iter}")

    # Predict on ALL day 3 rows and verify key alignment
    assert va[CANDIDATE_KEY].reset_index(drop=True).equals(va_keys_expected), "Key order mismatch on val3!"
    va["lgbm_score"] = ranker.predict(va[FEATURES_TEXT], num_iteration=best_iter)

    ndcg_all, n_active_all = evaluate_ndcg_at_k(va, "lgbm_score", k=10)
    va_eval["lgbm_score"] = ranker.predict(X_va_eval, num_iteration=best_iter)
    ndcg_pos, n_active_pos = evaluate_ndcg_at_k(va_eval, "lgbm_score", k=10)
    assert n_active_all == n_active_pos and math.isclose(ndcg_all, ndcg_pos, abs_tol=1e-12)

    pctr_day3, n_pctr = evaluate_ndcg_at_k(va, "pctr", k=10)
    elapsed = time.monotonic() - t0
    logger.log(
        f"Day 3 results ({n_active_all} active groups): "
        f"pCTR={pctr_day3:.6f}, LGBM+text={ndcg_all:.6f} (ref={REF_TEXT_CONTROL_DAY3:.6f}, "
        f"diff_vs_ref={ndcg_all - REF_TEXT_CONTROL_DAY3:+.6f}, gain_vs_pctr={ndcg_all - pctr_day3:+.6f}) in {elapsed:.1f}s"
    )

    model_path = run_dir / "artifacts" / "lgbm_text_day0_2_val3.txt"
    ranker.booster_.save_model(str(model_path))

    preds_path = run_dir / "artifacts" / "val_day3_predictions.csv"
    save_keyed_predictions(va[CANDIDATE_KEY], va["lgbm_score"].to_numpy(), preds_path)

    imp_df = pd.DataFrame({
        "feature": FEATURES_TEXT,
        "gain": ranker.booster_.feature_importance(importance_type="gain"),
        "split": ranker.booster_.feature_importance(importance_type="split"),
    }).sort_values("gain", ascending=False)
    imp_df.to_csv(run_dir / "artifacts" / "feature_importance_day3.csv", index=False)

    append_experiment_row(
        run_dir / "experiments.csv",
        {
            "run_id": run_id,
            "experiment_id": "exp_01_text_control_day3",
            "hypothesis": "Reproduce text LightGBM LambdaRank control (21 features, excl location_id)",
            "model_features": "LGBMRanker 13 num + category + 7 text",
            "settings": f"lr=0.05, leaves=31, min_child=100, sub=0.8, col=0.8, l2=1.0, early_stop=100",
            "seed": RANDOM_STATE,
            "best_iteration": best_iter,
            "day": 3,
            "ndcg10": f"{ndcg_all:.6f}",
            "delta_vs_text_control": f"{ndcg_all - REF_TEXT_CONTROL_DAY3:+.6f}",
            "elapsed_sec": f"{elapsed:.1f}",
            "artifact_path": str(model_path.relative_to(run_dir)),
        },
    )

    del tr, va, va_eval, X_tr, y_tr, X_va_eval, y_va_eval, ranker
    gc.collect()
    return best_iter, ndcg_all, pctr_day3


def confirm_day4(
    train_df: pd.DataFrame,
    fixed_iter: int,
    run_dir: Path,
    run_id: str,
    logger: RunLogger,
) -> tuple[float, float]:
    """Refit on days 0-3 with frozen iteration count and evaluate confirmation split day 4."""
    t0 = time.monotonic()
    logger.log(f"Stage 4: Confirmation split days 0-3 -> day 4 with fixed n_estimators={fixed_iter}...")

    tr = train_df[train_df["day"] < 4].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    va = train_df[train_df["day"] == 4].sort_values("search_id", kind="mergesort").reset_index(drop=True)
    assert_disjoint_searches(tr, va, "day0-3_vs_day4")

    tr_cat, [va_cat], _ = encode_categories(tr["category"], [va["category"]], logger, "day0-3_to_day4")
    tr["category"] = tr_cat
    va["category"] = va_cat

    tr_group = assert_contiguous_groups(tr, "train_day0_3")
    X_tr = tr[FEATURES_TEXT]
    y_tr = tr["target"].map(TARGET_MAP).astype("int8")

    params = dict(LGBM_PARAMS)
    params["n_estimators"] = fixed_iter
    ranker = LGBMRanker(**params)
    ranker.fit(X_tr, y_tr, group=tr_group, categorical_feature=CAT_FEATURES)

    va["lgbm_score"] = ranker.predict(va[FEATURES_TEXT])
    ndcg_day4, n_active_4 = evaluate_ndcg_at_k(va, "lgbm_score", k=10)
    pctr_day4, _ = evaluate_ndcg_at_k(va, "pctr", k=10)
    elapsed = time.monotonic() - t0
    logger.log(
        f"Day 4 confirmation ({n_active_4} active groups): "
        f"pCTR={pctr_day4:.6f}, LGBM+text={ndcg_day4:.6f} (gain_vs_pctr={ndcg_day4 - pctr_day4:+.6f}) in {elapsed:.1f}s"
    )

    model_path = run_dir / "artifacts" / "lgbm_text_day0_3_val4.txt"
    ranker.booster_.save_model(str(model_path))
    save_keyed_predictions(va[CANDIDATE_KEY], va["lgbm_score"].to_numpy(), run_dir / "artifacts" / "val_day4_predictions.csv")

    append_experiment_row(
        run_dir / "experiments.csv",
        {
            "run_id": run_id,
            "experiment_id": "exp_02_text_control_day4_confirm",
            "hypothesis": "Confirmation split days 0-3 -> day 4 with frozen iteration count from day 3",
            "model_features": "LGBMRanker 13 num + category + 7 text",
            "settings": f"fixed n_estimators={fixed_iter}, lr=0.05, leaves=31",
            "seed": RANDOM_STATE,
            "best_iteration": fixed_iter,
            "day": 4,
            "ndcg10": f"{ndcg_day4:.6f}",
            "delta_vs_text_control": "0.000000",
            "elapsed_sec": f"{elapsed:.1f}",
            "artifact_path": str(model_path.relative_to(run_dir)),
        },
    )

    del tr, va, X_tr, y_tr, ranker
    gc.collect()
    return ndcg_day4, pctr_day4


def refit_0_4_and_predict_test(
    train_parquet: Path,
    fixed_iter: int,
    run_dir: Path,
    run_id: str,
    logger: RunLogger,
) -> Path:
    """Train final model on all labeled days 0-4, free training data, then predict test in chunks."""
    t0 = time.monotonic()
    logger.log(f"Stage 5: Refitting final model on days 0-4 with fixed n_estimators={fixed_iter}...")

    train_full = pd.read_parquet(train_parquet)
    days_present = sorted(train_full["day"].unique().tolist())
    assert days_present == [0, 1, 2, 3, 4], f"Unexpected days in train: {days_present}"

    train_full = train_full.sort_values("search_id", kind="mergesort").reset_index(drop=True)
    tr_group = assert_contiguous_groups(train_full, "train_day0_4")

    tr_cat, _, categories = encode_categories(train_full["category"], [], logger, "day0-4_final")
    train_full["category"] = tr_cat

    X_full = train_full[FEATURES_TEXT]
    y_full = train_full["target"].map(TARGET_MAP).astype("int8")
    n_train_rows = len(X_full)
    n_train_groups = len(tr_group)
    logger.log(f"Training final model on days 0-4: rows={n_train_rows:,}, groups={n_train_groups:,}...")

    params = dict(LGBM_PARAMS)
    params["n_estimators"] = fixed_iter
    final_ranker = LGBMRanker(**params)
    final_ranker.fit(X_full, y_full, group=tr_group, categorical_feature=CAT_FEATURES)

    model_path = run_dir / "artifacts" / "lgbm_text_day0_4_final.txt"
    final_ranker.booster_.save_model(str(model_path))

    config = {
        "run_id": run_id,
        "days_trained": days_present,
        "fixed_n_estimators": fixed_iter,
        "features": FEATURES_TEXT,
        "categorical_features": CAT_FEATURES,
        "categories": categories,
        "lgbm_params": params,
        "train_rows": n_train_rows,
        "train_groups": n_train_groups,
    }
    config_path = run_dir / "artifacts" / "model_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Free all training memory before reading and scoring test.csv.gz
    del train_full, X_full, y_full, tr_group, tr_cat
    gc.collect()
    logger.log(f"Final model saved ({model_path.name}); freed training tables. Scoring test.csv.gz in chunks...")

    cat_index = pd.Index(categories)
    usecols_test = CANDIDATE_KEY + ["day", "query", "title"] + NUM_FEATURES + CAT_FEATURES
    pred_chunks: list[pd.DataFrame] = []
    n_test_rows = 0

    for idx, chunk in enumerate(
        pd.read_csv(
            DATA_DIR / "test.csv.gz",
            usecols=usecols_test,
            dtype={"search_id": "string", "item_id": "string", "day": "int8"},
            chunksize=250_000,
        ),
        start=1,
    ):
        text_vals = compute_text_features_chunk(chunk["query"], chunk["title"])
        chunk = chunk.drop(columns=["query", "title"])
        for col_i, col_name in enumerate(TEXT_FEATURES):
            chunk[col_name] = text_vals[:, col_i]
        del text_vals

        cat_obj = chunk["category"].astype("Int32").astype("object")
        unseen = cat_obj.notna() & ~cat_obj.isin(cat_index)
        if unseen.any():
            logger.log(f"  Test chunk {idx}: unseen categories={int(unseen.sum())} -> NaN")
            cat_obj = cat_obj.mask(unseen)
        chunk["category"] = pd.Categorical(cat_obj, categories=cat_index)

        for col in NUM_FEATURES:
            if col not in ("pctr", "price"):
                chunk[col] = chunk[col].astype("float32")

        scores = final_ranker.predict(chunk[FEATURES_TEXT])
        if not np.isfinite(scores).all():
            raise ValueError(f"Non-finite test predictions in chunk {idx}")

        pred_chunks.append(pd.DataFrame({
            "search_id": chunk["search_id"],
            "item_id": chunk["item_id"],
            "score": np.asarray(scores, dtype=np.float64),
        }))
        n_test_rows += len(chunk)
        logger.log(f"  Scored test chunk {idx}: {n_test_rows:,} rows")
        del chunk, scores
        gc.collect()

    del final_ranker
    gc.collect()

    preds_df = pd.concat(pred_chunks, ignore_index=True)
    del pred_chunks
    gc.collect()

    # Verify exact keys against BOTH sample_submission.csv and test.csv.gz
    logger.log("Verifying submission keys against sample_submission.csv and test.csv.gz...")
    sample_keys = pd.read_csv(
        DATA_DIR / "sample_submission.csv",
        usecols=CANDIDATE_KEY,
        dtype="string",
        keep_default_na=False,
    )
    test_keys = pd.read_csv(
        DATA_DIR / "test.csv.gz",
        usecols=CANDIDATE_KEY,
        dtype="string",
        keep_default_na=False,
    )

    assert len(sample_keys) == 979_632, f"Expected 979,632 sample rows, got {len(sample_keys)}"
    assert sample_keys.equals(test_keys), "sample_submission.csv keys differ from test.csv.gz!"
    assert len(preds_df) == len(sample_keys), f"Prediction row count mismatch: {len(preds_df)} != {len(sample_keys)}"
    assert not preds_df.duplicated(CANDIDATE_KEY).any(), "Duplicate (search_id, item_id) in predictions!"
    assert np.isfinite(preds_df["score"].to_numpy()).all(), "Non-finite scores in predictions!"

    # Align to sample_submission.csv key order explicitly
    aligned = sample_keys.merge(
        preds_df,
        on=CANDIDATE_KEY,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    assert aligned["score"].notna().all() and np.isfinite(aligned["score"].to_numpy()).all(), "Unmatched or NaN scores!"
    assert list(aligned.columns) == ["search_id", "item_id", "score"]

    sub_path = run_dir / "submission.csv"
    aligned.to_csv(sub_path, index=False)
    elapsed = time.monotonic() - t0
    logger.log(
        f"Submission verified & written to {sub_path} ({len(aligned):,} rows, "
        f"{sub_path.stat().st_size / 1e6:.2f} MB, score min={aligned['score'].min():.4f}, "
        f"max={aligned['score'].max():.4f}) in {elapsed:.1f}s"
    )

    del sample_keys, test_keys, preds_df, aligned
    gc.collect()
    return sub_path


def pack_and_verify_submission(run_dir: Path, logger: RunLogger) -> Path:
    """Run unmodified organizer pack_submission.py from run_dir and verify packed output."""
    out_name = "submission-top10.txt"
    out_path = run_dir / out_name
    if out_path.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_name = f"submission-top10-{stamp}.txt"
        out_path = run_dir / out_name

    cmd = [
        sys.executable,
        "../../data/pack_submission.py",
        "submission.csv",
        "--candidates",
        "../../data/test.csv.gz",
        "--output",
        out_name,
    ]
    logger.log(f"Running organizer packer from {run_dir}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True, check=False)
    if proc.stdout:
        logger.log(f"Packer stdout: {proc.stdout.strip()}")
    if proc.stderr:
        logger.log(f"Packer stderr: {proc.stderr.strip()}")
    if proc.returncode != 0:
        raise RuntimeError(f"pack_submission.py failed with exit code {proc.returncode}")

    lines = out_path.read_text(encoding="ascii").splitlines()
    assert len(lines) == 3, f"Expected 3 lines in packed output, got {len(lines)}"
    assert lines[0] == "BOOTCAMP-TOP10-1", f"Unexpected header: {lines[0]}"

    sample_packed_lines = (DATA_DIR / "packed_sample_submission.csv").read_text(encoding="ascii").splitlines()
    assert lines[1] == sample_packed_lines[1], (
        f"Test fingerprint mismatch! got {lines[1]} vs sample {sample_packed_lines[1]}"
    )

    raw_bytes = zlib.decompress(base64.b64decode(lines[2]))
    assert len(raw_bytes) > 0, "Empty decompressed payload in packed submission!"
    logger.log(
        f"Packed submission verified: {out_path.name} ({out_path.stat().st_size:,} B, "
        f"fingerprint={lines[1][:16]}..., payload={len(raw_bytes):,} raw bytes)"
    )
    return out_path


def write_readme(
    run_dir: Path,
    run_id: str,
    fixed_iter: int,
    day3_score: float,
    day3_pctr: float,
    day4_score: float | None,
    day4_pctr: float,
    packed_name: str,
) -> None:
    """Write concise reproducible README.md for the run."""
    day4_line = f"{day4_score:.6f}" if day4_score is not None else "skipped (time budget)"
    content = f"""# Run `{run_id}` — Avito Search Ranking (LightGBM + Text)

## Summary
- **Model:** CPU `LGBMRanker` (`objective="lambdarank"`, `label_gain=[0, 1, 3]`, `lambdarank_truncation_level=10`, `learning_rate=0.05`, `num_leaves=31`, `min_child_samples=100`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0`, `seed=42`)
- **Features (21):** 13 numeric features (excluding `day`, `target`, `location_id`) + categorical `category` + 7 lexical features (`text_overlap`, `text_query_coverage`, `text_title_coverage`, `text_jaccard`, `text_query_tokens`, `text_title_tokens`, `text_phrase_match`)
- **Selected boosting iterations (from Day 3 early stopping):** `{fixed_iter}`
- **Delivered final model training days:** Days `0-4` (`artifacts/lgbm_text_day0_4_final.txt`)

## Validation Results (External Official NDCG@10)
| Split | Active Searches | pCTR Baseline | LGBM + Text |
|---|---:|---:|---:|
| Day 3 (train 0-2, early stop) | 5,938 | {day3_pctr:.6f} | {day3_score:.6f} |
| Day 4 (train 0-3, frozen {fixed_iter} iters) | 6,397 | {day4_pctr:.6f} | {day4_line} |

## Exact Reproduction & Packaging Commands
```bash
cd /content/ranking_agent
python3 -u /content/ranking_agent/run_ranking.py --run-id {run_id}

# Repack submission independently from the run directory:
cd /content/ranking_agent/runs/{run_id}
python3 ../../data/pack_submission.py submission.csv --candidates ../../data/test.csv.gz --output {packed_name}
```
"""
    (run_dir / "README.md").write_text(content, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    args = parser.parse_args()

    run_id = args.run_id
    run_dir = WORK_ROOT / "runs" / run_id
    drive_dir = DRIVE_RUNS_ROOT / run_id
    for sub in ("src", "artifacts", "logs", "cache"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    logger = RunLogger(run_dir / "logs" / "run_ranking.log", t_start)
    logger.log(f"Starting run_id={run_id} | Python {sys.version.split()[0]} | LightGBM {lgb.__version__}")

    completed_stages: list[str] = []
    metrics_summary: dict[str, Any] = {"run_id": run_id}

    # ------------------------------------------------------------------
    # Stage 1: Metric Unit Tests & Dependency Versions
    # ------------------------------------------------------------------
    run_metric_unit_tests(logger)
    versions_txt = (
        f"python={sys.version.split()[0]}\n"
        f"numpy={np.__version__}\n"
        f"pandas={pd.__version__}\n"
        f"lightgbm={lgb.__version__}\n"
        f"psutil={psutil.__version__}\n"
    )
    (run_dir / "versions.txt").write_text(versions_txt, encoding="utf-8")
    completed_stages.append("stage1_metric_tests_and_versions")
    sync_checkpoint_to_drive(
        run_dir, drive_dir, run_id, completed_stages, metrics_summary,
        f"python3 -u /content/ranking_agent/run_ranking.py --run-id {run_id}",
        logger,
    )

    # ------------------------------------------------------------------
    # Stage 2: Chunked Feature Prep (Train 0-4) + pCTR Baselines + Smoke Test
    # ------------------------------------------------------------------
    train_parquet = run_dir / "cache" / "train_features.parquet"
    if train_parquet.exists():
        logger.log(f"Using existing local cache {train_parquet}")
    else:
        prepare_chunked_parquet(DATA_DIR / "train.csv.gz", train_parquet, is_train=True, logger=logger)

    train_df = pd.read_parquet(train_parquet)
    logger.log(f"Loaded train_features.parquet: shape={train_df.shape}")

    val3_raw = train_df[train_df["day"] == 3]
    val4_raw = train_df[train_df["day"] == 4]
    pctr_d3, n_d3 = evaluate_ndcg_at_k(val3_raw, "pctr", k=10)
    pctr_d4, n_d4 = evaluate_ndcg_at_k(val4_raw, "pctr", k=10)
    logger.log(
        f"Verified pCTR baselines: Day 3 = {pctr_d3:.6f} ({n_d3} active, ref {REF_PCTR_DAY3:.6f}/{REF_PCTR_DAY3_GROUPS}); "
        f"Day 4 = {pctr_d4:.6f} ({n_d4} active, ref {REF_PCTR_DAY4:.6f}/{REF_PCTR_DAY4_GROUPS})"
    )
    assert n_d3 == REF_PCTR_DAY3_GROUPS and abs(pctr_d3 - REF_PCTR_DAY3) < 1e-5, f"Day 3 pCTR mismatch: {pctr_d3}"
    assert n_d4 == REF_PCTR_DAY4_GROUPS and abs(pctr_d4 - REF_PCTR_DAY4) < 1e-5, f"Day 4 pCTR mismatch: {pctr_d4}"

    metrics_summary["pctr_day3"] = round(pctr_d3, 6)
    metrics_summary["pctr_day3_active_groups"] = n_d3
    metrics_summary["pctr_day4"] = round(pctr_d4, 6)
    metrics_summary["pctr_day4_active_groups"] = n_d4

    run_smoke_test(train_df, logger)
    completed_stages.append("stage2_features_pctr_and_smoke")
    sync_checkpoint_to_drive(
        run_dir, drive_dir, run_id, completed_stages, metrics_summary,
        f"python3 -u /content/ranking_agent/run_ranking.py --run-id {run_id}",
        logger,
    )

    # ------------------------------------------------------------------
    # Stage 3: Train on Days 0-2, Early Stop & Validate on Day 3
    # ------------------------------------------------------------------
    best_iter, ndcg_d3, _ = train_val_day3(train_df, run_dir, run_id, logger)
    metrics_summary["lgbm_text_day3"] = round(ndcg_d3, 6)
    metrics_summary["best_iteration_day3"] = best_iter
    completed_stages.append("stage3_train_0_2_val_day3")
    sync_checkpoint_to_drive(
        run_dir, drive_dir, run_id, completed_stages, metrics_summary,
        f"python3 -u /content/ranking_agent/run_ranking.py --run-id {run_id}",
        logger,
    )

    # ------------------------------------------------------------------
    # Stage 4: Confirmation Split Days 0-3 -> Day 4 (if time reserve allows)
    # ------------------------------------------------------------------
    remaining_sec = TIME_BUDGET_SEC - (time.monotonic() - t_start)
    ndcg_d4: float | None = None
    if remaining_sec > RESERVE_FOR_FINAL_SEC + 10 * 60:
        ndcg_d4, _ = confirm_day4(train_df, best_iter, run_dir, run_id, logger)
        metrics_summary["lgbm_text_day4_confirm"] = round(ndcg_d4, 6)
        completed_stages.append("stage4_confirm_day4")
        sync_checkpoint_to_drive(
            run_dir, drive_dir, run_id, completed_stages, metrics_summary,
            f"python3 -u /content/ranking_agent/run_ranking.py --run-id {run_id}",
            logger,
        )
    else:
        logger.log(f"Skipping Stage 4 confirmation split to preserve final training/packaging reserve ({remaining_sec:.0f}s left).")

    # Free train_df from Stage 2-4 before loading fresh for Stage 5
    del train_df, val3_raw, val4_raw
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 5: Refit on Days 0-4, Predict Test, Verify Keys
    # ------------------------------------------------------------------
    refit_0_4_and_predict_test(train_parquet, best_iter, run_dir, run_id, logger)
    metrics_summary["final_model_days"] = "0-4"
    metrics_summary["submission_rows"] = 979632
    completed_stages.append("stage5_refit_0_4_and_predict_test")
    sync_checkpoint_to_drive(
        run_dir, drive_dir, run_id, completed_stages, metrics_summary,
        f"cd {run_dir} && python3 ../../data/pack_submission.py submission.csv --candidates ../../data/test.csv.gz --output submission-top10.txt",
        logger,
    )

    # ------------------------------------------------------------------
    # Stage 6: Pack Submission & Final Sync
    # ------------------------------------------------------------------
    packed_path = pack_and_verify_submission(run_dir, logger)
    metrics_summary["packed_submission"] = packed_path.name
    metrics_summary["packed_bytes"] = packed_path.stat().st_size
    metrics_summary["total_elapsed_sec"] = round(time.monotonic() - t_start, 1)

    write_readme(run_dir, run_id, best_iter, ndcg_d3, pctr_d3, ndcg_d4, pctr_d4, packed_path.name)
    completed_stages.append("stage6_pack_and_finalize")
    sync_checkpoint_to_drive(
        run_dir, drive_dir, run_id, completed_stages, metrics_summary,
        "DONE (ready for user Stepik submission)",
        logger,
    )

    logger.log("PIPELINE COMPLETED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
