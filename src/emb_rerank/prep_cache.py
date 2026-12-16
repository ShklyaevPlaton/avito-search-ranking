#!/usr/bin/env python3
"""Prepare cached base+lexical+token data for active train (days 0-4) and test."""

from __future__ import annotations

import os

import gc
import re
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from snowballstemmer import stemmer

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
RUN_DIR = WORK_ROOT / "runs" / "20261216_1415_emb_rerank"
sys.path.insert(0, str(WORK_ROOT))

import run_ranking as baseline
import run_ranking_v2 as v2

WORD_BUCKETS = 16384
CHAR_BUCKETS = 16384
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d+")
RU_STEM = stemmer("russian")

_stem_cache: dict[str, str] = {}


def stem_word(w: str) -> str:
    res = _stem_cache.get(w)
    if res is None:
        res = RU_STEM.stemWord(w) if any("а" <= c <= "я" for c in w) else w
        if len(_stem_cache) < 200_000:
            _stem_cache[w] = res
    return res


def hash_u16(s: str, buckets: int) -> int:
    return zlib.crc32(s.encode("utf-8")) % buckets


def process_text_and_tokens(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compute baseline 7 text features + 8 lightweight stem/char3/digit features + split token bags."""
    n = len(df)
    q_arr = df["query"].fillna("").astype(str).to_numpy()
    t_arr = df["title"].fillna("").astype(str).to_numpy()

    base_txt = baseline.compute_text_features_chunk(df["query"], df["title"])
    for i, cname in enumerate(baseline.TEXT_FEATURES):
        df[cname] = base_txt[:, i]
    del base_txt

    extra = np.zeros((n, 9), dtype=np.float32)

    q_cache: dict[str, tuple[set[int], set[int], set[str], set[str], str]] = {}
    t_cache: dict[str, tuple[set[int], set[int], set[str], set[str], str]] = {}

    def parse(s: str):
        words = TOKEN_RE.findall(s.lower().replace("ё", "е"))
        w_ids = {hash_u16(w, WORD_BUCKETS) for w in words}
        norm = " ".join(words)
        if norm:
            padded = f" {norm} "
            c_ids = {hash_u16(padded[j:j + 3], CHAR_BUCKETS) for j in range(len(padded) - 2)}
        else:
            c_ids = set()
        stems = {stem_word(w) for w in words}
        nums = set(DIGIT_RE.findall(norm))
        return w_ids, c_ids, stems, nums, norm

    wm_l, wqm_l, wte_l = [], [], []
    cm_l, cqm_l, cte_l = [], [], []
    wm_off = np.empty(n + 1, dtype=np.int32)
    wqm_off = np.empty(n + 1, dtype=np.int32)
    wte_off = np.empty(n + 1, dtype=np.int32)
    cm_off = np.empty(n + 1, dtype=np.int32)
    cqm_off = np.empty(n + 1, dtype=np.int32)
    cte_off = np.empty(n + 1, dtype=np.int32)
    wm_off[0] = wqm_off[0] = wte_off[0] = 0
    cm_off[0] = cqm_off[0] = cte_off[0] = 0

    for i in range(n):
        qs = q_arr[i]
        qv = q_cache.get(qs)
        if qv is None:
            qv = parse(qs)
            q_cache[qs] = qv

        ts = t_arr[i]
        tv = t_cache.get(ts)
        if tv is None:
            tv = parse(ts)
            if len(t_cache) < 400_000:
                t_cache[ts] = tv

        qw, qc, qst, qnum, qnorm = qv
        tw, tc, tst, tnum, tnorm = tv

        wm = qw & tw
        wqm = qw - tw
        wte = tw - qw
        cm = qc & tc
        cqm = qc - tc
        cte = tc - qc

        wm_l.extend(wm); wqm_l.extend(wqm); wte_l.extend(wte)
        cm_l.extend(cm); cqm_l.extend(cqm); cte_l.extend(cte)

        wm_off[i + 1] = len(wm_l)
        wqm_off[i + 1] = len(wqm_l)
        wte_off[i + 1] = len(wte_l)
        cm_off[i + 1] = len(cm_l)
        cqm_off[i + 1] = len(cqm_l)
        cte_off[i + 1] = len(cte_l)

        st_both = len(qst & tst)
        st_union = len(qst | tst)
        c_both = len(cm)
        c_union = len(qc | tc)
        extra[i, 0] = st_both / len(qst) if qst else 0.0
        extra[i, 1] = st_both / len(tst) if tst else 0.0
        extra[i, 2] = st_both / st_union if st_union else 0.0
        extra[i, 3] = c_both / len(qc) if qc else 0.0
        extra[i, 4] = c_both / c_union if c_union else 0.0
        extra[i, 5] = len(qnum & tnum) / len(qnum) if qnum else 0.0
        extra[i, 6] = len(qnum - tnum)
        extra[i, 7] = 1.0 if (qnorm and tnorm.startswith(qnorm)) else 0.0
        extra[i, 8] = 1.0 if "скрыто" in ts.lower() else 0.0

    extra_names = [
        "stem_q_cov", "stem_t_cov", "stem_jaccard",
        "char3_q_cov", "char3_jaccard",
        "num_cov", "num_miss", "is_prefix", "title_has_hidden",
    ]
    for j, cname in enumerate(extra_names):
        df[cname] = extra[:, j]

    # Title copies within search (from prepare.py)
    df["title_copies"] = (df.groupby(["search_id", "title"], sort=False)["price"].transform("size") /
                          df.groupby("search_id", sort=False)["price"].transform("size")).astype(np.float32)

    df.drop(columns=["query", "title"], inplace=True)

    toks = {
        "wm_arr": np.asarray(wm_l, dtype=np.uint16), "wm_off": wm_off,
        "wqm_arr": np.asarray(wqm_l, dtype=np.uint16), "wqm_off": wqm_off,
        "wte_arr": np.asarray(wte_l, dtype=np.uint16), "wte_off": wte_off,
        "cm_arr": np.asarray(cm_l, dtype=np.uint16), "cm_off": cm_off,
        "cqm_arr": np.asarray(cqm_l, dtype=np.uint16), "cqm_off": cqm_off,
        "cte_arr": np.asarray(cte_l, dtype=np.uint16), "cte_off": cte_off,
    }
    return df, toks


def build_split(csv_path: Path, is_train: bool, out_pq: Path, out_npz: Path) -> None:
    t0 = time.monotonic()
    cols = baseline.CANDIDATE_KEY + ["day", "query", "title", "location_id"] + baseline.NUM_FEATURES + baseline.CAT_FEATURES
    if is_train:
        cols.append("target")
    dtypes = {"search_id": "string", "item_id": "string", "day": "int8"}
    if is_train:
        dtypes["target"] = "int8"

    parts = []
    for idx, chunk in enumerate(pd.read_csv(csv_path, usecols=cols, dtype=dtypes, chunksize=250_000), start=1):
        if is_train:
            # Keep active searches only? Wait: we keep active searches for train; for val3/val4 active searches match val3_ensemble!
            # Wait: what if we need full context? Keeping active searches first makes train 1.05M rows instead of 3.24M!
            # Note: a search_id could theoretically span chunks if not contiguous, though CSV is sorted by search_id!
            # Wait: check chunk boundaries! Never filter by active_searches inside a chunk!
            pass
        chunk["category"] = chunk["category"].astype("Int32")
        chunk["location_id"] = chunk["location_id"].astype("Int32")
        for c in baseline.NUM_FEATURES:
            if c not in ("pctr", "price"):
                chunk[c] = chunk[c].astype("float32")
        parts.append(chunk)
        print(f"  read {csv_path.name} chunk {idx} ({time.monotonic()-t0:.1f}s)", flush=True)

    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    df.sort_values("search_id", kind="stable", ignore_index=True, inplace=True)

    if is_train:
        df = df.loc[v2.active_searches(df)].reset_index(drop=True)
        print(f"  filtered train to active searches: {len(df):,} rows ({time.monotonic()-t0:.1f}s)", flush=True)

    df, toks = process_text_and_tokens(df)
    v2.add_relative_features(df)

    # Extra within-search relative features for neural network
    g = df["search_id"]
    for cname in ("stem_q_cov", "char3_jaccard"):
        s = df[cname].astype("float32")
        sg = s.groupby(g, sort=False)
        df[f"{cname}_rank"] = sg.rank(pct=True).astype("float32")
        df[f"{cname}_z"] = ((s - sg.transform("mean")) / np.maximum(sg.transform("std").fillna(0.0), 1e-3)).astype("float32")

    df.to_parquet(out_pq, index=False)
    np.savez(out_npz, **toks)
    print(f"Saved {out_pq.name} ({len(df):,} rows) and {out_npz.name} in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    cache_dir = RUN_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tr_pq, tr_npz = cache_dir / "train_act.parquet", cache_dir / "train_act_toks.npz"
    te_pq, te_npz = cache_dir / "test_all.parquet", cache_dir / "test_all_toks.npz"
    if not tr_pq.exists():
        build_split(WORK_ROOT / "data" / "train.csv.gz", True, tr_pq, tr_npz)
    if not te_pq.exists():
        build_split(WORK_ROOT / "data" / "test.csv.gz", False, te_pq, te_npz)


if __name__ == "__main__":
    main()
