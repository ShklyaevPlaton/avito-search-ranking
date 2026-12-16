#!/usr/bin/env python3
"""Prepare compact aligned tabular+lexical caches for Stage 2 Hybrid Transformer Ranker
and tokenize test.csv.gz with mmarco-mMiniLMv2-L12-H384-v1.
Train active rows are sorted by ["day", "search_id", "item_id"] matching
runs/20261216_1700_gpu_cross_enc/cache/train_act_mmarco_tok.npz.
Test rows are sorted by ["search_id", "item_id"].
"""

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
from transformers import AutoTokenizer

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
DATA_DIR = WORK_ROOT / "data"
S1_CACHE = WORK_ROOT / "runs" / "20261216_1700_gpu_cross_enc" / "cache"
RUN_DIR = WORK_ROOT / "runs" / "20261216_1748_hybrid_trf"
CACHE_DIR = RUN_DIR / "cache"

sys.path.insert(0, str(WORK_ROOT))
import run_ranking as baseline
import run_ranking_v2 as v2

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MAX_LEN = 48
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
DIGIT_RE = re.compile(r"\d+")
RU_STEM = stemmer("russian")
_stem_cache: dict[str, str] = {}


def stem_word(w: str) -> str:
    res = _stem_cache.get(w)
    if res is None:
        res = RU_STEM.stemWord(w) if any("а" <= c <= "я" for c in w) else w
        if len(_stem_cache) < 250_000:
            _stem_cache[w] = res
    return res


def add_lexical_features(df: pd.DataFrame) -> None:
    n = len(df)
    q_arr = df["query"].fillna("").astype(str).to_numpy()
    t_arr = df["title"].fillna("").astype(str).to_numpy()

    base_txt = baseline.compute_text_features_chunk(df["query"], df["title"])
    for i, cname in enumerate(baseline.TEXT_FEATURES):
        df[cname] = base_txt[:, i]
    del base_txt

    extra = np.zeros((n, 11), dtype=np.float32)
    q_cache: dict[str, tuple[set[str], set[str], set[str], str]] = {}
    t_cache: dict[str, tuple[set[str], set[str], set[str], str]] = {}

    def parse(s: str):
        norm = " ".join(TOKEN_RE.findall(s.lower().replace("ё", "е")))
        words = norm.split()
        stems = {stem_word(w) for w in words}
        nums = set(DIGIT_RE.findall(norm))
        padded = f" {norm} " if norm else ""
        c3 = {padded[j : j + 3] for j in range(max(0, len(padded) - 2))}
        return stems, c3, nums, norm

    for i in range(n):
        qs = q_arr[i]
        qv = q_cache.get(qs)
        if qv is None:
            qv = parse(qs)
            if len(q_cache) < 250_000:
                q_cache[qs] = qv
        ts = t_arr[i]
        tv = t_cache.get(ts)
        if tv is None:
            tv = parse(ts)
            if len(t_cache) < 500_000:
                t_cache[ts] = tv

        qst, qc3, qnum, qnorm = qv
        tst, tc3, tnum, tnorm = tv
        st_b = len(qst & tst)
        st_u = len(qst | tst)
        c_b = len(qc3 & tc3)
        c_u = len(qc3 | tc3)

        extra[i, 0] = st_b / len(qst) if qst else 0.0
        extra[i, 1] = st_b / len(tst) if tst else 0.0
        extra[i, 2] = st_b / st_u if st_u else 0.0
        extra[i, 3] = c_b / len(qc3) if qc3 else 0.0
        extra[i, 4] = c_b / c_u if c_u else 0.0
        extra[i, 5] = len(qnum & tnum) / len(qnum) if qnum else 0.0
        extra[i, 6] = len(qnum - tnum)
        extra[i, 7] = len(tnum - qnum)
        extra[i, 8] = 1.0 if (qnorm and tnorm.startswith(qnorm)) else 0.0
        extra[i, 9] = 1.0 if "скрыто" in ts.lower() else 0.0
        extra[i, 10] = float(len(ts))

    names = [
        "stem_q_cov", "stem_t_cov", "stem_jaccard",
        "char3_q_cov", "char3_jaccard",
        "num_cov", "num_miss", "num_extra", "is_prefix", "title_has_hidden", "title_char_len",
    ]
    for j, cname in enumerate(names):
        df[cname] = extra[:, j]

    g_size = df.groupby("search_id", sort=False)["pctr"].transform("size").astype("float32")
    df["title_copies"] = (df.groupby(["search_id", "title"], sort=False)["pctr"].transform("size") / g_size).astype("float32")
    df["same_price_share"] = (df.groupby(["search_id", "price"], sort=False)["pctr"].transform("size") / g_size).astype("float32")


def add_within_search_extras(df: pd.DataFrame) -> None:
    v2.add_relative_features(df)
    g = df["search_id"]

    # Within-search z-scores and group dispersion
    df["log_price"] = np.log1p(np.maximum(df["price"].to_numpy(dtype=np.float64), 0.0)).astype("float32")
    df["log_age"] = np.log1p(np.maximum(df["item_age_days"].to_numpy(dtype=np.float64), 0.0)).astype("float32")
    pctr_c = np.clip(df["pctr"].to_numpy(dtype=np.float32), 1e-4, 1.0 - 1e-4)
    df["pctr_logit"] = np.log(pctr_c / (1.0 - pctr_c)).astype("float32")

    for cname in ("pctr_logit", "log_price", "log_age", "stem_q_cov", "char3_jaccard", "text_jaccard"):
        s = df[cname].astype("float32")
        sg = s.groupby(g, sort=False)
        m = sg.transform("mean")
        sd = sg.transform("std").fillna(0.0)
        df[f"{cname}_z"] = ((s - m) / np.maximum(sd, 1e-3)).astype("float32")
        if cname in ("pctr_logit", "log_price", "log_age"):
            df[f"{cname}_gstd"] = sd.astype("float32")
        if cname in ("stem_q_cov", "char3_jaccard"):
            df[f"{cname}_rank"] = sg.rank(pct=True).astype("float32")


def tokenize_pairs(df: pd.DataFrame, tokenizer, out_path: Path, t0: float) -> None:
    if out_path.is_file():
        print(f"Token cache already exists: {out_path}", flush=True)
        return
    qs = df["query"].fillna("").astype(str).tolist()
    ts = df["title"].fillna("").astype(str).tolist()
    n = len(qs)
    all_ids = []
    for i in range(0, n, 50000):
        enc = tokenizer(qs[i : i + 50000], ts[i : i + 50000], truncation=True, max_length=MAX_LEN, padding=False)
        all_ids.extend(enc["input_ids"])
    lens = np.array([len(x) for x in all_ids], dtype=np.int32)
    off = np.empty(n + 1, dtype=np.int32)
    off[0] = 0
    np.cumsum(lens, out=off[1:])
    flat = np.empty(int(off[-1]), dtype=np.int32)
    pos = 0
    for seq in all_ids:
        L = len(seq)
        flat[pos : pos + L] = seq
        pos += L
    np.savez(out_path, ids=flat, off=off)
    print(f"Saved {out_path.name} ({n:,} rows, {flat.nbytes/1e6:.1f} MB) in {time.monotonic()-t0:.1f}s", flush=True)


def process_split(csv_path: Path, is_train: bool, tokenizer, out_pq: Path, out_tok: Path | None) -> None:
    t0 = time.monotonic()
    cols = baseline.CANDIDATE_KEY + ["day", "query", "title", "location_id"] + baseline.NUM_FEATURES + baseline.CAT_FEATURES
    if is_train:
        cols.append("target")
    dtypes = {"search_id": "string", "item_id": "string", "day": "int8"}
    if is_train:
        dtypes["target"] = "int8"

    parts = []
    for chunk in pd.read_csv(csv_path, usecols=cols, dtype=dtypes, chunksize=250_000):
        chunk["category"] = chunk["category"].astype("Int32")
        chunk["location_id"] = chunk["location_id"].astype("Int32")
        for c in baseline.NUM_FEATURES:
            if c not in ("pctr", "price"):
                chunk[c] = chunk[c].astype("float32")
        parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    if is_train:
        df = df.loc[v2.active_searches(df)].sort_values(["day", "search_id", "item_id"], kind="stable").reset_index(drop=True)
    else:
        df = df.sort_values(["search_id", "item_id"], kind="stable").reset_index(drop=True)
    print(f"{csv_path.name}: {len(df):,} rows loaded & sorted in {time.monotonic()-t0:.1f}s", flush=True)

    if out_tok is not None:
        tokenize_pairs(df, tokenizer, out_tok, t0)

    add_lexical_features(df)
    df.drop(columns=["query", "title"], inplace=True)
    gc.collect()
    add_within_search_extras(df)
    df.to_parquet(out_pq, index=False)
    print(f"Saved {out_pq.name} shape={df.shape} in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    S1_CACHE.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    tr_pq = CACHE_DIR / "train_act_tab.parquet"
    tr_tok = S1_CACHE / "train_act_mmarco_tok.npz"
    if not tr_pq.is_file():
        process_split(DATA_DIR / "train.csv.gz", True, tok, tr_pq, tr_tok if not tr_tok.is_file() else None)

    te_pq = CACHE_DIR / "test_all_tab.parquet"
    te_tok = CACHE_DIR / "test_mmarco_tok.npz"
    if not te_pq.is_file() or not te_tok.is_file():
        process_split(DATA_DIR / "test.csv.gz", False, tok, te_pq, te_tok)


if __name__ == "__main__":
    main()
