#!/usr/bin/env python3
"""Pilot & full trainer for Listwise EmbeddingBag (word + char 3-gram matched/unmatched) + v2 ranker."""

from __future__ import annotations

import os

import gc
import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
sys.path.insert(0, str(WORK_ROOT))
import run_ranking as baseline
import run_ranking_v2 as v2

WORD_BUCKETS = 16384
CHAR_BUCKETS = 16384
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def hash_str(s: str, buckets: int) -> int:
    # Fast deterministic 32-bit FNV-1a / zlib.crc32
    import zlib
    return zlib.crc32(s.encode("utf-8")) % buckets


def tokenize_norm(text: str) -> tuple[set[int], set[int]]:
    words = TOKEN_RE.findall(text.lower().replace("ё", "е"))
    w_ids = {hash_str(w, WORD_BUCKETS) for w in words}
    norm = " ".join(words)
    if norm:
        padded = f" {norm} "
        c_ids = {hash_str(padded[i:i + 3], CHAR_BUCKETS) for i in range(len(padded) - 2)}
    else:
        c_ids = set()
    return w_ids, c_ids


def build_split_tokens(queries: pd.Series, titles: pd.Series):
    """Build compact flat int32 arrays + offsets for (w_match, w_qmiss, w_textra, c_match, c_qmiss, c_textra)."""
    n = len(queries)
    # Cache unique queries and titles!
    q_arr = queries.fillna("").astype(str).to_numpy()
    t_arr = titles.fillna("").astype(str).to_numpy()

    q_cache: dict[str, tuple[set[int], set[int]]] = {}
    t_cache: dict[str, tuple[set[int], set[int]]] = {}

    wm_list, wqm_list, wte_list = [], [], []
    cm_list, cqm_list, cte_list = [], [], []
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
            qv = tokenize_norm(qs)
            q_cache[qs] = qv
        ts = t_arr[i]
        tv = t_cache.get(ts)
        if tv is None:
            tv = tokenize_norm(ts)
            if len(t_cache) < 500_000:
                t_cache[ts] = tv

        qw, qc = qv
        tw, tc = tv
        wm = qw & tw
        wqm = qw - tw
        wte = tw - qw
        cm = qc & tc
        cqm = qc - tc
        cte = tc - qc

        wm_list.extend(wm); wqm_list.extend(wqm); wte_list.extend(wte)
        cm_list.extend(cm); cqm_list.extend(cqm); cte_list.extend(cte)

        wm_off[i + 1] = len(wm_list)
        wqm_off[i + 1] = len(wqm_list)
        wte_off[i + 1] = len(wte_list)
        cm_off[i + 1] = len(cm_list)
        cqm_off[i + 1] = len(cqm_list)
        cte_off[i + 1] = len(cte_list)

    return {
        "wm": (np.asarray(wm_list, dtype=np.int32), wm_off),
        "wqm": (np.asarray(wqm_list, dtype=np.int32), wqm_off),
        "wte": (np.asarray(wte_list, dtype=np.int32), wte_off),
        "cm": (np.asarray(cm_list, dtype=np.int32), cm_off),
        "cqm": (np.asarray(cqm_list, dtype=np.int32), cqm_off),
        "cte": (np.asarray(cte_list, dtype=np.int32), cte_off),
    }


class EmbListwiseRanker(nn.Module):
    def __init__(self, tab_dim: int, w_dim: int = 16, c_dim: int = 16, hid: int = 48):
        super().__init__()
        self.w_emb = nn.EmbeddingBag(WORD_BUCKETS, w_dim, mode="sum", sparse=False)
        self.c_emb = nn.EmbeddingBag(CHAR_BUCKETS, c_dim, mode="sum", sparse=False)
        nn.init.normal_(self.w_emb.weight, std=0.01)
        nn.init.normal_(self.c_emb.weight, std=0.01)

        d = w_dim + c_dim
        txt_in = 5 * d + 2
        self.txt_proj = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(txt_in, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Dropout(0.30),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.item_enc = nn.Sequential(
            nn.Linear(64 + 24, hid),
            nn.SiLU(),
        )
        self.mix = nn.Sequential(
            nn.Linear(hid * 3, hid),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hid, 1),
        )
        self.base = nn.Linear(hid, 1)

    def _mean_from_sum(self, emb: nn.EmbeddingBag, idx_a, off_a, idx_b, off_b, idx_c, off_c):
        # off_* have length B + 1; EmbeddingBag takes off[:-1] of length B
        va = emb(idx_a, off_a[:-1])
        vb = emb(idx_b, off_b[:-1])
        vc = emb(idx_c, off_c[:-1])
        ca = (off_a[1:] - off_a[:-1]).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        cb = (off_b[1:] - off_b[:-1]).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        cc = (off_c[1:] - off_c[:-1]).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        cq = ((off_a[1:] - off_a[:-1]) + (off_b[1:] - off_b[:-1])).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        ct = ((off_a[1:] - off_a[:-1]) + (off_c[1:] - off_c[:-1])).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        vq = (va + vb) / cq
        vt = (va + vc) / ct
        return vq, vt, va / ca, vb / cb, vc / cc

    def forward(self, tab_x, tok_batch, ix, length):
        wq, wt, wm, wqm, wte = self._mean_from_sum(
            self.w_emb, *tok_batch["wm"], *tok_batch["wqm"], *tok_batch["wte"]
        )
        cq, ct, cm, cqm, cte = self._mean_from_sum(
            self.c_emb, *tok_batch["cm"], *tok_batch["cqm"], *tok_batch["cte"]
        )
        q = torch.cat([wq, cq], dim=1)
        t = torch.cat([wt, ct], dim=1)
        m = torch.cat([wm, cm], dim=1)
        qm = torch.cat([wqm, cqm], dim=1)
        te = torch.cat([wte, cte], dim=1)

        cos_w = torch.nn.functional.cosine_similarity(wq, wt, dim=1, eps=1e-6).unsqueeze(1)
        cos_c = torch.nn.functional.cosine_similarity(cq, ct, dim=1, eps=1e-6).unsqueeze(1)

        txt_feat = torch.cat([m, qm, te, q * t, torch.abs(q - t), cos_w, cos_c], dim=1)
        ht = self.txt_proj(txt_feat)
        hx = self.tab_proj(tab_x)
        h = self.item_enc(torch.cat([ht, hx], dim=1))

        ctx = h.new_zeros((len(length), h.shape[1])).index_add_(0, ix, h) / length[:, None]
        ctx = ctx[ix]
        return (self.mix(torch.cat([h, h - ctx, h * ctx], dim=1)) + self.base(h)).view(-1)


def slice_tok(toks, s: int, e: int):
    batch = {}
    for k, (arr, off) in toks.items():
        o_slice = off[s:e + 1]
        base = int(o_slice[0])
        end = int(o_slice[-1])
        idx_t = torch.from_numpy(arr[base:end].astype(np.int64, copy=False))
        # Relative offsets of length (e - s + 1) -> drop final offset for EmbeddingBag, wait!
        # In EmbeddingBag, offsets has length N (start offsets) when end is len(input)!
        # WAIT: we need len_offsets == N+1? In PyTorch EmbeddingBag, offsets MUST have length N (batch size)!
        # So we compute counts from o_slice (length N+1), and pass o_slice[:-1] - base to EmbeddingBag!
        rel_off = torch.from_numpy((o_slice - base).astype(np.int64))
        batch[k] = (idx_t, rel_off)
    return batch


def main():
    torch.set_num_threads(2)
    t0 = time.monotonic()

    # Load active searches from days 0-2 and day 3 for fast pilot
    cols = baseline.CANDIDATE_KEY + ["day", "query", "title", "target"] + baseline.NUM_FEATURES + baseline.CAT_FEATURES
    parts = []
    for chunk in pd.read_csv(WORK_ROOT / "data" / "train.csv.gz", usecols=cols,
                             dtype={"search_id": "string", "item_id": "string", "day": "int8", "target": "int8"},
                             chunksize=250_000):
        chunk = chunk[chunk["day"] <= 3].copy()
        if len(chunk) > 0:
            parts.append(chunk)
    df = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    df.sort_values("search_id", kind="stable", ignore_index=True, inplace=True)
    # Keep active searches only
    act = v2.active_searches(df)
    df = df.loc[act].reset_index(drop=True)

    # Pilot subset: 4000 active searches from days 0-2, 1000 active searches from day 3
    tr_all = df[df["day"] <= 2]
    va_all = df[df["day"] == 3]
    tr_sids = tr_all["search_id"].unique()[:4000]
    va_sids = va_all["search_id"].unique()[:1000]
    tr = tr_all[tr_all["search_id"].isin(tr_sids)].reset_index(drop=True)
    va = va_all[va_all["search_id"].isin(va_sids)].reset_index(drop=True)
    del df, tr_all, va_all
    gc.collect()

    # Compute text + v2 features
    for part in (tr, va):
        vals = baseline.compute_text_features_chunk(part["query"], part["title"])
        for i, cname in enumerate(baseline.TEXT_FEATURES):
            part[cname] = vals[:, i]
        v2.add_relative_features(part)
        part["seen_7d"] = (part["user_item_views_7d"] > 0).astype(np.float32)
        part["abs_pref"] = part["price_vs_user_logcat_median_7d"].abs().astype(np.float32)
        part["pref_avail"] = part["price_vs_user_logcat_median_7d"].notna().astype(np.float32)

    tab_cols = [c for c in baseline.FEATURES_TEXT if c != "category"] + [
        "search_size", "pctr_rank", "pctr_vs_median", "pctr_vs_max",
        "price_rank", "price_vs_median", "item_age_days_rank", "item_age_days_vs_median",
        "text_query_coverage_rank", "text_query_coverage_vs_median", "text_query_coverage_vs_max",
        "text_jaccard_rank", "text_jaccard_vs_median", "pctr_group_median", "exact_match_share",
        "seen_7d", "abs_pref", "pref_avail",
    ]
    cats = np.unique(tr["category"].to_numpy())
    a = tr[tab_cols].to_numpy(dtype=np.float32, copy=True)
    b = va[tab_cols].to_numpy(dtype=np.float32, copy=True)
    for j, cname in enumerate(tab_cols):
        if cname in ("price", "item_age_days", "user_views_7d", "user_item_views_7d", "user_logcat_views_7d"):
            a[:, j] = np.log1p(np.maximum(a[:, j], 0.0))
            b[:, j] = np.log1p(np.maximum(b[:, j], 0.0))
    mean = np.nanmean(a, axis=0)
    std = np.clip(np.nanstd(a, axis=0), 0.04, None)
    def prep_x(mat, cat_arr):
        m = (mat - mean) / std
        np.nan_to_num(m, copy=False)
        np.clip(m, -4.0, 4.0, out=m)
        cat_oh = (cat_arr[:, None] == cats[None, :]).astype(np.float32) * 2.0
        return torch.from_numpy(np.ascontiguousarray(np.column_stack([m, cat_oh])))

    X_tr = prep_x(a, tr["category"].to_numpy())
    X_va = prep_x(b, va["category"].to_numpy())
    g_tr = torch.from_numpy(v2.normalized_gain(tr).astype(np.float32))

    t1 = time.monotonic()
    tok_tr = build_split_tokens(tr["query"], tr["title"])
    tok_va = build_split_tokens(va["query"], va["title"])
    print(f"Tokenized tr={len(tr):,}, va={len(va):,} in {time.monotonic()-t1:.1f}s | X_tr={X_tr.shape}", flush=True)

    def make_batches(frame, toks, batch_groups=128):
        g = frame["search_id"].to_numpy()
        st = np.r_[0, np.flatnonzero(g[:-1] != g[1:]) + 1]
        sz = np.diff(np.r_[st, len(g)])
        grp_id = np.repeat(np.arange(len(st)), sz)
        out = []
        for b in range(0, len(st), batch_groups):
            s_row = int(st[b])
            e_row = int(st[b + batch_groups]) if (b + batch_groups) < len(st) else len(g)
            ix = torch.from_numpy(grp_id[s_row:e_row] - b)
            ln = torch.from_numpy(sz[b:b + batch_groups].astype(np.float32))
            tb = slice_tok(toks, s_row, e_row)
            out.append((slice(s_row, e_row), tb, ix, ln))
        return out

    tr_batches = make_batches(tr, tok_tr, 128)
    va_batches = make_batches(va, tok_va, 128)

    # Load val3_ensemble for pilot comparison
    ens3 = pd.read_csv(WORK_ROOT / "neural_ensemble" / "predictions" / "val3_ensemble.csv",
                       dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False)
    va_merged = va[["search_id", "item_id", "target"]].merge(ens3[["search_id", "item_id", "score"]],
                                                            on=["search_id", "item_id"], how="left", sort=False)
    base_ndcg, _ = baseline.evaluate_ndcg_at_k(va_merged, "score")
    print(f"Pilot baseline val3_ensemble NDCG@10 (1000 searches): {base_ndcg:.6f}", flush=True)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = EmbListwiseRanker(X_tr.shape[1])
    emb_params = list(model.w_emb.parameters()) + list(model.c_emb.parameters())
    other_params = [p for n, p in model.named_parameters() if not (n.startswith("w_emb.") or n.startswith("c_emb."))]
    opt = torch.optim.AdamW([
        {"params": emb_params, "lr": 0.001, "weight_decay": 0.10},
        {"params": other_params, "lr": 0.003, "weight_decay": 0.03},
    ])

    def z_grp(s, g):
        ser = pd.Series(s, index=g.index)
        mu = ser.groupby(g, sort=False).transform("mean").to_numpy()
        sd = ser.groupby(g, sort=False).transform("std").fillna(0.0).to_numpy()
        sd_safe = np.where(sd > 1e-8, sd, 1.0)
        return np.where(sd > 1e-8, (s - mu) / sd_safe, 0.0)

    z_base = z_grp(va_merged["score"].to_numpy(float), va_merged["search_id"])

    for ep in range(1, 9):
        t_ep = time.monotonic()
        model.train()
        if ep in (5, 7):
            opt.param_groups[0]["lr"] *= 0.5
        tot_loss = 0.0
        for b in rng.permutation(len(tr_batches)):
            sl, tb, ix, ln = tr_batches[b]
            z = model(X_tr[sl], tb, ix, ln).clamp(-16.0, 16.0)
            lse = torch.zeros(len(ln)).index_add_(0, ix, z.exp()).log()
            loss = (g_tr[sl] * (lse[ix] - z)).sum() / len(ln)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
        dt_ep = time.monotonic() - t_ep

        if ep in (2, 4, 6, 8):
            model.eval()
            with torch.inference_mode():
                preds = torch.cat([model(X_va[sl], tb, ix, ln) for sl, tb, ix, ln in va_batches]).numpy()
            va_merged["emb"] = preds
            nd_solo, _ = baseline.evaluate_ndcg_at_k(va_merged, "emb")
            z_emb = z_grp(preds.astype(float), va_merged["search_id"])
            best_b, best_w = base_ndcg, 0.0
            for w in (0.05, 0.1, 0.2, 0.3, 0.5):
                va_merged["b"] = (1.0 - w) * z_base + w * z_emb
                bs, _ = baseline.evaluate_ndcg_at_k(va_merged, "b")
                if bs > best_b:
                    best_b, best_w = bs, w
            print(f"Ep {ep} ({dt_ep:.1f}s, loss={tot_loss/len(tr_batches):.4f}): solo={nd_solo:.6f} | "
                  f"blend(w={best_w:.2f})={best_b:.6f} (delta={best_b - base_ndcg:+.6f})", flush=True)
        else:
            print(f"Ep {ep} ({dt_ep:.1f}s, loss={tot_loss/len(tr_batches):.4f})", flush=True)

    print(f"Total pilot elapsed: {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
