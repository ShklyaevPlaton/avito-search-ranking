#!/usr/bin/env python3
"""Train Listwise EmbeddingBag (word + char 3-gram matched/unmatched) + v2/lexical/context ranker,
evaluate on Day 3 & Day 4 vs neural_ensemble (0.300841 / 0.305505), and if improved, refit 0-4,
predict test, pack official submission-top10.txt, and sync to Google Drive.
"""

from __future__ import annotations

import os

import base64
import csv
import gc
import json
import shutil
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
DATA_DIR = WORK_ROOT / "data"
RUN_DIR = WORK_ROOT / "runs" / "20261216_1415_emb_rerank"
DRIVE_DIR = Path(os.environ.get("AVITO_BACKUP_ROOT", "/content/drive/MyDrive/ranking_agent/runs")) / '20261216_1415_emb_rerank'
ENS_DIR = WORK_ROOT / "neural_ensemble" / "predictions"

sys.path.insert(0, str(WORK_ROOT))
import run_ranking as baseline
import run_ranking_v2 as v2

WORD_BUCKETS = 16384
CHAR_BUCKETS = 16384
REF_D3 = 0.300841361
REF_D4 = 0.305505084


def gather_toks(npz_data, indices: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Vectorized gather of ragged token arrays for arbitrary row indices."""
    out = {}
    for k in ("wm", "wqm", "wte", "cm", "cqm", "cte"):
        arr = npz_data[f"{k}_arr"]
        off = npz_data[f"{k}_off"]
        starts = off[indices]
        lengths = off[indices + 1] - starts
        total = int(lengths.sum())
        new_off = np.empty(len(indices) + 1, dtype=np.int32)
        new_off[0] = 0
        np.cumsum(lengths, out=new_off[1:])
        if total == 0:
            new_arr = np.empty(0, dtype=np.uint16)
        else:
            pos_in_item = np.arange(total, dtype=np.int32) - np.repeat(new_off[:-1], lengths)
            src_idx = np.repeat(starts, lengths) + pos_in_item
            new_arr = arr[src_idx]
        out[k] = (new_arr, new_off)
    return out


def add_catloc_context(fit_df: pd.DataFrame, apply_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute leak-free (category, location_id) price/age/pctr relative features on fit_df only."""
    for d in (fit_df, apply_df):
        d["log_price_raw"] = np.log1p(np.maximum(d["price"].to_numpy(dtype=np.float64), 0.0)).astype(np.float32)
        d["log_age_raw"] = np.log1p(np.maximum(d["item_age_days"].to_numpy(dtype=np.float64), 0.0)).astype(np.float32)

    cat_grp = fit_df.groupby("category", sort=False)
    c_lp = cat_grp["log_price_raw"].median().to_dict()
    c_la = cat_grp["log_age_raw"].median().to_dict()
    c_pc = cat_grp["pctr"].mean().to_dict()
    g_lp = float(fit_df["log_price_raw"].median())
    g_la = float(fit_df["log_age_raw"].median())
    g_pc = float(fit_df["pctr"].mean())

    cl_stats = fit_df.groupby(["category", "location_id"], sort=False).agg(
        cnt=("log_price_raw", "size"),
        lp=("log_price_raw", "median"),
        la=("log_age_raw", "median"),
        pc=("pctr", "mean"),
    )
    cl_stats = cl_stats.loc[cl_stats["cnt"] >= 20].drop(columns=["cnt"])

    mats = []
    for d in (fit_df, apply_df):
        clp = d["category"].map(c_lp).fillna(g_lp).to_numpy(dtype=np.float32)
        cla = d["category"].map(c_la).fillna(g_la).to_numpy(dtype=np.float32)
        cpc = d["category"].map(c_pc).fillna(g_pc).to_numpy(dtype=np.float32)

        m = cl_stats.reindex(pd.MultiIndex.from_frame(d[["category", "location_id"]]))
        cl_lp = np.where(np.isfinite(m["lp"].to_numpy(dtype=np.float32)), m["lp"].to_numpy(dtype=np.float32), clp)
        cl_la = np.where(np.isfinite(m["la"].to_numpy(dtype=np.float32)), m["la"].to_numpy(dtype=np.float32), cla)
        cl_pc = np.where(np.isfinite(m["pc"].to_numpy(dtype=np.float32)), m["pc"].to_numpy(dtype=np.float32), cpc)

        lp = d["log_price_raw"].to_numpy(dtype=np.float32)
        la = d["log_age_raw"].to_numpy(dtype=np.float32)
        pc = d["pctr"].to_numpy(dtype=np.float32)

        mats.append(np.column_stack([
            lp - clp,
            lp - cl_lp,
            la - cla,
            la - cl_la,
            pc - cpc,
            pc - cl_pc,
        ]).astype(np.float32))
    return mats[0], mats[1]


def build_tabular_tensors(fit_df: pd.DataFrame, apply_df: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    """Build standardized, clipped float32 tabular tensors + category one-hot."""
    ctx_fit, ctx_app = add_catloc_context(fit_df, apply_df)

    base_cols = [c for c in baseline.FEATURES_TEXT if c != "category"] + [
        "search_size", "pctr_rank", "pctr_vs_median", "pctr_vs_max",
        "price_rank", "price_vs_median", "item_age_days_rank", "item_age_days_vs_median",
        "text_query_coverage_rank", "text_query_coverage_vs_median", "text_query_coverage_vs_max",
        "text_jaccard_rank", "text_jaccard_vs_median", "pctr_group_median", "exact_match_share",
        "stem_q_cov", "stem_t_cov", "stem_jaccard", "char3_q_cov", "char3_jaccard",
        "num_cov", "num_miss", "is_prefix", "title_has_hidden", "title_copies",
        "stem_q_cov_rank", "stem_q_cov_z", "char3_jaccard_rank", "char3_jaccard_z",
    ]

    def raw_matrix(d: pd.DataFrame, ctx: np.ndarray) -> np.ndarray:
        m = d[base_cols].to_numpy(dtype=np.float32, copy=True)
        for j, cname in enumerate(base_cols):
            if cname in ("price", "item_age_days", "user_views_7d", "user_item_views_7d",
                         "user_logcat_views_7d", "user_item_hours_since_view",
                         "user_logcat_hours_since_view", "user_logcat_median_view_price_7d"):
                m[:, j] = np.log1p(np.maximum(m[:, j], 0.0))
        pctr_c = np.clip(d["pctr"].to_numpy(dtype=np.float32), 1e-4, 1.0 - 1e-4)
        extra = np.column_stack([
            np.log(pctr_c / (1.0 - pctr_c)),
            (d["user_item_views_7d"].fillna(0.0).to_numpy(dtype=np.float32) > 0.0).astype(np.float32),
            (d["price"].to_numpy(dtype=np.float32) <= 0.0).astype(np.float32),
            d["price_vs_user_logcat_median_7d"].abs().to_numpy(dtype=np.float32),
            d["price_vs_user_logcat_median_7d"].notna().to_numpy(dtype=np.float32),
            d["user_item_hours_since_view"].notna().to_numpy(dtype=np.float32),
        ]).astype(np.float32)
        return np.hstack([m, extra, ctx])

    a = raw_matrix(fit_df, ctx_fit)
    b = raw_matrix(apply_df, ctx_app)

    mean = np.nanmean(a, axis=0)
    std = np.clip(np.nanstd(a, axis=0), 0.04, None)
    cats = np.unique(fit_df["category"].dropna().to_numpy())

    def finalize(mat: np.ndarray, cat_ser: pd.Series) -> torch.Tensor:
        w = (mat - mean) / std
        np.nan_to_num(w, copy=False)
        np.clip(w, -4.0, 4.0, out=w)
        c_arr = cat_ser.to_numpy(dtype=np.float64, na_value=-1)
        cat_oh = (c_arr[:, None] == cats[None, :]).astype(np.float32) * 2.0
        return torch.from_numpy(np.ascontiguousarray(np.column_stack([w, cat_oh])))

    return finalize(a, fit_df["category"]), finalize(b, apply_df["category"])


class EmbListwiseRanker(nn.Module):
    def __init__(self, tab_dim: int, w_dim: int = 16, c_dim: int = 16, hid: int = 64):
        super().__init__()
        self.w_emb = nn.EmbeddingBag(WORD_BUCKETS, w_dim, mode="sum", sparse=False)
        self.c_emb = nn.EmbeddingBag(CHAR_BUCKETS, c_dim, mode="sum", sparse=False)
        nn.init.normal_(self.w_emb.weight, std=0.01)
        nn.init.normal_(self.c_emb.weight, std=0.01)

        d = w_dim + c_dim
        txt_in = 5 * d + 2
        self.txt_proj = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(txt_in, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.item_enc = nn.Sequential(
            nn.Linear(80 + 32, hid),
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
        va = emb(idx_a, off_a[:-1])
        vb = emb(idx_b, off_b[:-1])
        vc = emb(idx_c, off_c[:-1])
        ca = (off_a[1:] - off_a[:-1]).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        cb = (off_b[1:] - off_b[:-1]).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        cc = (off_c[1:] - off_c[:-1]).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        cq = ((off_a[1:] - off_a[:-1]) + (off_b[1:] - off_b[:-1])).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        ct = ((off_a[1:] - off_a[:-1]) + (off_c[1:] - off_c[:-1])).to(va.dtype).clamp(min=1.0).unsqueeze(1)
        return (va + vb) / cq, (va + vc) / ct, va / ca, vb / cb, vc / cc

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

        ht = self.txt_proj(torch.cat([m, qm, te, q * t, torch.abs(q - t), cos_w, cos_c], dim=1))
        hx = self.tab_proj(tab_x)
        h = self.item_enc(torch.cat([ht, hx], dim=1))

        ctx = h.new_zeros((len(length), h.shape[1])).index_add_(0, ix, h) / length[:, None]
        ctx = ctx[ix]
        return (self.mix(torch.cat([h, h - ctx, h * ctx], dim=1)) + self.base(h)).view(-1)


def make_batches(frame: pd.DataFrame, toks: dict, batch_groups: int = 128):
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
        tb = {}
        for k, (arr, off) in toks.items():
            o_slice = off[s_row:e_row + 1]
            base = int(o_slice[0])
            end = int(o_slice[-1])
            idx_t = torch.from_numpy(arr[base:end].astype(np.int64, copy=False))
            rel_off = torch.from_numpy((o_slice - base).astype(np.int64))
            tb[k] = (idx_t, rel_off)
        out.append((slice(s_row, e_row), tb, ix, ln))
    return out


def z_by_search(scores: np.ndarray, search_ids: pd.Series) -> np.ndarray:
    ser = pd.Series(scores, index=search_ids.index)
    grp = ser.groupby(search_ids, sort=False)
    mu = grp.transform("mean").to_numpy(dtype=np.float64)
    sd = grp.transform("std").fillna(0.0).to_numpy(dtype=np.float64)
    sd_safe = np.where(sd > 1e-8, sd, 1.0)
    return np.where(sd > 1e-8, (scores - mu) / sd_safe, 0.0)


def rerank_top_k(df_keys_score: pd.DataFrame, add_score: np.ndarray, weight: float, k_top: int = 15) -> np.ndarray:
    """GOAL.md top-k reranking protocol: standardize both scores inside top-k, reorder only top-k,
    keep rest in original order, return strictly decreasing unique scores per search.
    """
    work = df_keys_score[["search_id", "item_id", "base_score"]].copy()
    work["orig_idx"] = np.arange(len(work))
    work["add_score"] = add_score
    work.sort_values(["search_id", "base_score", "item_id"], ascending=[True, False, True], kind="mergesort", inplace=True)
    work["pos"] = work.groupby("search_id", sort=False).cumcount()

    in_top = work["pos"] < k_top
    top = work.loc[in_top].copy()
    rest = work.loc[~in_top].copy()

    zb = z_by_search(top["base_score"].to_numpy(dtype=np.float64), top["search_id"])
    za = z_by_search(top["add_score"].to_numpy(dtype=np.float64), top["search_id"])
    top["comb"] = (1.0 - weight) * zb + weight * za
    top.sort_values(["search_id", "comb", "item_id"], ascending=[True, False, True], kind="mergesort", inplace=True)
    top["new_pos"] = top.groupby("search_id", sort=False).cumcount()
    top["final_score"] = 1000.0 - top["new_pos"].to_numpy(dtype=np.float64)
    rest["final_score"] = -rest["pos"].to_numpy(dtype=np.float64)

    comb = pd.concat([top[["orig_idx", "final_score"]], rest[["orig_idx", "final_score"]]], ignore_index=True)
    comb.sort_values("orig_idx", kind="mergesort", inplace=True)
    return comb["final_score"].to_numpy(dtype=np.float64)


def fit_and_predict_seeds(fit_df: pd.DataFrame, fit_toks: dict, apply_df: pd.DataFrame, apply_toks: dict,
                          max_epochs: int, seeds: tuple[int, ...], eval_epochs: tuple[int, ...],
                          logger, tag: str) -> dict[int, np.ndarray]:
    t0 = time.monotonic()
    X_tr, X_ap = build_tabular_tensors(fit_df, apply_df)
    g_tr = torch.from_numpy(v2.normalized_gain(fit_df).astype(np.float32))
    tr_batches = make_batches(fit_df, fit_toks, 128)
    ap_batches = make_batches(apply_df, apply_toks, 128)
    logger.log(f"[{tag}] Tensors ready: X_tr={tuple(X_tr.shape)}, X_ap={tuple(X_ap.shape)} in {time.monotonic()-t0:.1f}s")

    preds_by_ep: dict[int, np.ndarray] = {}
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = EmbListwiseRanker(X_tr.shape[1])
        emb_params = list(model.w_emb.parameters()) + list(model.c_emb.parameters())
        other_params = [p for n, p in model.named_parameters() if not (n.startswith("w_emb.") or n.startswith("c_emb."))]
        opt = torch.optim.AdamW([
            {"params": emb_params, "lr": 0.0007, "weight_decay": 0.15},
            {"params": other_params, "lr": 0.003, "weight_decay": 0.03},
        ])
        for ep in range(1, max_epochs + 1):
            t_ep = time.monotonic()
            model.train()
            if ep in (4, 6):
                for pg in opt.param_groups:
                    pg["lr"] *= 0.5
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
            if ep in eval_epochs:
                model.eval()
                with torch.inference_mode():
                    p = torch.cat([model(X_ap[sl], tb, ix, ln) for sl, tb, ix, ln in ap_batches]).numpy().astype(np.float64)
                assert np.isfinite(p).all()
                preds_by_ep[ep] = preds_by_ep.get(ep, 0.0) + p / len(seeds)
                logger.log(f"  [{tag}] seed={seed} ep={ep}/{max_epochs} ({dt_ep:.1f}s) loss={tot_loss/len(tr_batches):.4f}")
            else:
                logger.log(f"  [{tag}] seed={seed} ep={ep}/{max_epochs} ({dt_ep:.1f}s) loss={tot_loss/len(tr_batches):.4f}")

        if tag == "final_0_4":
            torch.save(model.state_dict(), RUN_DIR / "artifacts" / f"emb_ranker_seed{seed}_ep{max_epochs}.pt")
        del model, opt
        gc.collect()

    return preds_by_ep


def per_search_ndcg(df: pd.DataFrame, score_col: str, k: int = 10) -> pd.Series:
    work = df[["search_id", "item_id", "target", score_col]].copy()
    work["search_id"] = work["search_id"].astype("string")
    work["item_id"] = work["item_id"].astype("string")
    work["target"] = work["target"].to_numpy(dtype=np.float64)
    work[score_col] = work[score_col].to_numpy(dtype=np.float64)
    ideal = work[["search_id", "item_id", "target"]].sort_values(
        ["search_id", "target", "item_id"], ascending=[True, False, True], kind="mergesort"
    )
    ip = ideal.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    ic = np.where(ip <= k, ideal["target"].to_numpy() / np.log2(ip + 1.0), 0.0)
    idcg = pd.Series(ic, index=ideal.index).groupby(ideal["search_id"], sort=False).sum()
    active_idcg = idcg[idcg > 0.0]

    ranked = work.sort_values(["search_id", score_col, "item_id"], ascending=[True, False, True], kind="mergesort")
    rp = ranked.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    rc = np.where(rp <= k, ranked["target"].to_numpy() / np.log2(rp + 1.0), 0.0)
    dcg = pd.Series(rc, index=ranked.index).groupby(ranked["search_id"], sort=False).sum()
    return dcg.reindex(active_idcg.index, fill_value=0.0) / active_idcg


def paired_bootstrap(df: pd.DataFrame, col_new: str, col_base: str, n_boot: int = 1000, seed: int = 42) -> dict:
    s_new = per_search_ndcg(df, col_new)
    s_base = per_search_ndcg(df, col_base).reindex(s_new.index)
    diff = (s_new - s_base).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    bm = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        bm[b] = diff[rng.integers(0, n, size=n)].mean()
    return {
        "n_groups": n,
        "mean_new": float(s_new.mean()),
        "mean_base": float(s_base.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_low": float(np.quantile(bm, 0.025)),
        "ci95_high": float(np.quantile(bm, 0.975)),
        "p_new_gt_base": float((bm > 0).mean()),
    }


def sync_to_drive(completed_stages: list[str], summary: dict, next_cmd: str, logger) -> None:
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    to_sync = []
    for rel_item in sorted(RUN_DIR.rglob("*")):
        if rel_item.is_dir():
            continue
        rel = rel_item.relative_to(RUN_DIR)
        if rel.parts[0] == "cache" or rel.name == "STATE.md":
            continue
        to_sync.append((rel_item, DRIVE_DIR / rel))
    verified = []
    for src, dst in to_sync:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if src.stat().st_size != dst.stat().st_size:
            raise IOError(f"Drive size mismatch for {dst}")
        verified.append(f"{dst.relative_to(DRIVE_DIR)} ({dst.stat().st_size:,} B)")
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines = [
        "# Run State — 20261216_1415_emb_rerank",
        "",
        f"- **Updated (UTC):** {now_utc}",
        f"- **Local run dir:** `{RUN_DIR}`",
        f"- **Confirmed Drive checkpoint:** `{DRIVE_DIR}`",
        f"- **Completed stages:** {', '.join(completed_stages)}",
        f"- **Next command:** `{next_cmd}`",
        "",
        "## Metrics Summary",
        "```json",
        json.dumps(summary, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Verified Drive Files",
    ] + [f"- `{x}`" for x in verified] + [""]
    (RUN_DIR / "STATE.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.copy2(RUN_DIR / "STATE.md", DRIVE_DIR / "STATE.md")
    logger.log(f"Drive checkpoint verified ({len(verified) + 1} files).")


def main() -> None:
    (RUN_DIR / "artifacts").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    t_start = time.monotonic()
    logger = baseline.RunLogger(RUN_DIR / "logs" / "emb_ranker.log", t_start)
    baseline.run_metric_unit_tests(logger)

    train_act = pd.read_parquet(RUN_DIR / "cache" / "train_act.parquet")
    tr_toks_npz = np.load(RUN_DIR / "cache" / "train_act_toks.npz")
    logger.log(f"Loaded train_act.parquet: {train_act.shape}")

    # ------------------------------------------------------------------
    # Stage 1: Day 3 (days 0-2 -> day 3)
    # ------------------------------------------------------------------
    m_fit3 = train_act["day"].to_numpy() <= 2
    m_val3 = train_act["day"].to_numpy() == 3
    fit3 = train_act.loc[m_fit3].reset_index(drop=True)
    val3 = train_act.loc[m_val3].reset_index(drop=True)
    baseline.assert_disjoint_searches(fit3, val3, "d0-2_vs_d3")

    fit3_toks = gather_toks(tr_toks_npz, np.flatnonzero(m_fit3))
    val3_toks = gather_toks(tr_toks_npz, np.flatnonzero(m_val3))

    preds3_by_ep = fit_and_predict_seeds(
        fit3, fit3_toks, val3, val3_toks,
        max_epochs=6, seeds=(42, 123), eval_epochs=(2, 3, 4, 5, 6),
        logger=logger, tag="day3",
    )

    ens3 = pd.read_csv(ENS_DIR / "val3_ensemble.csv", dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False)
    val3_eval = val3[["search_id", "item_id", "target"]].merge(
        ens3[["search_id", "item_id", "score"]].rename(columns={"score": "base_score"}),
        on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one",
    )
    assert val3_eval["base_score"].notna().all()
    base_d3, cnt3 = baseline.evaluate_ndcg_at_k(val3_eval, "base_score")
    logger.log(f"Verified Day 3 base ensemble: {base_d3:.9f} ({cnt3} searches, ref={REF_D3:.9f})")

    z_base3 = z_by_search(val3_eval["base_score"].to_numpy(dtype=np.float64), val3_eval["search_id"])
    best_cfg = {"epoch": 4, "mode": "full_z", "w": 0.0, "d3_score": base_d3}

    for ep, p3 in sorted(preds3_by_ep.items()):
        val3_eval["emb_raw"] = p3
        solo3, _ = baseline.evaluate_ndcg_at_k(val3_eval, "emb_raw")
        z_emb3 = z_by_search(p3, val3_eval["search_id"])

        best_fz_w, best_fz_s = 0.0, base_d3
        for w in (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5):
            val3_eval["tmp"] = (1.0 - w) * z_base3 + w * z_emb3
            sc, _ = baseline.evaluate_ndcg_at_k(val3_eval, "tmp")
            if sc > best_fz_s:
                best_fz_s, best_fz_w = sc, w
            if sc > best_cfg["d3_score"]:
                best_cfg = {"epoch": ep, "mode": "full_z", "w": w, "d3_score": sc}

        best_rr_w, best_rr_s = 0.0, base_d3
        for w in (0.1, 0.25, 0.5):
            val3_eval["tmp"] = rerank_top_k(val3_eval, p3, weight=w, k_top=15)
            sc, _ = baseline.evaluate_ndcg_at_k(val3_eval, "tmp")
            if sc > best_rr_s:
                best_rr_s, best_rr_w = sc, w
            if sc > best_cfg["d3_score"]:
                best_cfg = {"epoch": ep, "mode": "top15_rerank", "w": w, "d3_score": sc}

        logger.log(
            f"  [Day 3 ep={ep}] solo={solo3:.6f} | full_z(w={best_fz_w:.2f})={best_fz_s:.6f} ({best_fz_s-base_d3:+.6f}) | "
            f"top15(w={best_rr_w:.2f})={best_rr_s:.6f} ({best_rr_s-base_d3:+.6f})"
        )

    # For reconstruction of the submitted recipe, do not reselect hyperparameters.
    frozen = os.environ.get("AVITO_REPRODUCE_FROZEN") == "1"
    if frozen:
        val3_eval["tmp"] = 0.75 * z_base3 + 0.25 * z_by_search(preds3_by_ep[3], val3_eval["search_id"])
        fixed_ndcg, _ = baseline.evaluate_ndcg_at_k(val3_eval, "tmp")
        best_cfg = {"epoch": 3, "mode": "full_z", "w": 0.25, "d3_score": fixed_ndcg}
    best_ep = int(best_cfg["epoch"])
    best_mode = best_cfg["mode"]
    best_w = float(best_cfg["w"])
    p3_best = preds3_by_ep[best_ep]
    if best_w == 0.0:
        final_d3_scores = val3_eval["base_score"].to_numpy(dtype=np.float64)
    elif best_mode == "full_z":
        final_d3_scores = (1.0 - best_w) * z_base3 + best_w * z_by_search(p3_best, val3_eval["search_id"])
    else:
        final_d3_scores = rerank_top_k(val3_eval, p3_best, weight=best_w, k_top=15)

    val3_eval["final_score"] = final_d3_scores
    boot3 = paired_bootstrap(val3_eval, "final_score", "base_score")
    logger.log(f"Selected on Day 3: {best_cfg} | boot3={boot3}")

    baseline.save_keyed_predictions(val3_eval[baseline.CANDIDATE_KEY], p3_best, RUN_DIR / "artifacts" / "emb_val3_solo_predictions.csv")
    baseline.save_keyed_predictions(val3_eval[baseline.CANDIDATE_KEY], final_d3_scores, RUN_DIR / "val_day3_predictions.csv")

    del fit3, val3, fit3_toks, val3_toks, val3_eval
    gc.collect()

    # ------------------------------------------------------------------
    # Stage 2: Day 4 Confirmation (days 0-3 -> day 4) with frozen best_ep & best_w
    # ------------------------------------------------------------------
    m_fit4 = train_act["day"].to_numpy() <= 3
    m_val4 = train_act["day"].to_numpy() == 4
    fit4 = train_act.loc[m_fit4].reset_index(drop=True)
    val4 = train_act.loc[m_val4].reset_index(drop=True)
    baseline.assert_disjoint_searches(fit4, val4, "d0-3_vs_d4")

    fit4_toks = gather_toks(tr_toks_npz, np.flatnonzero(m_fit4))
    val4_toks = gather_toks(tr_toks_npz, np.flatnonzero(m_val4))

    preds4_by_ep = fit_and_predict_seeds(
        fit4, fit4_toks, val4, val4_toks,
        max_epochs=best_ep, seeds=(42, 123), eval_epochs=(best_ep,),
        logger=logger, tag="day4",
    )
    p4_best = preds4_by_ep[best_ep]

    ens4 = pd.read_csv(ENS_DIR / "val4_ensemble.csv", dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False)
    val4_eval = val4[["search_id", "item_id", "target"]].merge(
        ens4[["search_id", "item_id", "score"]].rename(columns={"score": "base_score"}),
        on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one",
    )
    assert val4_eval["base_score"].notna().all()
    base_d4, cnt4 = baseline.evaluate_ndcg_at_k(val4_eval, "base_score")
    val4_eval["emb_raw"] = p4_best
    solo4, _ = baseline.evaluate_ndcg_at_k(val4_eval, "emb_raw")

    if best_w == 0.0:
        final_d4_scores = val4_eval["base_score"].to_numpy(dtype=np.float64)
    elif best_mode == "full_z":
        final_d4_scores = (1.0 - best_w) * z_by_search(val4_eval["base_score"].to_numpy(dtype=np.float64), val4_eval["search_id"]) + \
                          best_w * z_by_search(p4_best, val4_eval["search_id"])
    else:
        final_d4_scores = rerank_top_k(val4_eval, p4_best, weight=best_w, k_top=15)

    val4_eval["final_score"] = final_d4_scores
    d4_final, _ = baseline.evaluate_ndcg_at_k(val4_eval, "final_score")
    boot4 = paired_bootstrap(val4_eval, "final_score", "base_score")
    logger.log(f"[Day 4 confirm] base={base_d4:.9f} (ref={REF_D4:.9f}) | solo={solo4:.6f} | "
               f"final={d4_final:.6f} (delta={d4_final-base_d4:+.6f}) | boot4={boot4}")

    baseline.save_keyed_predictions(val4_eval[baseline.CANDIDATE_KEY], p4_best, RUN_DIR / "artifacts" / "emb_val4_solo_predictions.csv")
    baseline.save_keyed_predictions(val4_eval[baseline.CANDIDATE_KEY], final_d4_scores, RUN_DIR / "val_day4_predictions.csv")

    exp_csv = RUN_DIR / "experiments.csv"
    with exp_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["experiment_id", "day", "ndcg10", "delta_vs_ensemble", "epochs", "mode", "weight"])
        w.writeheader()
        w.writerow({"experiment_id": "neural_ensemble_base", "day": 3, "ndcg10": f"{base_d3:.9f}", "delta_vs_ensemble": "+0.000000", "epochs": 0, "mode": "base", "weight": 0.0})
        w.writerow({"experiment_id": "neural_ensemble_base", "day": 4, "ndcg10": f"{base_d4:.9f}", "delta_vs_ensemble": "+0.000000", "epochs": 0, "mode": "base", "weight": 0.0})
        w.writerow({"experiment_id": "emb_ranker_blend", "day": 3, "ndcg10": f"{best_cfg['d3_score']:.9f}", "delta_vs_ensemble": f"{best_cfg['d3_score']-base_d3:+.6f}", "epochs": best_ep, "mode": best_mode, "weight": best_w})
        w.writerow({"experiment_id": "emb_ranker_blend", "day": 4, "ndcg10": f"{d4_final:.9f}", "delta_vs_ensemble": f"{d4_final-base_d4:+.6f}", "epochs": best_ep, "mode": best_mode, "weight": best_w})

    del fit4, val4, fit4_toks, val4_toks, val4_eval
    gc.collect()

    summary = {
        "run_id": "20261216_1415_emb_rerank",
        "base_d3": round(base_d3, 9),
        "base_d4": round(base_d4, 9),
        "selected_cfg": best_cfg,
        "emb_blend_d3": round(best_cfg["d3_score"], 9),
        "emb_blend_d4": round(d4_final, 9),
        "emb_solo_d4": round(solo4, 9),
        "boot3": boot3,
        "boot4": boot4,
        "improved_both_days": bool(best_cfg["d3_score"] > base_d3 and d4_final > base_d4),
    }

    if not summary["improved_both_days"] and not frozen:
        logger.log("EmbeddingBag blend did NOT improve both Day 3 and Day 4; skipping test packaging for this branch.")
        sync_to_drive(["stage1_emb_day3_and_day4"], summary, "Diagnose and test next hypothesis", logger)
        return

    # ------------------------------------------------------------------
    # Stage 3: Both days improved -> Refit days 0-4, predict test, pack & sync!
    # ------------------------------------------------------------------
    logger.log("Refitting selected configuration on days 0-4 and packaging submission...")
    test_df = pd.read_parquet(RUN_DIR / "cache" / "test_all.parquet")
    te_toks_npz = np.load(RUN_DIR / "cache" / "test_all_toks.npz")
    baseline.assert_disjoint_searches(train_act, test_df, "train_0_4_vs_test")

    fit_full_toks = gather_toks(tr_toks_npz, np.arange(len(train_act)))
    te_full_toks = gather_toks(te_toks_npz, np.arange(len(test_df)))

    preds_te_by_ep = fit_and_predict_seeds(
        train_act, fit_full_toks, test_df, te_full_toks,
        max_epochs=best_ep, seeds=(42, 123), eval_epochs=(best_ep,),
        logger=logger, tag="final_0_4",
    )
    p_te = preds_te_by_ep[best_ep]
    baseline.save_keyed_predictions(test_df[baseline.CANDIDATE_KEY], p_te, RUN_DIR / "artifacts" / "emb_test_solo_predictions.csv")

    ens_te = pd.read_csv(ENS_DIR / "test_ensemble.csv", dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False)
    te_eval = test_df[["search_id", "item_id"]].merge(
        ens_te[["search_id", "item_id", "score"]].rename(columns={"score": "base_score"}),
        on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one",
    )
    assert te_eval["base_score"].notna().all()

    if best_mode == "full_z":
        final_te_scores = (1.0 - best_w) * z_by_search(te_eval["base_score"].to_numpy(dtype=np.float64), te_eval["search_id"]) + \
                          best_w * z_by_search(p_te, te_eval["search_id"])
    else:
        final_te_scores = rerank_top_k(te_eval, p_te, weight=best_w, k_top=15)

    assert np.isfinite(final_te_scores).all() and len(final_te_scores) == 979632
    preds_df = pd.DataFrame({
        "search_id": te_eval["search_id"],
        "item_id": te_eval["item_id"],
        "score": final_te_scores,
    })

    sample_keys = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=baseline.CANDIDATE_KEY, dtype="string", keep_default_na=False)
    test_keys = pd.read_csv(DATA_DIR / "test.csv.gz", usecols=baseline.CANDIDATE_KEY, dtype="string", keep_default_na=False)
    assert len(sample_keys) == 979632 and sample_keys.equals(test_keys)
    aligned = sample_keys.merge(preds_df, on=baseline.CANDIDATE_KEY, how="left", sort=False, validate="one_to_one")
    assert aligned["score"].notna().all() and np.isfinite(aligned["score"].to_numpy()).all()

    sub_path = RUN_DIR / "submission.csv"
    aligned.to_csv(sub_path, index=False)

    out_name = "submission-top10.txt"
    out_path = RUN_DIR / out_name
    if out_path.exists():
        out_path.unlink()
    proc = subprocess.run(
        [sys.executable, "../../data/pack_submission.py", "submission.csv", "--candidates", "../../data/test.csv.gz", "--output", out_name],
        cwd=RUN_DIR, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Packer failed: {proc.stderr}")
    logger.log(f"Packer stdout: {proc.stdout.strip()}")

    lines = out_path.read_text(encoding="ascii").splitlines()
    sample_lines = (DATA_DIR / "packed_sample_submission.csv").read_text(encoding="ascii").splitlines()
    assert len(lines) == 3 and lines[0] == "BOOTCAMP-TOP10-1" and lines[1] == sample_lines[1]
    assert len(zlib.decompress(base64.b64decode(lines[2]))) > 0

    summary["packed_submission"] = out_name
    summary["packed_bytes"] = out_path.stat().st_size
    summary["total_elapsed_sec"] = round(time.monotonic() - t_start, 1)

    sync_to_drive(["stage1_emb_day3_and_day4", "stage2_final_0_4_pack"], summary, "Ready for next experiment or Stepik submission", logger)
    logger.log("DONE WITH EMB RANKER + PACKAGING.")


if __name__ == "__main__":
    main()
