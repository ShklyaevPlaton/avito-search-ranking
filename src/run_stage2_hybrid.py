#!/usr/bin/env python3
"""Stage 2: End-to-end Hybrid Set-Transformer Cross-Encoder Ranker.
Implements all 4 core hypotheses:
1. Joint end-to-end training of text (mmarco-mMiniLMv2 top-6 layers) and tabular branches.
2. Learnable residual correction directly to raw logit(pctr).
3. Within-search semantic-neighbor comparison (relative price, age, pctr, close-competitor count)
   plus location popularity from fit_df only.
4. Combined LambdaLoss (linear gain 0/1/3, delta NDCG@10 weights) + Listwise Softmax (target / IDCG@10)
   + auxiliary target>0 and target==3 BCE heads.
"""

from __future__ import annotations

import os

import gc
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
S1_RUN = WORK_ROOT / "runs" / "20261216_1700_gpu_cross_enc"
RUN_DIR = WORK_ROOT / "runs" / "20261216_1748_hybrid_trf"
DRIVE_DIR = Path(os.environ.get("AVITO_BACKUP_ROOT", "/content/drive/MyDrive/ranking_agent/runs")) / '20261216_1748_hybrid_trf'
CACHE_DIR = RUN_DIR / "cache"

sys.path.insert(0, str(WORK_ROOT))
sys.path.insert(0, str(S1_RUN / "src"))
import run_ranking as baseline
import run_stage1_ce as s1

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REF_ENS_D3 = 0.300841361
REF_ENS_D4 = 0.305505084
REF_RES_D3 = 0.303980705  # Updated Stage 1 reserve!
REF_RES_D4 = 0.306772237
PREV_RES_D3 = 0.303321849
PREV_RES_D4 = 0.306222400

LOG1P_COLS = {
    "price", "item_age_days", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "title_char_len",
}


def log(msg: str, t0: float) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts} | +{time.monotonic()-t0:6.1f}s] {msg}", flush=True)


def add_catloc_context(fit_df: pd.DataFrame, apply_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    cat_grp = fit_df.groupby("category", sort=False)
    c_lp = cat_grp["log_price"].median().to_dict()
    c_la = cat_grp["log_age"].median().to_dict()
    c_pc = cat_grp["pctr"].mean().to_dict()
    g_lp = float(fit_df["log_price"].median())
    g_la = float(fit_df["log_age"].median())
    g_pc = float(fit_df["pctr"].mean())

    loc_cnt_map = fit_df["location_id"].value_counts().to_dict()
    cl_stats = fit_df.groupby(["category", "location_id"], sort=False).agg(
        cnt=("log_price", "size"),
        lp=("log_price", "median"),
        la=("log_age", "median"),
        pc=("pctr", "mean"),
    )
    catloc_cnt_map = cl_stats["cnt"].to_dict()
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
        lp = d["log_price"].to_numpy(dtype=np.float32)
        la = d["log_age"].to_numpy(dtype=np.float32)
        pc = d["pctr"].to_numpy(dtype=np.float32)

        loc_pop = np.log1p(d["location_id"].map(loc_cnt_map).fillna(0).to_numpy(dtype=np.float32))
        cl_pop = np.log1p(
            pd.Series(list(zip(d["category"].to_numpy(), d["location_id"].to_numpy()))).map(catloc_cnt_map).fillna(0).to_numpy(dtype=np.float32)
        )
        # Within-search location popularity relative to search mean
        lp_s = pd.Series(loc_pop, dtype=np.float32)
        loc_pop_z = (lp_s - lp_s.groupby(d["search_id"].to_numpy(), sort=False).transform("mean")).to_numpy(dtype=np.float32)

        mats.append(np.column_stack([
            lp - clp, lp - cl_lp, la - cla, la - cl_la, pc - cpc, pc - cl_pc,
            loc_pop, cl_pop, loc_pop_z,
        ]).astype(np.float32))
    return mats[0], mats[1]


def build_tabular_arrays(fit_df: pd.DataFrame, apply_df: pd.DataFrame):
    ctx_fit, ctx_app = add_catloc_context(fit_df, apply_df)
    drop_cols = {"search_id", "item_id", "day", "target", "category", "location_id", "ens_score", "res_score", "ce_score"}
    feat_cols = [c for c in fit_df.columns if c not in drop_cols]

    def raw_mat(d: pd.DataFrame, ctx: np.ndarray) -> np.ndarray:
        m = d[feat_cols].to_numpy(dtype=np.float32, copy=True)
        for j, c in enumerate(feat_cols):
            if c in LOG1P_COLS:
                m[:, j] = np.log1p(np.maximum(m[:, j], 0.0))
        extra = np.column_stack([
            (d["user_item_views_7d"].fillna(0.0).to_numpy(dtype=np.float32) > 0.0).astype(np.float32),
            (d["price"].to_numpy(dtype=np.float32) <= 0.0).astype(np.float32),
            ((d["price"].to_numpy(dtype=np.float32) % 100.0) == 0.0).astype(np.float32),
            ((d["price"].to_numpy(dtype=np.float32) % 1000.0) == 0.0).astype(np.float32),
            d["price_vs_user_logcat_median_7d"].abs().to_numpy(dtype=np.float32),
            d["price_vs_user_logcat_median_7d"].notna().to_numpy(dtype=np.float32),
            d["user_item_hours_since_view"].notna().to_numpy(dtype=np.float32),
        ]).astype(np.float32)
        return np.hstack([m, extra, ctx])

    a = raw_mat(fit_df, ctx_fit)
    b = raw_mat(apply_df, ctx_app)
    mean = np.nanmean(a, axis=0)
    std = np.clip(np.nanstd(a, axis=0), 0.04, None)

    def norm(x: np.ndarray) -> np.ndarray:
        w = (x - mean) / std
        np.nan_to_num(w, copy=False)
        np.clip(w, -5.0, 5.0, out=w)
        return np.ascontiguousarray(w, dtype=np.float32)

    cats = np.sort(fit_df["category"].dropna().unique().astype(np.int64))
    cat_map = {int(c): i + 1 for i, c in enumerate(cats)}
    loc_vc = fit_df["location_id"].dropna().value_counts()
    locs = np.sort(loc_vc[loc_vc >= 20].index.to_numpy(dtype=np.int64))
    loc_map = {int(l): i + 1 for i, l in enumerate(locs)}

    def map_ids(ser: pd.Series, mp: dict[int, int]) -> np.ndarray:
        arr = ser.fillna(-999999).to_numpy(dtype=np.int64)
        return np.array([mp.get(int(v), 0) for v in arr], dtype=np.int64)

    # Raw 3d vectors for semantic-neighbor comparisons: [pctr_logit, log_price, log_age]
    def raw_comp(d: pd.DataFrame) -> np.ndarray:
        return np.ascontiguousarray(np.column_stack([
            d["pctr_logit"].to_numpy(dtype=np.float32),
            d["log_price"].to_numpy(dtype=np.float32),
            d["log_age"].to_numpy(dtype=np.float32),
        ]), dtype=np.float32)

    meta = {
        "mean": mean,
        "std": std,
        "cat_map": cat_map,
        "loc_map": loc_map,
        "n_cats": len(cats) + 1,
        "n_locs": len(locs) + 1,
        "tab_dim": a.shape[1],
        "feat_cols": feat_cols,
    }
    return (
        norm(a), norm(b),
        raw_comp(fit_df), raw_comp(apply_df),
        map_ids(fit_df["category"], cat_map), map_ids(apply_df["category"], cat_map),
        map_ids(fit_df["location_id"], loc_map), map_ids(apply_df["location_id"], loc_map),
        meta,
    )


class HybridSetRanker(nn.Module):
    def __init__(self, model_name: str, tab_dim: int, n_cats: int, n_locs: int, freeze_layers: int = 6):
        super().__init__()
        self.ce = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
        for p in self.ce.roberta.embeddings.parameters():
            p.requires_grad = False
        for layer in self.ce.roberta.encoder.layer[:freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False

        h_trf = self.ce.config.hidden_size  # 384
        self.cat_emb = nn.Embedding(n_cats, 16)
        self.loc_emb = nn.Embedding(n_locs, 16)
        self.txt_proj = nn.Sequential(
            nn.LayerNorm(h_trf * 2),
            nn.Linear(h_trf * 2, 64),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim + 32, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        # 64 (txt) + 96 (tab) + 2 (ce_raw, ce_z) + 4 (sem_nbr_cnt, price_vs_sem, age_vs_sem, pctr_vs_sem) = 166
        self.fuse = nn.Sequential(
            nn.Linear(64 + 96 + 2 + 4, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256, dropout=0.10,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_trf = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.rank_head = nn.Sequential(
            nn.Linear(128 * 5, 128),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(128, 1),
        )
        self.base_head = nn.Linear(128, 1)
        # Hypothesis 2: explicit learnable residual skip on logit(pctr) and ce_z
        self.alpha_pctr = nn.Parameter(torch.tensor(0.80))
        self.alpha_ce = nn.Parameter(torch.tensor(0.20))
        self.click_head = nn.Linear(128, 1)
        self.contact_head = nn.Linear(128, 1)

    def forward(self, input_ids, attention_mask, tab_x, raw_comp, cat_id, loc_id, group_lens: list[int]):
        ro_out = self.ce.roberta(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = ro_out.last_hidden_state  # [N, L, 384]
        ce_logit = self.ce.classifier(seq_out).squeeze(-1).float()  # [N]

        cls_vec = seq_out[:, 0, :]
        m = attention_mask.unsqueeze(-1).to(seq_out.dtype)
        mean_vec = (seq_out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        txt_raw = torch.cat([cls_vec, mean_vec], dim=1).float()
        txt_norm = F.normalize(txt_raw, p=2, dim=1)
        txt_emb = self.txt_proj(txt_raw).float()

        tab_in = torch.cat([tab_x, self.cat_emb(cat_id), self.loc_emb(loc_id)], dim=1)
        tab_emb = self.tab_proj(tab_in).float()

        # Hypothesis 3: Semantic-neighbor comparison + within-search CE z-score
        B = len(group_lens)
        M_max = max(group_lens)
        ce_z_parts = []
        sem_feat_parts = []
        off = 0
        for gl in group_lens:
            seg_ce = ce_logit[off : off + gl]
            mu = seg_ce.mean()
            sd = seg_ce.std(unbiased=False).clamp(min=0.05)
            ce_z_parts.append(((seg_ce - mu) / sd).clamp(-4.0, 4.0))

            if gl > 1:
                tn = txt_norm[off : off + gl]  # [gl, 768]
                sim = tn @ tn.t()  # [gl, gl]
                eye = torch.eye(gl, dtype=torch.bool, device=sim.device)
                sim_other = sim.masked_fill(eye, -1e4)
                attn = F.softmax(sim_other / 0.25, dim=1)  # [gl, gl]
                nbr_cnt = torch.sigmoid((sim_other - 0.78) / 0.08).sum(dim=1, keepdim=True) / max(1.0, float(gl - 1))
                rc = raw_comp[off : off + gl]  # [gl, 3]: pctr_logit, log_price, log_age
                nbr_rc = attn @ rc
                diff_rc = rc - nbr_rc
                # [nbr_cnt, price_vs_sem, age_vs_sem, pctr_vs_sem]
                sem_f = torch.cat([
                    nbr_cnt,
                    diff_rc[:, 1:2].clamp(-4.0, 4.0),
                    diff_rc[:, 2:3].clamp(-4.0, 4.0),
                    diff_rc[:, 0:1].clamp(-4.0, 4.0),
                ], dim=1)
            else:
                sem_f = txt_emb.new_zeros((gl, 4))
            sem_feat_parts.append(sem_f)
            off += gl

        ce_z = torch.cat(ce_z_parts, dim=0)
        sem_feats = torch.cat(sem_feat_parts, dim=0)

        h_item = self.fuse(torch.cat([
            txt_emb,
            tab_emb,
            ce_logit.unsqueeze(1).clamp(-10.0, 10.0) * 0.2,
            ce_z.unsqueeze(1),
            sem_feats,
        ], dim=1))

        # Pack into [B, M_max, 128] for Set-Transformer + semantic cross-context
        padded = h_item.new_zeros((B, M_max, 128))
        pad_txt = txt_norm.new_zeros((B, M_max, txt_norm.shape[1]))
        pad_mask = torch.ones((B, M_max), dtype=torch.bool, device=h_item.device)
        off = 0
        for b, gl in enumerate(group_lens):
            padded[b, :gl] = h_item[off : off + gl]
            pad_txt[b, :gl] = txt_norm[off : off + gl]
            pad_mask[b, :gl] = False
            off += gl

        h_set_pad = self.set_trf(padded, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).unsqueeze(-1).float()
        ctx_pad = (h_set_pad * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1.0)

        # Semantic-neighbor weighted hidden context per search
        sim_b = torch.bmm(pad_txt, pad_txt.transpose(1, 2))  # [B, M, M]
        eye_b = torch.eye(M_max, dtype=torch.bool, device=sim_b.device).unsqueeze(0)
        sim_b = sim_b.masked_fill(pad_mask.unsqueeze(1) | eye_b, -1e4)
        attn_b = F.softmax(sim_b / 0.25, dim=2) * valid.squeeze(-1).unsqueeze(1)
        sem_ctx_pad = torch.bmm(attn_b, h_set_pad)  # [B, M, 128]

        h_set = torch.cat([h_set_pad[b, :gl] for b, gl in enumerate(group_lens)], dim=0)
        ctx = torch.cat([ctx_pad[b].expand(gl, 128) for b, gl in enumerate(group_lens)], dim=0)
        sem_ctx = torch.cat([sem_ctx_pad[b, :gl] for b, gl in enumerate(group_lens)], dim=0)

        comb = torch.cat([h_set, h_item, h_set - ctx, h_set * ctx, h_set - sem_ctx], dim=1)
        pctr_raw = raw_comp[:, 0]
        rank_logit = (
            self.rank_head(comb).squeeze(-1)
            + self.base_head(h_set).squeeze(-1)
            + self.alpha_pctr * pctr_raw
            + self.alpha_ce * ce_z
        )
        click_logit = self.click_head(h_set).squeeze(-1)
        contact_logit = self.contact_head(h_set).squeeze(-1)
        return rank_logit, click_logit, contact_logit


def compute_lambda_loss(scores: torch.Tensor, targets: torch.Tensor, idcg10: float) -> torch.Tensor:
    """Pairwise LambdaLoss with linear gain (0/1/3) and delta-NDCG weights."""
    if idcg10 <= 0.0:
        return scores.sum() * 0.0
    n = scores.shape[0]
    with torch.no_grad():
        order = torch.argsort(scores, descending=True)
        ranks = torch.empty_like(order)
        ranks[order] = torch.arange(1, n + 1, device=scores.device)
        disc = 1.0 / torch.log2(ranks.float() + 1.0)

    pos_idx = torch.nonzero(targets > 0, as_tuple=False).squeeze(-1)
    if pos_idx.numel() == 0:
        return scores.sum() * 0.0

    # All pairs (i, j) where targets[i] > targets[j]
    ti = targets[pos_idx].unsqueeze(1)  # [P, 1]
    tj = targets.unsqueeze(0)           # [1, N]
    valid = ti > tj                     # [P, N]
    if not valid.any():
        return scores.sum() * 0.0

    delta_gain = (ti - tj).clamp(min=0.0) / idcg10
    delta_disc = torch.abs(disc[pos_idx].unsqueeze(1) - disc.unsqueeze(0))
    weights = delta_gain * delta_disc
    diff = scores[pos_idx].unsqueeze(1) - scores.unsqueeze(0)
    pair_loss = F.softplus(-diff) * weights
    return pair_loss[valid].sum()


def group_layout(df: pd.DataFrame, row_offset: int):
    sids = df["search_id"].to_numpy()
    change = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    ptr = np.concatenate([[0], change, [len(df)]]).astype(np.int32)
    targets = df["target"].to_numpy(dtype=np.float32) if "target" in df.columns else None
    idcg = s1.compute_idcg10_per_group(targets, ptr) if targets is not None else None

    tok_groups, local_groups, weights, t_groups, idcg_list = [], [], [], [], []
    for g in range(len(ptr) - 1):
        s, e = int(ptr[g]), int(ptr[g + 1])
        loc = np.arange(s, e, dtype=np.int32)
        local_groups.append(loc)
        tok_groups.append(loc + row_offset)
        if targets is not None:
            t_g = targets[s:e]
            t_groups.append(t_g)
            idcg_list.append(float(idcg[g]))
            weights.append((t_g / idcg[g]).astype(np.float32) if idcg[g] > 0 else np.zeros(e - s, dtype=np.float32))
    return local_groups, tok_groups, weights, t_groups, idcg_list


@torch.no_grad()
def predict_groups(model: HybridSetRanker, flat_ids: np.ndarray, off: np.ndarray,
                   local_groups: list[np.ndarray], tok_groups: list[np.ndarray],
                   tab_x: np.ndarray, raw_comp: np.ndarray, cat_id: np.ndarray, loc_id: np.ndarray,
                   pad_id: int, spb: int = 12) -> np.ndarray:
    model.eval()
    n_groups = len(local_groups)
    n_rows = sum(len(g) for g in local_groups)
    preds = np.empty(n_rows, dtype=np.float32)
    g_maxlen = np.array([int((off[g + 1] - off[g]).max()) for g in tok_groups], dtype=np.int32)
    order = np.argsort(g_maxlen, kind="mergesort")

    for i in range(0, n_groups, spb):
        gb = order[i : i + spb]
        loc_idx = np.concatenate([local_groups[g] for g in gb])
        tok_idx = np.concatenate([tok_groups[g] for g in gb])
        glens = [len(local_groups[g]) for g in gb]

        ids, mask = s1.pad_from_flat(flat_ids, off, tok_idx, pad_id)
        ids = ids.cuda(non_blocking=True)
        mask = mask.cuda(non_blocking=True)
        tx = torch.from_numpy(tab_x[loc_idx]).cuda(non_blocking=True)
        rc = torch.from_numpy(raw_comp[loc_idx]).cuda(non_blocking=True)
        ci = torch.from_numpy(cat_id[loc_idx]).cuda(non_blocking=True)
        li = torch.from_numpy(loc_id[loc_idx]).cuda(non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            r_log, _, _ = model(ids, mask, tx, rc, ci, li, glens)
        preds[loc_idx] = r_log.float().cpu().numpy()
    return preds


def eval_hybrid(val_df: pd.DataFrame, preds: np.ndarray, ens_z: np.ndarray, res_z: np.ndarray, prev_res_z: np.ndarray) -> dict:
    tmp = val_df[["search_id", "item_id", "target"]].copy()
    tmp["hyb"] = preds
    solo, _ = baseline.evaluate_ndcg_at_k(tmp, "hyb")
    hyb_z = s1.zscore_by_group(tmp["search_id"], preds)

    best_ens, best_ew = -1.0, 0.0
    best_res, best_rw = -1.0, 0.0
    best_prev, best_pw = -1.0, 0.0
    res_curve = {}
    for w in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        tmp["b1"] = (1.0 - w) * ens_z + w * hyb_z
        s1_v, _ = baseline.evaluate_ndcg_at_k(tmp, "b1")
        if s1_v > best_ens:
            best_ens, best_ew = s1_v, w
        tmp["b2"] = (1.0 - w) * res_z + w * hyb_z
        s2_v, _ = baseline.evaluate_ndcg_at_k(tmp, "b2")
        res_curve[str(w)] = float(s2_v)
        if s2_v > best_res:
            best_res, best_rw = s2_v, w
        tmp["b3"] = (1.0 - w) * prev_res_z + w * hyb_z
        s3_v, _ = baseline.evaluate_ndcg_at_k(tmp, "b3")
        if s3_v > best_prev:
            best_prev, best_pw = s3_v, w

    return {
        "solo": float(solo),
        "best_ens": float(best_ens),
        "best_ew": float(best_ew),
        "best_res": float(best_res),
        "best_rw": float(best_rw),
        "best_prev_res": float(best_prev),
        "best_pw": float(best_pw),
        "res_curve": res_curve,
    }


def save_trainable_ckpt(model: HybridSetRanker, meta: dict, ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainable = {k: v.detach().cpu() for k, v in model.state_dict().items()
                 if not (k.startswith("ce.roberta.embeddings.") or any(k.startswith(f"ce.roberta.encoder.layer.{i}.") for i in range(6)))}
    torch.save({"state_dict": trainable, "meta": meta}, ckpt_dir / "hybrid_trainable.pt")


def train_and_eval_stage2(
    tag: str,
    tr_df: pd.DataFrame,
    tr_offset: int,
    val_df: pd.DataFrame,
    val_offset: int,
    flat_ids: np.ndarray,
    off: np.ndarray,
    pad_id: int,
    ens_z: np.ndarray,
    res_z: np.ndarray,
    prev_res_z: np.ndarray,
    epochs: float,
    spb: int,
    eval_every_frac: float,
    ckpt_dir: Path,
    t0: float,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_tab, val_tab, tr_rc, val_rc, tr_cat, val_cat, tr_loc, val_loc, meta = build_tabular_arrays(tr_df, val_df)
    tr_loc_g, tr_tok_g, tr_w_g, tr_t_g, tr_idcg = group_layout(tr_df, tr_offset)
    val_loc_g, val_tok_g, _, _, _ = group_layout(val_df, val_offset)

    n_groups = len(tr_loc_g)
    g_maxlen = np.array([int((off[g + 1] - off[g]).max()) for g in tr_tok_g], dtype=np.float32)
    log(f"[{tag}] Whole searches={n_groups:,}, rows={len(tr_df):,}, tab_dim={meta['tab_dim']}, cats={meta['n_cats']}, locs={meta['n_locs']}", t0)

    model = HybridSetRanker(MODEL_NAME, meta["tab_dim"], meta["n_cats"], meta["n_locs"], freeze_layers=6).cuda()
    trf_params = [p for p in model.ce.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("ce.") and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": trf_params, "lr": 2.5e-5, "weight_decay": 0.01},
        {"params": head_params, "lr": 8e-4, "weight_decay": 0.02},
    ])

    steps_per_ep = math.ceil(n_groups / spb)
    total_steps = max(1, int(round(steps_per_ep * epochs)))
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    eval_interval = max(1, int(round(steps_per_ep * eval_every_frac))) if eval_every_frac > 0 else total_steps
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_score = -1.0
    best_preds = None
    best_step = 0

    step = 0
    loss_acc = 0.0
    loss_cnt = 0
    t_tr = time.perf_counter()

    while step < total_steps:
        noisy_len = g_maxlen + rng.uniform(0.0, 5.0, size=n_groups).astype(np.float32)
        sorted_g = np.argsort(noisy_len, kind="mergesort")
        batches = [sorted_g[i : i + spb] for i in range(0, n_groups, spb)]
        b_perm = rng.permutation(len(batches))

        for b_i in b_perm:
            if step >= total_steps:
                break
            gb = batches[b_i]
            loc_idx = np.concatenate([tr_loc_g[g] for g in gb])
            tok_idx = np.concatenate([tr_tok_g[g] for g in gb])
            glens = [len(tr_loc_g[g]) for g in gb]
            w_list = [tr_w_g[g] for g in gb]
            idcg_list = [tr_idcg[g] for g in gb]
            t_arr = np.concatenate([tr_t_g[g] for g in gb])

            ids, mask = s1.pad_from_flat(flat_ids, off, tok_idx, pad_id)
            ids = ids.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            tx = torch.from_numpy(tr_tab[loc_idx]).cuda(non_blocking=True)
            rc = torch.from_numpy(tr_rc[loc_idx]).cuda(non_blocking=True)
            ci = torch.from_numpy(tr_cat[loc_idx]).cuda(non_blocking=True)
            li = torch.from_numpy(tr_loc[loc_idx]).cuda(non_blocking=True)
            y_t = torch.from_numpy(t_arr).cuda(non_blocking=True)
            y_click = (y_t > 0).float()
            y_cont = (y_t == 3).float()

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                r_log, c_log, k_log = model(ids, mask, tx, rc, ci, li, glens)
                r_f = r_log.float()
                loss_list = 0.0
                loss_lam = 0.0
                p = 0
                for gl, w_np, id_g in zip(glens, w_list, idcg_list):
                    w_t = torch.from_numpy(w_np).cuda(non_blocking=True)
                    seg_r = r_f[p : p + gl]
                    seg_y = y_t[p : p + gl]
                    loss_list = loss_list - torch.sum(w_t * F.log_softmax(seg_r, dim=0))
                    loss_lam = loss_lam + compute_lambda_loss(seg_r, seg_y, id_g)
                    p += gl
                loss_list = loss_list / len(glens)
                loss_lam = loss_lam / len(glens)
                loss_aux = 0.12 * F.binary_cross_entropy_with_logits(c_log.float(), y_click) + \
                           0.08 * F.binary_cross_entropy_with_logits(k_log.float(), y_cont)
                loss = 0.65 * loss_list + 0.35 * loss_lam + loss_aux

            old_scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                sched.step()

            step += 1
            loss_acc += float(loss.item())
            loss_cnt += 1

            if (eval_every_frac > 0 and step % eval_interval == 0) or step == total_steps:
                ep_frac = step / steps_per_ep
                dt = time.perf_counter() - t_tr
                preds = predict_groups(model, flat_ids, off, val_loc_g, val_tok_g, val_tab, val_rc, val_cat, val_loc, pad_id, spb=12)
                m = eval_hybrid(val_df, preds, ens_z, res_z, prev_res_z)
                avg_loss = loss_acc / max(1, loss_cnt)
                loss_acc, loss_cnt = 0.0, 0
                log(
                    f"[{tag}] step={step}/{total_steps} (ep={ep_frac:.2f}) | loss={avg_loss:.4f} | "
                    f"a_pctr={model.alpha_pctr.item():.2f}, a_ce={model.alpha_ce.item():.2f} | "
                    f"solo={m['solo']:.6f} | +ens={m['best_ens']:.6f}(w={m['best_ew']}) | "
                    f"+res={m['best_res']:.6f}(w={m['best_rw']}) | {dt:.1f}s",
                    t0,
                )
                history.append({"step": step, "ep_frac": ep_frac, "loss": avg_loss, **m})
                sel_metric = max(m["best_res"], m["solo"])
                if eval_every_frac == 0 or sel_metric > best_score:
                    best_score = sel_metric
                    best_preds = preds.copy()
                    best_step = step
                    save_trainable_ckpt(model, meta, ckpt_dir)

    del model, opt, sched, scaler
    torch.cuda.empty_cache()
    gc.collect()
    return best_step, best_preds, history


def sync_to_drive(summary: dict, t0: float) -> None:
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    verified = []
    for src in sorted(RUN_DIR.rglob("*")):
        if src.is_dir():
            continue
        rel = src.relative_to(RUN_DIR)
        if rel.parts[0] == "cache" or rel.name == "STATE.md":
            continue
        dst = DRIVE_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if src.stat().st_size != dst.stat().st_size:
            raise IOError(f"Drive size mismatch: {dst}")
        verified.append(f"{rel} ({dst.stat().st_size:,} B)")

    lines = [
        "# Run State — 20261216_1748_hybrid_trf",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}",
        f"- **Local run dir:** `{RUN_DIR}`",
        f"- **Confirmed Drive checkpoint:** `{DRIVE_DIR}`",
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
    log(f"Synced {len(verified)+1} files to Drive (including checkpoints!).", t0)


def main() -> None:
    t0 = time.monotonic()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "artifacts").mkdir(exist_ok=True)
    log("Loading cached tabular parquet and mmarco token arrays...", t0)
    df = pd.read_parquet(CACHE_DIR / "train_act_tab.parquet")
    z = np.load(S1_RUN / "cache" / "train_act_mmarco_tok.npz")
    flat_ids, off = z["ids"], z["off"]
    assert len(df) == len(off) - 1, f"Row mismatch: df={len(df)} vs tok={len(off)-1}"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    ens3 = pd.read_csv(WORK_ROOT / "base_ensemble/predictions/val3_ensemble.csv", dtype={"search_id": "string", "item_id": "string"})
    ens4 = pd.read_csv(WORK_ROOT / "base_ensemble/predictions/val4_ensemble.csv", dtype={"search_id": "string", "item_id": "string"})
    prev_res3 = pd.read_csv(WORK_ROOT / "runs/20261216_1415_emb_rerank/val_day3_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    prev_res4 = pd.read_csv(WORK_ROOT / "runs/20261216_1415_emb_rerank/val_day4_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    res3 = pd.read_csv(S1_RUN / "val_day3_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    res4 = pd.read_csv(S1_RUN / "val_day4_predictions.csv", dtype={"search_id": "string", "item_id": "string"})

    # ---------------- DAY 3 ----------------
    tr3_mask = df["day"].isin([0, 1, 2]).to_numpy()
    val3_mask = (df["day"] == 3).to_numpy()
    tr3_df = df.loc[tr3_mask].reset_index(drop=True)
    val3_df = df.loc[val3_mask].reset_index(drop=True)
    tr3_offset = int(np.flatnonzero(tr3_mask)[0])
    val3_offset = int(np.flatnonzero(val3_mask)[0])
    baseline.assert_disjoint_searches(tr3_df, val3_df, "d0-2_vs_d3")

    val3_df = val3_df.merge(ens3[["search_id", "item_id", "score"]].rename(columns={"score": "ens_score"}), on=["search_id", "item_id"], how="left")
    val3_df = val3_df.merge(res3[["search_id", "item_id", "score"]].rename(columns={"score": "res_score"}), on=["search_id", "item_id"], how="left")
    val3_df = val3_df.merge(prev_res3[["search_id", "item_id", "score"]].rename(columns={"score": "prev_res_score"}), on=["search_id", "item_id"], how="left")
    ens3_z = s1.zscore_by_group(val3_df["search_id"], val3_df["ens_score"].to_numpy(dtype=np.float64))
    res3_z = s1.zscore_by_group(val3_df["search_id"], val3_df["res_score"].to_numpy(dtype=np.float64))
    prev_res3_z = s1.zscore_by_group(val3_df["search_id"], val3_df["prev_res_score"].to_numpy(dtype=np.float64))

    _, hyb3_preds, hist3 = train_and_eval_stage2(
        tag="HYB D02->D3",
        tr_df=tr3_df, tr_offset=tr3_offset,
        val_df=val3_df, val_offset=val3_offset,
        flat_ids=flat_ids, off=off, pad_id=pad_id,
        ens_z=ens3_z, res_z=res3_z, prev_res_z=prev_res3_z,
        epochs=2.0, spb=12, eval_every_frac=0.5,
        ckpt_dir=RUN_DIR / "checkpoints" / "hyb_d02", t0=t0, seed=42,
    )
    del tr3_df
    gc.collect()

    best_h3 = max(hist3, key=lambda x: max(x["best_res"], x["solo"]))
    frozen_ep = float(best_h3["ep_frac"])
    frozen_w_res = float(best_h3["best_rw"])

    val3_df[["search_id", "item_id"]].assign(score=hyb3_preds).to_csv(RUN_DIR / "artifacts" / "hyb_val3_solo.csv", index=False)
    hyb3_z = s1.zscore_by_group(val3_df["search_id"], hyb3_preds)
    if best_h3["solo"] >= best_h3["best_res"]:
        val3_df["final_blend"] = hyb3_z
        blend_mode = "solo"
    else:
        val3_df["final_blend"] = (1.0 - frozen_w_res) * res3_z + frozen_w_res * hyb3_z
        blend_mode = f"s1res_w{frozen_w_res}"
    val3_df[["search_id", "item_id", "final_blend"]].rename(columns={"final_blend": "score"}).to_csv(
        RUN_DIR / "val_day3_predictions.csv", index=False
    )

    boot3_res = s1.paired_bootstrap(s1.per_search_ndcg(val3_df, "final_blend"), s1.per_search_ndcg(val3_df, "res_score"))
    boot3_prev = s1.paired_bootstrap(s1.per_search_ndcg(val3_df, "final_blend"), s1.per_search_ndcg(val3_df, "prev_res_score"))
    boot3_ens = s1.paired_bootstrap(s1.per_search_ndcg(val3_df, "final_blend"), s1.per_search_ndcg(val3_df, "ens_score"))
    log(f"D3 Selected ({blend_mode}, ep={frozen_ep:.2f}): solo={best_h3['solo']:.6f}, final={boot3_res['mean_new']:.6f} "
        f"(vs s1res {boot3_res['mean_diff']:+.6f} p={boot3_res['p_new_gt_base']:.3f} | vs prev_res {boot3_prev['mean_diff']:+.6f})", t0)

    # ---------------- DAY 4 ----------------
    tr4_mask = df["day"].isin([0, 1, 2, 3]).to_numpy()
    val4_mask = (df["day"] == 4).to_numpy()
    tr4_df = df.loc[tr4_mask].reset_index(drop=True)
    val4_df = df.loc[val4_mask].reset_index(drop=True)
    tr4_offset = int(np.flatnonzero(tr4_mask)[0])
    val4_offset = int(np.flatnonzero(val4_mask)[0])
    baseline.assert_disjoint_searches(tr4_df, val4_df, "d0-3_vs_d4")

    val4_df = val4_df.merge(ens4[["search_id", "item_id", "score"]].rename(columns={"score": "ens_score"}), on=["search_id", "item_id"], how="left")
    val4_df = val4_df.merge(res4[["search_id", "item_id", "score"]].rename(columns={"score": "res_score"}), on=["search_id", "item_id"], how="left")
    val4_df = val4_df.merge(prev_res4[["search_id", "item_id", "score"]].rename(columns={"score": "prev_res_score"}), on=["search_id", "item_id"], how="left")
    ens4_z = s1.zscore_by_group(val4_df["search_id"], val4_df["ens_score"].to_numpy(dtype=np.float64))
    res4_z = s1.zscore_by_group(val4_df["search_id"], val4_df["res_score"].to_numpy(dtype=np.float64))
    prev_res4_z = s1.zscore_by_group(val4_df["search_id"], val4_df["prev_res_score"].to_numpy(dtype=np.float64))

    _, hyb4_preds, hist4 = train_and_eval_stage2(
        tag="HYB D03->D4",
        tr_df=tr4_df, tr_offset=tr4_offset,
        val_df=val4_df, val_offset=val4_offset,
        flat_ids=flat_ids, off=off, pad_id=pad_id,
        ens_z=ens4_z, res_z=res4_z, prev_res_z=prev_res4_z,
        epochs=frozen_ep, spb=12, eval_every_frac=0.0,
        ckpt_dir=RUN_DIR / "checkpoints" / "hyb_d03", t0=t0, seed=42,
    )
    del tr4_df
    gc.collect()

    val4_df[["search_id", "item_id"]].assign(score=hyb4_preds).to_csv(RUN_DIR / "artifacts" / "hyb_val4_solo.csv", index=False)
    hyb4_z = s1.zscore_by_group(val4_df["search_id"], hyb4_preds)
    if blend_mode == "solo":
        val4_df["final_blend"] = hyb4_z
    else:
        val4_df["final_blend"] = (1.0 - frozen_w_res) * res4_z + frozen_w_res * hyb4_z
    val4_df[["search_id", "item_id", "final_blend"]].rename(columns={"final_blend": "score"}).to_csv(
        RUN_DIR / "val_day4_predictions.csv", index=False
    )

    boot4_res = s1.paired_bootstrap(s1.per_search_ndcg(val4_df, "final_blend"), s1.per_search_ndcg(val4_df, "res_score"))
    boot4_prev = s1.paired_bootstrap(s1.per_search_ndcg(val4_df, "final_blend"), s1.per_search_ndcg(val4_df, "prev_res_score"))
    boot4_ens = s1.paired_bootstrap(s1.per_search_ndcg(val4_df, "final_blend"), s1.per_search_ndcg(val4_df, "ens_score"))
    log(f"D4 Confirmation: solo={hist4[-1]['solo']:.6f}, final={boot4_res['mean_new']:.6f} "
        f"(vs s1res {boot4_res['mean_diff']:+.6f} p={boot4_res['p_new_gt_base']:.3f} | vs prev_res {boot4_prev['mean_diff']:+.6f})", t0)

    summary = {
        "model": f"HybridSetRanker({MODEL_NAME}, freeze=6, sem_nbr, lambda+listwise, pctr_res)",
        "frozen_ep": frozen_ep,
        "blend_mode": blend_mode,
        "frozen_w_res": frozen_w_res,
        "d3_solo": best_h3["solo"],
        "d3_final": boot3_res["mean_new"],
        "d3_s1res_ref": REF_RES_D3,
        "d4_solo": hist4[-1]["solo"],
        "d4_final": boot4_res["mean_new"],
        "d4_s1res_ref": REF_RES_D4,
        "boot3_s1res": boot3_res,
        "boot4_s1res": boot4_res,
        "boot3_prev_res": boot3_prev,
        "boot4_prev_res": boot4_prev,
        "boot3_ens": boot3_ens,
        "boot4_ens": boot4_ens,
        "hist3": hist3,
        "hist4": hist4,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (RUN_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sync_to_drive(summary, t0)


if __name__ == "__main__":
    main()
