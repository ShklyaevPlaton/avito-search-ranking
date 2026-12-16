#!/usr/bin/env python3
"""Stage 3: Extract leak-free zero-shot mmarco-mMiniLMv2 Cross-Encoder & semantic-neighbor
features + CorpusText TF-IDF/Char-LSA features, then train LGBM CrossEntropy & LambdaRank
and evaluate complementarity with Stage 2 HybridSetRanker + Stage 1 + base_ensemble.
"""

from __future__ import annotations

import os

import gc
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lightgbm import LGBMRanker, LGBMRegressor
from transformers import AutoModelForSequenceClassification, AutoTokenizer

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
DATA_DIR = WORK_ROOT / "data"
S1_RUN = WORK_ROOT / "runs" / "20261216_1700_gpu_cross_enc"
S2_RUN = WORK_ROOT / "runs" / "20261216_1748_hybrid_trf"
RUN_DIR = WORK_ROOT / "runs" / "20261216_1820_lgbm_ce"
DRIVE_DIR = Path(os.environ.get("AVITO_BACKUP_ROOT", "/content/drive/MyDrive/ranking_agent/runs")) / '20261216_1820_lgbm_ce'
CACHE_DIR = RUN_DIR / "cache"

sys.path.insert(0, str(WORK_ROOT))
sys.path.insert(0, str(WORK_ROOT / "base_ensemble" / "src"))
sys.path.insert(0, str(S1_RUN / "src"))
sys.path.insert(0, str(S2_RUN / "src"))

import run_ranking as baseline
import run_ranking_v2 as v2
import run_stage1_ce as s1
import run_stage2_hybrid as s2
from corpus_text import CorpusText

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REF_S2_D3 = 0.305833204
REF_S2_D4 = 0.308527668


def log(msg: str, t0: float) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts} | +{time.monotonic()-t0:6.1f}s] {msg}", flush=True)


@torch.no_grad()
def extract_zs_ce_and_sem(df: pd.DataFrame, tok_path: Path, out_pq: Path, pad_id: int, t0: float) -> pd.DataFrame:
    if out_pq.is_file():
        log(f"Loading cached {out_pq.name}", t0)
        return pd.read_parquet(out_pq)

    z = np.load(tok_path)
    flat_ids, off = z["ids"], z["off"]
    assert len(df) == len(off) - 1, f"Mismatch: {len(df)} vs {len(off)-1}"

    sids = df["search_id"].to_numpy()
    change = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    ptr = np.concatenate([[0], change, [len(df)]]).astype(np.int32)
    n_groups = len(ptr) - 1
    groups = [np.arange(ptr[g], ptr[g + 1], dtype=np.int32) for g in range(n_groups)]
    g_maxlen = np.array([int((off[g + 1] - off[g]).max()) for g in groups], dtype=np.int32)
    order = np.argsort(g_maxlen, kind="mergesort")

    raw_comp = np.column_stack([
        df["pctr_logit"].to_numpy(dtype=np.float32),
        df["log_price"].to_numpy(dtype=np.float32),
        df["log_age"].to_numpy(dtype=np.float32),
    ]).astype(np.float32)

    out = np.zeros((len(df), 6), dtype=np.float32)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).cuda().eval()
    spb = 20
    for i in range(0, n_groups, spb):
        gb = order[i : i + spb]
        idx = np.concatenate([groups[g] for g in gb])
        glens = [len(groups[g]) for g in gb]
        ids, mask = s1.pad_from_flat(flat_ids, off, idx, pad_id)
        ids = ids.cuda(non_blocking=True)
        mask = mask.cuda(non_blocking=True)
        rc = torch.from_numpy(raw_comp[idx]).cuda(non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            seq_out = model.roberta(input_ids=ids, attention_mask=mask).last_hidden_state
            ce_logit = model.classifier(seq_out).squeeze(-1).float()
            cls_vec = seq_out[:, 0, :]
            m = mask.unsqueeze(-1).to(seq_out.dtype)
            mean_vec = (seq_out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            txt_norm = F.normalize(torch.cat([cls_vec, mean_vec], dim=1).float(), p=2, dim=1)

        batch_out = np.empty((len(idx), 6), dtype=np.float32)
        p = 0
        for gl in glens:
            batch_out[p : p + gl, 0] = ce_logit[p : p + gl].cpu().numpy()
            if gl > 1:
                tn = txt_norm[p : p + gl]
                sim = tn @ tn.t()
                eye = torch.eye(gl, dtype=torch.bool, device=sim.device)
                sim_other = sim.masked_fill(eye, -1e4)
                attn = F.softmax(sim_other / 0.25, dim=1)
                nbr_cnt = torch.sigmoid((sim_other - 0.78) / 0.08).sum(dim=1) / max(1.0, float(gl - 1))
                max_sim = sim_other.max(dim=1).values
                rc_g = rc[p : p + gl]
                diff_rc = rc_g - (attn @ rc_g)
                batch_out[p : p + gl, 1] = nbr_cnt.cpu().numpy()
                batch_out[p : p + gl, 2] = max_sim.cpu().numpy()
                batch_out[p : p + gl, 3] = diff_rc[:, 1].cpu().numpy()  # price_vs_sem
                batch_out[p : p + gl, 4] = diff_rc[:, 2].cpu().numpy()  # age_vs_sem
                batch_out[p : p + gl, 5] = diff_rc[:, 0].cpu().numpy()  # pctr_vs_sem
            p += gl
        out[idx] = batch_out

    del model
    torch.cuda.empty_cache()

    ce_df = pd.DataFrame(out, columns=[
        "zs_ce_logit", "zs_sem_nbr_cnt", "zs_sem_max_sim",
        "zs_price_vs_sem", "zs_age_vs_sem", "zs_pctr_vs_sem",
    ])
    g = df["search_id"].to_numpy()
    s_ce = ce_df["zs_ce_logit"]
    sg = s_ce.groupby(g, sort=False)
    ce_df["zs_ce_z"] = ((s_ce - sg.transform("mean")) / np.maximum(sg.transform("std").fillna(0.0), 1e-3)).astype("float32")
    ce_df["zs_ce_rank"] = sg.rank(pct=True).astype("float32")
    ce_df["zs_ce_vs_max"] = (s_ce - sg.transform("max")).astype("float32")
    ce_df["zs_ce_x_pctr"] = (ce_df["zs_ce_z"] * df["pctr_logit_z"].to_numpy(dtype=np.float32)).astype("float32")

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    ce_df.to_parquet(out_pq, index=False)
    log(f"Extracted & saved {out_pq.name} ({len(ce_df):,} rows)", t0)
    return ce_df


def build_corpus_features(tr_df: pd.DataFrame, te_df: pd.DataFrame, t0: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_pq = CACHE_DIR / "train_corpus.parquet"
    te_pq = CACHE_DIR / "test_corpus.parquet"
    if tr_pq.is_file() and te_pq.is_file():
        log("Loading cached CorpusText features...", t0)
        return pd.read_parquet(tr_pq), pd.read_parquet(te_pq)

    ct = CorpusText().fit(DATA_DIR / "train.csv.gz")

    def compute_for_keys(csv_path: Path, target_df: pd.DataFrame, is_train: bool) -> pd.DataFrame:
        cols = ["search_id", "item_id", "query", "title"]
        raw = pd.read_csv(csv_path, usecols=cols, dtype={"search_id": "string", "item_id": "string"})
        aligned = target_df[["search_id", "item_id"]].merge(raw, on=["search_id", "item_id"], how="left", validate="one_to_one")
        del raw
        gc.collect()
        feats = ct(aligned["query"], aligned["title"])
        cdf = pd.DataFrame(feats)
        g = target_df["search_id"].to_numpy()
        for col in ("corpus_word_cosine", "corpus_char_cosine", "corpus_char_lsa", "corpus_stem_coverage"):
            s = cdf[col].astype("float32")
            sg = s.groupby(g, sort=False)
            cdf[f"{col}_rank"] = sg.rank(pct=True).astype("float32")
            cdf[f"{col}_z"] = ((s - sg.transform("mean")) / np.maximum(sg.transform("std").fillna(0.0), 1e-3)).astype("float32")
        return cdf

    tr_c = compute_for_keys(DATA_DIR / "train.csv.gz", tr_df, True)
    tr_c.to_parquet(tr_pq, index=False)
    te_c = compute_for_keys(DATA_DIR / "test.csv.gz", te_df, False)
    te_c.to_parquet(te_pq, index=False)
    log(f"Saved CorpusText caches: train={tr_c.shape}, test={te_c.shape}", t0)
    return tr_c, te_c


def prepare_split_frames(fit_df: pd.DataFrame, apply_df: pd.DataFrame, logger, tag: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    ctx_tr, ctx_ap = s2.add_catloc_context(fit_df, apply_df)
    ctx_names = [
        "lp_vs_cat", "lp_vs_catloc", "la_vs_cat", "la_vs_catloc", "pc_vs_cat", "pc_vs_catloc",
        "loc_pop", "catloc_pop", "loc_pop_z",
    ]
    for j, cname in enumerate(ctx_names):
        fit_df[cname] = ctx_tr[:, j]
        apply_df[cname] = ctx_ap[:, j]
    tr_c, [ap_c], _ = baseline.encode_categories(fit_df["category"], [apply_df["category"]], logger, tag)
    fit_df["category"] = tr_c
    apply_df["category"] = ap_c
    drop_cols = {"search_id", "item_id", "day", "target", "location_id"}
    cols = [c for c in fit_df.columns if c not in drop_cols]
    return cols, fit_df, apply_df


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
        "# Run State — 20261216_1820_lgbm_ce",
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
    log(f"Synced {len(verified)+1} files to Drive.", t0)


def main() -> None:
    t0 = time.monotonic()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "artifacts").mkdir(exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger = baseline.RunLogger(RUN_DIR / "logs" / "lgbm_ce.log", t0)

    tr_df = pd.read_parquet(S2_RUN / "cache" / "train_act_tab.parquet")
    te_df = pd.read_parquet(S2_RUN / "cache" / "test_all_tab.parquet")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    tr_zs = extract_zs_ce_and_sem(tr_df, S1_RUN / "cache" / "train_act_mmarco_tok.npz", CACHE_DIR / "train_zs_ce.parquet", pad_id, t0)
    te_zs = extract_zs_ce_and_sem(te_df, S2_RUN / "cache" / "test_mmarco_tok.npz", CACHE_DIR / "test_zs_ce.parquet", pad_id, t0)

    tr_corp, te_corp = build_corpus_features(tr_df, te_df, t0)
    del te_df, te_zs, te_corp
    gc.collect()

    for c in tr_zs.columns:
        tr_df[c] = tr_zs[c].to_numpy(dtype=np.float32)
    for c in tr_corp.columns:
        tr_df[c] = tr_corp[c].to_numpy(dtype=np.float32)
    del tr_zs, tr_corp
    gc.collect()
    log(f"Full Stage 3 train feature table: {tr_df.shape}", t0)

    s2_d3 = pd.read_csv(S2_RUN / "val_day3_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    s2_d4 = pd.read_csv(S2_RUN / "val_day4_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    hyb_d3 = pd.read_csv(S2_RUN / "artifacts" / "hyb_val3_solo.csv", dtype={"search_id": "string", "item_id": "string"})
    hyb_d4 = pd.read_csv(S2_RUN / "artifacts" / "hyb_val4_solo.csv", dtype={"search_id": "string", "item_id": "string"})
    s1_d3 = pd.read_csv(S1_RUN / "val_day3_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    s1_d4 = pd.read_csv(S1_RUN / "val_day4_predictions.csv", dtype={"search_id": "string", "item_id": "string"})

    ce_params = dict(baseline.LGBM_PARAMS)
    ce_params.pop("label_gain")
    ce_params.pop("lambdarank_truncation_level")
    ce_params.update(
        objective="cross_entropy", metric="cross_entropy", n_estimators=800,
        learning_rate=0.04, num_leaves=63, min_child_samples=120,
        colsample_bytree=0.7, reg_lambda=3.0, n_jobs=2,
    )
    lr_params = dict(baseline.LGBM_PARAMS)
    lr_params.update(
        n_estimators=800, learning_rate=0.04, num_leaves=47, min_child_samples=120,
        colsample_bytree=0.7, reg_lambda=3.0, n_jobs=2,
    )

    # ---------------- DAY 3 ----------------
    fit3 = tr_df.loc[tr_df["day"].isin([0, 1, 2])].reset_index(drop=True)
    val3 = tr_df.loc[tr_df["day"] == 3].reset_index(drop=True)
    baseline.assert_disjoint_searches(fit3, val3, "d0-2_vs_d3")
    cols, fit3, val3 = prepare_split_frames(fit3, val3, logger, "d3")

    y_fit3 = v2.normalized_gain(fit3)
    y_val3 = v2.normalized_gain(val3)
    m_ce3 = LGBMRegressor(**ce_params)
    m_ce3.fit(fit3[cols], y_fit3, eval_set=[(val3[cols], y_val3)], categorical_feature=["category"],
              callbacks=[lgb.early_stopping(60, verbose=False)])
    it_ce = int(m_ce3.best_iteration_)
    p_ce3 = m_ce3.predict(val3[cols], num_iteration=it_ce)
    m_ce3.booster_.save_model(str(RUN_DIR / "artifacts" / "lgbm_ce_d02.txt"))

    y_fit3_rel = fit3["target"].map(baseline.TARGET_MAP).to_numpy(dtype=np.int32)
    y_val3_rel = val3["target"].map(baseline.TARGET_MAP).to_numpy(dtype=np.int32)
    grp_fit3 = fit3.groupby("search_id", sort=False).size().to_numpy()
    grp_val3 = val3.groupby("search_id", sort=False).size().to_numpy()
    m_lr3 = LGBMRanker(**lr_params)
    m_lr3.fit(fit3[cols], y_fit3_rel, group=grp_fit3, eval_set=[(val3[cols], y_val3_rel)],
              eval_group=[grp_val3], eval_at=[10], categorical_feature=["category"],
              callbacks=[lgb.early_stopping(60, verbose=False)])
    it_lr = int(m_lr3.best_iteration_)
    p_lr3 = m_lr3.predict(val3[cols], num_iteration=it_lr)
    m_lr3.booster_.save_model(str(RUN_DIR / "artifacts" / "lgbm_lr_d02.txt"))

    eval3 = val3[["search_id", "item_id", "target"]].copy()
    eval3["ce"] = p_ce3
    eval3["lr"] = p_lr3
    ce_solo3, _ = baseline.evaluate_ndcg_at_k(eval3, "ce")
    lr_solo3, _ = baseline.evaluate_ndcg_at_k(eval3, "lr")

    ce3_z = s1.zscore_by_group(eval3["search_id"], np.log(np.clip(p_ce3, 1e-6, 1.0 - 1e-6)))
    lr3_z = s1.zscore_by_group(eval3["search_id"], p_lr3)
    eval3["lgbm_mix"] = 0.65 * ce3_z + 0.35 * lr3_z
    mix_solo3, _ = baseline.evaluate_ndcg_at_k(eval3, "lgbm_mix")
    log(f"D3 LGBM: it_ce={it_ce} (solo={ce_solo3:.6f}) | it_lr={it_lr} (solo={lr_solo3:.6f}) | mix={mix_solo3:.6f}", t0)

    eval3 = eval3.merge(s2_d3.rename(columns={"score": "s2"}), on=["search_id", "item_id"], how="left")
    eval3 = eval3.merge(hyb_d3.rename(columns={"score": "hyb"}), on=["search_id", "item_id"], how="left")
    eval3 = eval3.merge(s1_d3.rename(columns={"score": "s1"}), on=["search_id", "item_id"], how="left")
    s2_3_z = s1.zscore_by_group(eval3["search_id"], eval3["s2"].to_numpy())
    hyb_3_z = s1.zscore_by_group(eval3["search_id"], eval3["hyb"].to_numpy())
    s1_3_z = s1.zscore_by_group(eval3["search_id"], eval3["s1"].to_numpy())
    lgbm_3_z = s1.zscore_by_group(eval3["search_id"], eval3["lgbm_mix"].to_numpy())

    best_d3, best_w = -1.0, 0.0
    for w in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        eval3["b"] = (1.0 - w) * s2_3_z + w * lgbm_3_z
        sc, _ = baseline.evaluate_ndcg_at_k(eval3, "b")
        if sc > best_d3:
            best_d3, best_w = sc, w
    eval3["b_sel"] = (1.0 - best_w) * s2_3_z + best_w * lgbm_3_z

    # Also check direct (s1, hyb, lgbm) 3-way
    best_3d3, best_3w = -1.0, None
    for w_h in (0.25, 0.30, 0.35, 0.40):
        for w_l in (0.10, 0.15, 0.20, 0.25, 0.30):
            w_s = round(1.0 - w_h - w_l, 2)
            if w_s < 0.2:
                continue
            eval3["b3"] = w_s * s1_3_z + w_h * hyb_3_z + w_l * lgbm_3_z
            sc3, _ = baseline.evaluate_ndcg_at_k(eval3, "b3")
            if sc3 > best_3d3:
                best_3d3, best_3w = sc3, {"w_s1": w_s, "w_hyb": w_h, "w_lgbm": w_l}

    log(f"D3 Blend vs S2(0.305833): +lgbm={best_d3:.6f} (w={best_w}) | 3way={best_3d3:.6f} ({best_3w})", t0)
    eval3[["search_id", "item_id", "lgbm_mix"]].rename(columns={"lgbm_mix": "score"}).to_csv(RUN_DIR / "artifacts" / "lgbm_val3_solo.csv", index=False)
    eval3[["search_id", "item_id", "b_sel"]].rename(columns={"b_sel": "score"}).to_csv(RUN_DIR / "val_day3_predictions.csv", index=False)
    boot3 = s1.paired_bootstrap(s1.per_search_ndcg(eval3, "b_sel"), s1.per_search_ndcg(eval3, "s2"))
    del fit3, val3
    gc.collect()

    # ---------------- DAY 4 ----------------
    fit4 = tr_df.loc[tr_df["day"].isin([0, 1, 2, 3])].reset_index(drop=True)
    val4 = tr_df.loc[tr_df["day"] == 4].reset_index(drop=True)
    baseline.assert_disjoint_searches(fit4, val4, "d0-3_vs_d4")
    cols4, fit4, val4 = prepare_split_frames(fit4, val4, logger, "d4")

    ce4_p = dict(ce_params, n_estimators=it_ce)
    m_ce4 = LGBMRegressor(**ce4_p)
    m_ce4.fit(fit4[cols4], v2.normalized_gain(fit4), categorical_feature=["category"])
    p_ce4 = m_ce4.predict(val4[cols4])
    m_ce4.booster_.save_model(str(RUN_DIR / "artifacts" / "lgbm_ce_d03.txt"))

    lr4_p = dict(lr_params, n_estimators=it_lr)
    m_lr4 = LGBMRanker(**lr4_p)
    m_lr4.fit(fit4[cols4], fit4["target"].map(baseline.TARGET_MAP).to_numpy(dtype=np.int32),
              group=fit4.groupby("search_id", sort=False).size().to_numpy(), categorical_feature=["category"])
    p_lr4 = m_lr4.predict(val4[cols4])
    m_lr4.booster_.save_model(str(RUN_DIR / "artifacts" / "lgbm_lr_d03.txt"))

    eval4 = val4[["search_id", "item_id", "target"]].copy()
    eval4["ce"] = p_ce4
    eval4["lr"] = p_lr4
    ce_solo4, _ = baseline.evaluate_ndcg_at_k(eval4, "ce")
    lr_solo4, _ = baseline.evaluate_ndcg_at_k(eval4, "lr")
    ce4_z = s1.zscore_by_group(eval4["search_id"], np.log(np.clip(p_ce4, 1e-6, 1.0 - 1e-6)))
    lr4_z = s1.zscore_by_group(eval4["search_id"], p_lr4)
    eval4["lgbm_mix"] = 0.65 * ce4_z + 0.35 * lr4_z
    mix_solo4, _ = baseline.evaluate_ndcg_at_k(eval4, "lgbm_mix")
    log(f"D4 LGBM: ce_solo={ce_solo4:.6f} | lr_solo={lr_solo4:.6f} | mix={mix_solo4:.6f}", t0)

    eval4 = eval4.merge(s2_d4.rename(columns={"score": "s2"}), on=["search_id", "item_id"], how="left")
    eval4 = eval4.merge(hyb_d4.rename(columns={"score": "hyb"}), on=["search_id", "item_id"], how="left")
    eval4 = eval4.merge(s1_d4.rename(columns={"score": "s1"}), on=["search_id", "item_id"], how="left")
    s2_4_z = s1.zscore_by_group(eval4["search_id"], eval4["s2"].to_numpy())
    hyb_4_z = s1.zscore_by_group(eval4["search_id"], eval4["hyb"].to_numpy())
    s1_4_z = s1.zscore_by_group(eval4["search_id"], eval4["s1"].to_numpy())
    lgbm_4_z = s1.zscore_by_group(eval4["search_id"], eval4["lgbm_mix"].to_numpy())

    eval4["b_sel"] = (1.0 - best_w) * s2_4_z + best_w * lgbm_4_z
    eval4["b3"] = best_3w["w_s1"] * s1_4_z + best_3w["w_hyb"] * hyb_4_z + best_3w["w_lgbm"] * lgbm_4_z
    d4_sel, _ = baseline.evaluate_ndcg_at_k(eval4, "b_sel")
    d4_3w, _ = baseline.evaluate_ndcg_at_k(eval4, "b3")
    boot4 = s1.paired_bootstrap(s1.per_search_ndcg(eval4, "b_sel"), s1.per_search_ndcg(eval4, "s2"))
    log(f"D4 Blend vs S2(0.308528): +lgbm={d4_sel:.6f} (diff={boot4['mean_diff']:+.6f}, p={boot4['p_new_gt_base']:.3f}) | 3way={d4_3w:.6f}", t0)

    eval4[["search_id", "item_id", "lgbm_mix"]].rename(columns={"lgbm_mix": "score"}).to_csv(RUN_DIR / "artifacts" / "lgbm_val4_solo.csv", index=False)
    eval4[["search_id", "item_id", "b_sel"]].rename(columns={"b_sel": "score"}).to_csv(RUN_DIR / "val_day4_predictions.csv", index=False)

    summary = {
        "it_ce": it_ce, "it_lr": it_lr,
        "d3_ce_solo": ce_solo3, "d3_lr_solo": lr_solo3, "d3_lgbm_mix": mix_solo3,
        "d4_ce_solo": ce_solo4, "d4_lr_solo": lr_solo4, "d4_lgbm_mix": mix_solo4,
        "best_w_lgbm": best_w, "d3_blend": best_d3, "d4_blend": d4_sel,
        "best_3w": best_3w, "d3_3way": best_3d3, "d4_3way": d4_3w,
        "boot3_vs_s2": boot3, "boot4_vs_s2": boot4,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    (RUN_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sync_to_drive(summary, t0)


if __name__ == "__main__":
    main()
