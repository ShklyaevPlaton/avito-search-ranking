#!/usr/bin/env python3
"""Final 0-4 training, test inference, blending, key verification, and Stepik packaging.
Produces up to 3 genuinely distinct, verified submissions in separate directories:
1. best_hybrid_ensemble: 0.70 * z(0.85 * z(prev_res) + 0.15 * z(s1_ce)) + 0.30 * z(hyb_2seed)
2. alt_ens_hybrid:       0.60 * z(base_ensemble) + 0.40 * z(hyb_2seed)
3. solo_hybrid_2seed:    0.50 * z(hyb_s42) + 0.50 * z(hyb_s123)
"""

from __future__ import annotations

import os

import gc
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

WORK_ROOT = Path(os.environ.get("AVITO_WORK_ROOT", "/content/ranking_agent"))
DATA_DIR = WORK_ROOT / "data"
S1_RUN = WORK_ROOT / "runs" / "20261216_1700_gpu_cross_enc"
S2_RUN = WORK_ROOT / "runs" / "20261216_1748_hybrid_trf"
PREV_RES_RUN = WORK_ROOT / "runs" / "20261216_1415_emb_rerank"
RUN_DIR = WORK_ROOT / "runs" / "20261216_1900_final_ensemble"
DRIVE_DIR = Path(os.environ.get("AVITO_BACKUP_ROOT", "/content/drive/MyDrive/ranking_agent/runs")) / '20261216_1900_final_ensemble'

sys.path.insert(0, str(WORK_ROOT))
sys.path.insert(0, str(S1_RUN / "src"))
sys.path.insert(0, str(S2_RUN / "src"))

import run_ranking as baseline
import run_stage1_ce as s1
import run_stage2_hybrid as s2


def log(msg: str, t0: float) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts} | +{time.monotonic()-t0:6.1f}s] {msg}", flush=True)


def fit_s1_ce_04_and_predict_test(tr_act_df: pd.DataFrame, te_df: pd.DataFrame, pad_id: int, t0: float) -> np.ndarray:
    out_csv = RUN_DIR / "artifacts" / "ce_test_solo.csv"
    if out_csv.is_file():
        log("Loading existing ce_test_solo.csv...", t0)
        p = pd.read_csv(out_csv, dtype={"search_id": "string", "item_id": "string"})
        m = te_df[["search_id", "item_id"]].merge(p, on=["search_id", "item_id"], how="left", validate="one_to_one")
        assert m["score"].notna().all()
        return m["score"].to_numpy(dtype=np.float32)

    # Load raw query/title only to compute word_jacc for hard negative sampling
    raw_qt = pd.read_csv(
        DATA_DIR / "train.csv.gz",
        usecols=["search_id", "item_id", "query", "title"],
        dtype={"search_id": "string", "item_id": "string"},
    )
    qt = tr_act_df[["search_id", "item_id", "target", "pctr"]].merge(raw_qt, on=["search_id", "item_id"], how="left", validate="one_to_one")
    del raw_qt
    gc.collect()
    qt["word_jacc"] = s1.fast_jaccard(qt["query"].fillna("").astype(str).to_numpy(), qt["title"].fillna("").astype(str).to_numpy())
    qt.drop(columns=["query", "title"], inplace=True)

    z_tr = np.load(S1_RUN / "cache" / "train_act_mmarco_tok.npz")
    tr_ids, tr_off = z_tr["ids"], z_tr["off"]

    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)
    _, sel_groups, sel_weights = s1.sample_hard_search_groups(qt, max_items=20, seed=42)
    del qt
    gc.collect()

    n_groups = len(sel_groups)
    g_maxlen = np.array([int((tr_off[g + 1] - tr_off[g]).max()) for g in sel_groups], dtype=np.float32)
    log(f"[S1-CE 0-4] Train groups={n_groups:,}, sampled rows={sum(len(g) for g in sel_groups):,}", t0)

    model = AutoModelForSequenceClassification.from_pretrained(s1.MODEL_NAME, num_labels=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-5, weight_decay=0.01)
    steps_per_ep = math.ceil(n_groups / 12)
    total_steps = max(1, int(round(steps_per_ep * 0.5)))  # Frozen ep=0.50 from D3
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    noisy_len = g_maxlen + rng.uniform(0.0, 6.0, size=n_groups).astype(np.float32)
    sorted_g = np.argsort(noisy_len, kind="mergesort")
    batches = [sorted_g[i : i + 12] for i in range(0, n_groups, 12)]
    b_perm = rng.permutation(len(batches))

    step = 0
    for b_i in b_perm:
        if step >= total_steps:
            break
        gb = batches[b_i]
        batch_row_idx = np.concatenate([sel_groups[g] for g in gb])
        glens = [len(sel_groups[g]) for g in gb]
        bw = [sel_weights[g] for g in gb]

        ids, mask = s1.pad_from_flat(tr_ids, tr_off, batch_row_idx, pad_id)
        ids, mask = ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
            loss = 0.0
            p = 0
            for gl, w_np in zip(glens, bw):
                w_t = torch.from_numpy(w_np).cuda(non_blocking=True)
                loss = loss - torch.sum(w_t * F.log_softmax(logits[p : p + gl].float(), dim=0))
                p += gl
            loss = loss / len(glens)
        old_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            sched.step()
        step += 1

    ckpt = RUN_DIR / "checkpoints" / "ce_d04"
    ckpt.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt)
    log(f"[S1-CE 0-4] Trained {step} steps. Predicting {len(te_df):,} test rows...", t0)

    z_te = np.load(S2_RUN / "cache" / "test_mmarco_tok.npz")
    te_ids, te_off = z_te["ids"], z_te["off"]
    assert len(te_df) == len(te_off) - 1
    preds = s1.predict_flat(model, te_ids, te_off, np.arange(len(te_df), dtype=np.int32), pad_id, batch_size=512)
    te_df[["search_id", "item_id"]].assign(score=preds).to_csv(out_csv, index=False)

    del model, opt, sched, scaler, z_tr, z_te
    torch.cuda.empty_cache()
    gc.collect()
    log(f"[S1-CE 0-4] Saved {out_csv.name}", t0)
    return preds


def fit_hybrid_04_and_predict_test(tr_df: pd.DataFrame, te_df: pd.DataFrame, pad_id: int, seed: int, t0: float) -> np.ndarray:
    out_csv = RUN_DIR / "artifacts" / f"hyb_test_solo_s{seed}.csv"
    if out_csv.is_file():
        log(f"Loading existing {out_csv.name}...", t0)
        p = pd.read_csv(out_csv, dtype={"search_id": "string", "item_id": "string"})
        m = te_df[["search_id", "item_id"]].merge(p, on=["search_id", "item_id"], how="left", validate="one_to_one")
        assert m["score"].notna().all()
        return m["score"].to_numpy(dtype=np.float32)

    z_tr = np.load(S1_RUN / "cache" / "train_act_mmarco_tok.npz")
    tr_ids, tr_off = z_tr["ids"], z_tr["off"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    tr_tab, te_tab, tr_rc, te_rc, tr_cat, te_cat, tr_loc, te_loc, meta = s2.build_tabular_arrays(tr_df, te_df)
    tr_loc_g, tr_tok_g, tr_w_g, tr_t_g, tr_idcg = s2.group_layout(tr_df, 0)
    te_loc_g, te_tok_g, _, _, _ = s2.group_layout(te_df, 0)

    n_groups = len(tr_loc_g)
    g_maxlen = np.array([int((tr_off[g + 1] - tr_off[g]).max()) for g in tr_tok_g], dtype=np.float32)
    log(f"[HYB 0-4 s{seed}] Whole searches={n_groups:,}, rows={len(tr_df):,}, tab_dim={meta['tab_dim']}", t0)

    model = s2.HybridSetRanker(s2.MODEL_NAME, meta["tab_dim"], meta["n_cats"], meta["n_locs"], freeze_layers=6).cuda()
    trf_params = [p for p in model.ce.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("ce.") and p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": trf_params, "lr": 2.5e-5, "weight_decay": 0.01},
        {"params": head_params, "lr": 8e-4, "weight_decay": 0.02},
    ])

    steps_per_ep = math.ceil(n_groups / 12)
    total_steps = steps_per_ep  # Frozen ep=1.00 from D3
    warmup_steps = max(1, int(0.06 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    noisy_len = g_maxlen + rng.uniform(0.0, 5.0, size=n_groups).astype(np.float32)
    sorted_g = np.argsort(noisy_len, kind="mergesort")
    batches = [sorted_g[i : i + 12] for i in range(0, n_groups, 12)]
    b_perm = rng.permutation(len(batches))

    step = 0
    loss_acc = 0.0
    for b_i in b_perm:
        gb = batches[b_i]
        loc_idx = np.concatenate([tr_loc_g[g] for g in gb])
        tok_idx = np.concatenate([tr_tok_g[g] for g in gb])
        glens = [len(tr_loc_g[g]) for g in gb]
        w_list = [tr_w_g[g] for g in gb]
        idcg_list = [tr_idcg[g] for g in gb]
        t_arr = np.concatenate([tr_t_g[g] for g in gb])

        ids, mask = s1.pad_from_flat(tr_ids, tr_off, tok_idx, pad_id)
        ids, mask = ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)
        tx = torch.from_numpy(tr_tab[loc_idx]).cuda(non_blocking=True)
        rc = torch.from_numpy(tr_rc[loc_idx]).cuda(non_blocking=True)
        ci = torch.from_numpy(tr_cat[loc_idx]).cuda(non_blocking=True)
        li = torch.from_numpy(tr_loc[loc_idx]).cuda(non_blocking=True)
        y_t = torch.from_numpy(t_arr).cuda(non_blocking=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            r_log, c_log, k_log = model(ids, mask, tx, rc, ci, li, glens)
            r_f = r_log.float()
            loss_list, loss_lam, p = 0.0, 0.0, 0
            for gl, w_np, id_g in zip(glens, w_list, idcg_list):
                w_t = torch.from_numpy(w_np).cuda(non_blocking=True)
                seg_r = r_f[p : p + gl]
                loss_list = loss_list - torch.sum(w_t * F.log_softmax(seg_r, dim=0))
                loss_lam = loss_lam + s2.compute_lambda_loss(seg_r, y_t[p : p + gl], id_g)
                p += gl
            loss_list = loss_list / len(glens)
            loss_lam = loss_lam / len(glens)
            loss_aux = 0.12 * F.binary_cross_entropy_with_logits(c_log.float(), (y_t > 0).float()) + \
                       0.08 * F.binary_cross_entropy_with_logits(k_log.float(), (y_t == 3).float())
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
        if step % 500 == 0 or step == total_steps:
            log(f"[HYB 0-4 s{seed}] step={step}/{total_steps} | avg_loss={loss_acc/step:.4f}", t0)

    s2.save_trainable_ckpt(model, meta, RUN_DIR / "checkpoints" / f"hyb_d04_s{seed}")
    del z_tr, tr_tab, tr_rc, tr_cat, tr_loc
    gc.collect()

    z_te = np.load(S2_RUN / "cache" / "test_mmarco_tok.npz")
    te_ids, te_off = z_te["ids"], z_te["off"]
    assert len(te_df) == len(te_off) - 1
    preds = s2.predict_groups(model, te_ids, te_off, te_loc_g, te_tok_g, te_tab, te_rc, te_cat, te_loc, pad_id, spb=16)
    te_df[["search_id", "item_id"]].assign(score=preds).to_csv(out_csv, index=False)

    del model, opt, sched, scaler, z_te, te_tab, te_rc, te_cat, te_loc
    torch.cuda.empty_cache()
    gc.collect()
    log(f"[HYB 0-4 s{seed}] Saved {out_csv.name}", t0)
    return preds


def write_and_pack(variant_name: str, sub_keys: pd.DataFrame, te_keys: pd.DataFrame, scores: np.ndarray, t0: float) -> dict:
    vdir = RUN_DIR / variant_name
    vdir.mkdir(parents=True, exist_ok=True)
    assert np.isfinite(scores).all(), f"Non-finite scores in {variant_name}"
    pred_df = te_keys.assign(score=scores.astype(np.float64))
    aligned = sub_keys.merge(pred_df, on=["search_id", "item_id"], how="left", sort=False, validate="one_to_one")
    assert len(aligned) == 979632, f"Wrong length {len(aligned)}"
    assert aligned["score"].notna().all(), "Missing scores after merge!"
    assert not aligned.duplicated(["search_id", "item_id"]).any()

    csv_path = vdir / "submission.csv"
    txt_path = vdir / "submission-top10.txt"
    if txt_path.exists():
        txt_path.unlink()
    aligned.to_csv(csv_path, index=False)
    packer = DATA_DIR / "pack_submission.py"
    subprocess.run(
        [sys.executable, str(packer), str(csv_path), "--candidates", str(DATA_DIR / "test.csv.gz"), "--output", str(txt_path)],
        check=True,
    )
    lines = txt_path.read_text(encoding="ascii").splitlines()
    info = {
        "variant": variant_name,
        "rows": len(aligned),
        "header": lines[0],
        "fingerprint": lines[1],
        "txt_bytes": txt_path.stat().st_size,
        "csv_bytes": csv_path.stat().st_size,
    }
    log(f"Packed {variant_name}: {info['txt_bytes']:,} B, fp={info['fingerprint'][:16]}...", t0)
    return info


def main() -> None:
    t0 = time.monotonic()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "artifacts").mkdir(exist_ok=True)

    tr_df = pd.read_parquet(S2_RUN / "cache" / "train_act_tab.parquet")
    te_df = pd.read_parquet(S2_RUN / "cache" / "test_all_tab.parquet")
    tok = AutoTokenizer.from_pretrained(s2.MODEL_NAME)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1

    # 1. Stage 1 CE 0-4
    ce_te = fit_s1_ce_04_and_predict_test(tr_df, te_df, pad_id, t0)
    # 2. HybridSetRanker v1 seed=42 and seed=123 on 0-4
    hyb_s42 = fit_hybrid_04_and_predict_test(tr_df, te_df, pad_id, seed=42, t0=t0)
    hyb_s123 = fit_hybrid_04_and_predict_test(tr_df, te_df, pad_id, seed=123, t0=t0)

    del tr_df
    gc.collect()

    # Load base_ensemble & prev_res test predictions (read-only)
    ens_te = pd.read_csv(WORK_ROOT / "base_ensemble/predictions/test_ensemble.csv", dtype={"search_id": "string", "item_id": "string"})
    res_te = pd.read_csv(PREV_RES_RUN / "submission.csv", dtype={"search_id": "string", "item_id": "string"})
    sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["search_id", "item_id"],
                             dtype={"search_id": "string", "item_id": "string"}, keep_default_na=False)

    te_keys = te_df[["search_id", "item_id"]].copy()
    del te_df
    gc.collect()

    te_keys = te_keys.merge(ens_te.rename(columns={"score": "ens"}), on=["search_id", "item_id"], how="left", validate="one_to_one")
    te_keys = te_keys.merge(res_te.rename(columns={"score": "res"}), on=["search_id", "item_id"], how="left", validate="one_to_one")
    assert te_keys["ens"].notna().all() and te_keys["res"].notna().all()

    ens_z = s1.zscore_by_group(te_keys["search_id"], te_keys["ens"].to_numpy(dtype=np.float64))
    res_z = s1.zscore_by_group(te_keys["search_id"], te_keys["res"].to_numpy(dtype=np.float64))
    ce_z = s1.zscore_by_group(te_keys["search_id"], ce_te.astype(np.float64))
    h42_z = s1.zscore_by_group(te_keys["search_id"], hyb_s42.astype(np.float64))
    h123_z = s1.zscore_by_group(te_keys["search_id"], hyb_s123.astype(np.float64))

    hyb_2seed = 0.5 * h42_z + 0.5 * h123_z
    hyb_2seed_z = s1.zscore_by_group(te_keys["search_id"], hyb_2seed)
    s1res_z = s1.zscore_by_group(te_keys["search_id"], 0.85 * res_z + 0.15 * ce_z)

    v1_score = 0.70 * s1res_z + 0.30 * hyb_2seed_z
    v2_score = 0.70 * ens_z + 0.30 * hyb_2seed_z
    v3_score = hyb_2seed_z

    only_keys = te_keys[["search_id", "item_id"]]
    p1 = write_and_pack("best_hybrid_ensemble", sample_sub, only_keys, v1_score, t0)
    p2 = write_and_pack("alt_ens_hybrid", sample_sub, only_keys, v2_score, t0)
    p3 = write_and_pack("solo_hybrid_2seed", sample_sub, only_keys, v3_score, t0)
    assert p1["fingerprint"] == p2["fingerprint"] == p3["fingerprint"], "Fingerprint mismatch!"

    summary = {"variants": [p1, p2, p3], "elapsed_sec": round(time.monotonic() - t0, 1)}
    (RUN_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Sync all final files & checkpoints to Drive
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
    verified = []
    for src in sorted(RUN_DIR.rglob("*")):
        if src.is_dir():
            continue
        rel = src.relative_to(RUN_DIR)
        if rel.name == "STATE.md":
            continue
        dst = DRIVE_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if src.stat().st_size != dst.stat().st_size:
            raise IOError(f"Drive size mismatch: {dst}")
        verified.append(f"{rel} ({dst.stat().st_size:,} B)")

    lines = [
        "# Run State — 20261216_1900_final_ensemble",
        "",
        f"- **Updated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}",
        f"- **Confirmed Drive checkpoint:** `{DRIVE_DIR}`",
        "",
        "## Summary",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Verified Drive Files",
    ] + [f"- `{x}`" for x in verified] + [""]
    (RUN_DIR / "STATE.md").write_text("\n".join(lines), encoding="utf-8")
    shutil.copy2(RUN_DIR / "STATE.md", DRIVE_DIR / "STATE.md")
    log(f"ALL DONE! Synced {len(verified)+1} files to Drive in {time.monotonic()-t0:.1f}s.", t0)


if __name__ == "__main__":
    main()
