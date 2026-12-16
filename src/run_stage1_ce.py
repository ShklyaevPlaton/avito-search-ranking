#!/usr/bin/env python3
"""Stage 1: Full-scale Supervised Cross-Encoder (mmarco-mMiniLMv2-L12-H384-v1).
- Trains on Days 0-2 active searches (all positives + hard pctr/lexical + random negatives, max 20/search)
- Evaluates ALL candidates on Day 3 at 0.5, 1.0, 1.5, 2.0 epochs
- Freezes best epoch & blend weight on Day 3, refits on Days 0-3, evaluates ALL candidates on Day 4
- Saves tokenized cache & checkpoints locally, syncs predictions/metrics/code to Google Drive.
"""

from __future__ import annotations

import os

import gc
import json
import math
import re
import shutil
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
RUN_DIR = WORK_ROOT / "runs" / "20261216_1700_gpu_cross_enc"
DRIVE_DIR = Path(os.environ.get("AVITO_BACKUP_ROOT", "/content/drive/MyDrive/ranking_agent/runs")) / '20261216_1700_gpu_cross_enc'
CACHE_DIR = RUN_DIR / "cache"

sys.path.insert(0, str(WORK_ROOT))
import run_ranking as baseline

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MAX_LEN = 48
TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)
REF_ENS_D3 = 0.300841361
REF_ENS_D4 = 0.305505084
REF_RES_D3 = 0.303321849
REF_RES_D4 = 0.306222400


def log(msg: str, t0: float) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%SZ")
    print(f"[{ts} | +{time.monotonic()-t0:6.1f}s] {msg}", flush=True)


def fast_jaccard(queries: np.ndarray, titles: np.ndarray) -> np.ndarray:
    n = len(queries)
    out = np.zeros(n, dtype=np.float32)
    q_cache: dict[str, set[str]] = {}
    t_cache: dict[str, set[str]] = {}
    for i in range(n):
        qs = queries[i]
        qset = q_cache.get(qs)
        if qset is None:
            qset = set(TOKEN_RE.findall(qs.lower().replace("ё", "e")))
            if len(q_cache) < 200000:
                q_cache[qs] = qset
        ts = titles[i]
        tset = t_cache.get(ts)
        if tset is None:
            tset = set(TOKEN_RE.findall(ts.lower().replace("ё", "e")))
            if len(t_cache) < 400000:
                t_cache[ts] = tset
        if qset and tset:
            inter = len(qset & tset)
            if inter:
                out[i] = inter / len(qset | tset)
    return out


def tokenize_and_cache(df: pd.DataFrame, tokenizer, cache_path: Path, t0: float) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize (query, title) into compact flat uint16 array + int32 offsets."""
    if cache_path.is_file():
        log(f"Loading cached tokens from {cache_path.name}", t0)
        z = np.load(cache_path)
        return z["ids"], z["off"]

    qs = df["query"].fillna("").astype(str).tolist()
    ts = df["title"].fillna("").astype(str).tolist()
    n = len(qs)
    all_ids: list[list[int]] = []
    chunk = 50000
    for i in range(0, n, chunk):
        enc = tokenizer(qs[i : i + chunk], ts[i : i + chunk], truncation=True, max_length=MAX_LEN, padding=False)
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
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ids=flat, off=off)
    log(f"Tokenized & cached {n:,} pairs -> {cache_path.name} ({flat.nbytes/1e6:.1f} MB)", t0)
    return flat, off


def compute_idcg10_per_group(targets: np.ndarray, ptr: np.ndarray) -> np.ndarray:
    n_g = len(ptr) - 1
    idcg = np.zeros(n_g, dtype=np.float32)
    discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
    for g in range(n_g):
        s, e = ptr[g], ptr[g + 1]
        t = np.sort(targets[s:e])[::-1][:10]
        idcg[g] = float(np.sum(t * discounts[: len(t)]))
    return idcg


def sample_hard_search_groups(df: pd.DataFrame, max_items: int = 20, seed: int = 42) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Return selected row indices per group (all positives + hard pctr/jaccard + random negs),
    plus normalized listwise weights per group (using FULL-search IDCG@10!)."""
    rng = np.random.default_rng(seed)
    sids = df["search_id"].to_numpy()
    change = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    ptr = np.concatenate([[0], change, [len(df)]]).astype(np.int32)
    targets = df["target"].to_numpy(dtype=np.float32)
    pctr = df["pctr"].to_numpy(dtype=np.float32)
    jacc = df["word_jacc"].to_numpy(dtype=np.float32)
    idcg = compute_idcg10_per_group(targets, ptr)

    sel_groups: list[np.ndarray] = []
    sel_weights: list[np.ndarray] = []
    for g in range(len(ptr) - 1):
        s, e = int(ptr[g]), int(ptr[g + 1])
        m = e - s
        t_g = targets[s:e]
        w_full = t_g / idcg[g] if idcg[g] > 0 else np.zeros(m, dtype=np.float32)
        if m <= max_items:
            idx_local = np.arange(m, dtype=np.int32)
        else:
            pos_local = np.flatnonzero(t_g > 0).astype(np.int32)
            neg_local = np.flatnonzero(t_g == 0).astype(np.int32)
            need = max_items - len(pos_local)
            if need <= 0:
                idx_local = pos_local
            else:
                k_pctr = max(1, need // 3)
                k_jacc = max(1, need // 3)
                # Top hard by pctr
                order_p = neg_local[np.argsort(-pctr[s + neg_local], kind="mergesort")]
                pick_p = order_p[:k_pctr]
                chosen = set(pick_p.tolist())
                # Top hard by jaccard not yet chosen
                order_j = neg_local[np.argsort(-jacc[s + neg_local], kind="mergesort")]
                pick_j = [x for x in order_j if int(x) not in chosen][:k_jacc]
                chosen.update(int(x) for x in pick_j)
                # Remaining random negatives
                rem_need = need - len(chosen)
                if rem_need > 0:
                    avail = np.array([x for x in neg_local if int(x) not in chosen], dtype=np.int32)
                    if len(avail) > rem_need:
                        pick_r = rng.choice(avail, size=rem_need, replace=False)
                    else:
                        pick_r = avail
                    chosen.update(int(x) for x in pick_r)
                idx_local = np.sort(np.concatenate([pos_local, np.array(sorted(chosen), dtype=np.int32)]))
        sel_groups.append(s + idx_local)
        sel_weights.append(w_full[idx_local].astype(np.float32))
    return ptr, sel_groups, np.array(sel_weights, dtype=object)


def pad_from_flat(flat_ids: np.ndarray, off: np.ndarray, indices: np.ndarray, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    starts = off[indices]
    ends = off[indices + 1]
    lens = ends - starts
    maxlen = int(lens.max())
    bsz = len(indices)
    ids = torch.full((bsz, maxlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, maxlen), dtype=torch.long)
    for i in range(bsz):
        L = int(lens[i])
        if L > 0:
            ids[i, :L] = torch.from_numpy(flat_ids[starts[i] : ends[i]].astype(np.int64, copy=False))
            mask[i, :L] = 1
    return ids, mask


@torch.no_grad()
def predict_flat(model, flat_ids: np.ndarray, off: np.ndarray, row_indices: np.ndarray, pad_id: int, batch_size: int = 512) -> np.ndarray:
    model.eval()
    n = len(row_indices)
    lens = off[row_indices + 1] - off[row_indices]
    order = np.argsort(lens, kind="mergesort")
    preds = np.empty(n, dtype=np.float32)
    for i in range(0, n, batch_size):
        pos = order[i : i + batch_size]
        idx = row_indices[pos]
        ids, mask = pad_from_flat(flat_ids, off, idx, pad_id)
        ids = ids.cuda(non_blocking=True)
        mask = mask.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
        preds[pos] = logits.float().cpu().numpy()
    return preds


def zscore_by_group(sids: pd.Series, values: np.ndarray) -> np.ndarray:
    s = pd.Series(values, dtype=np.float64)
    g = s.groupby(sids.to_numpy(), sort=False)
    m = g.transform("mean").to_numpy()
    sd = g.transform("std").fillna(0.0).to_numpy()
    return np.where(sd > 1e-9, (values - m) / sd, 0.0)


def per_search_ndcg(df: pd.DataFrame, score_col: str) -> pd.Series:
    work = df[["search_id", "item_id", "target", score_col]].copy()
    work["target"] = work["target"].to_numpy(dtype=np.float64)
    work[score_col] = work[score_col].to_numpy(dtype=np.float64)
    ideal = work[["search_id", "item_id", "target"]].sort_values(
        ["search_id", "target", "item_id"], ascending=[True, False, True], kind="mergesort"
    )
    ipos = ideal.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    icont = np.where(ipos <= 10, ideal["target"].to_numpy() / np.log2(ipos + 1.0), 0.0)
    idcg = pd.Series(icont, index=ideal.index).groupby(ideal["search_id"], sort=False).sum()
    idcg = idcg[idcg > 0.0]

    ranked = work.sort_values(["search_id", score_col, "item_id"], ascending=[True, False, True], kind="mergesort")
    rpos = ranked.groupby("search_id", sort=False).cumcount().to_numpy() + 1
    rcont = np.where(rpos <= 10, ranked["target"].to_numpy() / np.log2(rpos + 1.0), 0.0)
    dcg = pd.Series(rcont, index=ranked.index).groupby(ranked["search_id"], sort=False).sum()
    return (dcg.reindex(idcg.index).fillna(0.0) / idcg)


def paired_bootstrap(new_s: pd.Series, base_s: pd.Series, n_boot: int = 1000, seed: int = 42) -> dict:
    a = new_s.to_numpy(dtype=np.float64)
    b = base_s.reindex(new_s.index).to_numpy(dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    n = len(diff)
    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = diff[idx].mean()
    return {
        "n_groups": int(n),
        "mean_new": float(a.mean()),
        "mean_base": float(b.mean()),
        "mean_diff": float(diff.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "p_new_gt_base": float((boot > 0.0).mean()),
    }


def eval_scores(val_df: pd.DataFrame, ce_scores: np.ndarray, ens_z: np.ndarray, res_z: np.ndarray,
                weights=(0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25)) -> dict:
    tmp = val_df[["search_id", "item_id", "target"]].copy()
    tmp["ce"] = ce_scores
    solo, _ = baseline.evaluate_ndcg_at_k(tmp, "ce")
    ce_z = zscore_by_group(tmp["search_id"], ce_scores)

    best_ens, best_ew = -1.0, 0.0
    best_res, best_rw = -1.0, 0.0
    res_curve = {}
    for w in weights:
        tmp["b1"] = (1.0 - w) * ens_z + w * ce_z
        s1, _ = baseline.evaluate_ndcg_at_k(tmp, "b1")
        if s1 > best_ens:
            best_ens, best_ew = s1, w
        tmp["b2"] = (1.0 - w) * res_z + w * ce_z
        s2, _ = baseline.evaluate_ndcg_at_k(tmp, "b2")
        res_curve[str(w)] = float(s2)
        if s2 > best_res:
            best_res, best_rw = s2, w
    return {
        "solo": float(solo),
        "best_ens": float(best_ens),
        "best_ew": float(best_ew),
        "best_res": float(best_res),
        "best_rw": float(best_rw),
        "res_curve": res_curve,
    }


def train_and_eval(
    tag: str,
    tr_df: pd.DataFrame,
    tr_row_offset: int,
    flat_ids: np.ndarray,
    off: np.ndarray,
    val_df: pd.DataFrame,
    val_row_indices: np.ndarray,
    ens_z: np.ndarray,
    res_z: np.ndarray,
    pad_id: int,
    epochs: float,
    lr: float,
    spb: int,
    eval_every_frac: float,
    ckpt_dir: Path,
    t0: float,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    _, sel_groups_local, sel_weights = sample_hard_search_groups(tr_df, max_items=20, seed=seed)
    n_groups = len(sel_groups_local)
    # Global indices in flat_ids/off + max token length per group for length-bucketing
    sel_groups = [g + tr_row_offset for g in sel_groups_local]
    g_maxlen = np.array([int((off[g + 1] - off[g]).max()) for g in sel_groups], dtype=np.float32)
    total_sampled_rows = sum(len(g) for g in sel_groups)
    log(f"[{tag}] Train groups={n_groups:,}, sampled rows={total_sampled_rows:,} (from {len(tr_df):,})", t0)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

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
    best_res = -1.0
    best_preds = None
    best_step = 0

    step = 0
    ep_idx = 0
    loss_acc = 0.0
    loss_cnt = 0
    t_train = time.perf_counter()

    while step < total_steps:
        ep_idx += 1
        # Length-bucketed group ordering with jitter so batch shapes are compact
        noisy_len = g_maxlen + rng.uniform(0.0, 6.0, size=n_groups).astype(np.float32)
        sorted_g = np.argsort(noisy_len, kind="mergesort")
        batches = [sorted_g[i : i + spb] for i in range(0, n_groups, spb)]
        b_perm = rng.permutation(len(batches))

        for b_i in b_perm:
            if step >= total_steps:
                break
            g_batch = batches[b_i]
            batch_row_idx = np.concatenate([sel_groups[g] for g in g_batch])
            group_lens = [len(sel_groups[g]) for g in g_batch]
            batch_w = [sel_weights[g] for g in g_batch]

            ids, mask = pad_from_flat(flat_ids, off, batch_row_idx, pad_id)
            ids = ids.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)

            model.train()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)
                loss = 0.0
                p = 0
                for gl, w_np in zip(group_lens, batch_w):
                    g_logits = logits[p : p + gl].float()
                    w_t = torch.from_numpy(w_np).cuda(non_blocking=True)
                    loss = loss - torch.sum(w_t * F.log_softmax(g_logits, dim=0))
                    p += gl
                loss = loss / len(group_lens)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            step += 1
            loss_acc += float(loss.item())
            loss_cnt += 1

            if (eval_every_frac > 0 and step % eval_interval == 0) or step == total_steps:
                ep_frac = step / steps_per_ep
                dt_tr = time.perf_counter() - t_train
                preds = predict_flat(model, flat_ids, off, val_row_indices, pad_id, batch_size=512)
                metrics = eval_scores(val_df, preds, ens_z, res_z)
                avg_loss = loss_acc / max(1, loss_cnt)
                loss_acc, loss_cnt = 0.0, 0
                log(
                    f"[{tag}] step={step}/{total_steps} (ep={ep_frac:.2f}) | loss={avg_loss:.4f} | "
                    f"solo={metrics['solo']:.6f} | +ens={metrics['best_ens']:.6f}(w={metrics['best_ew']}) | "
                    f"+res={metrics['best_res']:.6f}(w={metrics['best_rw']}) | {dt_tr:.1f}s",
                    t0,
                )
                history.append({"step": step, "ep_frac": ep_frac, "loss": avg_loss, **metrics})
                if eval_every_frac == 0 or metrics["best_res"] > best_res:
                    best_res = metrics["best_res"]
                    best_preds = preds.copy()
                    best_step = step
                    model.save_pretrained(ckpt_dir)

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
        "# Run State — 20261216_1700_gpu_cross_enc",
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
    log("Loading train.csv.gz active rows...", t0)

    df = pd.read_csv(
        DATA_DIR / "train.csv.gz",
        usecols=["search_id", "item_id", "day", "target", "pctr", "query", "title"],
        dtype={"search_id": "string", "item_id": "string", "day": "int8", "target": "int8", "pctr": "float32"},
    )
    df["is_active"] = df.groupby("search_id", sort=False)["target"].transform("max") > 0
    df = df[df["is_active"]].sort_values(["day", "search_id", "item_id"], kind="stable").reset_index(drop=True)
    df["word_jacc"] = fast_jaccard(
        df["query"].fillna("").astype(str).to_numpy(),
        df["title"].fillna("").astype(str).to_numpy(),
    )
    log(f"Active train loaded: {len(df):,} rows across days {df['day'].min()}..{df['day'].max()}", t0)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 1
    flat_ids, off = tokenize_and_cache(df, tok, CACHE_DIR / "train_act_mmarco_tok.npz", t0)
    df.drop(columns=["query", "title"], inplace=True)
    gc.collect()

    ens3 = pd.read_csv(WORK_ROOT / "base_ensemble/predictions/val3_ensemble.csv", dtype={"search_id": "string", "item_id": "string"})
    ens4 = pd.read_csv(WORK_ROOT / "base_ensemble/predictions/val4_ensemble.csv", dtype={"search_id": "string", "item_id": "string"})
    res3 = pd.read_csv(WORK_ROOT / "runs/20261216_1415_emb_rerank/val_day3_predictions.csv", dtype={"search_id": "string", "item_id": "string"})
    res4 = pd.read_csv(WORK_ROOT / "runs/20261216_1415_emb_rerank/val_day4_predictions.csv", dtype={"search_id": "string", "item_id": "string"})

    # ---------------- DAY 3 ----------------
    tr3_mask = df["day"].isin([0, 1, 2]).to_numpy()
    val3_mask = (df["day"] == 3).to_numpy()
    tr3_df = df.loc[tr3_mask].reset_index(drop=True)
    val3_df = df.loc[val3_mask].reset_index(drop=True)
    tr3_offset = int(np.flatnonzero(tr3_mask)[0])
    val3_indices = np.flatnonzero(val3_mask).astype(np.int32)
    baseline.assert_disjoint_searches(tr3_df, val3_df, "d0-2_vs_d3")

    val3_df = val3_df.merge(ens3[["search_id", "item_id", "score"]].rename(columns={"score": "ens_score"}),
                            on=["search_id", "item_id"], how="left")
    val3_df = val3_df.merge(res3[["search_id", "item_id", "score"]].rename(columns={"score": "res_score"}),
                            on=["search_id", "item_id"], how="left")
    ens3_z = zscore_by_group(val3_df["search_id"], val3_df["ens_score"].to_numpy(dtype=np.float64))
    res3_z = zscore_by_group(val3_df["search_id"], val3_df["res_score"].to_numpy(dtype=np.float64))

    log(f"Ref Day 3 -> ens={baseline.evaluate_ndcg_at_k(val3_df, 'ens_score')[0]:.6f}, res={baseline.evaluate_ndcg_at_k(val3_df, 'res_score')[0]:.6f}", t0)

    best_step3, ce3_preds, hist3 = train_and_eval(
        tag="D02->D3",
        tr_df=tr3_df,
        tr_row_offset=tr3_offset,
        flat_ids=flat_ids,
        off=off,
        val_df=val3_df,
        val_row_indices=val3_indices,
        ens_z=ens3_z,
        res_z=res3_z,
        pad_id=pad_id,
        epochs=2.0,
        lr=2.5e-5,
        spb=12,
        eval_every_frac=0.5,
        ckpt_dir=RUN_DIR / "checkpoints" / "ce_d02",
        t0=t0,
        seed=42,
    )
    del tr3_df
    gc.collect()

    best_h3 = max(hist3, key=lambda x: x["best_res"])
    frozen_ep = float(best_h3["ep_frac"])
    frozen_w_res = float(best_h3["best_rw"])
    frozen_w_ens = float(best_h3["best_ew"])

    # Save Day 3 solo & blended predictions
    val3_out = val3_df[["search_id", "item_id"]].copy()
    val3_out["score"] = ce3_preds
    val3_out.to_csv(RUN_DIR / "artifacts" / "ce_val3_solo.csv", index=False)

    ce3_z = zscore_by_group(val3_df["search_id"], ce3_preds)
    val3_df["blend_res"] = (1.0 - frozen_w_res) * res3_z + frozen_w_res * ce3_z
    val3_df[["search_id", "item_id", "blend_res"]].rename(columns={"blend_res": "score"}).to_csv(
        RUN_DIR / "val_day3_predictions.csv", index=False
    )

    boot3_res = paired_bootstrap(per_search_ndcg(val3_df, "blend_res"), per_search_ndcg(val3_df, "res_score"))
    boot3_ens = paired_bootstrap(per_search_ndcg(val3_df, "blend_res"), per_search_ndcg(val3_df, "ens_score"))
    log(f"Selected on D3: ep={frozen_ep:.2f}, w_res={frozen_w_res}, blend_res={boot3_res['mean_new']:.6f} "
        f"(diff={boot3_res['mean_diff']:+.6f}, p={boot3_res['p_new_gt_base']:.3f})", t0)

    # ---------------- DAY 4 ----------------
    tr4_mask = df["day"].isin([0, 1, 2, 3]).to_numpy()
    val4_mask = (df["day"] == 4).to_numpy()
    tr4_df = df.loc[tr4_mask].reset_index(drop=True)
    val4_df = df.loc[val4_mask].reset_index(drop=True)
    tr4_offset = int(np.flatnonzero(tr4_mask)[0])
    val4_indices = np.flatnonzero(val4_mask).astype(np.int32)
    baseline.assert_disjoint_searches(tr4_df, val4_df, "d0-3_vs_d4")

    val4_df = val4_df.merge(ens4[["search_id", "item_id", "score"]].rename(columns={"score": "ens_score"}),
                            on=["search_id", "item_id"], how="left")
    val4_df = val4_df.merge(res4[["search_id", "item_id", "score"]].rename(columns={"score": "res_score"}),
                            on=["search_id", "item_id"], how="left")
    ens4_z = zscore_by_group(val4_df["search_id"], val4_df["ens_score"].to_numpy(dtype=np.float64))
    res4_z = zscore_by_group(val4_df["search_id"], val4_df["res_score"].to_numpy(dtype=np.float64))

    log(f"Ref Day 4 -> ens={baseline.evaluate_ndcg_at_k(val4_df, 'ens_score')[0]:.6f}, res={baseline.evaluate_ndcg_at_k(val4_df, 'res_score')[0]:.6f}", t0)

    _, ce4_preds, hist4 = train_and_eval(
        tag="D03->D4",
        tr_df=tr4_df,
        tr_row_offset=tr4_offset,
        flat_ids=flat_ids,
        off=off,
        val_df=val4_df,
        val_row_indices=val4_indices,
        ens_z=ens4_z,
        res_z=res4_z,
        pad_id=pad_id,
        epochs=frozen_ep,
        lr=2.5e-5,
        spb=12,
        eval_every_frac=0.0,
        ckpt_dir=RUN_DIR / "checkpoints" / "ce_d03",
        t0=t0,
        seed=42,
    )
    del tr4_df
    gc.collect()

    val4_out = val4_df[["search_id", "item_id"]].copy()
    val4_out["score"] = ce4_preds
    val4_out.to_csv(RUN_DIR / "artifacts" / "ce_val4_solo.csv", index=False)

    ce4_z = zscore_by_group(val4_df["search_id"], ce4_preds)
    val4_df["blend_res"] = (1.0 - frozen_w_res) * res4_z + frozen_w_res * ce4_z
    val4_df[["search_id", "item_id", "blend_res"]].rename(columns={"blend_res": "score"}).to_csv(
        RUN_DIR / "val_day4_predictions.csv", index=False
    )

    boot4_res = paired_bootstrap(per_search_ndcg(val4_df, "blend_res"), per_search_ndcg(val4_df, "res_score"))
    boot4_ens = paired_bootstrap(per_search_ndcg(val4_df, "blend_res"), per_search_ndcg(val4_df, "ens_score"))
    log(f"Day 4 confirmation: solo={hist4[-1]['solo']:.6f}, blend_res={boot4_res['mean_new']:.6f} "
        f"(diff={boot4_res['mean_diff']:+.6f}, p={boot4_res['p_new_gt_base']:.3f})", t0)

    summary = {
        "model": MODEL_NAME,
        "frozen_ep": frozen_ep,
        "frozen_w_res": frozen_w_res,
        "frozen_w_ens": frozen_w_ens,
        "d3_solo": best_h3["solo"],
        "d3_blend_res": boot3_res["mean_new"],
        "d3_res_ref": REF_RES_D3,
        "d4_solo": hist4[-1]["solo"],
        "d4_blend_res": boot4_res["mean_new"],
        "d4_res_ref": REF_RES_D4,
        "boot3_res": boot3_res,
        "boot4_res": boot4_res,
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
