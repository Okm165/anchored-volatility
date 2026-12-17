"""Train the exact final cross-attention model (AnchoredNewsVolatilityNet).

This is a dedicated final-model experiment: only the big cross-attention model
over 8 market (price/VIX/calendar) features + ChronoBERT headline tokens is fitted,
separately per rolling fold and seed with rich training, prediction and
attention diagnostics.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from vol_core.qlike import patton_qlike
from vol_data.io import write_text_atomic
from vol_eval.config import RunConfig
from vol_eval.folds import analysis_eligible_panel, build_rolling_folds
from vol_eval.walk_forward_oof import feature_matrix
from vol_features.panel_schema import MARKET_FEATURES
from vol_models.neural.anchored import (
    AnchoredNewsVolatilityNet,
    NeuralVolConfig,
    patton_qlike_member_loss,
    qlike_from_predictions,
)
from vol_models.neural.text_backbone import make_text_encoder
from vol_models.neural.text_config import chrono_model_id
from vol_models.neural.training import (
    _eval_val_qlike,
    _step0_anchor_parity,
    build_adamw_param_groups,
)
from vol_models.neural.training_data import prepare_training_data, set_seeds
from vol_models.news_tensors import build_news_tensors
from vol_models.text_cache import TextEmbeddingCache

ROOT = Path(__file__).resolve().parent.parent

# Exact final model/training recipe, derived from the single RunConfig source.
_RUN_CFG = RunConfig()
MODEL_CFG = {
    k: getattr(_RUN_CFG, k)
    for k in (
        "d_model",
        "n_heads",
        "n_plr_freqs",
        "d_plr_embed",
        "k_ensemble",
        "dropout",
        "eta_half_width",
    )
}
TRAIN_CFG = {
    k: getattr(_RUN_CFG, k)
    for k in (
        "seeds",
        "max_epochs",
        "patience",
        "lr_neural",
        "lr_anchor",
        "weight_decay",
        "anchor_weight_decay",
        "grad_clip",
        "winsor_q",
    )
} | {"glm_l2_penalty": _RUN_CFG.glm_l2}


def train_seed_rich(seed, data, ncfg):
    """Exact same optimization as HEAD training.py, plus epoch-by-epoch logging."""
    set_seeds(seed)
    model = AnchoredNewsVolatilityNet(ncfg, eta_ref=data.glm.eta_ref).to(data.dev)
    model.load_anchor_from_glm(data.glm, freeze_anchor=False)
    rel_diff = _step0_anchor_parity(model, data)

    best_loss = _eval_val_qlike(model, data)
    initial_val_loss = best_loss
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    no_improve = 0
    opt = torch.optim.AdamW(
        build_adamw_param_groups(
            model,
            lr_neural=TRAIN_CFG["lr_neural"],
            lr_anchor=TRAIN_CFG["lr_anchor"],
            weight_decay=TRAIN_CFG["weight_decay"],
            anchor_weight_decay=TRAIN_CFG["anchor_weight_decay"],
        )
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, TRAIN_CFG["max_epochs"]))

    val_hist = [float(best_loss)]
    train_hist = []
    gate_hist = []
    gate_tanh_hist = []
    grad_norm_hist = []
    member_std_hist = []
    step0_gate_grad = float("nan")
    step1_gate = float("nan")
    max_grad_norm = 0.0
    epochs_run = 0
    for epoch in range(TRAIN_CFG["max_epochs"]):
        model.train()
        opt.zero_grad(set_to_none=True)
        eta_tr = model(data.x_tr, data.ne_tr, data.dt_tr, data.vm_tr)
        loss = patton_qlike_member_loss(eta_tr, data.y_tr)
        loss_val = float(loss.item())
        train_hist.append(loss_val)
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"non-finite train loss seed={seed} epoch={epoch}")
        loss.backward()
        gate_grad = model.res_gate.grad
        if gate_grad is not None and epoch == 0:
            step0_gate_grad = float(gate_grad.detach().item())
        gnorm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=TRAIN_CFG["grad_clip"]
            ).item()
        )
        max_grad_norm = max(max_grad_norm, gnorm)
        grad_norm_hist.append(gnorm)
        opt.step()
        if epoch == 0:
            step1_gate = float(model.res_gate.detach().item())
        sched.step()
        epochs_run = epoch + 1
        gate_hist.append(float(model.res_gate.detach().item()))
        gate_tanh_hist.append(float(torch.tanh(model.res_gate.detach()).item()))
        member_std_hist.append(float(eta_tr.double().std(dim=1, unbiased=False).mean().item()))
        vl = _eval_val_qlike(model, data)
        val_hist.append(vl)
        if not math.isfinite(vl):
            raise FloatingPointError(f"non-finite val qlike seed={seed} epoch={epoch}")
        if vl < best_loss - 1e-6:
            best_loss = vl
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch + 1
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= TRAIN_CFG["patience"]:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        eta_va_members = model(data.x_va, data.ne_va, data.dt_va, data.vm_va)
        _eta_anchor_va, delta_va_members = model.forward_components(
            data.x_va, data.ne_va, data.dt_va, data.vm_va
        )
        h_val_best = model.predict_variance(data.x_va, data.ne_va, data.dt_va, data.vm_va)
        best_val_qlike = float(qlike_from_predictions(data.y_va, h_val_best).item())
        member_eta_std = float(eta_va_members.double().std(dim=1, unbiased=False).mean().item())
        delta_std = float(delta_va_members.double().std(dim=1, unbiased=False).mean().item())
        h_train_best = model.predict_variance(data.x_tr, data.ne_tr, data.dt_tr, data.vm_tr)
        train_qlike_after_restore = float(qlike_from_predictions(data.y_tr, h_train_best).item())
        val_seed_pred = h_val_best.detach().cpu().numpy().astype(np.float64)
    diag = {
        "seed": int(seed),
        "epochs_run": int(epochs_run),
        "best_epoch": int(best_epoch),
        "initial_val_qlike": float(initial_val_loss),
        "best_val_qlike": float(best_val_qlike),
        "final_train_qlike": float(train_qlike_after_restore),
        "final_train_loss_last_epoch": float(train_hist[-1]),
        "step0_anchor_max_rel_diff": float(rel_diff),
        "step0_gate_grad": float(step0_gate_grad),
        "step1_gate": float(step1_gate),
        "final_gate": float(model.res_gate.detach().item()),
        "final_gate_tanh": float(torch.tanh(model.res_gate.detach()).item()),
        "member_log_eta_std": float(member_eta_std),
        "member_delta_eta_std": float(delta_std),
        "step0_loss": float(data.step0_train_qlike),
        "max_grad_norm": float(max_grad_norm),
        "val_history": val_hist,
        "train_loss_history": train_hist,
        "gate_history": gate_hist,
        "gate_tanh_history": gate_tanh_hist,
        "grad_norm_history": grad_norm_hist,
        "member_std_history": member_std_hist,
    }
    return model, diag, val_seed_pred


def attention_diagnostics(model, xs, ne, dt, vm):
    """Recompute cross-attention weights for diagnostics (no architecture change)."""
    model.eval()
    with torch.no_grad():
        att = model.news_xattn
        neural_dtype = model.plr.frequencies.dtype
        x_mn = xs.to(dtype=neural_dtype)
        clean_emb = torch.where(vm.unsqueeze(-1), ne, torch.zeros_like(ne)).to(dtype=neural_dtype)
        clean_dt = torch.where(vm, dt, torch.zeros_like(dt)).to(dtype=neural_dtype)
        market_state = model.market_proj(model.plr(x_mn))
        news_tokens = model.news_proj(clean_emb)
        clean_tokens = torch.where(vm.unsqueeze(-1), news_tokens, torch.zeros_like(news_tokens)).to(
            dtype=neural_dtype
        )
        bsz, seq_len, _ = clean_tokens.shape
        q = att.q_head_norm(
            att.q_proj(att.norm_q(market_state))
            .view(bsz, 1, att.n_heads, att.head_dim)
            .transpose(1, 2)
        )
        kv_norm = att.norm_kv(clean_tokens)
        k_news = att.k_head_norm(
            att.k_proj(kv_norm).view(bsz, seq_len, att.n_heads, att.head_dim).transpose(1, 2)
        )
        k_sink = att.k_head_norm(att.k_sink).expand(bsz, -1, -1, -1)
        k_full = torch.cat([k_sink, k_news], dim=2)
        bias = att._attention_bias(vm.contiguous(), dt, q, bsz, seq_len)
        scores = (q @ k_full.transpose(-1, -2)) / math.sqrt(att.head_dim) + bias
        w = torch.softmax(scores, dim=-1)[:, :, 0, :]  # B,H,L+1
        sink = w[:, :, 0]  # B,H
        news_w = w[:, :, 1:]
        news_mass = news_w.sum(-1)
        age = clean_dt.unsqueeze(1).expand(-1, att.n_heads, -1)
        mean_age = (news_w * age).sum(-1) / news_mass.clamp_min(1e-12)
        entropy = -(w.clamp_min(1e-12) * w.clamp_min(1e-12).log()).sum(-1)
        eff_n = news_mass.pow(2) / news_w.pow(2).sum(-1).clamp_min(1e-12)
        max_w = news_w.max(-1).values
        # actual cross-attn output + ffn norm
        news_ctx = att(market_state, news_tokens, dt, vm)
        news_ctx_ffn = model.news_ffn(news_ctx)
        decay = torch.nn.functional.softplus(att.raw_decay).detach().cpu().numpy()
        hl = np.log(2.0) / np.maximum(decay, 1e-12)
        out = {
            "sink_mass_mean": float(sink.mean().item()),
            "sink_mass_by_head": sink.mean(0).detach().cpu().numpy().tolist(),
            "news_mass_by_head": news_mass.mean(0).detach().cpu().numpy().tolist(),
            "entropy_by_head": entropy.mean(0).detach().cpu().numpy().tolist(),
            "mean_age_hours_by_head": mean_age.mean(0).detach().cpu().numpy().tolist(),
            "effective_articles_by_head": eff_n.mean(0).detach().cpu().numpy().tolist(),
            "max_news_weight_by_head": max_w.mean(0).detach().cpu().numpy().tolist(),
            "decay_rate_by_head": decay.tolist(),
            "init_half_life_hours_by_head": hl.tolist(),
            "market_state_norm_mean": float(market_state.norm(dim=-1).mean().item()),
            "news_ctx_pre_ffn_norm_mean": float(news_ctx.norm(dim=-1).mean().item()),
            "news_ctx_post_ffn_norm_mean": float(news_ctx_ffn.norm(dim=-1).mean().item()),
        }
        row_sink = sink.mean(1).detach().cpu().numpy()
        row_age = mean_age.mean(1).detach().cpu().numpy()
        row_ent = entropy.mean(1).detach().cpu().numpy()
        row_eff = eff_n.mean(1).detach().cpu().numpy()
    return out, row_sink, row_age, row_ent, row_eff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "lockbox", "all"], default="dev")
    ap.add_argument(
        "--windows-file",
        default=str(ROOT / "run_market/cross_attention_exact/news_windows_most_recent_64.parquet"),
    )
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--out", type=str, default=str(ROOT / "run_market/cross_attention_exact"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig()
    panel = pl.read_parquet(ROOT / "run_market/data/gold/panel_vti.parquet")
    windows = pl.read_parquet(args.windows_file)
    panel = panel.drop(["news_texts", "news_dt_hours"]).join(windows, on="session_date", how="left")
    if panel["news_texts"].null_count() or panel["news_dt_hours"].null_count():
        raise AssertionError("recent64 news windows missing panel sessions")
    elig = analysis_eligible_panel(panel, data_start=cfg.data_start)
    y_all = elig["y_rv"].to_numpy().astype(np.float64)
    dates = elig["session_date"].to_list()
    x_all = feature_matrix(elig)
    dev_folds, _ = build_rolling_folds(
        dates, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end, starting_fold_id=0
    )
    lock_folds, _ = build_rolling_folds(
        dates,
        cfg,
        split="lockbox",
        start_date=cfg.lockbox_start,
        end_date=cfg.lockbox_end,
        starting_fold_id=len(dev_folds),
    )
    folds = []
    if args.split in ("dev", "all"):
        folds += dev_folds
    if args.split in ("lockbox", "all"):
        folds += lock_folds
    if args.max_folds:
        folds = folds[: args.max_folds]
    device = torch.device("cuda", 0)
    cache_root = ROOT / "run_market/data/gold/chrono_bert"
    enc_cache = {}
    fold_results = []
    t_start = time.time()
    for fold in folds:
        t0 = time.time()
        ckpt = fold.ckpt_year
        if enc_cache and ckpt not in enc_cache:
            enc_cache.clear()
            gc.collect()
            torch.cuda.empty_cache()
        if ckpt not in enc_cache:
            enc = make_text_encoder(
                "chrono",
                test_year=fold.test_year,
                device=device,
                max_length=cfg.encoder_max_length,
                batch_size=cfg.encoder_batch_size,
                verify_rocm_parity=False,
            )
            if enc.model_id != chrono_model_id(ckpt):
                raise AssertionError(f"ckpt mismatch {enc.model_id} vs {chrono_model_id(ckpt)}")
            cache = TextEmbeddingCache(cache_root, enc)
            enc_cache[ckpt] = (enc, cache)
        enc, cache = enc_cache[ckpt]
        nwin = fold.window_end - fold.window_start
        win_panel = elig.slice(fold.window_start, nwin)
        emb_win, dt_win, vm_win = build_news_tensors(
            win_panel, cache, max_headlines=cfg.max_headlines
        )
        x_win = x_all[fold.window_start : fold.window_end]
        y_win = y_all[fold.window_start : fold.window_end]
        ncfg = NeuralVolConfig(
            n_market_features=len(MARKET_FEATURES), d_text_in=enc.embedding_dim, **MODEL_CFG
        )
        data = prepare_training_data(
            x_win,
            emb_win,
            dt_win,
            vm_win,
            y_win,
            ncfg,
            embargo_days=cfg.embargo_days,
            val_days=cfg.val_days,
            device=device,
            min_train_days=cfg.min_train_days,
            glm_l2_penalty=TRAIN_CFG["glm_l2_penalty"],
            winsor_q=TRAIN_CFG["winsor_q"],
        )
        del emb_win, dt_win, vm_win
        models = []
        diags = []
        val_seed_preds = []
        for seed in TRAIN_CFG["seeds"]:
            model, diag, vpred = train_seed_rich(seed, data, ncfg)
            models.append(model)
            diags.append(diag)
            val_seed_preds.append(vpred)
        # test tensors
        te = np.asarray(fold.test_idx, dtype=np.int64)
        test_panel = elig.slice(int(te[0]), int(te.size))
        emb_te, dt_te, vm_te = build_news_tensors(
            test_panel, cache, max_headlines=cfg.max_headlines
        )
        xs_te = torch.as_tensor(
            data.glm.standardizer.transform(x_all[te]), dtype=torch.float32, device=device
        )
        ne_te = torch.as_tensor(emb_te, device=device)
        dt_te_t = torch.as_tensor(dt_te, device=device)
        vm_te_t = torch.as_tensor(vm_te, device=device)
        anchor_te = data.glm.predict(x_all[te])
        rng = np.random.default_rng(1009 + fold.fold_id)
        perm = rng.permutation(te.size)
        ne_perm = ne_te[torch.as_tensor(perm, device=device)]
        dt_perm = dt_te_t[torch.as_tensor(perm, device=device)]
        vm_perm = vm_te_t[torch.as_tensor(perm, device=device)]
        vm_zero = torch.zeros_like(vm_te_t)
        full_seeds = []
        none_seeds = []
        perm_seeds = []
        attn_seed_summaries = []
        row_sink_list = []
        row_age_list = []
        row_ent_list = []
        row_eff_list = []
        with torch.inference_mode():
            for model in models:
                model.eval()
                pf = (
                    model.predict_variance(xs_te, ne_te, dt_te_t, vm_te_t)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                pn = (
                    model.predict_variance(xs_te, ne_te, dt_te_t, vm_zero)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                pp = (
                    model.predict_variance(xs_te, ne_perm, dt_perm, vm_perm)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                full_seeds.append(pf)
                none_seeds.append(pn)
                perm_seeds.append(pp)
                a_info, rs, ra, re, ref = attention_diagnostics(
                    model, xs_te, ne_te, dt_te_t, vm_te_t
                )
                attn_seed_summaries.append(a_info)
                row_sink_list.append(rs)
                row_age_list.append(ra)
                row_ent_list.append(re)
                row_eff_list.append(ref)
            # val ensemble predictions under full vs zero-news
            x_va = data.x_va
            full_va_seeds = []
            none_va_seeds = []
            for model in models:
                full_va_seeds.append(
                    model.predict_variance(x_va, data.ne_va, data.dt_va, data.vm_va)
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                none_va_seeds.append(
                    model.predict_variance(
                        x_va, data.ne_va, data.dt_va, torch.zeros_like(data.vm_va)
                    )
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
        full_arr = np.mean(np.stack(full_seeds), axis=0)
        none_arr = np.mean(np.stack(none_seeds), axis=0)
        perm_arr = np.mean(np.stack(perm_seeds), axis=0)
        val_y = data.y_va.cpu().numpy().astype(np.float64)
        val_anchor = data.h_glm_va.astype(np.float64)
        val_full = np.mean(np.stack(full_va_seeds), axis=0)
        val_none = np.mean(np.stack(none_va_seeds), axis=0)
        # fold diagnostics summary
        y_te = y_all[te].astype(np.float64)
        q_anchor = float(patton_qlike(y_te, anchor_te).mean())
        q_full = float(patton_qlike(y_te, full_arr).mean())
        q_none = float(patton_qlike(y_te, none_arr).mean())
        q_perm = float(patton_qlike(y_te, perm_arr).mean())
        q_va_anchor = float(patton_qlike(val_y, val_anchor).mean())
        q_va_full = float(patton_qlike(val_y, val_full).mean())
        q_va_none = float(patton_qlike(val_y, val_none).mean())
        rec = {
            "fold_id": int(fold.fold_id),
            "split": fold.split,
            "window_start": int(fold.window_start),
            "window_end": int(fold.window_end),
            "test_year": int(fold.test_year),
            "ckpt_year": int(ckpt),
            "n_train": int(data.x_tr.shape[0]),
            "n_val": int(data.x_va.shape[0]),
            "n_test": int(te.size),
            "dates": [str(d) for d in fold.test_dates],
            "qlike": {
                "anchor": q_anchor,
                "full": q_full,
                "no_news": q_none,
                "permuted": q_perm,
                "val_anchor": q_va_anchor,
                "val_full": q_va_full,
                "val_no_news": q_va_none,
            },
            "delta_full_anchor": q_full - q_anchor,
            "delta_no_news_anchor": q_none - q_anchor,
            "delta_permuted_anchor": q_perm - q_anchor,
            "delta_full_no_news": q_full - q_none,
            "seed_diags": diags,
            "attn_summary": {
                k: float(np.mean([s[k] for s in attn_seed_summaries]))
                for k in attn_seed_summaries[0]
                if not isinstance(attn_seed_summaries[0][k], list)
            },
            "attn_by_head": {
                k: np.mean(np.array([s[k] for s in attn_seed_summaries]), axis=0).tolist()
                for k in [
                    "sink_mass_by_head",
                    "news_mass_by_head",
                    "entropy_by_head",
                    "mean_age_hours_by_head",
                    "effective_articles_by_head",
                    "max_news_weight_by_head",
                    "decay_rate_by_head",
                    "init_half_life_hours_by_head",
                ]
            },
            "elapsed_s": float(time.time() - t0),
        }
        fold_results.append(rec)
        # Save arrays per fold to npz later; collect
        arrays = {
            "test_idx": te,
            "y_test": y_te,
            "anchor": anchor_te,
            "full": full_arr,
            "no_news": none_arr,
            "permuted": perm_arr,
            "seed_full": np.stack(full_seeds, axis=1),
            "seed_no_news": np.stack(none_seeds, axis=1),
            "seed_permuted": np.stack(perm_seeds, axis=1),
            "y_val": val_y,
            "anchor_val": val_anchor,
            "full_val": val_full,
            "no_news_val": val_none,
            "val_seed_full": np.stack(full_va_seeds, axis=1),
            "val_seed_no_news": np.stack(none_va_seeds, axis=1),
            "attn_row_sink": np.stack(row_sink_list, axis=1).mean(axis=1),
            "attn_row_age": np.stack(row_age_list, axis=1).mean(axis=1),
            "attn_row_entropy": np.stack(row_ent_list, axis=1).mean(axis=1),
            "attn_row_effective_articles": np.stack(row_eff_list, axis=1).mean(axis=1),
        }
        for k, v in arrays.items():
            rec.setdefault("_arrays", {})[k] = v
        print(
            f"fold {fold.fold_id:2d} ({fold.split}) ckpt={ckpt} elapsed={time.time() - t0:.1f}s "
            f"Q anchor={q_anchor:.6f} full={q_full:.6f} no_news={q_none:.6f} perm={q_perm:.6f} "
            f"d_full={q_full - q_anchor:+.6f} d_text={q_full - q_none:+.6f} "
            f"valI={q_va_anchor - q_va_full:+.6f} "
            f"gates={[round(d['final_gate_tanh'], 3) for d in diags]} "
            f"best_ep={[d['best_epoch'] for d in diags]}",
            flush=True,
        )
        # preserve fold arrays separately to avoid giant JSON
        np.savez_compressed(out_dir / f"fold_{fold.fold_id:02d}.npz", **arrays)
        del models, data, emb_te, dt_te, vm_te, ne_te, dt_te_t, vm_te_t, ne_perm, dt_perm, vm_perm
        torch.cuda.empty_cache()
    # Save diagnostics json without arrays
    for rec in fold_results:
        rec.pop("_arrays", None)
    write_text_atomic(
        out_dir / "fold_diagnostics.json",
        json.dumps(
            {
                "config": {
                    "model": {
                        **MODEL_CFG,
                        "attn_half_lives_hours": [1.0, 48.0],
                    },
                    "train": {
                        **{
                            k: (list(v) if isinstance(v, tuple) else v)
                            for k, v in TRAIN_CFG.items()
                        }
                    },
                    "window_days": cfg.window_days,
                    "refit_step": cfg.refit_step,
                    "embargo_days": cfg.embargo_days,
                    "val_days": cfg.val_days,
                    "min_train_days": cfg.min_train_days,
                    "data_start": cfg.data_start,
                    "max_headlines": cfg.max_headlines,
                    "text_window": "docs_recent64",
                    "text_window_file": args.windows_file,
                    "feature_set": list(MARKET_FEATURES),
                },
                "param_count": int(
                    sum(
                        p.numel()
                        for p in AnchoredNewsVolatilityNet(
                            NeuralVolConfig(
                                n_market_features=len(MARKET_FEATURES), d_text_in=768, **MODEL_CFG
                            )
                        ).parameters()
                    )
                ),
                "folds": fold_results,
            },
            indent=2,
            default=float,
        ),
    )
    print("done", len(folds), "folds elapsed", round(time.time() - t_start, 1), "out", out_dir)


if __name__ == "__main__":
    main()
