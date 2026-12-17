"""Long-horizon (200-epoch, no early stopping) diagnostic for the final cross-attention model.

Trains only the exact final cross-attention model on all 39 folds
(or a selected subset) to understand long-run train/validation/test dynamics,
gate evolution and overfitting.
"""

from __future__ import annotations

import argparse
import json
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
)
from vol_models.neural.text_backbone import make_text_encoder
from vol_models.neural.text_config import chrono_model_id
from vol_models.neural.training import EpochObservation, fit_single_seed
from vol_models.neural.training_data import prepare_training_data
from vol_models.news_tensors import build_news_tensors
from vol_models.text_cache import TextEmbeddingCache

ROOT = Path(__file__).resolve().parent.parent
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
SEEDS = _RUN_CFG.seeds
DEFAULT_MAX_EPOCHS = 200
DEFAULT_FOLD_IDS = [0, 8, 14, 24, 29, 32, 35]


def run_seed(seed, data, ncfg, x_te, anchor_te, ne_te, dt_te, vm_te, y_te, max_epochs):
    """Full-length library fit (early stopping disabled) with per-epoch test tracking."""
    hist = {
        k: []
        for k in (
            "train_loss",
            "val_qlike",
            "test_qlike",
            "gate",
            "gate_tanh",
            "grad_norm",
            "member_std",
        )
    }
    initial = {}

    def test_qlike(model) -> float:
        model.eval()
        with torch.inference_mode():
            h_te = model.predict_variance(x_te, ne_te, dt_te, vm_te)
        return float(patton_qlike(y_te, h_te.cpu().numpy()).mean())

    def observe(obs: EpochObservation) -> None:
        if obs.epochs_completed == 0:
            initial.update(val=obs.val_qlike, test=test_qlike(obs.model))
            return
        gate = obs.model.res_gate.detach()
        hist["train_loss"].append(obs.train_loss)
        hist["val_qlike"].append(obs.val_qlike)
        hist["test_qlike"].append(test_qlike(obs.model))
        hist["gate"].append(float(gate.item()))
        hist["gate_tanh"].append(float(torch.tanh(gate).item()))
        hist["grad_norm"].append(obs.grad_norm)
        member_std = obs.eta_train.double().std(dim=1, unbiased=False).mean()
        hist["member_std"].append(float(member_std.item()))
        if obs.epochs_completed % 20 == 0:
            print(
                f"  seed {seed} epoch {obs.epochs_completed}: train={obs.train_loss:.5f} "
                f"val={obs.val_qlike:.5f} test={hist['test_qlike'][-1]:.5f} "
                f"gate={hist['gate_tanh'][-1]:+.4f}",
                flush=True,
            )

    model, diag = fit_single_seed(
        seed,
        data,
        ncfg,
        max_epochs=max_epochs,
        patience=max_epochs + 1,  # never early-stop: this diagnostic runs every epoch
        grad_clip=_RUN_CFG.grad_clip,
        lr_neural=_RUN_CFG.lr_neural,
        lr_anchor=_RUN_CFG.lr_anchor,
        weight_decay=_RUN_CFG.weight_decay,
        anchor_weight_decay=_RUN_CFG.anchor_weight_decay,
        on_epoch=observe,
    )
    best_epoch = diag.best_epoch
    return {
        "seed": seed,
        "initial_val_qlike": initial["val"],
        "initial_test_qlike": initial["test"],
        "best_epoch": best_epoch,
        "best_val_qlike": diag.best_val_qlike,
        "best_val_state_test_qlike": test_qlike(model),
        "last_val_qlike": hist["val_qlike"][-1],
        "last_test_qlike": hist["test_qlike"][-1],
        "final_gate_tanh": hist["gate_tanh"][-1],
        "best_gate_tanh": hist["gate_tanh"][best_epoch - 1] if best_epoch > 0 else 0.0,
        "step0_gate_grad": diag.step0_gate_grad,
        "step0_anchor_max_rel_diff": diag.step0_anchor_max_rel_diff,
        "history": hist,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    ap.add_argument("--folds", type=str, default="all", help="all, selected, or comma ids")
    default_out = (
        ROOT
        / "run_market/cross_attention_exact/long_training_diagnostic/long_training_diagnostic.json"
    )
    ap.add_argument("--out", type=str, default=str(default_out))
    args = ap.parse_args()
    if args.folds == "all":
        fold_ids = None
    elif args.folds == "selected":
        fold_ids = DEFAULT_FOLD_IDS
    else:
        fold_ids = [int(x) for x in args.folds.split(",") if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = RunConfig()
    panel = pl.read_parquet(ROOT / "run_market/data/gold/panel_vti.parquet")
    windows = pl.read_parquet(
        ROOT / "run_market/cross_attention_exact/news_windows_most_recent_64.parquet"
    )
    panel = panel.drop(["news_texts", "news_dt_hours"]).join(windows, on="session_date", how="left")
    elig = analysis_eligible_panel(panel, data_start=cfg.data_start)
    y_all = elig["y_rv"].to_numpy().astype(np.float64)
    dates = elig["session_date"].to_list()
    x_all = feature_matrix(elig)
    dev, _ = build_rolling_folds(
        dates, cfg, split="dev", start_date=cfg.dev_start, end_date=cfg.dev_end, starting_fold_id=0
    )
    lock, _ = build_rolling_folds(
        dates,
        cfg,
        split="lockbox",
        start_date=cfg.lockbox_start,
        end_date=cfg.lockbox_end,
        starting_fold_id=len(dev),
    )
    all_folds = dev + lock
    folds_by_id = {f.fold_id: f for f in all_folds}
    chosen_ids = sorted(folds_by_id) if fold_ids is None else fold_ids
    device = torch.device("cuda", 0)
    cache_root = ROOT / "run_market/data/gold/chrono_bert"
    enc_cache = {}
    results = []
    t_start = time.time()
    for fid in chosen_ids:
        fold = folds_by_id[fid]
        t0 = time.time()
        ckpt = fold.ckpt_year
        if enc_cache and ckpt not in enc_cache:
            enc_cache.clear()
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
                raise AssertionError("ckpt mismatch")
            cache = TextEmbeddingCache(cache_root, enc)
            enc_cache[ckpt] = (enc, cache)
        enc, cache = enc_cache[ckpt]
        nwin = fold.window_end - fold.window_start
        win_panel = elig.slice(fold.window_start, nwin)
        emb_win, dt_win, vm_win = build_news_tensors(
            win_panel, cache, max_headlines=cfg.max_headlines
        )
        ncfg = NeuralVolConfig(
            n_market_features=len(MARKET_FEATURES), d_text_in=enc.embedding_dim, **MODEL_CFG
        )
        data = prepare_training_data(
            x_all[fold.window_start : fold.window_end],
            emb_win,
            dt_win,
            vm_win,
            y_all[fold.window_start : fold.window_end],
            ncfg,
            embargo_days=cfg.embargo_days,
            val_days=cfg.val_days,
            device=device,
            min_train_days=cfg.min_train_days,
            glm_l2_penalty=1e-2,
            winsor_q=(0.005, 0.995),
        )
        del emb_win, dt_win, vm_win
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
        y_te = y_all[te].astype(np.float64)
        seed_results = []
        for seed in SEEDS:
            print(f"fold {fid} seed {seed} ...", flush=True)
            sr = run_seed(
                seed, data, ncfg, xs_te, anchor_te, ne_te, dt_te_t, vm_te_t, y_te, args.max_epochs
            )
            sr["anchor_test_qlike"] = float(patton_qlike(y_te, anchor_te).mean())
            sr["anchor_val_qlike"] = sr["initial_val_qlike"]
            seed_results.append(sr)
        rec = {
            "fold_id": fid,
            "split": fold.split,
            "dates": [str(d) for d in fold.test_dates],
            "anchor_test_qlike": float(patton_qlike(y_te, anchor_te).mean()),
            "elapsed_s": time.time() - t0,
            "seeds": seed_results,
        }
        results.append(rec)
        print(
            f"fold {fid} done elapsed={time.time() - t0:.1f}s "
            f"anchor={rec['anchor_test_qlike']:.5f} "
            f"last_test={[round(s['last_test_qlike'], 5) for s in seed_results]} "
            f"best_test={[round(s['best_val_state_test_qlike'], 5) for s in seed_results]}",
            flush=True,
        )
    param_count = int(
        sum(
            p.numel()
            for p in AnchoredNewsVolatilityNet(
                NeuralVolConfig(n_market_features=8, d_text_in=768, **MODEL_CFG)
            ).parameters()
        )
    )
    write_text_atomic(
        out_path,
        json.dumps(
            {
                "max_epochs": args.max_epochs,
                "fold_selection": args.folds,
                "model_cfg": {
                    k: (list(v) if isinstance(v, tuple) else v) for k, v in MODEL_CFG.items()
                },
                "seeds": list(SEEDS),
                "param_count_per_seed": param_count,
                "param_count_per_fold": param_count * len(SEEDS),
                "elapsed_s": time.time() - t_start,
                "folds": results,
            },
            indent=2,
            default=float,
        ),
    )
    print("done elapsed", round(time.time() - t_start, 1), "out", out_path)


if __name__ == "__main__":
    main()
