"""Pre-encode literal docs most-recent-64 text windows into per-checkpoint caches."""

from __future__ import annotations

import gc
import time
from pathlib import Path

import polars as pl
import torch
from vol_eval.config import RunConfig
from vol_eval.folds import analysis_eligible_panel, build_rolling_folds
from vol_models.neural.text_backbone import make_text_encoder
from vol_models.text_cache import TextEmbeddingCache

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cfg = RunConfig()
    panel = pl.read_parquet(ROOT / "run_market/data/gold/panel_vti.parquet")
    windows = pl.read_parquet(
        ROOT / "run_market/cross_attention_exact/news_windows_most_recent_64.parquet"
    )
    dates_all = panel["session_date"].to_list()
    date_to_idx = {d: i for i, d in enumerate(dates_all)}
    win_texts = windows["news_texts"].to_list()
    elig = analysis_eligible_panel(panel, data_start=cfg.data_start)
    dates = elig["session_date"].to_list()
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
    by_year: dict[int, set[int]] = {}
    for f in dev + lock:
        s = by_year.setdefault(f.ckpt_year, set())
        for i in range(f.window_start, f.window_end):
            s.add(date_to_idx[dates[i]])
        for i in f.test_idx:
            s.add(date_to_idx[dates[i]])
    device = torch.device("cuda", 0)
    cache_root = ROOT / "run_market/data/gold/chrono_bert"
    test_year_for = {2022: 2023, 2023: 2024, 2024: 2025}
    for ckpt in sorted(by_year):
        t0 = time.time()
        texts: list[str] = []
        seen: set[str] = set()
        for i in sorted(by_year[ckpt]):
            for t in win_texts[i]:
                if t not in seen:
                    seen.add(t)
                    texts.append(t)
        enc = make_text_encoder(
            "chrono",
            test_year=test_year_for[ckpt],
            device=device,
            max_length=cfg.encoder_max_length,
            batch_size=cfg.encoder_batch_size,
            verify_rocm_parity=False,
        )
        cache = TextEmbeddingCache(cache_root, enc)
        before = len(cache)
        out = cache.encode_texts_cached(texts)
        if out.shape != (len(texts), enc.embedding_dim):
            raise AssertionError(out.shape)
        print(
            f"ckpt={ckpt} rows={len(by_year[ckpt])} unique_texts={len(texts)} "
            f"cache_before={before} cache_after={len(cache)} elapsed={time.time() - t0:.1f}s",
            flush=True,
        )
        del cache, enc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
