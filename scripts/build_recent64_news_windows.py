"""Build the literal final-model-contract causal 24h news window.

Docs: up to L<=64 *most recent* pre-cutoff headlines within 24h prior to tau_t,
with dt_hours=(tau_t-created_at_utc)/3600 and strict created_at_utc < tau_t.
Each headline text is headline + summary joined with a sentence boundary.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from vol_data.io import write_parquet_atomic
from vol_features.news_features import article_text

ROOT = Path(__file__).resolve().parent.parent


def build_windows() -> pl.DataFrame:
    panel = pl.read_parquet(ROOT / "run_market/data/gold/panel_vti.parquet").sort("session_date")
    news = pl.read_parquet(ROOT / "run_market/data/silver/news.parquet").sort(
        ["created_at_utc", "article_id"]
    )
    headlines = news.get_column("headline").to_list()
    summaries = news.get_column("summary").to_list()
    created_ns = news["created_at_utc"].dt.timestamp("ns").to_numpy().astype(np.int64)
    texts = [
        article_text(str(h), str(s) if s is not None else None)
        for h, s in zip(headlines, summaries, strict=True)
    ]
    taus = panel["tau_utc_ns"].to_numpy().astype(np.int64)
    window_ns = 24 * 3600 * 1_000_000_000
    out_texts: list[list[str]] = []
    out_dt: list[list[float]] = []
    for tau in taus:
        left = int(np.searchsorted(created_ns, int(tau) - window_ns, side="left"))
        right = int(np.searchsorted(created_ns, int(tau), side="left"))
        take = min(64, right - left)
        idxs = range(right - take, right)
        out_texts.append([str(texts[j]) for j in idxs])
        out_dt.append([float(int(tau) - int(created_ns[j])) / 3_600_000_000_000.0 for j in idxs])
    return pl.DataFrame(
        {
            "session_date": panel["session_date"],
            "news_texts": out_texts,
            "news_dt_hours": out_dt,
        },
        schema={
            "session_date": pl.Date,
            "news_texts": pl.List(pl.String),
            "news_dt_hours": pl.List(pl.Float64),
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default=str(ROOT / "run_market/cross_attention_exact/news_windows_most_recent_64.parquet"),
    )
    args = ap.parse_args()
    df = build_windows()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(df, out)
    lens = df["news_texts"].list.len().to_numpy()
    max_dt = max(max(x) if x else 0.0 for x in df["news_dt_hours"].to_list())
    print(
        f"wrote {out} rows={df.height} len[min/mean/max]="
        f"{lens.min()}/{lens.mean():.2f}/{lens.max()} "
        f"max_dt_h={max_dt:.4f} rows_lt64={(lens < 64).sum()}"
    )


if __name__ == "__main__":
    main()
