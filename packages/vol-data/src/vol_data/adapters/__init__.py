"""Imperative-shell data adapters (last-mile vendor boundary), returning Result frames.

Each provider lives in its own focused module; this package exposes only the
adapter objects and parser entrypoints used by the provider layer, tests and
orchestration.  No feature math lives here and no adapter reads a future
timestamp.
"""

from __future__ import annotations

from vol_data.adapters.alpaca_bars import AlpacaBarsAdapter as AlpacaBarsAdapter
from vol_data.adapters.alpaca_bars import parse_bar_rows as parse_bar_rows
from vol_data.adapters.alpaca_news import AlpacaNewsAdapter as AlpacaNewsAdapter
from vol_data.adapters.base import AlpacaCredentials as AlpacaCredentials
from vol_data.adapters.base import MonotonicRateLimiter as MonotonicRateLimiter
from vol_data.adapters.base import with_retries as with_retries
from vol_data.adapters.cboe import CboeAdapter as CboeAdapter
from vol_data.adapters.cboe import parse_cboe_csvs as parse_cboe_csvs
from vol_data.contracts import DataSourceError as DataSourceError
