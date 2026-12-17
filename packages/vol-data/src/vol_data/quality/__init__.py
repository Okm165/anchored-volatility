"""Pre-model data quality gates and anomaly detection.

Every frame flowing from bronze to silver and from silver to the causal gold panel
passes through these checks.  The goal is not only to satisfy Dataframely schema
contracts but also to *surface anomalies* that silently destroy volatility
estimates: extended-hours bars, missing 5-minute bars, half-days, IEX-only volume,
duplicate/truncated news timestamps, missing CBOE sessions and look-ahead clocks.
"""

from __future__ import annotations

from vol_data.quality.bars import audit_bars as audit_bars
from vol_data.quality.cboe import audit_cboe as audit_cboe
from vol_data.quality.news import audit_news as audit_news
from vol_data.quality.report import DataQualityError as DataQualityError
from vol_data.quality.report import DataQualityReport as DataQualityReport
