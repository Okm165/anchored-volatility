"""Generic lake layouts, bronze snapshot sink and immutable SHA-256 manifests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict, cast

from vol_data.contracts import DatasetSnapshot, SourceMetadata, validate_entity_id
from vol_data.io import (
    LakePaths,
    validate_relative_posix_path,
    write_bytes_atomic,
    write_json_atomic,
    write_parquet_atomic,
    write_sha256_manifest_exact,
)

if TYPE_CHECKING:
    from pathlib import Path


class BronzePaths(TypedDict):
    bars: Path
    news: Path
    volatility: Path
    sha: Path
    source: Path


class SilverPaths(TypedDict):
    bars: Path
    news: Path
    volatility: Path
    quality_report: Path


class GoldPaths(TypedDict):
    panel: Path
    pre_model_report: Path
    causality_report: Path
    panel_qa: Path
    cache_dir: Path


def _validate_layout(prefix: str, fields: dict[str, str]) -> None:
    for field_name, rel_name in fields.items():
        validate_relative_posix_path(rel_name, label=f"{prefix} layout {field_name}")
    if len(set(fields.values())) != len(fields):
        raise ValueError(f"{prefix} layout filenames must be distinct")


@dataclass(frozen=True, slots=True)
class BronzeLayout:
    """Logical bronze dataset filenames (relative to ``data/bronze``)."""

    bars: str
    news: str
    volatility: str
    manifest: str = "sha256sums.json"
    source_meta: str = "source.json"

    def validate(self) -> None:
        _validate_layout(
            "bronze",
            {
                "bars": self.bars,
                "news": self.news,
                "volatility": self.volatility,
                "manifest": self.manifest,
                "source_meta": self.source_meta,
            },
        )

    def paths(self, root: Path) -> BronzePaths:
        self.validate()
        base = LakePaths(root).bronze
        return {
            "bars": base / self.bars,
            "news": base / self.news,
            "volatility": base / self.volatility,
            "sha": base / self.manifest,
            "source": base / self.source_meta,
        }


@dataclass(frozen=True, slots=True)
class SilverLayout:
    """Logical silver dataset filenames (relative to ``data/silver``)."""

    bars: str
    news: str
    volatility: str
    quality_report: str = "quality_report.json"

    def validate(self) -> None:
        _validate_layout(
            "silver",
            {
                "bars": self.bars,
                "news": self.news,
                "volatility": self.volatility,
                "quality_report": self.quality_report,
            },
        )

    def paths(self, root: Path) -> SilverPaths:
        self.validate()
        base = LakePaths(root).silver
        return {
            "bars": base / self.bars,
            "news": base / self.news,
            "volatility": base / self.volatility,
            "quality_report": base / self.quality_report,
        }


@dataclass(frozen=True, slots=True)
class GoldLayout:
    """Logical gold dataset filenames (relative to ``data/gold``)."""

    panel: str
    pre_model_report: str = "pre_model_report.json"
    causality_report: str = "causality_report.json"
    panel_qa: str = "panel_qa.json"
    cache_dir: str = "chrono_bert"

    def validate(self) -> None:
        _validate_layout(
            "gold",
            {
                "panel": self.panel,
                "pre_model_report": self.pre_model_report,
                "causality_report": self.causality_report,
                "panel_qa": self.panel_qa,
                "cache_dir": self.cache_dir,
            },
        )

    def paths(self, root: Path) -> GoldPaths:
        self.validate()
        base = LakePaths(root).gold
        return {
            "panel": base / self.panel,
            "pre_model_report": base / self.pre_model_report,
            "causality_report": base / self.causality_report,
            "panel_qa": base / self.panel_qa,
            "cache_dir": base / self.cache_dir,
        }


def default_bronze_layout(entity_id: str = "VTI") -> BronzeLayout:
    """Canonical bronze lake filenames for the requested instrument."""
    validate_entity_id(entity_id)
    entity_slug = entity_id.strip().lower()
    return BronzeLayout(
        bars=f"bars_{entity_slug}_5m.parquet", news="news.parquet", volatility="cboe_vol.parquet"
    )


def default_silver_layout(entity_id: str = "VTI") -> SilverLayout:
    validate_entity_id(entity_id)
    slug = entity_id.strip().lower()
    return SilverLayout(
        bars=f"bars_{slug}_5m.parquet", news="news.parquet", volatility="cboe_vol.parquet"
    )


def default_gold_layout(entity_id: str = "VTI") -> GoldLayout:
    validate_entity_id(entity_id)
    slug = entity_id.strip().lower()
    return GoldLayout(panel=f"panel_{slug}.parquet")


def _validate_snapshot_raw_files(
    snapshot: DatasetSnapshot, reserved: set[str]
) -> list[tuple[str, bytes]]:
    validated_raw: list[tuple[str, bytes]] = []
    seen_raw_keys: set[str] = set()
    for raw_key, payload in sorted(snapshot.raw_files.items()):
        validate_relative_posix_path(raw_key, label="raw file")
        if raw_key in reserved or raw_key in seen_raw_keys:
            raise ValueError(f"Raw file path collides with another bronze artifact: {raw_key!r}")
        seen_raw_keys.add(raw_key)
        validated_raw.append((f"data/bronze/{raw_key}", payload))
    return validated_raw


def bronze_manifest_paths(layout: BronzeLayout) -> list[str]:
    """Required relative bronze manifest entries for a layout."""
    return [f"data/bronze/{name}" for name in (layout.bars, layout.news, layout.volatility)]


def _reserved_paths(reserved: set[str], chosen: BronzeLayout) -> set[str]:
    return {f"data/bronze/{name}" for name in reserved} | {
        f"data/bronze/{chosen.bars}",
        f"data/bronze/{chosen.news}",
        f"data/bronze/{chosen.volatility}",
    }


def write_bronze_snapshot(
    root: Path, snapshot: DatasetSnapshot, *, layout: BronzeLayout | None = None
) -> SourceMetadata:
    """Write a snapshot atomically, replace the SHA manifest and clean stale optionals."""
    LakePaths(root).ensure()
    validate_entity_id(snapshot.entity_id)
    chosen = layout or default_bronze_layout(snapshot.entity_id)
    chosen.validate()
    b = chosen.paths(root)
    reserved = {chosen.bars, chosen.news, chosen.volatility, chosen.manifest, chosen.source_meta}
    validated_raw = _validate_snapshot_raw_files(snapshot, reserved)
    entries: dict[str, str] = {
        f"data/bronze/{chosen.bars}": write_parquet_atomic(
            snapshot.bars, b["bars"], sort_by=["entity_id", "ts_utc"]
        ),
        f"data/bronze/{chosen.news}": write_parquet_atomic(
            snapshot.news, b["news"], sort_by=["created_at_utc", "article_id"]
        ),
        f"data/bronze/{chosen.volatility}": write_parquet_atomic(
            snapshot.volatility, b["volatility"], sort_by=["session_date"]
        ),
    }
    for rel, payload in validated_raw:
        entries[rel] = write_bytes_atomic(root / rel, payload)
    old_raw_entries: dict[str, str] = {}
    if b["sha"].is_file():
        try:
            loaded_raw: object = json.loads(b["sha"].read_text(encoding="utf-8"))
            if isinstance(loaded_raw, dict):
                loaded_old = cast("dict[object, object]", loaded_raw)
                old_raw_entries = {
                    str(k): str(v)
                    for k, v in loaded_old.items()
                    if str(k).startswith("data/bronze/")
                }
        except Exception:
            old_raw_entries = {}
    stale_raw = sorted(set(old_raw_entries) - set(entries) - set(_reserved_paths(reserved, chosen)))
    write_sha256_manifest_exact(b["sha"], entries)
    for rel in stale_raw:
        stale_path = root / rel
        try:
            resolved = stale_path.resolve()
            if resolved.is_relative_to(b["bars"].parent.resolve()) and stale_path.is_file():
                stale_path.unlink()
        except OSError:
            continue
    meta = cast("SourceMetadata", dict(snapshot.source_meta))
    write_json_atomic(b["source"], meta)
    return meta


def bronze_paths(root: Path, entity_id: str = "VTI") -> BronzePaths:
    """Role-keyed bronze path accessor backed by the generic :class:`BronzeLayout`."""
    return default_bronze_layout(entity_id).paths(root)


def silver_paths(root: Path, entity_id: str = "VTI") -> SilverPaths:
    return default_silver_layout(entity_id).paths(root)


def gold_paths(root: Path, entity_id: str = "VTI") -> GoldPaths:
    return default_gold_layout(entity_id).paths(root)
