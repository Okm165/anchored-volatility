"""Generic ingestion/lake-boundary tests independent of any concrete vendor SDK."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import polars as pl
from vol_core.result import Err, Ok
from vol_data.adapters import DataSourceError
from vol_data.contracts import DatasetSnapshot, IngestRequest
from vol_data.ingestion import ingest_dataset
from vol_data.lake import default_bronze_layout
from vol_data.providers import SyntheticDataProvider
from vol_data.synthetic import generate_synthetic_dataset

if TYPE_CHECKING:
    from pathlib import Path


def test_synthetic_provider_is_entity_generic_and_writes_exact_manifest(tmp_path: Path) -> None:
    request = IngestRequest(
        entity_id="QQQ",
        start_date=dt.date(2024, 1, 2),
        end_date=dt.date(2024, 1, 12),
        synthetic_seed=7,
        max_articles_per_day=4,
    )
    res = ingest_dataset(tmp_path, SyntheticDataProvider(), request)
    assert isinstance(res, Ok)
    meta = res.value
    assert meta["source"] == "synthetic"
    layout = default_bronze_layout("QQQ")
    assert layout.bars == "bars_qqq_5m.parquet"
    paths = layout.paths(tmp_path)
    assert paths["bars"].exists() and paths["news"].exists() and paths["volatility"].exists()
    bars = pl.read_parquet(paths["bars"])
    assert set(bars.get_column("entity_id").to_list()) == {"QQQ"}
    manifest = json.loads(paths["sha"].read_text())
    assert set(manifest) == {
        "data/bronze/bars_qqq_5m.parquet",
        "data/bronze/news.parquet",
        "data/bronze/cboe_vol.parquet",
    }
    assert json.loads(paths["source"].read_text()) == meta


@dataclass
class _StubProvider:
    payload: DatasetSnapshot | None = None
    error: str | None = None

    @property
    def name(self) -> str:
        return "stub"

    def fetch(self, request: IngestRequest) -> Ok[DatasetSnapshot] | Err[DataSourceError]:
        if self.error is not None:
            return Err(DataSourceError(self.name, self.error))
        assert self.payload is not None
        return Ok(self.payload)


def test_custom_provider_snapshot_and_failure_contract(tmp_path: Path) -> None:
    ds = generate_synthetic_dataset("2024-01-02", "2024-01-05", seed=3, entity_id="ABC")
    snapshot = DatasetSnapshot(
        entity_id="ABC",
        bars=ds.bars,
        news=ds.news,
        volatility=ds.cboe,
        raw_files={"vendor/sample.txt": b"opaque-vendor-payload"},
        source_meta={"source": "custom-vendor", "note": "generic provider contract"},
    )
    request = IngestRequest(
        entity_id="ABC", start_date=dt.date(2024, 1, 2), end_date=dt.date(2024, 1, 5)
    )
    res = ingest_dataset(tmp_path / "ok", _StubProvider(payload=snapshot), request)
    assert isinstance(res, Ok)
    assert res.value["source"] == "custom-vendor"
    raw_path = tmp_path / "ok" / "data/bronze/vendor/sample.txt"
    assert raw_path.read_bytes() == b"opaque-vendor-payload"
    manifest = json.loads((tmp_path / "ok/data/bronze/sha256sums.json").read_text())
    assert "data/bronze/vendor/sample.txt" in manifest
    assert "data/bronze/bars_abc_5m.parquet" in manifest

    failed = ingest_dataset(tmp_path / "bad", _StubProvider(error="boom"), request)
    assert isinstance(failed, Err) and "boom" in failed.error.message

    mismatch_request = IngestRequest(
        entity_id="XYZ", start_date=dt.date(2024, 1, 2), end_date=dt.date(2024, 1, 5)
    )
    mismatch = ingest_dataset(
        tmp_path / "mismatch", _StubProvider(payload=snapshot), mismatch_request
    )
    assert isinstance(mismatch, Err) and "entity_id" in mismatch.error.message
    assert not (tmp_path / "mismatch" / "data").exists()


def test_ingest_request_validation_and_bronze_layout_rejects_bad_dates(tmp_path: Path) -> None:
    bad = IngestRequest(
        entity_id="VTI", start_date=dt.date(2024, 1, 5), end_date=dt.date(2024, 1, 2)
    )
    res = ingest_dataset(tmp_path, SyntheticDataProvider(), bad)
    assert isinstance(res, Err)
    bad_entity = IngestRequest(
        entity_id="  ", start_date=dt.date(2024, 1, 2), end_date=dt.date(2024, 1, 5)
    )
    assert isinstance(
        ingest_dataset(tmp_path, SyntheticDataProvider(), bad_entity),
        Err,
    )


def test_generic_lake_layouts_use_entity_slug_paths() -> None:
    from vol_data.lake import default_bronze_layout, default_gold_layout, default_silver_layout

    assert default_bronze_layout().bars == "bars_vti_5m.parquet"
    assert default_silver_layout().bars == "bars_vti_5m.parquet"
    assert default_gold_layout().panel == "panel_vti.parquet"
    assert default_silver_layout("QQQ").bars == "bars_qqq_5m.parquet"
    assert default_gold_layout("QQQ").panel == "panel_qqq.parquet"


def test_verify_sha256_manifest_exact_detects_tamper_missing_and_traversal(tmp_path: Path) -> None:
    import pytest
    from vol_data.io import verify_sha256_manifest_exact

    req = IngestRequest(
        entity_id="VTI",
        start_date=dt.date(2024, 1, 2),
        end_date=dt.date(2024, 1, 5),
        synthetic_seed=3,
    )
    res = ingest_dataset(tmp_path, SyntheticDataProvider(), req)
    assert isinstance(res, Ok)
    layout = default_bronze_layout("VTI")
    b = layout.paths(tmp_path)
    required = [
        f"data/bronze/{layout.bars}",
        f"data/bronze/{layout.news}",
        f"data/bronze/{layout.volatility}",
    ]
    entries = verify_sha256_manifest_exact(tmp_path, b["sha"], required)
    assert set(required) <= set(entries)
    # Tampered file bytes -> mismatch
    b["news"].write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatches"):
        verify_sha256_manifest_exact(tmp_path, b["sha"], required)
    # Missing required manifest entry
    import json

    trimmed = {k: v for k, v in entries.items() if not k.endswith("cboe_vol.parquet")}
    b["sha"].write_text(json.dumps(trimmed), encoding="utf-8")
    with pytest.raises(ValueError, match="missing required entries"):
        verify_sha256_manifest_exact(tmp_path, b["sha"], required)
    # Path traversal entry rejected before touching files
    malicious = {**entries, "../escape.txt": "deadbeef"}
    b["sha"].write_text(json.dumps(malicious), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe manifest paths"):
        verify_sha256_manifest_exact(tmp_path, b["sha"], required)


def test_entity_id_and_raw_file_paths_cannot_escape_lake(tmp_path: Path) -> None:
    import pytest
    from vol_data.contracts import IngestRequest
    from vol_data.lake import default_bronze_layout, write_bronze_snapshot

    ds = generate_synthetic_dataset("2024-01-02", "2024-01-05", seed=3, entity_id="ABC")
    for bad_id in ("../escape", "a/b", "..", " bad", "bad "):
        req = IngestRequest(
            entity_id=bad_id,
            start_date=dt.date(2024, 1, 2),
            end_date=dt.date(2024, 1, 5),
        )
        with pytest.raises(ValueError, match="entity_id"):
            req.validate()
    layout = default_bronze_layout("ABC")
    for raw_key in ("../escape.txt", "/abs.txt", "vendor/../../escape.txt", ".", "a//b"):
        snapshot = DatasetSnapshot(
            entity_id="ABC",
            bars=ds.bars,
            news=ds.news,
            volatility=ds.cboe,
            raw_files={raw_key: b"payload"},
            source_meta={"source": "evil"},
        )
        root = tmp_path / f"unsafe-{abs(hash(raw_key))}"
        with pytest.raises(ValueError, match="Unsafe raw file path"):
            write_bronze_snapshot(root, snapshot, layout=layout)
        assert not (root.parent / "escape.txt").exists()
    # Unsafe snapshot entity_id / layout names are rejected before writing.
    from vol_data.lake import BronzeLayout

    bad_snapshot = DatasetSnapshot(
        entity_id="../escape",
        bars=ds.bars,
        news=ds.news,
        volatility=ds.cboe,
        source_meta={"source": "evil"},
    )
    with pytest.raises(ValueError, match="entity_id"):
        write_bronze_snapshot(tmp_path / "bad-entity", bad_snapshot)
    with pytest.raises(ValueError, match="Unsafe bronze layout"):
        write_bronze_snapshot(
            tmp_path / "bad-layout",
            snapshot,
            layout=BronzeLayout(
                bars="../bars.parquet", news="news.parquet", volatility="v.parquet"
            ),
        )
    # Raw key colliding with a canonical bronze filename is rejected before writing.
    root = tmp_path / "collision"
    snapshot = DatasetSnapshot(
        entity_id="ABC",
        bars=ds.bars,
        news=ds.news,
        volatility=ds.cboe,
        raw_files={"news.parquet": b"not parquet"},
        source_meta={"source": "evil"},
    )
    with pytest.raises(ValueError, match="collides"):
        write_bronze_snapshot(root, snapshot, layout=layout)
    assert not layout.paths(root)["news"].exists()


def test_verify_sha256_manifest_exact_rejects_duplicate_nonhex_backslash_and_symlink(
    tmp_path: Path,
) -> None:
    import pytest
    from vol_core.hashing import sha256_file
    from vol_data.io import verify_sha256_manifest_exact

    root = tmp_path / "root"
    req = IngestRequest(
        entity_id="VTI",
        start_date=dt.date(2024, 1, 2),
        end_date=dt.date(2024, 1, 5),
        synthetic_seed=3,
    )
    res = ingest_dataset(root, SyntheticDataProvider(), req)
    assert isinstance(res, Ok)
    layout = default_bronze_layout("VTI")
    b = layout.paths(root)
    required = [
        f"data/bronze/{layout.bars}",
        f"data/bronze/{layout.news}",
        f"data/bronze/{layout.volatility}",
    ]
    entries = verify_sha256_manifest_exact(root, b["sha"], required)

    # Duplicate JSON keys are rejected by the strict object parser.
    dup_text = (
        f'{{"{required[0]}": "{entries[required[0]]}", "{required[0]}": "{entries[required[0]]}"}}'
    )
    b["sha"].write_text(dup_text, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate manifest key"):
        verify_sha256_manifest_exact(root, b["sha"], required)

    # Non-hex digest is reported as malformed rather than a generic mismatch.
    bad_digest = {**entries, required[0]: "not-a-sha256-digest"}
    b["sha"].write_text(json.dumps(bad_digest), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed entries"):
        verify_sha256_manifest_exact(root, b["sha"], required)

    # Backslash paths are rejected before touching the filesystem.
    bad_backslash = {**entries, "data\\bronze\\escape.parquet": "0" * 64}
    b["sha"].write_text(json.dumps(bad_backslash), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe manifest paths"):
        verify_sha256_manifest_exact(root, b["sha"], required)

    # A symlink inside the lake pointing outside root cannot satisfy a manifest entry.
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"outside payload")
    symlink = root / "data" / "bronze" / "escape_link.parquet"
    symlink.symlink_to(outside)
    symlink_entries = {
        **entries,
        "data/bronze/escape_link.parquet": sha256_file(outside),
    }
    b["sha"].write_text(json.dumps(symlink_entries), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe manifest paths"):
        verify_sha256_manifest_exact(root, b["sha"], required)
