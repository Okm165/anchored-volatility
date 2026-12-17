"""Immutable data-lake IO helpers: atomic writes, row-group sizing, SHA-256 manifests."""

from __future__ import annotations

import hashlib
import io
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, cast

from vol_core.validation import is_sha256_hex

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import polars as pl


@dataclass(frozen=True, slots=True)
class LakePaths:
    root: Path

    @property
    def bronze(self) -> Path:
        return self.root / "data" / "bronze"

    @property
    def silver(self) -> Path:
        return self.root / "data" / "silver"

    @property
    def gold(self) -> Path:
        return self.root / "data" / "gold"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    def ensure(self) -> None:
        for p in (self.bronze, self.silver, self.gold, self.artifacts):
            p.mkdir(parents=True, exist_ok=True)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dataframe_content_sha256(df: pl.DataFrame) -> str:
    """Deterministic content hash over schema + Arrow IPC bytes."""
    buf = io.BytesIO()
    df.write_ipc(buf)
    return sha256_bytes(buf.getvalue())


def _atomic_temp_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex}")


def write_bytes_atomic(path: Path, payload: bytes) -> str:
    tmp = _atomic_temp_path(path)
    try:
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return sha256_bytes(payload)


def write_text_atomic(path: Path, text: str) -> str:
    return write_bytes_atomic(path, text.encode("utf-8"))


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> str:
    text = json.dumps(payload, indent=indent, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return write_text_atomic(path, text + "\n")


def write_parquet_atomic(
    df: pl.DataFrame,
    path: Path,
    *,
    sort_by: list[str] | None = None,
    row_group_size: int = 250_000,
) -> str:
    """Sort, write and fsync an immutable Parquet snapshot atomically.

    Returns SHA-256 of the written file bytes.  Row-group size follows the
    Polars/DuckDB sweet spot (~250k-300k rows) for large frames.
    """
    if sort_by:
        df = df.sort(sort_by)
    tmp = _atomic_temp_path(path)
    try:
        df.write_parquet(
            tmp,
            compression="zstd",
            row_group_size=max(1, min(row_group_size, max(df.height, 1))),
            statistics=True,
        )
        with tmp.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return sha256_file(path)


def update_sha256_manifest(path: Path, entries: Mapping[str, str]) -> dict[str, str]:
    """Merge entries into ``sha256sums.json`` deterministically."""
    existing: dict[str, str] = {}
    if path.exists():
        try:
            loaded: object = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Cannot read SHA-256 manifest {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Malformed SHA-256 manifest {path}: expected string mapping")
        loaded_map = cast("dict[object, object]", loaded)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in loaded_map.items()):
            raise ValueError(f"Malformed SHA-256 manifest {path}: expected string mapping")
        existing = {
            k: v for k, v in loaded_map.items() if isinstance(k, str) and isinstance(v, str)
        }
    merged = dict(existing)
    merged.update(entries)
    ordered = dict(sorted(merged.items()))
    write_json_atomic(path, ordered)
    return ordered


def write_sha256_manifest_exact(path: Path, entries: Mapping[str, str]) -> dict[str, str]:
    """Replace ``sha256sums.json`` with exactly ``entries`` (no stale snapshot keys)."""
    ordered = {k: v for k, v in sorted(entries.items())}
    write_json_atomic(path, ordered)
    return ordered


def _strict_manifest_object(pairs: list[tuple[object, object]]) -> dict[object, object]:
    out: dict[object, object] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate manifest key {key!r}")
        out[key] = value
    return out


def _unsafe_relative_path(value: object) -> bool:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\\" in value
        or "\x00" in value
        or value.startswith("/")
    ):
        return True
    pure = PurePosixPath(value)
    return (
        pure.is_absolute()
        or not pure.parts
        or pure.as_posix() != value
        or any(part in ("", ".", "..") for part in pure.parts)
        or ":" in pure.parts[0]
    )


def _manifest_path_problem(rel: object) -> str | None:
    return f"unsafe path {rel!r}" if _unsafe_relative_path(rel) else None


def _read_manifest_object(manifest_path: Path) -> dict[object, object]:
    if not manifest_path.is_file():
        raise ValueError(f"Missing SHA-256 manifest: {manifest_path}")
    try:
        raw: object = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_manifest_object,
        )
    except Exception as exc:
        raise ValueError(f"Cannot read SHA-256 manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"SHA-256 manifest {manifest_path} is not a JSON object")
    return cast("dict[object, object]", raw)


def _partition_manifest_entries(
    raw: Mapping[object, object], required_rel_paths: Sequence[str]
) -> tuple[dict[str, str], list[str], list[str], list[str]]:
    malformed_entries: list[str] = []
    entries: dict[str, str] = {}
    invalid_paths: list[str] = []
    for key, value in raw.items():
        if not isinstance(key, str) or _manifest_path_problem(key) is not None:
            invalid_paths.append(str(key))
            continue
        if not is_sha256_hex(value):
            malformed_entries.append(f"{key!r}={value!r}")
            continue
        entries[key] = value
    missing_required = [rel for rel in required_rel_paths if rel not in entries]
    return (entries, malformed_entries, missing_required, invalid_paths)


def _scan_manifest_files(
    root: Path, entries: Mapping[str, str], invalid_paths: list[str]
) -> tuple[list[str], list[str]]:
    missing_files: list[str] = []
    mismatches: list[str] = []
    root_resolved = root.resolve()
    for rel, expected in sorted(entries.items()):
        target = root / rel
        try:
            target_resolved = target.resolve()
        except OSError:
            invalid_paths.append(rel)
            continue
        if not target_resolved.is_relative_to(root_resolved):
            invalid_paths.append(rel)
            continue
        if not target.is_file():
            missing_files.append(rel)
            continue
        actual = sha256_file(target)
        if actual != expected:
            mismatches.append(f"{rel} (expected {expected[:12]}, got {actual[:12]})")
    return (missing_files, mismatches)


def verify_sha256_manifest_exact(
    root: Path,
    manifest_path: Path,
    required_rel_paths: Sequence[str],
) -> dict[str, str]:
    """Verify an exact SHA-256 snapshot manifest and every file it references.

    Rejects duplicate JSON keys, non-hex digests, unsafe paths (including
    backslashes, traversal and symlinks escaping ``root``), missing required
    entries, missing files and hash mismatches.  Returns the validated mapping.
    """
    raw = _read_manifest_object(manifest_path)
    entries, malformed, missing_required, invalid_paths = _partition_manifest_entries(
        raw, required_rel_paths
    )
    missing_files, mismatches = _scan_manifest_files(root, entries, invalid_paths)
    problems: list[str] = []
    if malformed:
        problems.append(f"malformed entries {malformed[:5]}")
    if missing_required:
        problems.append(f"missing required entries {missing_required[:5]}")
    if invalid_paths:
        problems.append(f"unsafe manifest paths {invalid_paths[:5]}")
    if missing_files:
        problems.append(f"missing files {missing_files[:5]}")
    if mismatches:
        problems.append(f"hash mismatches {mismatches[:5]}")
    if problems:
        raise ValueError("SHA-256 manifest verification failed: " + "; ".join(problems))
    return entries


def validate_relative_posix_path(value: object, *, label: str) -> str:
    """Validate a canonical relative POSIX path (no traversal, no backslashes/NUL).

    Returns the validated string.  Raises ``ValueError`` with a stable message
    that names the offending field so callers can surface actionable errors.
    """
    if _unsafe_relative_path(value):
        raise ValueError(f"Unsafe {label} path {value!r}")
    return cast("str", value)
