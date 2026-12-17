"""Checkpoint-isolated text embedding cache with atomic checksummed persistence."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import uuid
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import polars as pl
from vol_core.validation import is_sha256_hex, is_strict_int

if TYPE_CHECKING:
    from vol_models.neural.text_config import TextEncoder


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_HASH_SUFFIX_RE = re.compile(r"^.+?-[0-9a-f]{16}$")


def _safe_model_key(model_id: str) -> str:
    sanitized = "".join(c if c.isalnum() or c in "-_." else "_" for c in model_id)
    if not sanitized or sanitized in {".", ".."} or ".." in sanitized:
        raise ValueError(f"Unsafe embedding cache model_id: {model_id!r}")
    # Unsanitized IDs keep their historical directory name.  IDs that needed
    # sanitization receive a hash suffix; safe IDs that happen to match that
    # suffix shape also receive one so two distinct model_ids can never collide.
    if sanitized != model_id or _HASH_SUFFIX_RE.fullmatch(sanitized):
        digest = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:16]
        return f"{sanitized}-{digest}"
    return sanitized


def _canonical_signature(signature: object) -> dict[str, Any] | None:
    if signature is None:
        return None
    if not isinstance(signature, Mapping):
        raise ValueError("encoder.cache_signature must be a mapping or None")
    signature_map = cast("Mapping[object, object]", signature)
    raw: dict[str, Any] = {str(k): v for k, v in signature_map.items()}
    try:
        canonical = cast("object", json.loads(json.dumps(raw, sort_keys=True, allow_nan=False)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"encoder.cache_signature must be JSON-serializable: {exc}") from exc
    if not isinstance(canonical, dict):
        raise ValueError("encoder.cache_signature must serialize to a JSON object")
    canonical_map = cast("dict[object, object]", canonical)
    return {str(k): v for k, v in canonical_map.items()}


@contextlib.contextmanager
def _cache_lock(cache_dir: Path) -> Generator[None, None, None]:
    lock_path = cache_dir / ".cache.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TextEmbeddingCache:
    """Disk-backed per-checkpoint embedding cache with model-id isolation checks."""

    def __init__(self, root: Path, encoder: TextEncoder) -> None:
        self.root = Path(root)
        self.encoder = encoder
        model_id_obj = cast("object", encoder.model_id)
        if not isinstance(model_id_obj, str) or not model_id_obj.strip():
            raise ValueError("encoder.model_id must be a non-empty string")
        self.model_id = model_id_obj
        raw_dim = encoder.embedding_dim
        if not is_strict_int(raw_dim) or raw_dim < 1:
            raise ValueError("encoder.embedding_dim must be an integer >= 1")
        self.dim = raw_dim
        self.cache_signature = _canonical_signature(getattr(encoder, "cache_signature", None))
        safe_key = _safe_model_key(self.model_id)
        self.cache_dir = self.root / safe_key
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._parquet = self.cache_dir / "embeddings.parquet"
        self._meta = self.cache_dir / "meta.json"
        self._pending_meta = self.cache_dir / "meta.json.pending"
        self._cache: dict[str, np.ndarray] = {}
        with _cache_lock(self.cache_dir):
            self._load()
        self._dirty = False

    @staticmethod
    def _is_unit_norm(vec: np.ndarray) -> bool:
        norm = float(np.linalg.norm(vec.astype(np.float64)))
        return math.isfinite(norm) and math.isclose(norm, 1.0, rel_tol=0.0, abs_tol=0.001)

    def _validate_meta(self, loaded: object) -> dict[str, Any]:
        if not isinstance(loaded, dict):
            raise ValueError(f"Embedding cache meta.json is not an object: {self._meta}")
        loaded_map = cast("dict[object, object]", loaded)
        loaded_meta: dict[str, Any] = {str(k): v for k, v in loaded_map.items()}
        if loaded_meta.get("model_id") != self.model_id:
            raise ValueError(
                f"Embedding cache model_id mismatch in {self.cache_dir}: "
                f"{loaded_meta.get('model_id')!r} != {self.model_id!r}"
            )
        stored_dim = loaded_meta.get("embedding_dim")
        if not is_strict_int(stored_dim) or stored_dim != self.dim:
            raise ValueError("Embedding cache dimension mismatch")
        if "dtype" in loaded_meta and loaded_meta.get("dtype") != "float32-le":
            raise ValueError(
                f"Embedding cache dtype mismatch in {self.cache_dir}: "
                f"{loaded_meta.get('dtype')!r} != 'float32-le'"
            )
        if (
            self.cache_signature is not None or "cache_signature" in loaded_meta
        ) and loaded_meta.get("cache_signature") != self.cache_signature:
            raise ValueError(
                f"Embedding cache cache_signature mismatch in {self.cache_dir}: "
                f"stored={loaded_meta.get('cache_signature')!r} "
                f"current={self.cache_signature!r}"
            )
        return loaded_meta

    def _read_parquet_entries(self, path: Path) -> dict[str, np.ndarray]:
        df = pl.read_parquet(path)
        if df.columns != ["text_sha256", "embedding_bytes"]:
            raise ValueError(f"Unexpected embedding cache schema: {df.columns}")
        hash_col = df.get_column("text_sha256")
        if hash_col.is_duplicated().any():
            dup_col = hash_col.filter(hash_col.is_duplicated())
            dup = sorted({str(h) for h in dup_col.to_list()})[:5]
            raise ValueError(f"Duplicate text_sha256 row in embedding cache: {dup}")
        raw_hashes = [str(h) for h in hash_col.to_list()]
        entries: dict[str, np.ndarray] = {}
        for key, b in zip(raw_hashes, df.get_column("embedding_bytes").to_list(), strict=True):
            try:
                raw = bytes(b)
                arr = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
            except Exception as exc:
                raise ValueError(f"Corrupt cached embedding bytes for hash {key}: {exc}") from exc
            if arr.shape != (self.dim,):
                raise ValueError(f"Corrupt cached embedding shape {arr.shape} for hash {key}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Corrupt non-finite cached embedding for hash {key}")
            if not self._is_unit_norm(arr):
                raise ValueError(
                    f"Corrupt non-unit-norm cached embedding for hash {key} "
                    f"(norm={float(np.linalg.norm(arr.astype(np.float64))):.6g})"
                )
            entries[key] = arr
        for key in raw_hashes:
            if not is_sha256_hex(key):
                raise ValueError(f"Malformed text_sha256 in embedding cache: {key!r}")
        return entries

    def _load_disk_entries(self) -> dict[str, np.ndarray]:
        try:
            loaded_obj = json.loads(self._meta.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Cannot read embedding cache meta.json: {exc}") from exc
        loaded_meta = self._validate_meta(loaded_obj)
        entries = self._read_parquet_entries(self._parquet)
        if "dtype" not in loaded_meta:
            raise ValueError("Embedding cache meta.json missing required field 'dtype'")
        if "count" not in loaded_meta:
            raise ValueError("Embedding cache meta.json missing required field 'count'")
        stored_count = loaded_meta["count"]
        if not is_strict_int(stored_count) or stored_count < 0:
            raise ValueError(
                f"Embedding cache count mismatch in {self.cache_dir}: invalid meta count"
            )
        if stored_count != len(entries):
            raise ValueError(
                f"Embedding cache count mismatch in {self.cache_dir}: "
                f"meta={stored_count} parquet={len(entries)}"
            )
        stored_sha = loaded_meta.get("embeddings_sha256")
        if not is_sha256_hex(stored_sha):
            raise ValueError("Embedding cache meta.json missing or malformed embeddings_sha256")
        actual_sha = _file_sha256(self._parquet)
        if actual_sha != stored_sha:
            raise ValueError(
                f"Embedding cache parquet checksum mismatch in {self.cache_dir}: "
                f"meta={stored_sha[:12]} actual={actual_sha[:12]}"
            )
        return entries

    def _recover_pending_commit(self) -> None:
        """Finish or roll back a flush interrupted between its two file swaps.

        ``_flush`` stages the new meta as ``meta.json.pending`` before swapping in
        the parquet.  If the parquet already matches the pending checksum the
        commit is rolled forward; otherwise the parquet swap never happened and
        the stale pending meta is discarded.  Caller must hold the cache lock.
        """
        if not self._pending_meta.exists():
            return
        try:
            pending_sha = json.loads(self._pending_meta.read_text(encoding="utf-8")).get(
                "embeddings_sha256"
            )
        except Exception:
            pending_sha = None
        if self._parquet.exists() and _file_sha256(self._parquet) == pending_sha:
            os.replace(self._pending_meta, self._meta)
        else:
            self._pending_meta.unlink()

    def _load(self) -> None:
        self._recover_pending_commit()
        meta_exists = self._meta.exists()
        parquet_exists = self._parquet.exists()
        if meta_exists and not parquet_exists:
            raise ValueError(
                f"Embedding cache {self._meta} exists without embeddings.parquet; "
                "refusing to trust a truncated cache"
            )
        if parquet_exists and not meta_exists:
            raise ValueError(
                f"Embedding cache {self._parquet} exists without meta.json; "
                "refusing to mix checkpoints"
            )
        if not parquet_exists:
            return
        self._cache = self._load_disk_entries()

    def _flush(self) -> None:
        if not self._dirty:
            return
        with _cache_lock(self.cache_dir):
            self._recover_pending_commit()
            # Merge entries written by concurrent cache instances so writers do not
            # silently drop each other's embeddings.  Validate the full on-disk
            # snapshot (meta schema/count + parquet checksum) before mutating it.
            meta_exists = self._meta.exists()
            parquet_exists = self._parquet.exists()
            if meta_exists != parquet_exists:
                raise ValueError(
                    f"Refusing to overwrite corrupt embedding cache {self.cache_dir}: "
                    "incomplete meta/parquet pair"
                )
            if meta_exists and parquet_exists:
                try:
                    disk_entries = self._load_disk_entries()
                except Exception as exc:
                    raise ValueError(
                        f"Refusing to overwrite corrupt embedding cache {self.cache_dir}: {exc}"
                    ) from exc
                for h, vec in disk_entries.items():
                    self._cache.setdefault(h, vec)
            hashes = sorted(self._cache.keys())
            blobs = [self._cache[h].astype("<f4", copy=False).tobytes() for h in hashes]
            df = pl.DataFrame(
                {
                    "text_sha256": pl.Series(hashes, dtype=pl.String),
                    "embedding_bytes": pl.Series(blobs, dtype=pl.Binary),
                }
            )
            token = f"{os.getpid()}.{uuid.uuid4().hex}"
            tmp = self._parquet.with_name(self._parquet.name + f".tmp.{token}")
            mtmp = self._meta.with_name(self._meta.name + f".tmp.{token}")
            try:
                df.write_parquet(tmp, compression="zstd")
                with tmp.open("rb") as handle:
                    os.fsync(handle.fileno())
                parquet_sha = _file_sha256(tmp)
                meta: dict[str, Any] = {
                    "model_id": self.model_id,
                    "embedding_dim": self.dim,
                    "count": len(hashes),
                    "dtype": "float32-le",
                    "embeddings_sha256": parquet_sha,
                }
                if self.cache_signature is not None:
                    meta["cache_signature"] = self.cache_signature
                mtmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                with mtmp.open("rb") as handle:
                    os.fsync(handle.fileno())
                # Two-phase commit: stage meta, swap parquet, then promote meta.
                os.replace(mtmp, self._pending_meta)
                os.replace(tmp, self._parquet)
                os.replace(self._pending_meta, self._meta)
            finally:
                for leftover in (tmp, mtmp):
                    if leftover.exists():
                        leftover.unlink()
            self._dirty = False

    def __len__(self) -> int:
        return len(self._cache)

    def encode_texts_cached(self, texts: list[str]) -> np.ndarray:
        """Return embeddings in the same order as ``texts`` using only this model_id cache."""
        texts_obj = cast("object", texts)
        if not isinstance(texts_obj, (list, tuple)):
            raise ValueError("texts must be a list or tuple of strings")
        raw_texts = cast("list[object] | tuple[object, ...]", texts_obj)
        if not raw_texts:
            return np.empty((0, self.dim), dtype=np.float32)
        if any(not isinstance(t, str) for t in raw_texts):
            raise ValueError("texts must contain only strings")
        text_list = [cast("str", t) for t in raw_texts]
        hashes = [_sha256_text(t) for t in text_list]
        missing_texts: dict[str, str] = {}
        for h, t in zip(hashes, text_list, strict=True):
            if h not in self._cache and h not in missing_texts:
                missing_texts[h] = t
        if missing_texts:
            miss_hashes = list(missing_texts.keys())
            miss_texts = [missing_texts[h] for h in miss_hashes]
            encoded = self.encoder.encode_numpy(miss_texts)
            arr: npt.NDArray[np.float32] = np.asarray(encoded, dtype=np.float32)
            if arr.ndim != 2 or arr.shape != (len(miss_texts), self.dim):
                raise ValueError(
                    f"Encoder returned shape {arr.shape}, expected ({len(miss_texts)},{self.dim})"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError("Encoder returned non-finite embeddings")
            for h, vec in zip(miss_hashes, arr, strict=True):
                vec_arr = cast("np.ndarray", vec)
                if not self._is_unit_norm(vec_arr):
                    raise ValueError(
                        "Encoder returned non-L2-normalized embeddings required by the final "
                        f"text contract (hash {h}, norm={float(np.linalg.norm(vec_arr)):.6g})"
                    )
            new_entries = {
                h: cast("np.ndarray", vec).astype(np.float32, copy=True)
                for h, vec in zip(miss_hashes, arr, strict=True)
            }
            self._cache.update(new_entries)
            self._dirty = True
            try:
                self._flush()
            except Exception:
                for h in new_entries:
                    self._cache.pop(h, None)
                self._dirty = False
                raise
        out = np.stack([self._cache[h] for h in hashes], axis=0).astype(np.float32, copy=False)
        return out
