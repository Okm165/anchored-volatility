"""Frozen text-encoder implementations: production ChronoBERT and CI hash encoder.

Configuration/protocols live in :mod:`vol_models.neural.text_config`; the
ChronoBERT runtime lives in :mod:`vol_models.neural.chrono_backend`.  This
module owns the encoder objects and the :func:`make_text_encoder` factory.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import re
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vol_core.validation import require_int

from vol_models.neural.chrono_backend import encode_texts, load_backend
from vol_models.neural.text_config import (
    PitTextBackboneConfig,
    TextEncoder,
    chrono_checkpoint_year,
    hash_encoder_model_id,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_TOKEN_RE = re.compile("[a-z0-9']+")


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def make_text_encoder(
    kind: str,
    test_year: int,
    device: torch.device,
    *,
    max_length: int = 128,
    batch_size: int = 128,
    verify_rocm_parity: bool = True,
    local_files_only: bool = False,
) -> TextEncoder:
    if kind == "chrono":
        cfg = PitTextBackboneConfig(
            test_year=test_year, max_length=max_length, batch_size=batch_size
        )
        return FrozenChronoBertEncoder(
            cfg, device, verify_rocm_parity=verify_rocm_parity, local_files_only=local_files_only
        )
    if kind == "hash":
        return HashingTextEncoder(embedding_dim=768, test_year=test_year)
    raise ValueError(f"Unknown text encoder kind: {kind!r}")


class HashingTextEncoder:
    """Deterministic leakage-free n-gram hashing encoder for CI/synthetic smoke tests.

    NOT a scientific text model.  Production runs must use
    :class:`FrozenChronoBertEncoder`; this encoder exists so synthetic pipeline
    tests and offline CI can exercise the complete final neural architecture without
    downloading 600 MB checkpoints.
    """

    def __init__(self, embedding_dim: int = 768, test_year: int | None = None) -> None:
        require_int("embedding_dim", embedding_dim, minimum=1)
        if test_year is not None:
            require_int("test_year", test_year)
            chrono_checkpoint_year(test_year)
        self._dim = embedding_dim
        self._test_year = test_year

    @property
    def model_id(self) -> str:
        if self._test_year is None:
            return hash_encoder_model_id(self._dim)
        ckpt = chrono_checkpoint_year(self._test_year)
        return hash_encoder_model_id(self._dim, ckpt)

    @property
    def embedding_dim(self) -> int:
        return self._dim

    @property
    def cache_signature(self) -> dict[str, Any]:
        return {"kind": "hash-ngram", "dim": self._dim, "model_id": self.model_id}

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float64)
        toks = _TOKEN_RE.findall(text.lower())
        feats: list[tuple[str, float]] = []
        for t in toks:
            feats.append((f"u:{t}", 1.0))
        for a, b in pairwise(toks):
            feats.append((f"b:{a}_{b}", 0.5))
        for tok, w in feats:
            h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(h, "little")
            idx = val % self._dim
            sign = 1.0 if val >> 12 & 1 == 0 else -1.0
            vec[idx] += sign * w
        vec += 0.001
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0 or not math.isfinite(norm):
            vec = np.zeros(self._dim, dtype=np.float64)
            vec[0] = 1.0
            norm = 1.0
        return (vec / norm).astype(np.float32)

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        return np.stack([self._encode_one(t) for t in texts], axis=0)

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        return torch.from_numpy(self.encode_numpy(texts))


class FrozenChronoBertEncoder:
    """Frozen ModernBERT encoder using native SDPA (no flash-attn wheel).

    On ROCm, a startup parity probe compares low-precision GPU embeddings against
    a float32 CPU reference (cosine similarity > 0.999).  If SDPA fails parity the
    encoder automatically falls back to ``attn_implementation="eager"`` (and as a
    final safety net float32 on device) and records the chosen configuration.
    """

    def __init__(
        self,
        cfg: PitTextBackboneConfig,
        device: torch.device,
        *,
        verify_rocm_parity: bool = True,
        local_files_only: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.local_files_only = local_files_only
        self.verify_rocm_parity = verify_rocm_parity
        backend = load_backend(
            cfg, device, local_files_only=local_files_only, verify_rocm_parity=verify_rocm_parity
        )
        self._tokenizer = backend.tokenizer
        self._model = backend.model
        self._hidden_size = backend.hidden_size
        self.attn_implementation_used = backend.attn_implementation_used
        self.dtype_used = backend.dtype_used
        self.parity_cosine = backend.parity_cosine

    @property
    def model_id(self) -> str:
        return self.cfg.model_id

    @property
    def tokenizer(self) -> object:
        return self._tokenizer

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    @property
    def ckpt_year(self) -> int:
        return self.cfg.ckpt_year

    @property
    def embedding_dim(self) -> int:
        return self._hidden_size

    @property
    def cache_signature(self) -> dict[str, Any]:
        transformers_version = _package_version("transformers")
        return {
            "kind": "chrono-bert",
            "model_id": self.model_id,
            "max_length": self.cfg.max_length,
            "pooling": "masked-mean-l2-v1",
            "device_type": self.device.type,
            "dtype_used": str(self.dtype_used),
            "attn_implementation_used": self.attn_implementation_used,
            "hidden_size": self._hidden_size,
            "transformers_version": transformers_version,
            "revision": getattr(getattr(self._model, "config", None), "_commit_hash", None),
        }

    def _encode_tensor(
        self, texts: Sequence[str], device: torch.device | None = None
    ) -> np.ndarray:
        return encode_texts(
            self._model,
            self._tokenizer,
            texts,
            hidden_size=self.embedding_dim,
            max_length=self.cfg.max_length,
            batch_size=self.cfg.batch_size,
            run_device=device if device is not None else self.device,
        )

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        return torch.from_numpy(self._encode_tensor(texts))

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_tensor(texts)
