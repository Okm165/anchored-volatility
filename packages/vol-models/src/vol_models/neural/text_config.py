"""Point-in-time text-backbone configuration and encoder protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import torch
from vol_core.validation import is_strict_int, require_int

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

MAX_CHRONO_CHECKPOINT_YEAR: int = 2024
MIN_CHRONO_CHECKPOINT_YEAR: int = 1999


def chrono_checkpoint_year(test_year: int) -> int:
    """Single source for point-in-time checkpoint year ``min(test_year - 1, 2024)``."""
    if not is_strict_int(test_year):
        raise ValueError(f"test_year must be an integer year, got {test_year!r}")
    y = min(test_year - 1, MAX_CHRONO_CHECKPOINT_YEAR)
    if y < MIN_CHRONO_CHECKPOINT_YEAR:
        raise ValueError(
            f"No ChronoBERT checkpoint before {MIN_CHRONO_CHECKPOINT_YEAR} (test_year={test_year})."
        )
    return y


def chrono_model_id(ckpt_year: int) -> str:
    """Canonical Hugging Face checkpoint id for a validated ChronoBERT year."""
    year = require_int(
        "ckpt_year",
        ckpt_year,
        minimum=MIN_CHRONO_CHECKPOINT_YEAR,
        maximum=MAX_CHRONO_CHECKPOINT_YEAR,
    )
    return f"manelalab/chrono-bert-v1-{year}1231"


def hash_encoder_model_id(embedding_dim: int, ckpt_year: int | None = None) -> str:
    """Canonical model/cache id for the deterministic offline hashing encoder."""
    dim = require_int("embedding_dim", embedding_dim, minimum=1)
    if ckpt_year is None:
        return f"hash-ngram-{dim}-v1"
    year = require_int(
        "ckpt_year",
        ckpt_year,
        minimum=MIN_CHRONO_CHECKPOINT_YEAR,
        maximum=MAX_CHRONO_CHECKPOINT_YEAR,
    )
    return f"hash-ngram-{dim}-v1-ckpt{year}"


@dataclass(frozen=True, slots=True)
class PitTextBackboneConfig:
    test_year: int
    max_length: int = 128
    batch_size: int = 128
    attn_implementation: Literal["sdpa", "eager"] = "sdpa"
    dtype: torch.dtype = torch.bfloat16

    def __post_init__(self) -> None:
        require_int("test_year", self.test_year)
        chrono_checkpoint_year(self.test_year)
        require_int("max_length", self.max_length, minimum=1)
        require_int("batch_size", self.batch_size, minimum=1)
        attn_obj = cast("object", self.attn_implementation)
        if not isinstance(attn_obj, str) or attn_obj not in {"sdpa", "eager"}:
            raise ValueError(f"Unknown attn_implementation={self.attn_implementation!r}")
        dtype_obj = cast("object", self.dtype)
        if not isinstance(dtype_obj, torch.dtype) or not dtype_obj.is_floating_point:
            raise ValueError("dtype must be a floating torch.dtype")

    @property
    def ckpt_year(self) -> int:
        return chrono_checkpoint_year(self.test_year)

    @property
    def model_id(self) -> str:
        return chrono_model_id(self.ckpt_year)


@runtime_checkable
class TextEncoder(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def embedding_dim(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> torch.Tensor: ...

    def encode_numpy(self, texts: Sequence[str]) -> np.ndarray: ...


class Tokenizer(Protocol):
    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool,
        truncation: bool,
        max_length: int,
        return_tensors: str,
    ) -> dict[str, Any]: ...
