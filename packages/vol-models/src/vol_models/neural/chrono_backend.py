"""ChronoBERT runtime loading, tokenization, pooling and ROCm parity probing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vol_models.neural.text_config import PitTextBackboneConfig, Tokenizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LoadedChronoBackend:
    tokenizer: Tokenizer
    model: torch.nn.Module
    hidden_size: int
    attn_implementation_used: str
    dtype_used: torch.dtype
    parity_cosine: float | None


def from_pretrained(
    model_id: str, attn_implementation: str, dtype: torch.dtype, *, local_files_only: bool
) -> torch.nn.Module:
    from transformers import AutoModel

    kwargs: dict[str, Any] = {"attn_implementation": attn_implementation}
    if local_files_only:
        kwargs["local_files_only"] = True
    try:
        model_obj: object = cast(
            "object", AutoModel.from_pretrained(model_id, dtype=dtype, **kwargs)
        )
    except TypeError:
        model_obj = cast("object", AutoModel.from_pretrained(model_id, torch_dtype=dtype, **kwargs))
    if not isinstance(model_obj, torch.nn.Module):
        raise RuntimeError(f"Unexpected model type returned for {model_id}")
    model = model_obj
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_tokenizer(model_id: str, *, local_files_only: bool) -> Tokenizer:
    from transformers import AutoTokenizer

    kwargs: dict[str, Any] = {}
    if local_files_only:
        kwargs["local_files_only"] = True
    tok = cast("object", AutoTokenizer.from_pretrained(model_id, **kwargs))
    if not callable(tok):
        raise RuntimeError(f"Unexpected tokenizer type returned for {model_id}")
    return cast("Tokenizer", tok)


def hidden_size(model: torch.nn.Module) -> int:
    return int(getattr(model.config, "hidden_size", 768))


def encode_batch(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    batch: Sequence[object],
    *,
    max_length: int,
    run_device: torch.device,
) -> np.ndarray:
    clean_batch = [t if isinstance(t, str) and t.strip() else " " for t in batch]
    toks = tokenizer(
        clean_batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    )
    input_ids = toks["input_ids"].to(run_device)
    attention_mask = toks["attention_mask"].to(run_device)
    model_inputs: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "token_type_ids" in toks:
        model_inputs["token_type_ids"] = toks["token_type_ids"].to(run_device)
    output = model(**model_inputs)
    hidden = output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    pooled_f = F.normalize(pooled.float(), p=2, dim=-1)
    arr = pooled_f.detach().cpu().numpy().astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("ChronoBERT produced non-finite embeddings")
    return arr


def encode_texts(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    texts: Sequence[str],
    *,
    hidden_size: int,
    max_length: int,
    batch_size: int,
    run_device: torch.device,
) -> np.ndarray:
    if not texts:
        return np.empty((0, hidden_size), dtype=np.float32)
    model.eval()
    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            chunks.append(
                encode_batch(model, tokenizer, batch, max_length=max_length, run_device=run_device)
            )
    return np.concatenate(chunks, axis=0)


def _probe_on_device(
    *,
    cfg: PitTextBackboneConfig,
    device: torch.device,
    probe_texts: list[str],
    ref: np.ndarray,
    tokenizer: Tokenizer,
    hidden_size: int,
    attn_impl: str,
    dtype: torch.dtype,
    local_files_only: bool,
) -> tuple[bool, float, torch.nn.Module | None]:
    try:
        model = from_pretrained(cfg.model_id, attn_impl, dtype, local_files_only=local_files_only)
        model = model.to(device).to(dtype=dtype)
        probe = encode_texts(
            model,
            tokenizer,
            probe_texts,
            hidden_size=hidden_size,
            max_length=cfg.max_length,
            batch_size=cfg.batch_size,
            run_device=device,
        )
        ref_n = ref / np.maximum(np.linalg.norm(ref, axis=1, keepdims=True), 1e-12)
        probe_n = probe / np.maximum(np.linalg.norm(probe, axis=1, keepdims=True), 1e-12)
        cos = float(np.min(np.sum(ref_n * probe_n, axis=1)))
        ok = bool(np.all(np.isfinite(probe)) and cos > 0.999)
        return (ok, cos, model if ok else None)
    except Exception as exc:
        logger.warning("ChronoBERT probe attn=%s dtype=%s failed: %r", attn_impl, dtype, exc)
        return (False, float("-inf"), None)


def _load_rocm_backend(
    cfg: PitTextBackboneConfig, device: torch.device, *, local_files_only: bool
) -> LoadedChronoBackend:
    probe_texts = [
        "Emergency warning: liquidity crisis hits global equities",
        "Markets steady as investors await routine economic data",
    ]
    tokenizer = load_tokenizer(cfg.model_id, local_files_only=local_files_only)
    ref_model = from_pretrained(
        cfg.model_id, "eager", torch.float32, local_files_only=local_files_only
    ).to("cpu")
    hidden = hidden_size(ref_model)
    ref = encode_texts(
        ref_model,
        tokenizer,
        probe_texts,
        hidden_size=hidden,
        max_length=cfg.max_length,
        batch_size=cfg.batch_size,
        run_device=torch.device("cpu"),
    )
    attempts: list[tuple[str, torch.dtype]] = []
    for candidate in (
        (cfg.attn_implementation, cfg.dtype),
        ("eager", cfg.dtype),
        ("eager", torch.float32),
    ):
        if candidate not in attempts:
            attempts.append(candidate)
    outcomes: list[str] = []
    for attn_impl, dtype in attempts:
        ok, cos, model = _probe_on_device(
            cfg=cfg,
            device=device,
            probe_texts=probe_texts,
            ref=ref,
            tokenizer=tokenizer,
            hidden_size=hidden,
            attn_impl=attn_impl,
            dtype=dtype,
            local_files_only=local_files_only,
        )
        if ok and model is not None:
            return LoadedChronoBackend(
                tokenizer=tokenizer,
                model=model,
                hidden_size=hidden,
                attn_implementation_used=attn_impl,
                dtype_used=dtype,
                parity_cosine=cos,
            )
        outcomes.append(f"{attn_impl}/{dtype}: cos={cos:.6f}")
    raise RuntimeError(
        "ChronoBERT ROCm numerical parity failed for every backend attempt: " + "; ".join(outcomes)
    )


def load_backend(
    cfg: PitTextBackboneConfig,
    device: torch.device,
    *,
    local_files_only: bool,
    verify_rocm_parity: bool,
) -> LoadedChronoBackend:
    tokenizer = load_tokenizer(cfg.model_id, local_files_only=local_files_only)
    is_rocm = device.type == "cuda" and getattr(torch.version, "hip", None) is not None
    if is_rocm:
        if not verify_rocm_parity:
            logger.warning(
                "Ignoring verify_rocm_parity=False on ROCm: running mandatory parity probe"
            )
        return _load_rocm_backend(cfg, device, local_files_only=local_files_only)
    dtype = cfg.dtype if device.type == "cuda" else torch.float32
    model = from_pretrained(
        cfg.model_id, cfg.attn_implementation, dtype, local_files_only=local_files_only
    ).to(device)
    return LoadedChronoBackend(
        tokenizer=tokenizer,
        model=model,
        hidden_size=hidden_size(model),
        attn_implementation_used=cfg.attn_implementation,
        dtype_used=dtype,
        parity_cosine=None,
    )
