"""AMD ROCm parity tests: network forward/backward and (slow) ChronoBERT vs CPU fp64."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch
from vol_models.neural.rocm_runtime import configure_accelerator
from vol_models.neural.text_backbone import FrozenChronoBertEncoder
from vol_models.neural.text_config import PitTextBackboneConfig


def _has_rocm() -> bool:
    return torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None


pytestmark = pytest.mark.skipif(not _has_rocm(), reason="ROCm/HIP GPU not available")


@pytest.mark.skipif(
    os.environ.get("RUN_CHRONO_PARITY") != "1",
    reason="slow: set RUN_CHRONO_PARITY=1 to download/load ChronoBERT",
)
def test_rocm_chronobert_bfloat16_sdpa_parity_vs_cpu_float32() -> None:
    ctx = configure_accelerator(device_index=0, deterministic=True)
    cfg = PitTextBackboneConfig(test_year=2025, max_length=64, batch_size=4)
    assert cfg.model_id == "manelalab/chrono-bert-v1-20241231"
    gpu_encoder = FrozenChronoBertEncoder(cfg, ctx.device, verify_rocm_parity=True)
    texts = [
        "Emergency warning: liquidity crisis hits global equities",
        "Markets steady as investors await routine economic data",
        "Central bank downgrade sparks technology selloff fears",
    ]
    gpu_vec = gpu_encoder.encode_numpy(texts)
    cpu_encoder = FrozenChronoBertEncoder(cfg, torch.device("cpu"), verify_rocm_parity=False)
    cpu_vec = cpu_encoder.encode_numpy(texts)
    assert gpu_vec.shape == (3, 768) and cpu_vec.shape == (3, 768)
    assert np.all(np.isfinite(gpu_vec)) and np.all(np.isfinite(cpu_vec))
    assert np.allclose(np.linalg.norm(gpu_vec, axis=1), 1.0, atol=1e-3)
    assert gpu_encoder.attn_implementation_used in {"sdpa", "eager"}
    assert gpu_encoder.dtype_used in {torch.bfloat16, torch.float32}
    if gpu_encoder.parity_cosine is not None:
        assert gpu_encoder.parity_cosine > 0.999
    cos = np.sum(gpu_vec * cpu_vec, axis=1) / (
        np.linalg.norm(gpu_vec, axis=1) * np.linalg.norm(cpu_vec, axis=1)
    )
    assert float(np.min(cos)) > 0.999
