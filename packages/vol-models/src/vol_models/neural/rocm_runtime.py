"""AMD ROCm / CUDA / CPU accelerator detection and numerically safe SDPA context.

On AMD ROCm PyTorch maps HIP onto the ``torch.cuda`` API.  AOTriton's EFFICIENT /
FLASH SDPA backends have exhibited silent numerical corruption for custom masks
on some ROCm GPUs and for large head dimensions.  The frozen ChronoBERT encoder
has modest sequence length and head size, so forcing the exact ``MATH`` backend
on ROCm is cheap and eliminates the silent kernel risk.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from vol_core.validation import require_bool, require_int

if TYPE_CHECKING:
    from collections.abc import Generator

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AcceleratorContext:
    device: torch.device
    backend: str  # "rocm" | "cuda" | "cpu"
    device_name: str
    hip_version: str | None
    device_count: int
    warning: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "device": str(self.device),
            "backend": self.backend,
            "device_name": self.device_name,
            "hip_version": self.hip_version,
            "device_count": self.device_count,
            "warning": self.warning,
        }


_IGPU_NAME_TOKENS = (
    "ryzen",
    "raphael",
    "renoir",
    "cezanne",
    "rembrandt",
    "picasso",
    "lucienne",
    "phoenix",
    "strix",
)
_KNOWN_IGPU_ARCHS = frozenset(
    {"gfx902", "gfx90c", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152"}
)


def _looks_like_igpu(name: str, arch: str | None = None) -> bool:
    lowered = name.lower()
    if any(token in lowered for token in _IGPU_NAME_TOKENS):
        return True
    if arch is not None and arch.strip().lower() in _KNOWN_IGPU_ARCHS:
        return True
    return "radeon(tm) graphics" in lowered and not (
        arch and arch.strip().lower().startswith("gfx11")
    )


def configure_accelerator(
    device_index: int = 0,
    deterministic: bool = True,
    *,
    prefer_cpu: bool = False,
) -> AcceleratorContext:
    """Detect ROCm(HIP) / CUDA / CPU, validate the selected accelerator, set determinism."""
    require_int("device_index", device_index, minimum=0)
    require_bool("deterministic", deterministic)
    require_bool("prefer_cpu", prefer_cpu)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

    if prefer_cpu or not torch.cuda.is_available():
        return AcceleratorContext(torch.device("cpu"), "cpu", "CPU", None, 0)

    hip_ver = getattr(torch.version, "hip", None)
    is_rocm = hip_ver is not None
    n_devs = torch.cuda.device_count()
    if device_index >= n_devs:
        raise ValueError(f"device_index={device_index} out of range for {n_devs} visible devices")
    names = [torch.cuda.get_device_name(i) for i in range(n_devs)]
    selected_name = names[device_index]
    if not selected_name.strip():
        raise RuntimeError(f"Selected accelerator device {device_index} has an empty name")
    selected_props = cast("Any", torch.cuda.get_device_properties(device_index))
    selected_arch = getattr(selected_props, "gcnArchName", None)
    warning: str | None = None
    if is_rocm and n_devs > 1:
        warning = (
            f"ROCm exposes {n_devs} devices {names} without an explicit visibility filter. "
            "Restrict visible devices to the intended accelerator before training."
        )
        logger.warning(warning)
    if is_rocm and _looks_like_igpu(selected_name, selected_arch):
        raise RuntimeError(
            f"Selected ROCm device {device_index} ({selected_name!r}, arch={selected_arch!r}) "
            f"appears to be an integrated GPU on visible devices {names}. Restrict visible devices "
            "to the discrete GPU and use device_index=0."
        )
    dev = torch.device(f"cuda:{device_index}")
    torch.cuda.set_device(dev)
    name = torch.cuda.get_device_name(dev)
    if name != selected_name:
        raise RuntimeError(
            f"Selected device name changed during configuration: {selected_name!r} -> {name!r}"
        )
    return AcceleratorContext(
        device=dev,
        backend="rocm" if is_rocm else "cuda",
        device_name=name,
        hip_version=str(hip_ver) if hip_ver is not None else None,
        device_count=n_devs,
        warning=warning,
    )


@contextlib.contextmanager
def safe_sdpa_context(device: torch.device | str) -> Generator[None]:
    """Force the exact MATH SDPA backend on AMD ROCm/HIP for short custom-mask attention."""
    dev = torch.device(device)
    is_rocm = dev.type == "cuda" and getattr(torch.version, "hip", None) is not None
    if is_rocm:
        with sdpa_kernel([SDPBackend.MATH]):
            yield
    else:
        yield
