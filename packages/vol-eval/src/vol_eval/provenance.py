"""Code-tree, environment and package version provenance for REFORMS manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from vol_core.hashing import sha256_file

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vol_models.neural.rocm_runtime import AcceleratorContext


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def environment_info(accel: AcceleratorContext) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        # OS and architecture only: the kernel release changes on routine host updates
        # without affecting numerics and would otherwise perturb the hashed run_id.
        "platform": f"{platform.system()}-{platform.machine()}",
        "packages": {
            p: _version(p)
            for p in (
                "numpy",
                "scipy",
                "polars",
                "dataframely",
                "torch",
                "transformers",
                "arch",
                "exchange-calendars",
                "alpaca-py",
                "beartype",
                "jaxtyping",
            )
        },
        "torch": {
            "version": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "cuda": getattr(torch.version, "cuda", None),
        },
        "accelerator": accel.to_dict(),
    }


def _resolve_code_root(root: Path) -> Path:
    """Locate the repository source tree even when ``--root`` points at a data lake."""
    for candidate in (root, *Path(__file__).resolve().parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "packages").is_dir():
            return candidate
    return root


def _code_files(code_root: Path, extra_files: Sequence[str] | None) -> list[Path]:
    files: list[Path] = []
    for sub in ("packages", "tests"):
        d = code_root / sub
        if d.exists():
            files.extend(sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts))
            if sub == "packages":
                files.extend(sorted(p for p in d.glob("*/pyproject.toml")))
    for rel in ("pyproject.toml", "tach.toml", "uv.lock"):
        p = code_root / rel
        if p.exists():
            files.append(p)
    if extra_files:
        for rel in extra_files:
            p = code_root / rel
            if p.exists():
                files.append(p)
    return sorted(set(files), key=lambda x: str(x.relative_to(code_root)))


def source_tree_hash(root: Path, extra_files: Sequence[str] | None = None) -> dict[str, Any]:
    """Deterministic hash of implementation code/config/lockfile (excludes data/artifacts)."""
    code_root = _resolve_code_root(root)
    h = hashlib.sha256()
    entries: dict[str, str] = {}
    for p in _code_files(code_root, extra_files):
        rel = str(p.relative_to(code_root))
        fh = sha256_file(p)
        entries[rel] = fh
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(fh.encode("ascii"))
        h.update(b"\n")
    return {
        "source_tree_sha256": h.hexdigest(),
        "n_files": len(entries),
        "files": entries,
        "uv_lock_sha256": entries.get("uv.lock"),
    }
