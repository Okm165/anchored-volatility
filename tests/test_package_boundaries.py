"""Static package-DAG and banned-source gates (independent of tach internals)."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = ROOT / "packages"
BANNED_SOURCES = {
    "yfinance",
    "stooq",
    "fnspid",
    "finmultitime",
    "finnhub",
    "gdelt",
    "alpaca_trade_api",
}


def _imports(tree: ast.Module) -> list[tuple[int, str]]:
    """Return ``(lineno, top_level_module)`` for absolute imports, including function-local ones."""
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend((node.lineno, alias.name.split(".")[0]) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module is not None:
            out.append((node.lineno, node.module.split(".")[0]))
    return out


def _package_of(path: Path) -> str:
    rel = path.relative_to(PKG_ROOT)
    return rel.parts[2]


def test_package_dag_matches_tach_configuration() -> None:
    config = tomllib.loads((ROOT / "tach.toml").read_text(encoding="utf-8"))
    allowed: dict[str, set[str]] = {}
    for mod in config["modules"]:
        allowed[mod["path"]] = set(mod.get("depends_on", []))
    assert set(allowed) == {"vol_core", "vol_data", "vol_features", "vol_models", "vol_eval"}
    assert allowed["vol_core"] == set()
    assert allowed["vol_data"] == {"vol_core"}
    assert allowed["vol_features"] == {"vol_core"}
    assert allowed["vol_models"] == {"vol_core"}
    assert allowed["vol_eval"] == {"vol_core", "vol_data", "vol_features", "vol_models"}

    violations: list[str] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        owner = _package_of(path)
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, mod in _imports(tree):
            if mod in allowed and mod != owner and mod not in allowed[owner]:
                violations.append(
                    f"{path.relative_to(ROOT)}:{lineno}: {owner} imports forbidden {mod}"
                )
    assert violations == []


def test_no_banned_market_data_libraries_imported() -> None:
    violations: list[str] = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for lineno, mod in _imports(tree):
            if mod in BANNED_SOURCES:
                violations.append(f"{path.relative_to(ROOT)}:{lineno}: banned {mod}")
    assert violations == []


def test_each_workspace_package_declares_its_tach_dependencies() -> None:
    config = tomllib.loads((ROOT / "tach.toml").read_text(encoding="utf-8"))
    for mod in config["modules"]:
        pkg_dir = PKG_ROOT / mod["path"].replace("_", "-")
        assert (pkg_dir / "pyproject.toml").exists(), pkg_dir
        assert (pkg_dir / "src" / mod["path"] / "__init__.py").exists(), mod["path"]


@pytest.mark.parametrize("rel", ["pyproject.toml", "uv.lock", "tach.toml"])
def test_repository_configs_present(rel: str) -> None:
    assert (ROOT / rel).is_file()
