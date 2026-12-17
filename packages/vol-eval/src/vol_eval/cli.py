"""Single one-way pipeline entrypoint: ``anchored-vol {run,ingest,prepare,train,evaluate}``."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

from vol_core.values import json_safe

from vol_eval.pipeline import (
    PipelineError,
    RunConfig,
    bronze_paths,
    configure_accelerator,
    evaluate_and_write,
    ingest_live_bronze,
    load_prepared_for_train,
    prepare_from_bronze,
    run_end_to_end,
    run_rolling_walk_forward,
    write_synthetic_bronze,
)
from vol_eval.preparation_io import read_source_metadata


@dataclass(frozen=True, slots=True)
class _ConfigFlag:
    field: str
    value_type: Callable[[str], Any]
    choices: tuple[str, ...] | None = None

    @property
    def option(self) -> str:
        return f"--{self.field.replace('_', '-')}"


_CONFIG_FLAGS: tuple[_ConfigFlag, ...] = (
    _ConfigFlag("entity_id", str),
    _ConfigFlag("window_days", int),
    _ConfigFlag("refit_step", int),
    _ConfigFlag("embargo_days", int),
    _ConfigFlag("val_days", int),
    _ConfigFlag("min_train_days", int),
    _ConfigFlag("max_headlines", int),
    _ConfigFlag("text_encoder", str, ("chrono", "hash")),
    _ConfigFlag("mcs_reps", int),
    _ConfigFlag("mcs_block_size", int),
    _ConfigFlag("mcs_size", float),
    _ConfigFlag("data_start", str),
    _ConfigFlag("dev_start", str),
    _ConfigFlag("dev_end", str),
    _ConfigFlag("lockbox_start", str),
    _ConfigFlag("lockbox_end", str),
    _ConfigFlag("synthetic_start", str),
    _ConfigFlag("synthetic_end", str),
    _ConfigFlag("synthetic_seed", int),
    _ConfigFlag("live_start", str),
    _ConfigFlag("live_end", str),
    _ConfigFlag("max_articles_per_day_synthetic", int),
    _ConfigFlag("min_median_daily_volume", float),
)


def _add_config_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("configuration")
    g.add_argument(
        "--config-json", type=Path, default=None, help="JSON file with RunConfig overrides"
    )
    for flag in _CONFIG_FLAGS:
        g.add_argument(
            flag.option,
            dest=flag.field,
            type=flag.value_type,
            choices=flag.choices,
            default=None,
        )
    g.add_argument(
        "--seeds", type=str, default=None, help="comma separated integer seeds, e.g. 11,22,33,44,55"
    )
    g.add_argument("--device-index", type=int, default=0)
    g.add_argument("--cpu", action="store_true", help="Force CPU even if a GPU is available")
    g.add_argument("--verify-rocm-parity", action="store_true", default=None)
    g.add_argument("--no-verify-rocm-parity", action="store_true")


def build_config(args: argparse.Namespace) -> RunConfig:
    base = RunConfig()
    kwargs: dict[str, Any] = {}
    if getattr(args, "config_json", None):
        cfg_path = Path(args.config_json)
        try:
            data = cast("object", json.loads(cfg_path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot load config JSON {cfg_path}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Config JSON {cfg_path} must contain a JSON object")
        base = RunConfig.from_dict(cast("dict[str, Any]", data))
    for opt in _CONFIG_FLAGS:
        val = getattr(args, opt.field, None)
        if val is not None:
            kwargs[opt.field] = val
    if getattr(args, "seeds", None):
        kwargs["seeds"] = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())
    if getattr(args, "no_verify_rocm_parity", False):
        kwargs["verify_rocm_parity"] = False
    if getattr(args, "verify_rocm_parity", None) is True:
        kwargs["verify_rocm_parity"] = True
    cfg = RunConfig.from_dict({**base.to_dict(), **kwargs})
    cfg.validate()
    return cfg


def _print_json(payload: Any) -> None:
    print(json.dumps(json_safe(payload), indent=2, sort_keys=True, ensure_ascii=False))


def _execute(action: Callable[[], dict[str, Any] | None], *, credential_exit: bool = False) -> int:
    try:
        payload = action()
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2 if credential_exit and "credentials" in str(exc).lower() else 1
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if payload is None:
        return 1
    _print_json(payload)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cfg = build_config(args)
    return _execute(
        lambda: run_end_to_end(
            root,
            cfg,
            source=args.source,
            device_index=args.device_index,
            prefer_cpu=bool(args.cpu),
            do_ingest=not bool(args.use_existing_bronze),
        ),
        credential_exit=True,
    )


def cmd_ingest(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cfg = build_config(args)
    action = (
        (lambda: write_synthetic_bronze(root, cfg))
        if args.source == "synthetic"
        else (lambda: ingest_live_bronze(root, cfg))
    )
    return _execute(action, credential_exit=True)


def cmd_prepare(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cfg = build_config(args)
    source = args.source

    def run() -> dict[str, Any] | None:
        nonlocal source
        if source is None:
            meta = read_source_metadata(bronze_paths(root, cfg.entity_id)["source"])
            if meta is None:
                print("ERROR: no bronze source.json; run ingest with --source", file=sys.stderr)
                return None
            source = str(meta.get("source", "synthetic"))
        prepared = prepare_from_bronze(root, cfg, source=source)
        return {
            "source": source,
            "config_hash": cfg.config_hash,
            "quality_reports": prepared.quality_reports,
            "panel_qa": prepared.panel_qa,
            "causal_prefix_invariance": prepared.causal_report,
            "coverage": prepared.coverage,
        }

    return _execute(run)


def cmd_train(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    cfg = build_config(args)
    try:
        prepared, source_meta = load_prepared_for_train(root, cfg)
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    accel = configure_accelerator(
        device_index=args.device_index, deterministic=True, prefer_cpu=bool(args.cpu)
    )

    def run() -> dict[str, Any]:
        walk = run_rolling_walk_forward(prepared.panel, cfg, accel=accel, root=root)
        summary, _ = evaluate_and_write(
            root=root, cfg=cfg, accel=accel, source_meta=source_meta, prepared=prepared, walk=walk
        )
        return summary

    return _execute(run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anchored-vol",
        description=(
            "Point-in-time anchored volatility modeling and falsification pipeline "
            "(VTI next-session 5m RV)."
        ),
    )
    parser.add_argument(
        "--root", type=str, default=".", help="Workspace/data-lake root (default: cwd)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser(
        "run",
        help="End-to-end ingest -> validate/QA -> gold -> rolling train -> falsify -> artifacts",
    )
    p_run.add_argument("--source", choices=["synthetic", "live"], default="synthetic")
    p_run.add_argument("--use-existing-bronze", action="store_true")
    _add_config_args(p_run)
    p_run.set_defaults(func=cmd_run)

    p_ing = sub.add_parser(
        "ingest", help="Stage 0: fetch/write bronze snapshots + SHA-256 manifest"
    )
    p_ing.add_argument("--source", choices=["synthetic", "live"], default="synthetic")
    _add_config_args(p_ing)
    p_ing.set_defaults(func=cmd_ingest)

    p_prep = sub.add_parser(
        "prepare", help="Stage 1/2: silver validation, QA anomalies, gold panel, causality gate"
    )
    p_prep.add_argument("--source", choices=["synthetic", "live"], default=None)
    _add_config_args(p_prep)
    p_prep.set_defaults(func=cmd_prepare)

    p_train = sub.add_parser(
        "train",
        help="Stage 3/4: rolling walk-forward, DM-HLN, MCS, lockbox verdict, REFORMS manifest",
    )
    _add_config_args(p_train)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser(
        "evaluate", help="Alias for train/evaluate from an existing gold panel with frozen config"
    )
    _add_config_args(p_eval)
    p_eval.set_defaults(func=cmd_train)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result: int = args.func(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return result


if __name__ == "__main__":
    raise SystemExit(main())
