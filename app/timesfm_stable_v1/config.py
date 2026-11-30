"""Configuration loading for the stable-v1 production project."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProductionConfig:
    stable_version: str
    default_provider: str
    default_market_duckdb: str
    default_index_duckdb: str
    default_horizon: int
    default_top_k: int
    default_context_length: int | None
    default_akshare_adjust: str
    runs_dir: str
    latest_dir: str
    logs_dir: str
    tmp_dir: str
    refresh_latest: bool
    write_group_outputs: bool
    artifact_manifest: str
    config_json: str
    batch_dir: str
    group_definitions_dir: str
    model_dir: str
    timesfm_src_dir: str
    # Optional strategy / portfolio extensions (backward-compatible defaults)
    ranking_mode: str = "composite"
    min_price: float | None = None
    max_per_group: int | None = None
    min_avg_amount_20d: float | None = None
    portfolio_enabled: bool = False
    rebalance_period: int = 20
    timing_mode: str = "none"
    timing_ma_window: int = 20
    timing_index_symbol: str = "sh000906"
    portfolio_state_path: str | None = None


@dataclass(frozen=True)
class RuntimeConfig:
    project_root: Path
    stable_version: str
    provider: str
    market_duckdb: str
    index_duckdb: str
    start: str | None
    end: str | None
    horizon: int
    top_k: int
    context_length: int | None
    akshare_adjust: str
    model_dir: Path
    runs_dir: Path
    latest_dir: Path
    logs_dir: Path
    tmp_dir: Path
    refresh_latest: bool
    write_group_outputs: bool
    artifact_manifest: Path
    config_json: Path
    batch_dir: Path
    group_definitions_dir: Path
    # Optional strategy / portfolio extensions
    ranking_mode: str = "composite"
    min_price: float | None = None
    max_per_group: int | None = None
    min_avg_amount_20d: float | None = None
    portfolio_enabled: bool = False
    rebalance_period: int = 20
    timing_mode: str = "none"
    timing_ma_window: int = 20
    timing_index_symbol: str = "sh000906"
    portfolio_state_path: Path | None = None
    dry_run_state: bool = False


def get_project_root() -> Path:
    env_root = os.environ.get("STABLE_V1_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置文件格式错误: {path}")
    return data


def _resolve_runtime_data_path(project_root: Path, raw_path: str) -> str:
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return str(path.resolve())

    candidates = [
        (project_root / path),
        (project_root.parent / path),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate.resolve())
    return str((project_root / path).resolve())


def load_production_config(project_root: Path | None = None, config_path: Path | None = None) -> ProductionConfig:
    root = (project_root or get_project_root()).resolve()
    if config_path is not None:
        path = config_path.resolve()
    else:
        path = root / "configs" / "production.yaml"
    raw = _read_yaml(path)

    app = raw.get("app", {})
    defaults = raw.get("defaults", {})
    runtime = raw.get("runtime", {})
    artifacts = raw.get("artifacts", {})
    strategy = raw.get("strategy", {}) or {}
    portfolio = raw.get("portfolio", {}) or {}

    raw_min_price = strategy.get("min_price")
    raw_max_per_group = strategy.get("max_per_group")
    raw_min_amt = strategy.get("min_avg_amount_20d")
    raw_state_path = portfolio.get("state_path")

    return ProductionConfig(
        stable_version=str(app.get("stable_version", "stable-v1")),
        default_provider=str(defaults.get("provider", "akshare")),
        default_market_duckdb=str(defaults.get("market_duckdb", "data/market.duckdb")),
        default_index_duckdb=str(defaults.get("index_duckdb", "data/index_market.duckdb")),
        default_horizon=int(defaults.get("horizon", 1)),
        default_top_k=int(defaults.get("top_k", 20)),
        default_context_length=defaults.get("context_length"),
        default_akshare_adjust=str(defaults.get("akshare_adjust", "qfq")),
        runs_dir=str(runtime.get("runs_dir", "runs")),
        latest_dir=str(runtime.get("latest_dir", "latest")),
        logs_dir=str(runtime.get("logs_dir", "logs")),
        tmp_dir=str(runtime.get("tmp_dir", "tmp")),
        refresh_latest=bool(runtime.get("refresh_latest", True)),
        write_group_outputs=bool(runtime.get("write_group_outputs", True)),
        artifact_manifest=str(artifacts.get("manifest", "artifacts/frozen/manifest.json")),
        config_json=str(artifacts.get("config_json", "artifacts/frozen/data/tasks/seed_stage2_final28/seed_stage2_final28_config.json")),
        batch_dir=str(artifacts.get("batch_dir", "artifacts/frozen/data/tasks/seed_stage2_final28_batch_20260416_092647")),
        group_definitions_dir=str(artifacts.get("group_definitions_dir", "artifacts/frozen/data/group_definitions_all")),
        model_dir=str(artifacts.get("model_dir", "artifacts/vendor/local_timesfm_model")),
        timesfm_src_dir=str(artifacts.get("timesfm_src_dir", "artifacts/vendor/timesfm-master/src")),
        ranking_mode=str(strategy.get("ranking_mode", "composite")),
        min_price=float(raw_min_price) if raw_min_price is not None else None,
        max_per_group=int(raw_max_per_group) if raw_max_per_group is not None else None,
        min_avg_amount_20d=float(raw_min_amt) if raw_min_amt is not None else None,
        portfolio_enabled=bool(portfolio.get("enabled", False)),
        rebalance_period=int(portfolio.get("rebalance_period", 20)),
        timing_mode=str(portfolio.get("timing_mode", "none")),
        timing_ma_window=int(portfolio.get("timing_ma_window", 20)),
        timing_index_symbol=str(portfolio.get("timing_index_symbol", "sh000906")),
        portfolio_state_path=str(raw_state_path) if raw_state_path else None,
    )


def build_runtime_config(args: Any, project_root: Path | None = None, config_path: Path | None = None) -> RuntimeConfig:
    root = (project_root or get_project_root()).resolve()
    prod = load_production_config(root, config_path=config_path)

    arg_state = getattr(args, "portfolio_state", None)
    state_raw = arg_state or prod.portfolio_state_path
    state_path = (
        Path(state_raw).expanduser().resolve()
        if state_raw and Path(state_raw).expanduser().is_absolute()
        else ((root / state_raw).resolve() if state_raw else None)
    )

    arg_min_price = getattr(args, "min_price", None)
    arg_max_pg = getattr(args, "max_per_group", None)
    arg_min_amt = getattr(args, "min_avg_amount_20d", None)

    return RuntimeConfig(
        project_root=root,
        stable_version=prod.stable_version,
        provider=str(getattr(args, "provider", None) or prod.default_provider),
        market_duckdb=_resolve_runtime_data_path(
            root,
            str(getattr(args, "market_duckdb", None) or prod.default_market_duckdb),
        ),
        index_duckdb=_resolve_runtime_data_path(
            root,
            str(getattr(args, "index_duckdb", None) or prod.default_index_duckdb),
        ),
        start=getattr(args, "start", None),
        end=getattr(args, "end", None),
        horizon=int(getattr(args, "horizon", None) or prod.default_horizon),
        top_k=int(getattr(args, "top_k", None) or prod.default_top_k),
        context_length=getattr(args, "context_length", None)
        if getattr(args, "context_length", None) is not None
        else prod.default_context_length,
        akshare_adjust=str(getattr(args, "akshare_adjust", None) or prod.default_akshare_adjust),
        model_dir=(root / prod.model_dir).resolve() if getattr(args, "model_dir", None) is None else Path(args.model_dir).resolve(),
        runs_dir=(root / prod.runs_dir).resolve(),
        latest_dir=(root / prod.latest_dir).resolve(),
        logs_dir=(root / prod.logs_dir).resolve(),
        tmp_dir=(root / prod.tmp_dir).resolve(),
        refresh_latest=prod.refresh_latest,
        write_group_outputs=prod.write_group_outputs,
        artifact_manifest=(root / prod.artifact_manifest).resolve(),
        config_json=(root / prod.config_json).resolve(),
        batch_dir=(root / prod.batch_dir).resolve(),
        group_definitions_dir=(root / prod.group_definitions_dir).resolve(),
        ranking_mode=str(getattr(args, "ranking_mode", None) or prod.ranking_mode),
        min_price=float(arg_min_price) if arg_min_price is not None else prod.min_price,
        max_per_group=int(arg_max_pg) if arg_max_pg is not None else prod.max_per_group,
        min_avg_amount_20d=float(arg_min_amt) if arg_min_amt is not None else prod.min_avg_amount_20d,
        portfolio_enabled=bool(getattr(args, "enable_portfolio", False) or prod.portfolio_enabled),
        rebalance_period=int(getattr(args, "rebalance_period", None) or prod.rebalance_period),
        timing_mode=str(getattr(args, "timing_mode", None) or prod.timing_mode),
        timing_ma_window=int(getattr(args, "timing_ma_window", None) or prod.timing_ma_window),
        timing_index_symbol=str(getattr(args, "timing_index_symbol", None) or prod.timing_index_symbol),
        portfolio_state_path=state_path,
        dry_run_state=bool(getattr(args, "dry_run_state", False)),
    )
