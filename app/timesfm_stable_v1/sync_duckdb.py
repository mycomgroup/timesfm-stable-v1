"""Incremental daily OHLCV & broad-index synchronization into local DuckDB databases."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RuntimeConfig
from .prediction import normalize_seed
from .providers import (
    DataRequest,
    load_historical_data,
    load_index_history,
    normalize_symbol,
)
from .universe import get_stock_universe

logger = logging.getLogger(__name__)

DEFAULT_INDEX_SYMBOLS = ("sh000906", "sh000300", "sh000905")


def _ensure_market_table(con: Any) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_data (
            symbol VARCHAR NOT NULL,
            date DATE NOT NULL,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            volume DOUBLE,
            amount DOUBLE,
            adjust VARCHAR NOT NULL
        )
        """
    )


def _ensure_index_table(con: Any) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS index_daily_data (
            symbol VARCHAR NOT NULL,
            date DATE NOT NULL,
            close DOUBLE
        )
        """
    )


def collect_universe_symbols(cfg: RuntimeConfig) -> list[str]:
    """Collect all unique 6-digit stock symbols referenced by cfg.config_json."""
    payload = json.loads(cfg.config_json.read_text(encoding="utf-8"))
    seeds = payload.get("seeds", [])
    if not isinstance(seeds, list):
        return []
    symbols: set[str] = set()
    for row in seeds:
        group_name = str(row.get("best_group", "")).strip()
        if not group_name:
            continue
        group_syms = get_stock_universe(
            group_name,
            duckdb_path=cfg.index_duckdb if cfg.index_duckdb and Path(cfg.index_duckdb).exists() else None,
            group_definitions_dir=str(cfg.group_definitions_dir),
        )
        for s in group_syms:
            symbols.add(normalize_seed(s))
    return sorted(symbols)


def _query_last_dates(con: Any, table: str, adjust: str | None = None) -> dict[str, pd.Timestamp]:
    if adjust is not None:
        rows = con.execute(
            f"SELECT symbol, MAX(date) FROM {table} WHERE adjust = ? GROUP BY symbol",
            [adjust],
        ).fetchall()
    else:
        rows = con.execute(f"SELECT symbol, MAX(date) FROM {table} GROUP BY symbol").fetchall()
    out: dict[str, pd.Timestamp] = {}
    for sym, max_dt in rows:
        if sym and max_dt is not None:
            out[str(sym)] = pd.Timestamp(max_dt).normalize()
    return out


def _upsert_market_frame(con: Any, db_symbol: str, adjust: str, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    clean = df.copy()
    clean["date"] = pd.to_datetime(clean["date"]).dt.strftime("%Y-%m-%d")
    clean = clean.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"], keep="last")
    if clean.empty:
        return 0

    for col in ("open", "high", "low", "close", "volume", "amount"):
        if col not in clean.columns:
            clean[col] = 0.0 if col in ("volume", "amount") else clean["close"]
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
    clean = clean.dropna(subset=["close"])
    clean = clean[clean["close"] > 0]
    if clean.empty:
        return 0

    min_date = str(clean["date"].min())
    max_date = str(clean["date"].max())
    insert_df = pd.DataFrame(
        {
            "symbol": db_symbol,
            "date": pd.to_datetime(clean["date"]).dt.date,
            "open": clean["open"].astype(float),
            "high": clean["high"].astype(float),
            "low": clean["low"].astype(float),
            "close": clean["close"].astype(float),
            "volume": clean["volume"].fillna(0.0).astype(float),
            "amount": clean["amount"].fillna(0.0).astype(float),
            "adjust": adjust,
        }
    )

    con.execute(
        "DELETE FROM daily_data WHERE symbol = ? AND adjust = ? AND date >= ? AND date <= ?",
        [db_symbol, adjust, min_date, max_date],
    )
    con.register("_tmp_sync_daily", insert_df)
    try:
        con.execute("INSERT INTO daily_data SELECT * FROM _tmp_sync_daily")
    finally:
        con.unregister("_tmp_sync_daily")
    return int(len(insert_df))


def _upsert_index_frame(con: Any, index_symbol: str, df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    clean = df.copy()
    clean["date"] = pd.to_datetime(clean["date"]).dt.strftime("%Y-%m-%d")
    clean["close"] = pd.to_numeric(clean["close"], errors="coerce")
    clean = clean.dropna(subset=["date", "close"]).drop_duplicates(subset=["date"], keep="last")
    clean = clean[clean["close"] > 0]
    if clean.empty:
        return 0

    min_date = str(clean["date"].min())
    max_date = str(clean["date"].max())
    insert_df = pd.DataFrame(
        {
            "symbol": index_symbol.strip().lower(),
            "date": pd.to_datetime(clean["date"]).dt.date,
            "close": clean["close"].astype(float),
        }
    )
    con.execute(
        "DELETE FROM index_daily_data WHERE symbol = ? AND date >= ? AND date <= ?",
        [index_symbol.strip().lower(), min_date, max_date],
    )
    con.register("_tmp_sync_index", insert_df)
    try:
        con.execute("INSERT INTO index_daily_data SELECT * FROM _tmp_sync_index")
    finally:
        con.unregister("_tmp_sync_index")
    return int(len(insert_df))


def sync_duckdb_databases(
    *,
    symbols: list[str],
    market_duckdb: Path,
    index_duckdb: Path | None = None,
    index_symbols: tuple[str, ...] = DEFAULT_INDEX_SYMBOLS,
    provider: str = "eastmoney",
    akshare_adjust: str = "qfq",
    end_date: str | None = None,
    lookback_days: int = 420,
    overlap_days: int = 5,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Incrementally sync stock OHLCV and index close history into local DuckDB files."""
    import duckdb  # noqa: PLC0415

    if provider not in {"eastmoney", "akshare"}:
        raise ValueError(f"sync_duckdb 仅支持 eastmoney 或 akshare 数据源，当前为: {provider}")

    end_str = end_date or datetime.now().strftime("%Y-%m-%d")
    end_ts = pd.Timestamp(end_str).normalize()
    default_start = (end_ts - pd.Timedelta(days=max(int(lookback_days), 30))).strftime("%Y-%m-%d")
    overlap = max(int(overlap_days), 1)

    market_duckdb = Path(market_duckdb).resolve()
    market_duckdb.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(str(market_duckdb))
    try:
        _ensure_market_table(con)
        last_dates = _query_last_dates(con, "daily_data", adjust=akshare_adjust)
    finally:
        con.close()

    norm_symbols = sorted({normalize_seed(s) for s in symbols if str(s).strip()})

    def _fetch_stock(sym: str) -> tuple[str, str, pd.DataFrame | None, str | None]:
        db_sym = normalize_symbol(sym, "db")
        last_dt = last_dates.get(db_sym)
        start_str = (
            (last_dt - pd.Timedelta(days=overlap)).strftime("%Y-%m-%d")
            if last_dt is not None
            else default_start
        )
        try:
            req = DataRequest(
                provider=provider,
                symbol=sym,
                start=start_str,
                end=end_str,
                value_column="close",
                auto_fetch_akshare=False,
                akshare_adjust=akshare_adjust,
                kline=True,
            )
            df = load_historical_data(req)
            return sym, db_sym, df, None
        except Exception as exc:
            return sym, db_sym, None, f"{type(exc).__name__}: {exc}"

    fetched: list[tuple[str, str, pd.DataFrame | None, str | None]] = []
    # AkShare Sina uses py_mini_racer V8 which is not thread-safe
    workers = 1 if provider == "akshare" else max(1, min(int(max_workers), len(norm_symbols) or 1))
    if workers == 1:
        for sym in norm_symbols:
            fetched.append(_fetch_stock(sym))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_fetch_stock, sym) for sym in norm_symbols]
            for fut in as_completed(futs):
                fetched.append(fut.result())

    synced_stocks = 0
    rows_upserted = 0
    failed_stocks: dict[str, str] = {}

    con = duckdb.connect(str(market_duckdb))
    try:
        _ensure_market_table(con)
        for sym, db_sym, df, err in sorted(fetched, key=lambda x: x[0]):
            if err is not None or df is None or df.empty:
                failed_stocks[sym] = err or "empty dataframe"
                continue
            rows_upserted += _upsert_market_frame(con, db_sym, akshare_adjust, df)
            synced_stocks += 1
    finally:
        con.close()

    synced_indices = 0
    index_rows_upserted = 0
    failed_indices: dict[str, str] = {}
    if index_duckdb is not None and index_symbols:
        idx_path = Path(index_duckdb).resolve()
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        idx_con = duckdb.connect(str(idx_path))
        try:
            _ensure_index_table(idx_con)
            idx_last_dates = _query_last_dates(idx_con, "index_daily_data", adjust=None)
            for idx_sym in index_symbols:
                clean_idx = idx_sym.strip().lower()
                last_dt = idx_last_dates.get(clean_idx)
                start_str = (
                    (last_dt - pd.Timedelta(days=overlap)).strftime("%Y-%m-%d")
                    if last_dt is not None
                    else default_start
                )
                try:
                    idx_df = load_index_history(
                        clean_idx,
                        provider,
                        start=start_str,
                        end=end_str,
                    )
                    if idx_df is None or idx_df.empty:
                        failed_indices[clean_idx] = "empty index dataframe"
                        continue
                    index_rows_upserted += _upsert_index_frame(idx_con, clean_idx, idx_df)
                    synced_indices += 1
                except Exception as exc:
                    failed_indices[clean_idx] = f"{type(exc).__name__}: {exc}"
        finally:
            idx_con.close()

    return {
        "provider": provider,
        "akshare_adjust": akshare_adjust,
        "end_date": end_str,
        "market_duckdb": str(market_duckdb),
        "index_duckdb": str(Path(index_duckdb).resolve()) if index_duckdb is not None else "",
        "requested_stocks": len(norm_symbols),
        "synced_stocks": synced_stocks,
        "failed_stocks": len(failed_stocks),
        "stock_rows_upserted": rows_upserted,
        "synced_indices": synced_indices,
        "failed_indices": len(failed_indices),
        "index_rows_upserted": index_rows_upserted,
        "stock_errors": failed_stocks,
        "index_errors": failed_indices,
    }
