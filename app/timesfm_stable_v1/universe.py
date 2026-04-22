"""Minimal stock universe loader for stable-v1."""

from __future__ import annotations

import json
from pathlib import Path


def _normalize_code(code: str) -> str:
    return "".join(ch for ch in str(code) if ch.isdigit()).zfill(6)


def _query_constituents(index_symbol: str, duckdb_path: str) -> list[str]:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("请先安装 duckdb") from exc

    con = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        result = con.execute(
            "SELECT code FROM index_constituents WHERE index_symbol = ? ORDER BY code",
            [index_symbol],
        ).fetchall()
        return [_normalize_code(row[0]) for row in result]
    except Exception:
        return []
    finally:
        con.close()


def _load_dynamic_group(index_symbol: str, group_definitions_dir: str) -> list[str]:
    base = Path(group_definitions_dir)
    if not base.exists():
        return []

    for file in sorted(base.glob("*.json")):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue

        if isinstance(payload, dict) and isinstance(payload.get("groups"), list):
            for item in payload["groups"]:
                if not isinstance(item, dict):
                    continue
                if str(item.get("name", "")).strip() != index_symbol:
                    continue
                syms = item.get("symbols", [])
                return [_normalize_code(sym) for sym in syms if str(sym).strip()]

        if isinstance(payload, dict) and isinstance(payload.get(index_symbol), list):
            return [_normalize_code(sym) for sym in payload[index_symbol] if str(sym).strip()]
    return []


def get_stock_universe(index_symbol: str, duckdb_path: str, group_definitions_dir: str) -> list[str]:
    normalized = str(index_symbol).strip()
    if normalized.startswith("single_"):
        symbol = _normalize_code(normalized.split("single_", 1)[1])
        return [symbol] if symbol and symbol != "000000" else []

    stocks = _query_constituents(normalized, duckdb_path)
    if stocks:
        return stocks

    dynamic_stocks = _load_dynamic_group(normalized, group_definitions_dir)
    if dynamic_stocks:
        return dynamic_stocks

    return []
