"""Minimal stock universe loader for stable-v1."""

from __future__ import annotations

import json
from pathlib import Path


def _normalize_code(code: str) -> str:
    return "".join(ch for ch in str(code) if ch.isdigit()).zfill(6)


def _query_constituents(index_symbol: str, duckdb_path: str) -> list[str]:
    if not duckdb_path or not Path(duckdb_path).exists():
        return []
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("请先安装 duckdb") from exc

    con = None
    try:
        con = duckdb.connect(str(duckdb_path), read_only=True)
        result = con.execute(
            "SELECT code FROM index_constituents WHERE index_symbol = ? ORDER BY code",
            [index_symbol],
        ).fetchall()
        return [_normalize_code(row[0]) for row in result]
    except Exception:
        return []
    finally:
        if con is not None:
            con.close()


_DYNAMIC_GROUP_INDEX_CACHE: dict[str, dict[str, list[str]]] = {}


def _build_dynamic_group_index(base: Path) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for file in sorted(base.glob("*.json")):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            continue

        if not isinstance(payload, dict):
            continue

        if isinstance(payload.get("groups"), list):
            for item in payload["groups"]:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "")).strip()
                syms = item.get("symbols", [])
                if name and isinstance(syms, list) and name not in index:
                    index[name] = [_normalize_code(sym) for sym in syms if str(sym).strip()]

        for key, value in payload.items():
            if key == "groups":
                continue
            if isinstance(value, list) and key not in index:
                index[str(key).strip()] = [_normalize_code(sym) for sym in value if str(sym).strip()]
    return index


def clear_dynamic_group_cache() -> None:
    _DYNAMIC_GROUP_INDEX_CACHE.clear()


def _load_dynamic_group(index_symbol: str, group_definitions_dir: str) -> list[str]:
    base = Path(group_definitions_dir)
    if not base.exists():
        return []

    cache_key = str(base.resolve())
    index = _DYNAMIC_GROUP_INDEX_CACHE.get(cache_key)
    if index is None:
        index = _build_dynamic_group_index(base)
        _DYNAMIC_GROUP_INDEX_CACHE[cache_key] = index

    return list(index.get(index_symbol, []))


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
