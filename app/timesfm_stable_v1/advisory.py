"""Lightweight daily live advisory: MA20 regime traffic light & buffered rebalance plan (10-buy / 30-sell)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .scoring import select_top_candidates


def _normalize_code(raw: Any) -> str:
    digits = "".join(ch for ch in str(raw) if ch.isdigit())
    return digits.zfill(6) if digits else ""


def compute_pool_ma20_signal(
    price_histories: dict[str, pd.Series],
    window: int = 20,
    min_periods: int = 10,
) -> dict[str, Any]:
    """Compute equal-weight pool NAV vs MA20 directly from already-loaded universe close histories."""
    if not price_histories:
        return {
            "status": "UNKNOWN",
            "as_of_date": "",
            "nav": None,
            "ma20": None,
            "diff_pct": None,
            "symbol_count": 0,
            "window": int(window),
        }

    cleaned: dict[str, pd.Series] = {}
    tail_rows = max(int(window) * 4, 90)
    for sym, s in price_histories.items():
        if s is None or len(s) == 0:
            continue
        ser = pd.to_numeric(s, errors="coerce").dropna().astype(float)
        ser.index = pd.to_datetime(ser.index).normalize()
        ser = ser[ser > 0.0]
        ser = ser[~ser.index.duplicated(keep="last")].sort_index().tail(tail_rows)
        if len(ser) >= 2:
            cleaned[sym] = ser

    if not cleaned:
        return {
            "status": "UNKNOWN",
            "as_of_date": "",
            "nav": None,
            "ma20": None,
            "diff_pct": None,
            "symbol_count": 0,
            "window": int(window),
        }

    ret_series = [
        ser.pct_change().replace([np.inf, -np.inf], np.nan).clip(-0.22, 0.22).rename(sym)
        for sym, ser in cleaned.items()
    ]
    pct_df = pd.concat(ret_series, axis=1).sort_index()
    daily_ret = pct_df.mean(axis=1, skipna=True).dropna()
    if len(daily_ret) < min_periods:
        return {
            "status": "UNKNOWN",
            "as_of_date": str(pct_df.index[-1].date()) if len(pct_df) else "",
            "nav": None,
            "ma20": None,
            "diff_pct": None,
            "symbol_count": len(cleaned),
            "window": int(window),
        }

    nav = (1.0 + daily_ret).cumprod()
    ma = nav.rolling(window=window, min_periods=min_periods).mean()
    latest_nav = float(nav.iloc[-1])
    latest_ma = float(ma.iloc[-1])
    if not (np.isfinite(latest_nav) and np.isfinite(latest_ma) and latest_ma > 0.0):
        return {
            "status": "UNKNOWN",
            "as_of_date": str(nav.index[-1].date()),
            "nav": None,
            "ma20": None,
            "diff_pct": None,
            "symbol_count": len(cleaned),
            "window": int(window),
        }
    diff_pct = (latest_nav / latest_ma - 1.0) * 100.0
    status = "GREEN" if latest_nav >= latest_ma else "RED"
    return {
        "status": status,
        "as_of_date": str(nav.index[-1].date()),
        "nav": round(latest_nav, 6),
        "ma20": round(latest_ma, 6),
        "diff_pct": round(diff_pct, 2),
        "symbol_count": len(cleaned),
        "window": int(window),
    }


def _load_index_series_from_duckdb(index_duckdb: str, index_symbol: str, end: str | None) -> pd.Series:
    path = Path(index_duckdb)
    if not path.exists():
        return pd.Series(dtype=float)

    import duckdb  # noqa: PLC0415

    code6 = _normalize_code(index_symbol)
    candidates = [index_symbol, code6, f"sh{code6}", f"sz{code6}"]
    con = duckdb.connect(str(path), read_only=True)
    try:
        tables = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        for tbl in tables:
            cols = [r[0] for r in con.execute(f"DESCRIBE {tbl}").fetchall()]
            col_lower = {c.lower(): c for c in cols}
            if not {"date", "close"}.issubset(col_lower.keys()):
                continue
            sym_col = col_lower.get("symbol") or col_lower.get("index_code") or col_lower.get("code")
            if not sym_col:
                continue
            date_col = col_lower["date"]
            close_col = col_lower["close"]
            placeholders = ", ".join(["?"] * len(candidates))
            sql = f"SELECT {date_col} AS date, {close_col} AS close FROM {tbl} WHERE {sym_col} IN ({placeholders})"
            params: list[Any] = list(candidates)
            if end:
                sql += f" AND {date_col} <= ?"
                params.append(end)
            sql += f" ORDER BY {date_col}"
            df = con.execute(sql, params).df()
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"]).dt.normalize()
                df = df.dropna(subset=["date", "close"]).drop_duplicates("date", keep="last").sort_values("date")
                return df.set_index("date")["close"].astype(float)
    finally:
        con.close()
    return pd.Series(dtype=float)


def _load_index_series_from_akshare(index_symbol: str, end: str | None) -> pd.Series:
    import akshare as ak  # noqa: PLC0415

    fetcher = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily", None)
    if fetcher is None:
        return pd.Series(dtype=float)

    df = fetcher(symbol=index_symbol)
    if df is None or df.empty:
        return pd.Series(dtype=float)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if end:
        df = df[df["date"] <= pd.Timestamp(end)]
    df = df.dropna(subset=["date", "close"]).drop_duplicates("date", keep="last").sort_values("date")
    return df.set_index("date")["close"].astype(float)


def compute_index_ma20_signal(
    index_symbol: str = "sh000906",
    provider: str = "akshare",
    index_duckdb: str | None = None,
    end: str | None = None,
    window: int = 20,
    min_periods: int = 10,
) -> dict[str, Any]:
    """Compute broad index (default sh000906 CSI 800) close vs MA20 with DuckDB/AkShare/EastMoney fallback."""
    series = pd.Series(dtype=float)
    source = ""
    error = ""
    try:
        from .providers import load_index_history  # noqa: PLC0415

        idx_start = None
        if end:
            idx_start = (pd.Timestamp(end) - pd.Timedelta(days=max(int(window) * 5, 120))).strftime("%Y-%m-%d")
        idx_df = load_index_history(
            index_symbol,
            provider,
            index_duckdb=index_duckdb,
            start=idx_start,
            end=end,
        )
        if idx_df is not None and not idx_df.empty:
            idx_df = idx_df.copy()
            idx_df["date"] = pd.to_datetime(idx_df["date"]).dt.normalize()
            idx_df = idx_df.dropna(subset=["date", "close"]).drop_duplicates("date", keep="last").sort_values("date")
            series = idx_df.set_index("date")["close"].astype(float)
            source = provider
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    if series.empty:
        try:
            if provider == "duckdb" and index_duckdb:
                series = _load_index_series_from_duckdb(index_duckdb, index_symbol, end)
                if not series.empty:
                    source = "duckdb"
            if series.empty and provider == "akshare":
                series = _load_index_series_from_akshare(index_symbol, end)
                if not series.empty:
                    source = "akshare"
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

    if len(series) < min_periods:
        return {
            "symbol": index_symbol,
            "status": "UNKNOWN",
            "as_of_date": str(series.index[-1].date()) if len(series) else "",
            "close": round(float(series.iloc[-1]), 2) if len(series) else None,
            "ma20": None,
            "diff_pct": None,
            "window": int(window),
            "source": source,
            "error": error,
        }

    ma = series.rolling(window=window, min_periods=min_periods).mean()
    latest_close = float(series.iloc[-1])
    latest_ma = float(ma.iloc[-1])
    diff_pct = (latest_close / latest_ma - 1.0) * 100.0 if latest_ma > 0 else 0.0
    return {
        "symbol": index_symbol,
        "status": "GREEN" if latest_close >= latest_ma else "RED",
        "as_of_date": str(series.index[-1].date()),
        "close": round(latest_close, 2),
        "ma20": round(latest_ma, 2),
        "diff_pct": round(diff_pct, 2),
        "window": int(window),
        "source": source,
        "error": error,
    }


def _index_display_name(symbol: str) -> str:
    s = str(symbol or "").lower()
    if s.endswith("000906"):
        return f"中证800 (`{symbol}`)"
    if s.endswith("000001"):
        return f"上证指数 (`{symbol}`)"
    if s.endswith("000300"):
        return f"沪深300 (`{symbol}`)"
    if s.endswith("000905"):
        return f"中证500 (`{symbol}`)"
    return f"基准指数 (`{symbol}`)"


def build_regime_advisory(pool_sig: dict[str, Any], index_sig: dict[str, Any]) -> dict[str, Any]:
    """Combine pool equal-weight MA20 and broad index MA20 into Blend50_50 (100% / 50% / 0%) guidance."""
    p_st = str(pool_sig.get("status", "UNKNOWN")).upper()
    i_st = str(index_sig.get("status", "UNKNOWN")).upper()
    idx_sym = str(index_sig.get("symbol", "sh000906"))

    if p_st == "GREEN" and i_st == "GREEN":
        light = "GREEN"
        target_exposure = 1.0
        action_hint = f"绿灯（建议 100% 目标仓位）：本池等权与 {idx_sym} 均站上 20 日均线，可按策略正常建仓/换仓。"
    elif p_st == "GREEN" and i_st == "RED":
        light = "GREEN_CAUTIOUS"
        target_exposure = 0.5
        action_hint = f"黄绿灯（建议 50% 半仓）：本池等权站上 20 日均线，但 {idx_sym} 仍在均线下方，建议半仓控制回撤。"
    elif p_st == "GREEN":
        light = "GREEN_CAUTIOUS"
        target_exposure = 1.0
        action_hint = "绿灯（本池达标）：本池等权站上 20 日均线（宽基指数数据缺失），可按策略执行并注意控制单票仓位。"
    elif p_st == "RED" and i_st == "GREEN":
        light = "YELLOW"
        target_exposure = 0.5
        action_hint = f"黄灯（建议 50% 半仓/谨慎）：{idx_sym} 站上 20 日均线，但本股票池整体仍在 20 日均线下方，建议半仓或轻仓观望。"
    elif p_st == "RED":
        light = "RED"
        target_exposure = 0.0
        action_hint = "红灯（建议 0% 空仓避险）：本股票池与大盘均跌破 20 日均线，系统性回撤风险偏高，建议空仓观望、暂缓补买。"
    elif i_st == "GREEN":
        light = "GREEN_CAUTIOUS"
        target_exposure = 0.5
        action_hint = f"绿灯偏谨慎（建议半仓）：{idx_sym} 站上 20 日均线（本池均线样本不足），可轻仓执行。"
    elif i_st == "RED":
        light = "RED"
        target_exposure = 0.0
        action_hint = f"红灯（建议空仓观望）：{idx_sym} 跌破 20 日均线（本池均线样本不足），建议空仓避险。"
    else:
        light = "UNKNOWN"
        target_exposure = 0.5
        action_hint = "灰灯（均线数据不足）：未能计算出完整 MA20 信号，请结合大盘走势自行判断仓位。"

    return {
        "light": light,
        "target_exposure": target_exposure,
        "action_hint": action_hint,
        "pool_ma20": pool_sig,
        "index_ma20": index_sig,
    }


def load_holdings_file(path: Path | None) -> list[str]:
    """Load current held 6-digit stock symbols from a .txt or .csv file."""
    if path is None:
        return []
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"持仓文件不存在: {file_path}")

    symbols: list[str] = []
    seen: set[str] = set()

    def _add(raw_val: Any) -> None:
        code = _normalize_code(raw_val)
        if code and code not in seen:
            seen.add(code)
            symbols.append(code)

    if file_path.suffix.lower() == ".csv":
        with file_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames and any(f.strip().lower() in {"symbol", "code", "stock", "stock_code"} for f in reader.fieldnames):
                col = next(f for f in reader.fieldnames if f.strip().lower() in {"symbol", "code", "stock", "stock_code"})
                for row in reader:
                    _add(row.get(col, ""))
                return symbols

    full_code_re = re.compile(r"^(?:sh|sz|bj)?(\d{6})(?:\.(?:sh|sz|bj))?$", re.IGNORECASE)
    short_code_re = re.compile(r"^\d{1,6}$")
    for raw_line in file_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = [t.strip() for t in re.split(r"[,;\t\s]+", line) if t.strip()]
        matched_6 = [m.group(1) for t in tokens if (m := full_code_re.match(t))]
        if matched_6:
            for code6 in matched_6:
                _add(code6)
        elif len(tokens) == 1 and short_code_re.match(tokens[0]):
            _add(tokens[0])
    return symbols


def build_rebalance_plan(
    all_predictions: pd.DataFrame,
    holdings: list[str] | None = None,
    buy_k: int = 10,
    hold_rank: int = 30,
    max_per_group: int = 2,
    regime: dict[str, Any] | None = None,
    min_price: float | None = 5.0,
    min_avg_amount_20d: float | None = 30_000_000.0,
    capital: float = 1_000_000.0,
) -> dict[str, Any]:
    """Build buffered rebalance plan (default: 100W / 10 stocks, tradable >=5 RMB & >=30M avg turnover, max 2/group, sell >30)."""
    norm_holdings: list[str] = []
    seen_h: set[str] = set()
    for sym in holdings or []:
        code = _normalize_code(sym)
        if code and code not in seen_h:
            seen_h.add(code)
            norm_holdings.append(code)

    if regime and regime.get("target_exposure") is not None:
        target_exposure = float(regime["target_exposure"])
    elif regime and str(regime.get("light", "")).upper() == "RED":
        target_exposure = 0.0
    elif regime and str(regime.get("light", "")).upper() == "YELLOW":
        target_exposure = 0.5
    else:
        target_exposure = 1.0
    per_stock_full = float(capital) / max(int(buy_k), 1)
    per_stock_suggested = per_stock_full * target_exposure

    if all_predictions.empty:
        return {
            "buy_k": int(buy_k),
            "hold_rank": int(hold_rank),
            "max_per_group": int(max_per_group),
            "min_price": min_price,
            "min_avg_amount_20d": min_avg_amount_20d,
            "capital": float(capital),
            "target_exposure": target_exposure,
            "per_stock_budget_full": round(per_stock_full, 2),
            "per_stock_budget_suggested": round(per_stock_suggested, 2),
            "current_holdings_count": len(norm_holdings),
            "keep": [],
            "sell": [],
            "buy": [],
            "skipped_unaffordable": [],
            "target_portfolio": [],
            "regime_override_warning": "",
        }

    # Rank FULL universe (do NOT drop expected_return <= 0, otherwise held/suspended stocks appear out_of_universe)
    sort_cols = [
        c for c in ["final_score", "expected_return", "trade_score", "recent20_avg_ret"] if c in all_predictions.columns
    ]
    ranked_all = all_predictions.copy()
    if sort_cols:
        ranked_all = ranked_all.sort_values(by=sort_cols, ascending=[False] * len(sort_cols))
    ranked_all["symbol"] = ranked_all["symbol"].map(_normalize_code)
    ranked_all = ranked_all.drop_duplicates(subset=["symbol"], keep="first").reset_index(drop=True)
    ranked_all["global_rank"] = range(1, len(ranked_all) + 1)

    if "tradable" not in ranked_all.columns:
        ranked_all["tradable"] = True
    if "risk_flags" not in ranked_all.columns:
        ranked_all["risk_flags"] = ""

    # Assign tradable_rank among tradable rows (excluding non-positive expected_return, < min_price, and illiquid < min_avg_amount_20d for new buys)
    tradable_mask = ranked_all["tradable"] == True  # noqa: E712
    if "expected_return" in ranked_all.columns:
        tradable_mask = tradable_mask & (pd.to_numeric(ranked_all["expected_return"], errors="coerce").fillna(0.0) > 0.0)
    if min_price is not None and "last_price" in ranked_all.columns:
        tradable_mask = tradable_mask & (pd.to_numeric(ranked_all["last_price"], errors="coerce").fillna(0.0) >= float(min_price))
    if min_avg_amount_20d is not None and float(min_avg_amount_20d) > 0 and "avg_amount_20d" in ranked_all.columns:
        amt_series = pd.to_numeric(ranked_all["avg_amount_20d"], errors="coerce")
        if (amt_series > 0).any():
            tradable_mask = tradable_mask & (amt_series.fillna(0.0) >= float(min_avg_amount_20d))
    tradable_df = ranked_all[tradable_mask].copy().reset_index(drop=True)
    tradable_df["tradable_rank"] = range(1, len(tradable_df) + 1)
    tradable_rank_map = dict(zip(tradable_df["symbol"], tradable_df["tradable_rank"]))

    by_symbol = {row["symbol"]: row for _, row in ranked_all.iterrows()}

    def _lot_sizing(sym: str, price: float | None) -> tuple[int, int, float, int]:
        if price is None or price <= 0:
            return 0, 0, 0.0, 0
        min_shares = 200 if str(sym).startswith("688") else 100
        sugg_shares = int((per_stock_suggested / price) // 100) * 100
        if sugg_shares < min_shares:
            sugg_shares = 0
        full_shares = int((per_stock_full / price) // 100) * 100
        if full_shares < min_shares:
            full_shares = 0
        est_amt = round(sugg_shares * price, 2)
        return sugg_shares, sugg_shares // 100, est_amt, full_shares

    def _row_payload(sym: str, row: pd.Series | None, reason: str, *, include_sizing: bool = False) -> dict[str, Any]:
        if row is None:
            return {
                "symbol": sym,
                "best_group": "",
                "global_rank": None,
                "tradable_rank": None,
                "expected_return": None,
                "final_score": None,
                "last_price": None,
                "avg_amount_20d_wan": None,
                "risk_flags": "out_of_universe",
                "suggested_shares": None,
                "suggested_lots": None,
                "suggested_amount": None,
                "full_shares": None,
                "reason": reason,
            }
        lp = round(float(row.get("last_price", 0.0)), 4)
        raw_amt = row.get("avg_amount_20d")
        amt_wan = round(float(raw_amt) / 10_000.0, 1) if raw_amt is not None and pd.notna(raw_amt) and float(raw_amt) > 0 else None
        s_sh, s_lots, s_amt, f_sh = _lot_sizing(sym, lp) if include_sizing else (None, None, None, None)
        return {
            "symbol": sym,
            "best_group": str(row.get("best_group", "")),
            "global_rank": int(row["global_rank"]),
            "tradable_rank": int(tradable_rank_map[sym]) if sym in tradable_rank_map else None,
            "expected_return": round(float(row.get("expected_return", 0.0)), 4),
            "final_score": round(float(row.get("final_score", 0.0)), 6),
            "last_price": lp,
            "avg_amount_20d_wan": amt_wan,
            "risk_flags": str(row.get("risk_flags", "")),
            "suggested_shares": s_sh,
            "suggested_lots": s_lots,
            "suggested_amount": s_amt,
            "full_shares": f_sh,
            "reason": reason,
        }

    keep_items: list[dict[str, Any]] = []
    sell_items: list[dict[str, Any]] = []
    kept_symbols: set[str] = set()
    group_counts: dict[str, int] = {}

    for sym in norm_holdings:
        row = by_symbol.get(sym)
        if row is None:
            sell_items.append(_row_payload(sym, None, "不在当前股票池内，建议卖出"))
            continue

        flags_set = {f.strip() for f in str(row.get("risk_flags", "")).split(",") if f.strip()}
        is_suspended = bool(flags_set & {"stale_data", "zero_volume"})
        t_rank = tradable_rank_map.get(sym)
        g_rank = int(row["global_rank"])

        if is_suspended:
            keep_items.append(_row_payload(sym, row, "疑似停牌/无成交量，暂锁定持有待复牌"))
            kept_symbols.add(sym)
            grp = str(row.get("best_group", ""))
            if grp:
                group_counts[grp] = group_counts.get(grp, 0) + 1
        elif (t_rank is not None and t_rank <= hold_rank) or (t_rank is None and g_rank <= hold_rank):
            rank_label = f"可交易第 {t_rank} 名" if t_rank is not None else f"综合第 {g_rank} 名"
            keep_items.append(_row_payload(sym, row, f"仍在缓冲阈值前 {hold_rank} 名内（{rank_label}），继续持有"))
            kept_symbols.add(sym)
            grp = str(row.get("best_group", ""))
            if grp:
                group_counts[grp] = group_counts.get(grp, 0) + 1
        else:
            rank_label = f"可交易第 {t_rank} 名" if t_rank is not None else f"综合第 {g_rank} 名"
            sell_items.append(_row_payload(sym, row, f"跌出缓冲前 {hold_rank} 名（当前{rank_label}），建议次日开盘卖出"))

    slots_needed = max(int(buy_k) - len(keep_items), 0)
    buy_items: list[dict[str, Any]] = []
    skipped_unaffordable: list[str] = []

    if slots_needed > 0:
        for _, row in tradable_df.iterrows():
            sym = str(row["symbol"])
            if sym in kept_symbols:
                continue
            lp_val = float(row.get("last_price", 0.0)) if pd.notna(row.get("last_price")) else 0.0
            s_sh, _, _, f_sh = _lot_sizing(sym, lp_val)
            # Skip stocks that cannot afford even 1 minimum valid board lot (100 shares main/ChiNext, 200 shares STAR 688xxx)
            if (target_exposure > 0.0 and s_sh <= 0) or (target_exposure <= 0.0 and f_sh <= 0):
                skipped_unaffordable.append(sym)
                continue
            grp = str(row.get("best_group", ""))
            if max_per_group > 0 and grp and group_counts.get(grp, 0) >= max_per_group:
                continue
            if grp:
                group_counts[grp] = group_counts.get(grp, 0) + 1
            reason = f"可交易第 {int(row['tradable_rank'])} 名，通过风控/流动性与限组({max_per_group})检查，建议次日开盘补买"
            buy_items.append(_row_payload(sym, row, reason, include_sizing=True))
            if len(buy_items) >= slots_needed:
                break

    warning = ""
    if regime and str(regime.get("light", "")).upper() == "RED":
        warning = "【红灯避险提示】当前 MA20 处于红灯状态（目标仓位 0%）：建议空仓观望，暂缓执行下方补买清单！"
    elif regime and str(regime.get("light", "")).upper() in {"YELLOW", "GREEN_CAUTIOUS"} and target_exposure < 1.0:
        warning = f"【半仓谨慎提示】当前 MA20 建议目标仓位 {target_exposure * 100:.0f}%：下方建议股数已按 {target_exposure * 100:.0f}% 仓位自动折算为 100 股整数手。"

    target_portfolio = [x["symbol"] for x in keep_items] + [x["symbol"] for x in buy_items]
    return {
        "buy_k": int(buy_k),
        "hold_rank": int(hold_rank),
        "max_per_group": int(max_per_group),
        "min_price": min_price,
        "min_avg_amount_20d": min_avg_amount_20d,
        "capital": float(capital),
        "target_exposure": target_exposure,
        "per_stock_budget_full": round(per_stock_full, 2),
        "per_stock_budget_suggested": round(per_stock_suggested, 2),
        "current_holdings_count": len(norm_holdings),
        "keep": keep_items,
        "sell": sell_items,
        "buy": buy_items,
        "skipped_unaffordable": skipped_unaffordable,
        "target_portfolio": target_portfolio,
        "regime_override_warning": warning,
    }


def _md_table(items: list[dict[str, Any]], empty_text: str, *, show_sizing: bool = False) -> list[str]:
    if not items:
        return [empty_text, ""]
    if show_sizing:
        lines = [
            "| 股票代码 | 所属组 | 可交易排名 | 综合分 | 预测涨幅(%) | 最新价 | 20日均额(万) | 建议买股(手) | 预估金额(元) | 满仓参考(股) | 风控标记 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for it in items:
            t_rk = "-" if it["tradable_rank"] is None else str(it["tradable_rank"])
            f_sc = "-" if it["final_score"] is None else f"{it['final_score']:.4f}"
            e_rt = "-" if it["expected_return"] is None else f"{it['expected_return']:+.2f}%"
            lp = "-" if it["last_price"] is None else f"{it['last_price']:.2f}"
            amt_w = "-" if it.get("avg_amount_20d_wan") is None else f"{it['avg_amount_20d_wan']:,.0f}"
            s_sh = "-" if it.get("suggested_shares") is None else f"{it['suggested_shares']:,} ({it['suggested_lots']}手)"
            s_amt = "-" if it.get("suggested_amount") is None else f"{it['suggested_amount']:,.0f}"
            f_sh = "-" if it.get("full_shares") is None else f"{it['full_shares']:,}"
            rf = it["risk_flags"] or "正常"
            lines.append(
                f"| `{it['symbol']}` | {it['best_group'] or '-'} | {t_rk} | {f_sc} | {e_rt} | {lp} | {amt_w} | **{s_sh}** | {s_amt} | {f_sh} | {rf} |"
            )
        lines.append("")
        return lines

    lines = [
        "| 股票代码 | 所属组 | 可交易排名 | 综合分 | 预测涨幅(%) | 最新价 | 20日均额(万) | 风控标记 | 说明 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for it in items:
        t_rk = "-" if it["tradable_rank"] is None else str(it["tradable_rank"])
        f_sc = "-" if it["final_score"] is None else f"{it['final_score']:.4f}"
        e_rt = "-" if it["expected_return"] is None else f"{it['expected_return']:+.2f}%"
        lp = "-" if it["last_price"] is None else f"{it['last_price']:.2f}"
        amt_w = "-" if it.get("avg_amount_20d_wan") is None else f"{it['avg_amount_20d_wan']:,.0f}"
        rf = it["risk_flags"] or "正常"
        lines.append(
            f"| `{it['symbol']}` | {it['best_group'] or '-'} | {t_rk} | {f_sc} | {e_rt} | {lp} | {amt_w} | {rf} | {it['reason']} |"
        )
    lines.append("")
    return lines


def render_daily_report_md(
    summary: dict[str, Any],
    regime: dict[str, Any],
    rebalance_plan: dict[str, Any],
    top_candidates: pd.DataFrame,
    *,
    portfolio_summary: dict[str, Any] | None = None,
    target_weights: pd.DataFrame | None = None,
    rebalance_orders: pd.DataFrame | None = None,
) -> str:
    """Render concise, human-readable daily live report (daily_report.md) without conflicting signals."""
    pool_sig = regime.get("pool_ma20", {})
    idx_sig = regime.get("index_ma20", {})

    lines: list[str] = [
        f"# 每日实盘操作简报 ({summary.get('data_cutoff_date', '')})",
        "",
        f"- 运行批次：`{summary.get('run_name', '')}` | 版本：`{summary.get('stable_version', '')}` | 数据源：`{summary.get('provider', '')}` | 覆盖标的：`{summary.get('unique_symbols', 0)}` 只 | 停牌/滞后：`{summary.get('stale_symbols_count', 0)}` 行",
        "",
        "## 一、仓位红绿灯（Blend 50/50 MA20 择时建议）",
        "",
        f"> **{regime.get('action_hint', '')}**",
        "",
        "| 指标 | 当前状态 | 截止日期 | 当前值 | 20日均线 | 偏离幅度 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    p_diff = "-" if pool_sig.get("diff_pct") is None else f"{pool_sig['diff_pct']:+.2f}%"
    p_nav = "-" if pool_sig.get("nav") is None else f"{pool_sig['nav']:.4f}"
    p_ma = "-" if pool_sig.get("ma20") is None else f"{pool_sig['ma20']:.4f}"
    lines.append(
        f"| **本股票池等权 ({pool_sig.get('symbol_count', 0)}只)** | **{pool_sig.get('status', 'UNKNOWN')}** | {pool_sig.get('as_of_date', '-')} | {p_nav} | {p_ma} | {p_diff} |"
    )

    i_diff = "-" if idx_sig.get("diff_pct") is None else f"{idx_sig['diff_pct']:+.2f}%"
    i_cl = "-" if idx_sig.get("close") is None else f"{idx_sig['close']:.2f}"
    i_ma = "-" if idx_sig.get("ma20") is None else f"{idx_sig['ma20']:.2f}"
    idx_label = _index_display_name(str(idx_sig.get("symbol", "sh000906")))
    lines.append(
        f"| {idx_label} | **{idx_sig.get('status', 'UNKNOWN')}** | {idx_sig.get('as_of_date', '-')} | {i_cl} | {i_ma} | {i_diff} |"
    )
    lines.append("")

    if portfolio_summary is not None:
        exp_pct = float(portfolio_summary.get("target_exposure", 0.0)) * 100.0
        cash_pct = float(portfolio_summary.get("cash_weight", 0.0)) * 100.0
        turn_pct = float(portfolio_summary.get("est_one_way_turnover", 0.0)) * 100.0
        lines.extend(
            [
                f"## 二、低换手分批调仓指令（T={portfolio_summary.get('rebalance_period', 20)} 份滚动 · 目标仓位 {exp_pct:.0f}% / 现金 {cash_pct:.0f}%）",
                "",
                f"- 当前步数：`step={portfolio_summary.get('step', 0)}`（轮换槽位 `{portfolio_summary.get('active_slot', 0)}`） | 目标持仓：`{portfolio_summary.get('n_target_holdings', 0)}` 只 | 买入：`{portfolio_summary.get('n_buy_orders', 0)}` 笔 | 卖出：`{portfolio_summary.get('n_sell_orders', 0)}` 笔 | 预估单边换手：`{turn_pct:.2f}%`",
                "",
            ]
        )
        if rebalance_orders is not None and not rebalance_orders.empty:
            active_orders = rebalance_orders[rebalance_orders["action"].isin(["SELL", "BUY"])]
            if active_orders.empty:
                lines.extend(["今日无买卖变动（全部维持原仓位）。", ""])
            else:
                lines.extend(
                    [
                        "### 今日买卖变动（按先卖后买排序）",
                        "",
                        "| 操作 | 股票代码 | 所属组 | 原权重 | 目标权重 | 变动权重 |",
                        "| :---: | :--- | :--- | :---: | :---: | :---: |",
                    ]
                )
                for _, row in active_orders.iterrows():
                    lines.append(
                        f"| **{row['action']}** | `{row['symbol']}` | {row.get('best_group', '-') or '-'} | "
                        f"{float(row['prev_weight'])*100:.2f}% | {float(row['target_weight'])*100:.2f}% | {float(row['delta_weight'])*100:+.2f}% |"
                    )
                lines.append("")
        if target_weights is not None and not target_weights.empty:
            lines.extend(
                [
                    "### 调仓后目标持仓（按目标权重前 25 只）",
                    "",
                    "| 股票代码 | 所属组 | 目标权重 | 占份数 | 最新价 | 预测涨幅(%) |",
                    "| :--- | :--- | :---: | :---: | :---: | :---: |",
                ]
            )
            for _, row in target_weights.head(25).iterrows():
                lp = "-" if pd.isna(row.get("last_price")) else f"{float(row['last_price']):.2f}"
                er = "-" if pd.isna(row.get("expected_return")) else f"{float(row['expected_return']):+.2f}%"
                lines.append(
                    f"| `{row['symbol']}` | {row.get('best_group', '-') or '-'} | "
                    f"{float(row['target_weight'])*100:.2f}% | {int(row.get('tranche_count', 0))} | {lp} | {er} |"
                )
            lines.append("")
    else:
        buy_k = rebalance_plan["buy_k"]
        hold_rk = rebalance_plan["hold_rank"]
        mpg = rebalance_plan["max_per_group"]
        cap_wan = float(rebalance_plan.get("capital", 1_000_000.0)) / 10_000.0
        exp_pct = float(rebalance_plan.get("target_exposure", 1.0)) * 100.0
        min_px = rebalance_plan.get("min_price")
        min_amt_wan = (
            float(rebalance_plan["min_avg_amount_20d"]) / 10_000.0
            if rebalance_plan.get("min_avg_amount_20d")
            else 0.0
        )
        per_sugg = float(rebalance_plan.get("per_stock_budget_suggested", 0.0))
        lines.extend(
            [
                f"## 二、持仓缓冲调仓清单（{buy_k}买{hold_rk}卖 · 限组 {mpg} · 股价≥{min_px or 0:g}元 · 20日均额≥{min_amt_wan:,.0f}万）",
                "",
                f"- 账户配置：总资金 **{cap_wan:,.0f} 万** | 当前红绿灯目标仓位 **{exp_pct:.0f}%** | 单票建议预算 **{per_sugg:,.0f} 元**（按 100 股整数手自动折算）",
                "",
            ]
        )
        if rebalance_plan.get("regime_override_warning"):
            lines.extend([f"> ⚠️ **{rebalance_plan['regime_override_warning']}**", ""])

        if rebalance_plan["current_holdings_count"] == 0:
            lines.append(f"未传入当前持仓文件（`--holdings-file`），以下为**空仓建仓推荐 Top {buy_k} 清单**：")
            lines.append("")
            lines.extend(_md_table(rebalance_plan["buy"], "暂无满足条件的可交易候选。", show_sizing=True))
        else:
            lines.append(
                f"当前持仓 **{rebalance_plan['current_holdings_count']}** 只 → "
                f"继续持有 **{len(rebalance_plan['keep'])}** 只 / 建议卖出 **{len(rebalance_plan['sell'])}** 只 / 建议补买 **{len(rebalance_plan['buy'])}** 只"
            )
            lines.append("")
            lines.append(f"### 1. 建议卖出（跌出前 {hold_rk} 名）")
            lines.append("")
            lines.extend(_md_table(rebalance_plan["sell"], "无需要卖出的持仓。"))
            lines.append(f"### 2. 继续持有（保留在缓冲前 {hold_rk} 名内）")
            lines.append("")
            lines.extend(_md_table(rebalance_plan["keep"], "无继续持有的仓位。"))
            lines.append("### 3. 建议补买（次日开盘按整数手补齐目标仓位）")
            lines.append("")
            lines.extend(_md_table(rebalance_plan["buy"], "仓位已满，无需补买。", show_sizing=True))

        if rebalance_plan["target_portfolio"]:
            codes_str = ", ".join(f"`{c}`" for c in rebalance_plan["target_portfolio"])
            lines.extend([f"**调仓后目标持仓（{len(rebalance_plan['target_portfolio'])} 只）**：{codes_str}", ""])

    lines.extend(["## 三、原始 Top 候选全览（兼容原有输出）", ""])
    if top_candidates is not None and not top_candidates.empty:
        lines.extend(
            [
                "| 排名 | 股票代码 | 所属组 | 综合分 | 预测涨幅(%) | 最新价 | 风控标记 |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for rank_num, row in enumerate(top_candidates.head(20).to_dict(orient="records"), start=1):
            raw_rf = row.get("risk_flags")
            rf = str(raw_rf).strip() if pd.notna(raw_rf) and str(raw_rf).strip() else "正常"
            lines.append(
                f"| {rank_num} | `{row['symbol']}` | {row.get('best_group', '-')} | "
                f"{float(row.get('final_score', 0.0)):.4f} | {float(row.get('expected_return', 0.0)):+.2f}% | "
                f"{float(row.get('last_price', 0.0)):.2f} | {rf} |"
            )
        lines.append("")

    return "\n".join(lines)
