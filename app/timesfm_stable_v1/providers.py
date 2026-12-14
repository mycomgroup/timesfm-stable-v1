#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""历史数据提供方。"""

from __future__ import annotations

import io
import logging
import os
from pathlib import Path
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DataRequest:
    provider: str
    symbol: str | None = None
    start: str | None = None
    end: str | None = None
    input_csv: str | None = None
    input_parquet: str | None = None
    duckdb_path: str | None = None
    date_column: str = "date"
    value_column: str = "close"
    auto_fetch_akshare: bool = False
    oss_file_template: str = "{symbol}.csv"
    oss_date_column: str = "日期"
    oss_value_column: str = "close"
    tushare_field: str = "close"
    akshare_adjust: str | None = None
    kline: bool = False


def normalize_symbol(symbol: str, target: str) -> str:
    """统一的代码归一化入口。target: akshare/tushare/duckdb/db 等。"""
    s = symbol.strip().lower()
    # 提取数字部分
    digits = "".join(filter(str.isdigit, s))
    if not digits or len(digits) < 5 or len(digits) > 6:
        raise ValueError(
            f"无法识别的股票代码 '{symbol}': 提取到数字 '{digits}'，期望5-6位数字"
        )
    pure_code = digits.zfill(6)

    if target in {"akshare", "duckdb", "db"}:
        if s.startswith(("sh", "sz", "bj")):
            return s
        if pure_code.startswith("6"):
            return "sh" + pure_code
        if pure_code.startswith(("0", "3")):
            return "sz" + pure_code
        if pure_code.startswith(("4", "8", "92")):
            return "bj" + pure_code
        return pure_code

    if target == "tushare":
        s = symbol.upper()
        if s.endswith((".SH", ".SZ", ".BJ")):
            return s
        if pure_code.startswith("6"):
            return f"{pure_code}.SH"
        if pure_code.startswith(("0", "3")):
            return f"{pure_code}.SZ"
        if pure_code.startswith(("4", "8", "92")):
            return f"{pure_code}.BJ"
        return pure_code

    return pure_code


def standardize_symbol(symbol: str, provider: str) -> str:
    """根据数据源类型标准化股票代码格式。"""
    return normalize_symbol(symbol, provider)


def batch_load_historical_data(
    symbols: list[str],
    provider: str,
    start: str | None = None,
    end: str | None = None,
    **kwargs
) -> pd.DataFrame:
    """
    批量加载多只股票的历史数据，返回宽表格式 (Index=date, Columns=symbol, Values=close)。
    """
    frames = []
    failed: list[str] = []
    for s in symbols:
        try:
            # 构造临时的请求对象以复用现有逻辑
            req = DataRequest(
                provider=provider,
                symbol=s,
                start=start,
                end=end,
                input_csv=kwargs.get("input_csv"),
                input_parquet=kwargs.get("input_parquet"),
                date_column=kwargs.get("date_column", "date"),
                value_column=kwargs.get(
                    "value_column",
                    "close" if provider in {"akshare", "duckdb"} else "value",
                ),
                auto_fetch_akshare=False,
                oss_file_template=kwargs.get("oss_file_template", "{symbol}.csv"),
                oss_date_column=kwargs.get("oss_date_column", "日期"),
                oss_value_column=kwargs.get("oss_value_column", "close"),
                tushare_field=kwargs.get("tushare_field", "close"),
                akshare_adjust=kwargs.get("akshare_adjust", None),
                kline=kwargs.get("kline", False),
                duckdb_path=kwargs.get("duckdb_path"),
            )
            df = load_historical_data(req)
            if not df.empty:
                df = df.rename(columns={"value": s})
                frames.append(df.set_index("date")[s])
        except Exception as e:
            logger.warning("加载股票 %s 数据失败: %s", s, e)
            failed.append(s)
            continue

    if failed:
        logger.warning(
            "批量加载完成: %d/%d 成功, %d 失败 %s",
            len(frames), len(symbols), len(failed), failed,
        )

    if not frames:
        return pd.DataFrame()
        
    return pd.concat(frames, axis=1).sort_index()


def load_historical_data(req: DataRequest) -> pd.DataFrame:
    if req.provider == "local":
        return load_from_local(req)
    if req.provider == "oss":
        return load_from_oss(req)
    if req.provider == "tushare":
        return load_from_tushare(req)
    if req.provider == "akshare":
        return load_from_akshare(req)
    if req.provider == "eastmoney":
        return load_from_eastmoney(req)
    if req.provider == "duckdb":
        return load_from_duckdb(req)
    raise ValueError(f"不支持的数据源: {req.provider}")


def load_from_local(req: DataRequest) -> pd.DataFrame:
    if req.input_csv:
        df = pd.read_csv(req.input_csv)
    elif req.input_parquet:
        df = pd.read_parquet(req.input_parquet)
    elif req.auto_fetch_akshare:
        if not req.symbol:
            raise ValueError("local 自动拉取模式需要提供 --symbol，例如 600519")
        local_path = _auto_fetch_to_local(req)
        df = pd.read_csv(local_path)
    else:
        raise ValueError("local 模式必须提供 --input-csv 或 --input-parquet")
    
    if req.kline:
        # 尝试保留 OHLCV 常用列
        ohlc_cols = ["open", "high", "low", "close", "volume", "开盘", "最高", "最低", "收盘", "成交量"]
        date_col = req.date_column
        val_col = req.value_column
        available_cols = [c for c in ohlc_cols if c in df.columns and c != date_col]
        return _standardize_output(df, date_col, val_col, req.symbol, extra_cols=available_cols)

    return _standardize_output(df, req.date_column, req.value_column, req.symbol)


def load_from_oss(req: DataRequest) -> pd.DataFrame:
    try:
        import oss2
    except ImportError as exc:
        raise ImportError("使用 oss 数据源前请安装 oss2") from exc

    key_id = os.environ.get("OSS_ACCESS_KEY_ID")
    key_secret = os.environ.get("OSS_ACCESS_KEY_SECRET")
    endpoint = os.environ.get("OSS_ENDPOINT")
    bucket_name = os.environ.get("OSS_BUCKET")
    prefix = os.environ.get("OSS_PREFIX", "hangqing/daily_data/")

    if not all([key_id, key_secret, endpoint, bucket_name]):
        raise ValueError("OSS 环境变量不完整，至少需要 OSS_ACCESS_KEY_ID/SECRET/ENDPOINT/BUCKET")
    if not req.symbol:
        raise ValueError("oss 模式必须提供 --symbol")

    auth = oss2.Auth(key_id, key_secret)
    bucket = oss2.Bucket(auth, endpoint, bucket_name)
    
    # 支持带前缀的standardize_symbol，如 sh600519
    formatted_symbol = standardize_symbol(req.symbol, "akshare") 
    object_name = req.oss_file_template.format(symbol=formatted_symbol)
    object_path = f"{prefix.rstrip('/')}/{object_name}".lstrip("/")
    
    try:
        content = bucket.get_object(object_path).read()
    except Exception as e:
        # 尝试不带前缀的纯数字
        pure_symbol = "".join(filter(str.isdigit, req.symbol)).zfill(6)
        object_name = req.oss_file_template.format(symbol=pure_symbol)
        object_path = f"{prefix.rstrip('/')}/{object_name}".lstrip("/")
        content = bucket.get_object(object_path).read()

    if object_name.endswith(".parquet"):
        df = pd.read_parquet(io.BytesIO(content))
    else:
        # 支持多种中文表头
        df = pd.read_csv(io.BytesIO(content))
        
    date_col = req.oss_date_column
    if date_col not in df.columns and "日期" in df.columns:
        date_col = "日期"
        
    val_col = req.oss_value_column
    if val_col not in df.columns and "close" in df.columns:
        val_col = "close"
    elif val_col not in df.columns and "收盘" in df.columns:
        val_col = "收盘"

    if req.kline:
        ohlc_map = {"开盘": "open", "最高": "high", "最低": "low", "收盘": "close", "成交量": "volume"}
        extra_cols = []
        for cn_name, en_name in ohlc_map.items():
            if cn_name in df.columns and cn_name not in [date_col, val_col]:
                extra_cols.append(cn_name)
            elif en_name in df.columns and en_name not in [date_col, val_col]:
                extra_cols.append(en_name)
        return _standardize_output(df, date_col, val_col, req.symbol, extra_cols=extra_cols)

    return _standardize_output(df, date_col, val_col, req.symbol)


def load_from_duckdb(req: DataRequest) -> pd.DataFrame:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError("使用 duckdb 数据源前请安装 duckdb") from exc

    if not req.duckdb_path:
        raise ValueError("duckdb 模式必须提供 --duckdb-path")
    if not req.symbol:
        raise ValueError("duckdb 模式必须提供 --symbol")

    db_symbol = normalize_symbol(req.symbol, "db")
    con = duckdb.connect(req.duckdb_path, read_only=True)
    try:
        cols_meta = {r[0].lower() for r in con.execute("DESCRIBE daily_data").fetchall()}
        select_cols = ["date", "open", "high", "low", "close", "volume"]
        if "amount" in cols_meta:
            select_cols.append("amount")
        sql = (
            f"SELECT {', '.join(select_cols)} FROM daily_data "
            "WHERE symbol = ? AND close > 0 AND volume > 0"
        )
        params: list[object] = [db_symbol]
        if req.akshare_adjust and "adjust" in cols_meta:
            sql += " AND adjust = ?"
            params.append(req.akshare_adjust)
        if req.start:
            sql += " AND date >= ?"
            params.append(req.start)
        if req.end:
            sql += " AND date <= ?"
            params.append(req.end)
        sql += " ORDER BY date"
        df = con.execute(sql, params).fetchdf()
    finally:
        con.close()

    if df.empty:
        raise ValueError(f"DuckDB 未返回数据: {req.symbol}")

    df = df.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    val_col = req.value_column or "close"
    if req.kline:
        extra_cols = [c for c in ["open", "high", "low", "close", "volume", "amount"] if c in df.columns]
        return _standardize_output(df, "date", val_col, req.symbol, extra_cols=extra_cols)

    return _standardize_output(df, "date", val_col, req.symbol)


def load_from_tushare(req: DataRequest) -> pd.DataFrame:
    try:
        import tushare as ts
    except ImportError as exc:
        raise ImportError("使用 tushare 数据源前请安装 tushare") from exc

    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        raise ValueError("缺少环境变量 TUSHARE_TOKEN")
    if not req.symbol:
        raise ValueError("tushare 模式必须提供 --symbol，例如 600519.SH")

    ts.set_token(token)
    pro = ts.pro_api()
    ts_code = standardize_symbol(req.symbol, "tushare")
    df = pro.daily(ts_code=ts_code, start_date=_tushare_date(req.start), end_date=_tushare_date(req.end))
    if df.empty:
        raise ValueError(f"Tushare 未返回数据: {req.symbol}")
    
    if req.kline:
        # Tushare 默认返回: ts_code, trade_date, open, high, low, close, pre_close, change, pct_chg, vol, amount
        extra_cols = [c for c in ["open", "high", "low", "vol"] if c in df.columns]
        return _standardize_output(df, "trade_date", req.tushare_field, req.symbol, extra_cols=extra_cols)
        
    return _standardize_output(df, "trade_date", req.tushare_field, req.symbol)


def load_from_akshare(req: DataRequest) -> pd.DataFrame:
    try:
        import akshare as ak
    except ImportError as exc:
        raise ImportError("使用 akshare 数据源前请安装 akshare") from exc

    if not req.symbol:
        raise ValueError("akshare 模式必须提供 --symbol，例如 600519")

    symbol_sina = standardize_symbol(req.symbol, "akshare")
    start = _akshare_date(req.start)
    end = _akshare_date(req.end)
    adjust = "qfq" if req.akshare_adjust is None else req.akshare_adjust
    pure_symbol = symbol_sina[-6:]

    # 兼容 AkShare >=1.20.46 重命名（stock_zh_a_hist_sina / stock_zh_a_hist_em）与旧版接口
    sina_fn = getattr(ak, "stock_zh_a_hist_sina", None) or getattr(ak, "stock_zh_a_daily", None)
    em_fn = getattr(ak, "stock_zh_a_hist_em", None) or getattr(ak, "stock_zh_a_hist", None)

    import time as _time  # noqa: PLC0415

    df = pd.DataFrame()
    last_exc: Exception | None = None
    for attempt in range(3):
        if sina_fn is not None:
            try:
                kwargs: dict[str, Any] = {"symbol": symbol_sina, "adjust": adjust}
                if start:
                    kwargs["start_date"] = start
                if end:
                    kwargs["end_date"] = end
                cand = sina_fn(**kwargs)
                if cand is not None and not cand.empty:
                    df = cand
                    break
            except Exception as exc:
                last_exc = exc

        if em_fn is not None:
            try:
                cand = em_fn(
                    symbol=pure_symbol,
                    start_date=start or "20000101",
                    end_date=end or pd.Timestamp.today().strftime("%Y%m%d"),
                    adjust=adjust,
                    period="daily",
                )
                if cand is not None and not cand.empty:
                    df = cand
                    break
            except Exception as exc:
                last_exc = exc

        if attempt < 2:
            _time.sleep(0.5 * (attempt + 1))

    if df.empty:
        if last_exc is not None:
            raise ValueError(f"AkShare 未返回数据: {req.symbol} ({type(last_exc).__name__}: {last_exc})") from last_exc
        raise ValueError(f"AkShare 未返回数据: {req.symbol}")
        
    date_col = "date" if "date" in df.columns else ("日期" if "日期" in df.columns else df.columns[0])
    val_col = "close" if "close" in df.columns else ("收盘" if "收盘" in df.columns else "收盘价")
    
    if req.kline:
        # AkShare 常见列名转换为标准英文
        # 即使接口返回的是英文，extra_cols 也会在 _standardize_output中被正确识别
        ohlc_map = {"开盘": "open", "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"}
        extra_cols = []
        for cn, en in ohlc_map.items():
            if cn in df.columns:
                extra_cols.append(cn)
            elif en in df.columns:
                extra_cols.append(en)
        return _standardize_output(df, date_col, val_col, req.symbol, extra_cols=extra_cols)

    return _standardize_output(df, date_col, val_col, req.symbol)


def _standardize_output(
    df: pd.DataFrame, date_col: str, val_col: str, symbol: str | None, extra_cols: list[str] | None = None
) -> pd.DataFrame:
    # 转换为日期格式并重命名列
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    # [P0 Fix] Use more robust column standardization to avoid KeyError or index corruption
    if val_col in df.columns and val_col != "value":
        df = df.assign(value=df[val_col])
    
    # Handle extra OHLCV columns
    std_map = {
        "开盘": "open", "最高": "high", "最低": "low", "成交量": "volume", "vol": "volume", "收盘": "close", "成交额": "amount"
    }
    if extra_cols:
        for col in extra_cols:
            target = std_map.get(col, col.lower())
            if col in df.columns and target not in df.columns:
                df = df.assign(**{target: df[col]})

    # Re-map standard names if they don't exist
    if "date" not in df.columns:
        df = df.assign(date=df[date_col])
    
    # Ensure both 'value' and 'close' exist (TimesFM needs 'value', UI/Legacy needs 'close')
    if "close" not in df.columns and "value" in df.columns:
        df = df.assign(close=df["value"])
    elif "value" not in df.columns and "close" in df.columns:
        df = df.assign(value=df["close"])
    
    # Final column alignment
    target_cols = ["date", "value", "open", "high", "low", "close", "volume", "amount"]
    actual_cols = [c for c in target_cols if c in df.columns]
    df = (
        df[actual_cols]
        .dropna(subset=["date"])
        .sort_values("date")
        .drop_duplicates(subset=["date"], keep="last")
        .reset_index(drop=True)
    )
    return df


def _to_eastmoney_secid(symbol: str, is_index: bool = False) -> str:
    s = symbol.strip().lower()
    digits = "".join(ch for ch in s if ch.isdigit()).zfill(6)
    if is_index:
        if s.startswith("sz") or digits.startswith("399"):
            return f"0.{digits}"
        return f"1.{digits}"
    if s.startswith("sh") or (digits.startswith(("5", "6", "9")) and not digits.startswith("92")):
        return f"1.{digits}"
    return f"0.{digits}"


def _fetch_eastmoney_kline(
    secid: str,
    beg: str = "20200101",
    end: str = "20991231",
    fqt: int = 1,
    retries: int = 4,
    timeout: int = 15,
) -> list[str]:
    import json
    import time
    import urllib.request

    url = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}&fields1=f1,f2,f3,f4,f5,f6"
        f"&fields2=f51,f52,f53,f54,f55,f56,f57"
        f"&klt=101&fqt={fqt}&beg={beg}&end={end}"
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                    "Referer": "https://quote.eastmoney.com/",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            data = payload.get("data")
            if not data:
                return []
            return list(data.get("klines", []) or [])
        except Exception as exc:
            last_err = exc
            time.sleep(0.4 * (attempt + 1))
    raise RuntimeError(f"EastMoney 行情拉取失败 ({secid}): {last_err}")


def load_from_eastmoney(req: DataRequest) -> pd.DataFrame:
    if not req.symbol:
        raise ValueError("eastmoney 模式必须提供 symbol")
    beg = _akshare_date(req.start) or "20200101"
    end = _akshare_date(req.end) or "20991231"
    fqt_map = {"qfq": 1, "hfq": 2, "": 0}
    adj = "qfq" if req.akshare_adjust is None else req.akshare_adjust
    fqt = fqt_map.get(adj.lower(), 1)
    secid = _to_eastmoney_secid(req.symbol, is_index=False)
    klines = _fetch_eastmoney_kline(secid, beg=beg, end=end, fqt=fqt)
    if not klines:
        raise ValueError(f"EastMoney 未返回数据: {req.symbol}")

    rows: list[dict[str, object]] = []
    for line in klines:
        # EastMoney order: f51=date, f52=open, f53=close, f54=high, f55=low, f56=volume, f57=amount
        parts = line.split(",")
        if len(parts) < 7:
            continue
        op, cl, hi, lo, vol, amt = (
            float(parts[1]),
            float(parts[2]),
            float(parts[3]),
            float(parts[4]),
            float(parts[5]),
            float(parts[6]),
        )
        if op <= 0 or cl <= 0 or hi <= 0 or lo <= 0 or vol <= 0:
            continue
        rows.append(
            {
                "date": parts[0],
                "open": op,
                "close": cl,
                "high": hi,
                "low": lo,
                "volume": vol,
                "amount": amt,
            }
        )
    if not rows:
        raise ValueError(f"EastMoney 无有效日线数据: {req.symbol}")
    df = pd.DataFrame(rows)
    extra_cols = ["open", "high", "low", "close", "volume", "amount"] if req.kline else None
    return _standardize_output(df, "date", "close", req.symbol, extra_cols=extra_cols)


def load_index_history(
    index_symbol: str,
    provider: str,
    *,
    index_duckdb: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Load daily index close history (`date`, `close`) for market timing (e.g. CSI 800 `sh000906`).

    For DuckDB, falls back to synthetic 50/50 CSI300+CSI500 proxy if `sh000906` is absent.
    """
    sym = index_symbol.strip().lower()
    if provider == "duckdb" and index_duckdb and Path(index_duckdb).exists():
        import duckdb

        con = duckdb.connect(index_duckdb, read_only=True)
        try:
            def _q_idx(code: str) -> pd.DataFrame:
                sql = "SELECT date, close FROM index_daily_data WHERE symbol = ? AND close > 0"
                params: list[object] = [code]
                if start:
                    sql += " AND date >= ?"
                    params.append(start)
                if end:
                    sql += " AND date <= ?"
                    params.append(end)
                sql += " ORDER BY date"
                out = con.execute(sql, params).fetchdf()
                if not out.empty:
                    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
                    out = out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
                return out

            df = _q_idx(sym)
            if not df.empty:
                return df
            if sym == "sh000906":
                df300 = _q_idx("sh000300")
                df500 = _q_idx("sh000905")
                if not df300.empty and not df500.empty:
                    merged = pd.merge(
                        df300.rename(columns={"close": "c300"}),
                        df500.rename(columns={"close": "c500"}),
                        on="date",
                        how="inner",
                    ).sort_values("date")
                    r300 = merged["c300"].pct_change().fillna(0.0)
                    r500 = merged["c500"].pct_change().fillna(0.0)
                    proxy = 1000.0 * (1.0 + 0.5 * r300 + 0.5 * r500).cumprod()
                    return pd.DataFrame({"date": merged["date"].tolist(), "close": proxy.to_numpy(dtype=float)})
        finally:
            con.close()

    # Live index fetch via AkShare (if installed) or EastMoney direct HTTP
    if provider == "akshare":
        try:
            import akshare as ak

            idx_fn = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily", None)
            df_ak = idx_fn(symbol=sym) if idx_fn is not None else None
            if df_ak is not None and not df_ak.empty:
                out = pd.DataFrame(
                    {
                        "date": pd.to_datetime(df_ak["date"]).dt.strftime("%Y-%m-%d"),
                        "close": pd.to_numeric(df_ak["close"], errors="coerce"),
                    }
                ).dropna()
                if start:
                    out = out[out["date"] >= str(start)]
                if end:
                    out = out[out["date"] <= str(end)]
                out = out.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)
                if not out.empty:
                    return out
        except Exception as exc:
            logger.warning("AkShare 指数拉取失败 (%s)，回退 EastMoney: %s", sym, exc)

    beg = _akshare_date(start) or "20200101"
    end_str = _akshare_date(end) or "20991231"
    secid = _to_eastmoney_secid(sym, is_index=True)
    klines = _fetch_eastmoney_kline(secid, beg=beg, end=end_str, fqt=0)
    rows = []
    for line in klines:
        parts = line.split(",")
        if len(parts) < 3:
            continue
        cl = float(parts[2])
        if cl > 0:
            rows.append({"date": parts[0], "close": cl})
    if not rows:
        raise ValueError(f"无法获取指数行情: {index_symbol}")
    return pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def _tushare_date(date_str: str | None) -> str | None:
    if date_str is None:
        return None
    return pd.to_datetime(date_str).strftime("%Y%m%d")


def _akshare_date(date_str: str | None) -> str | None:
    if date_str is None:
        return None
    return pd.to_datetime(date_str).strftime("%Y%m%d")


def _auto_fetch_to_local(req: DataRequest) -> str:
    df = _try_tushare(req)
    if df is None:
        df = _try_oss(req)
    if df is None:
        df = _try_akshare(req)

    # 修正路径寻址
    repo_root = Path(__file__).resolve().parents[2]
    data_dir = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    file_name = f"{req.symbol}.csv"
    file_path = data_dir / file_name
    df.to_csv(file_path, index=False)
    return str(file_path)


def _try_tushare(req: DataRequest) -> pd.DataFrame | None:
    token = os.environ.get("TUSHARE_TOKEN")
    if not token:
        return None
    try:
        return load_from_tushare(req)
    except Exception:
        return None


def _try_oss(req: DataRequest) -> pd.DataFrame | None:
    if not os.environ.get("OSS_ACCESS_KEY_ID"):
        return None
    try:
        return load_from_oss(req)
    except Exception:
        return None


def _try_akshare(req: DataRequest) -> pd.DataFrame | None:
    try:
        return load_from_akshare(req)
    except Exception:
        return None


def _auto_date_range(start: str | None, end: str | None) -> tuple[str, str]:
    end_dt = pd.to_datetime(end) if end else pd.Timestamp.today().normalize()
    start_dt = pd.to_datetime(start) if start else end_dt - pd.Timedelta(days=365)
    return start_dt.strftime("%Y%m%d"), end_dt.strftime("%Y%m%d")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch historical data.")
    parser.add_argument(
        "--provider",
        type=str,
        default="akshare",
        help="Data provider (akshare, tushare, oss, duckdb)",
    )
    parser.add_argument("--symbol", type=str, required=True, help="Stock symbol, e.g., 002594")
    parser.add_argument("--start", type=str, default="2015-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, help="End date (YYYY-MM-DD), default is today")
    parser.add_argument("--output", type=str, required=True, help="Output CSV path")
    parser.add_argument("--kline", action="store_true", default=True, help="Fetch K-line format data")
    parser.add_argument("--duckdb-path", type=str, help="DuckDB file path (market.duckdb)")
    
    args = parser.parse_args()
    
    req = DataRequest(
        provider=args.provider,
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        kline=args.kline,
        duckdb_path=args.duckdb_path,
    )
    
    print(f"Fetching data for {args.symbol} from {args.provider}...")
    df = load_historical_data(req)
    print(f"Fetched {len(df)} rows.")
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
