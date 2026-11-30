"""Lightweight live risk tagging and optional candidate filtering for stable-v1."""

from __future__ import annotations

import pandas as pd

from .scoring import select_top_candidates


def _board_limit_thresholds(symbol: str, default_limit_up: float = 9.8) -> tuple[float, float]:
    """Return (limit_up_pct, one_word_pct) based on A-share board rules (10% main, 20% 300/301/688, 30% BSE)."""
    digits = "".join(ch for ch in str(symbol) if ch.isdigit()).zfill(6)
    if digits.startswith(("300", "301", "688")):
        return 19.5, 19.0
    if digits.startswith(("8", "4", "92")):
        return 29.5, 29.0
    return float(default_limit_up), min(float(default_limit_up), 9.5)


def tag_risk_flags(
    df: pd.DataFrame,
    data_cutoff_date: str | None = None,
    limit_up_pct: float = 9.8,
) -> pd.DataFrame:
    """为预测表追加实盘可交易性标记列（risk_flags, tradable），不改变排序与数值。"""
    out = df.copy()
    if out.empty:
        out["risk_flags"] = pd.Series(dtype=str)
        out["tradable"] = pd.Series(dtype=bool)
        return out

    cutoff = data_cutoff_date
    if not cutoff and "last_history_date" in out.columns and not out["last_history_date"].dropna().empty:
        cutoff = str(out["last_history_date"].dropna().astype(str).max())

    flags_list: list[str] = []
    tradable_list: list[bool] = []

    for row in out.itertuples(index=False):
        flags: list[str] = []

        last_date = getattr(row, "last_history_date", None)
        if cutoff and last_date is not None and str(last_date) < str(cutoff):
            flags.append("stale_data")

        last_vol = getattr(row, "last_volume", None)
        if last_vol is not None and pd.notna(last_vol) and float(last_vol) <= 0.0:
            flags.append("zero_volume")

        last_pct = getattr(row, "last_pct_chg", None)
        is_one_word = bool(getattr(row, "is_one_word_bar", False))
        sym = getattr(row, "symbol", "")
        lim_up, one_word_lim = _board_limit_thresholds(str(sym), default_limit_up=limit_up_pct)
        if last_pct is not None and pd.notna(last_pct):
            pct_val = float(last_pct)
            if is_one_word and pct_val >= one_word_lim:
                flags.append("one_word_limit_up")
            elif pct_val >= lim_up:
                flags.append("limit_up")
            elif is_one_word and pct_val <= -one_word_lim:
                flags.append("one_word_limit_down")

        flags_str = ",".join(flags)
        flags_list.append(flags_str)
        tradable_list.append(len(flags) == 0)

    out["risk_flags"] = flags_list
    out["tradable"] = tradable_list
    return out


def select_candidates_with_risk(
    df: pd.DataFrame,
    top_k: int,
    risk_mode: str = "tag_only",
    max_per_group: int = 0,
) -> pd.DataFrame:
    """在既有选股排序基础上支持 tag_only（默认不改榜单）或 filter（过滤不可交易标的并限组内席位）。"""
    mode = (risk_mode or "tag_only").strip().lower()
    if mode not in {"tag_only", "filter"}:
        raise ValueError(f"unsupported risk_mode: {risk_mode}")

    source = df
    if mode == "filter" and "tradable" in df.columns:
        tradable_df = df[df["tradable"] == True].copy()  # noqa: E712
        if not tradable_df.empty:
            source = tradable_df

    if max_per_group <= 0 or "best_group" not in source.columns:
        return select_top_candidates(source, top_k)

    # 先按原始规则排序并按 symbol 去重，再按单组席位上限截断至 top_k
    ranked = select_top_candidates(source, len(source))
    selected_indices: list[int] = []
    group_counts: dict[str, int] = {}
    for idx, row in ranked.iterrows():
        grp = str(row["best_group"])
        cnt = group_counts.get(grp, 0)
        if cnt >= max_per_group:
            continue
        group_counts[grp] = cnt + 1
        selected_indices.append(idx)
        if len(selected_indices) >= top_k:
            break

    return ranked.loc[selected_indices].reset_index(drop=True)
