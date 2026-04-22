"""Scoring and candidate selection."""

from __future__ import annotations

import pandas as pd


def rank_pct(series: pd.Series, ascending: bool = False) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    if vals.notna().sum() == 0:
        return pd.Series(0.0, index=series.index, dtype=float)
    fill_val = float(vals.median()) if vals.notna().any() else 0.0
    vals = vals.fillna(fill_val)
    if vals.nunique(dropna=True) <= 1:
        return pd.Series(0.5, index=series.index, dtype=float)
    pct = vals.rank(method="average", ascending=ascending, pct=True).astype(float)
    score = 1.0 - pct + (1.0 / max(len(vals), 1))
    return score.clip(lower=0.0, upper=1.0)


def score_predictions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["seed_signal"] = rank_pct(out["expected_return"], ascending=False)
    out["companion_stability"] = rank_pct(out["trade_score"], ascending=False)
    out["recent_performance"] = rank_pct(out["recent20_avg_ret"], ascending=False)
    out["final_score"] = (
        0.5 * out["seed_signal"]
        + 0.3 * out["companion_stability"]
        + 0.2 * out["recent_performance"]
    )
    return out


def select_top_candidates(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    positive_predictions = df[df["expected_return"] > 0].copy()
    candidate_source = positive_predictions if not positive_predictions.empty else df
    return (
        candidate_source.sort_values(
            by=["final_score", "expected_return", "trade_score", "recent20_avg_ret"],
            ascending=[False, False, False, False],
        )
        .drop_duplicates(subset=["symbol"], keep="first")
        .head(top_k)
        .reset_index(drop=True)
    )

