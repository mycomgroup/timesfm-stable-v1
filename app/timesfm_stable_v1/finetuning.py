from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from .features import FeatureExtractor, get_feature_names

# 标准化后的特征 + 收益率目标下，0.1 几乎不起正则作用；32 维共线特征需要更强的收缩。
DEFAULT_RIDGE_ALPHA = 10.0


# 适配器的两个“语义标记”，训练与推理必须一致：
#   target_mode: 残差目标的单位
#     - "price_delta": 目标 = 未来价 - base（绝对价差，单位：元，旧版 adapter 默认）
#     - "return":      目标 = (未来价 - base) / 最后观测价（相对收益率，推荐）
#   base_mode: 残差的基准价
#     - "timesfm":       base = TimesFM 在 horizon 步的点预测（旧版 run_group_eval 训练的 adapter）
#     - "last_observed": base = 上下文最后一个观测价
TARGET_MODE_PRICE_DELTA = "price_delta"
TARGET_MODE_RETURN = "return"
BASE_MODE_TIMESFM = "timesfm"
BASE_MODE_LAST_OBSERVED = "last_observed"
_VALID_TARGET_MODES = {TARGET_MODE_PRICE_DELTA, TARGET_MODE_RETURN}
_VALID_BASE_MODES = {BASE_MODE_TIMESFM, BASE_MODE_LAST_OBSERVED}

# 残差收益率的合理上限，用于抑制脏数据（复权错误/停牌错位）对拟合的破坏。
MAX_ABS_RESIDUAL_RETURN = 0.5


@dataclass
class AdapterWeights:
    coef: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    feature_names: List[str]
    context_len: int
    horizon_len: int
    stock_code: Optional[str] = None
    target_mode: str = TARGET_MODE_PRICE_DELTA
    base_mode: str = BASE_MODE_TIMESFM


def infer_base_mode(feature_names: List[str], mean: np.ndarray, scale: np.ndarray) -> str:
    """为没有显式 base_mode 的旧 adapter 推断基准价语义。

    以 last_observed 训练时 base_pred 特征恒为 0，StandardScaler 得到 mean=0, scale=1；
    以 TimesFM 预测训练时该特征有真实方差。无法判断时按旧版 run_group_eval 的行为视为 timesfm。
    """
    if "base_pred" not in feature_names:
        return BASE_MODE_TIMESFM
    idx = feature_names.index("base_pred")
    try:
        m = float(np.asarray(mean).reshape(-1)[idx])
        sc = float(np.asarray(scale).reshape(-1)[idx])
    except (IndexError, ValueError):
        return BASE_MODE_TIMESFM
    if abs(m) < 1e-9 and (sc < 1e-8 or abs(sc - 1.0) < 1e-6):
        return BASE_MODE_LAST_OBSERVED
    return BASE_MODE_TIMESFM


class LinearAdapter:
    def __init__(self, weights: AdapterWeights):
        self.weights = weights

    def apply(self, features: np.ndarray) -> np.ndarray:
        # 增加 epsilon 防止除零溢出
        scale = self.weights.scale + 1e-9
        scaled_features = (features - self.weights.mean) / scale
        ones = np.ones((scaled_features.shape[0], 1), dtype=np.float32)
        x_aug = np.concatenate([scaled_features, ones], axis=1)
        residuals = x_aug @ self.weights.coef
        return residuals

    def base_value(self, timesfm_point: float, last_observed: float) -> float:
        """返回与训练语义一致的基准价。"""
        if self.weights.base_mode == BASE_MODE_LAST_OBSERVED:
            return float(last_observed)
        return float(timesfm_point)

    def residual_to_price_delta(self, raw_output: float, last_observed: float) -> float:
        """把适配器原始输出还原成“元”为单位的价格增量。"""
        if self.weights.target_mode == TARGET_MODE_RETURN:
            return float(raw_output) * float(last_observed)
        return float(raw_output)

    def adjust_point(
        self,
        features: np.ndarray,
        timesfm_point: float,
        last_observed: float,
    ) -> float:
        """给定特征与 TimesFM 点预测，返回修正后的价格预测（训练/推理语义对齐）。"""
        raw = float(self.apply(features.reshape(1, -1))[0])
        base = self.base_value(timesfm_point, last_observed)
        return base + self.residual_to_price_delta(raw, last_observed)


def train_linear_adapter(
    train_X: np.ndarray,
    train_y: np.ndarray,
    train_base: np.ndarray,
    context_len: int,
    horizon_len: int,
    feature_names: List[str],
    stock_code: Optional[str] = None,
    model_type: str = "ridge",
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    huber_epsilon: float = 1.35,
    sample_weights: Optional[np.ndarray] = None,
    train_last: Optional[np.ndarray] = None,
    target_mode: Optional[str] = None,
    base_mode: str = BASE_MODE_TIMESFM,
) -> AdapterWeights:
    """训练线性残差适配器。

    Args:
        train_base: 每个样本的基准价（由 base_mode 决定是 TimesFM 预测还是最后观测价）。
        train_last: 每个样本上下文的最后观测价。提供时默认使用相对收益率目标
            ``(y - base) / last``，避免高价股在平方损失里按价格量级主导拟合；
            不提供时退回旧版“元”为单位的绝对价差目标。
        target_mode: 显式指定目标单位（``return`` / ``price_delta``），默认按 train_last 是否提供推断。
        base_mode: 记录训练时的基准价语义，推理侧据此选择 base，保证 train/serve 一致。
    """
    if base_mode not in _VALID_BASE_MODES:
        raise ValueError(f"base_mode must be one of: {sorted(_VALID_BASE_MODES)}")
    if target_mode is None:
        target_mode = TARGET_MODE_RETURN if train_last is not None else TARGET_MODE_PRICE_DELTA
    if target_mode not in _VALID_TARGET_MODES:
        raise ValueError(f"target_mode must be one of: {sorted(_VALID_TARGET_MODES)}")
    if target_mode == TARGET_MODE_RETURN and train_last is None:
        raise ValueError("target_mode='return' 需要提供 train_last（每个样本的最后观测价）")
    # 预处理输入，确保无 NaN/Inf
    train_X = np.nan_to_num(train_X, nan=0.0, posinf=0.0, neginf=0.0)
    
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(train_X)
    residuals = np.asarray(train_y, dtype=np.float64) - np.asarray(train_base, dtype=np.float64)
    if target_mode == TARGET_MODE_RETURN:
        last = np.asarray(train_last, dtype=np.float64)
        residuals = np.divide(residuals, last, out=np.zeros_like(residuals), where=np.abs(last) > 1e-8)
        residuals = np.clip(residuals, -MAX_ABS_RESIDUAL_RETURN, MAX_ABS_RESIDUAL_RETURN)

    x_scaled = np.nan_to_num(x_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    residuals = np.nan_to_num(residuals, nan=0.0, posinf=0.0, neginf=0.0)

    if sample_weights is not None:
        sample_weights = np.asarray(sample_weights, dtype=np.float32)

    model_type = model_type.lower()
    if model_type == "lstsq":
        x_aug = np.concatenate([x_scaled, np.ones((x_scaled.shape[0], 1), dtype=np.float32)], axis=1)
        coef, residuals_sum, rank, _ = np.linalg.lstsq(x_aug, residuals, rcond=0.01)
        y_pred_res = x_aug @ coef
        print(f"  [Adapter:lstsq] rank={rank}, res_sum={float(np.sum(residuals_sum)) if residuals_sum.size else 0.0:.4e}")
    elif model_type == "ridge":
        model = Ridge(alpha=ridge_alpha, fit_intercept=True, random_state=42)
        model.fit(x_scaled, residuals, sample_weight=sample_weights)
        coef = np.concatenate([model.coef_.astype(np.float32), np.array([model.intercept_], dtype=np.float32)])
        y_pred_res = model.predict(x_scaled)
    elif model_type == "huber":
        model = HuberRegressor(epsilon=huber_epsilon, alpha=ridge_alpha, fit_intercept=True)
        model.fit(x_scaled, residuals, sample_weight=sample_weights)
        coef = np.concatenate([model.coef_.astype(np.float32), np.array([model.intercept_], dtype=np.float32)])
        y_pred_res = model.predict(x_scaled)
    else:
        raise ValueError("model_type must be one of: lstsq, ridge, huber")

    ss_res = float(np.sum((residuals - y_pred_res) ** 2))
    ss_tot = float(np.sum((residuals - np.mean(residuals)) ** 2))
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 1e-8 else 0.0
    print(f"  [Adapter:{model_type}] Training R2 Score: {r2:.4f}")

    return AdapterWeights(
        coef=coef.astype(np.float32),
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        feature_names=feature_names,
        context_len=context_len,
        horizon_len=horizon_len,
        stock_code=stock_code,
        target_mode=target_mode,
        base_mode=base_mode,
    )


def save_adapter(weights: AdapterWeights, path: str):
    import torch

    data = {
        "adapter_coef": weights.coef,
        "scaler_mean": weights.mean,
        "scaler_scale": weights.scale,
        "feature_names": weights.feature_names,
        "context_len": weights.context_len,
        "horizon_len": weights.horizon_len,
        "stock_code": weights.stock_code,
        "target_mode": weights.target_mode,
        "base_mode": weights.base_mode,
    }
    torch.save(data, path)


def load_adapter(path: str) -> AdapterWeights:
    import torch

    data = torch.load(path, map_location="cpu", weights_only=False)
    # 旧版 adapter 没有语义标记：目标一律是“元”为单位的价差，基准价按特征统计推断。
    target_mode = data.get("target_mode") or TARGET_MODE_PRICE_DELTA
    base_mode = data.get("base_mode") or infer_base_mode(
        data["feature_names"], data["scaler_mean"], data["scaler_scale"]
    )
    return AdapterWeights(
        coef=data["adapter_coef"],
        mean=data["scaler_mean"],
        scale=data["scaler_scale"],
        feature_names=data["feature_names"],
        context_len=data["context_len"],
        horizon_len=data["horizon_len"],
        stock_code=data.get("stock_code"),
        target_mode=target_mode,
        base_mode=base_mode,
    )


def main() -> None:
    import argparse
    from pathlib import Path

    import pandas as pd

    parser = argparse.ArgumentParser(description="训练线性残差适配器。")
    parser.add_argument("--stock-code", type=str, required=True, help="股票代码")
    parser.add_argument("--data-path", type=str, required=True, help="训练数据 (history.csv) 的路径")
    parser.add_argument("--output-path", type=str, required=True, help="适配器权重 (.pth) 的保存路径")
    parser.add_argument("--context-len", type=int, default=60, help="上下文长度")
    parser.add_argument("--horizon-len", type=int, default=1, help="预测步长")
    parser.add_argument("--feature-set", type=str, default="technical", help="使用的特征组合名称")
    parser.add_argument("--train-days", type=int, default=None, help="仅使用最近 N 天的数据进行训练")
    parser.add_argument("--train-end", type=str, default=None, help="训练截止日 YYYY-MM-DD")
    parser.add_argument("--model-type", type=str, default="ridge", choices=["lstsq", "ridge", "huber"])
    parser.add_argument("--ridge-alpha", type=float, default=DEFAULT_RIDGE_ALPHA)
    parser.add_argument("--huber-epsilon", type=float, default=1.35)

    args = parser.parse_args()

    stock_code = args.stock_code
    data_path = Path(args.data_path)
    save_path = Path(args.output_path)

    print(f"开始为股票 {stock_code} 训练线性适配器...")
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    df = pd.read_csv(data_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values("date")

    if args.train_end and "date" in df.columns:
        train_end = pd.Timestamp(args.train_end)
        df = df[df["date"] <= train_end]

    for _col in ("value", "open", "high", "low", "close"):
        if _col in df.columns:
            df.loc[pd.to_numeric(df[_col], errors="coerce") <= 0, _col] = np.nan
    df = df.ffill().bfill()

    if args.train_days:
        df = df.tail(args.train_days + args.context_len + args.horizon_len)

    prices = df["value"].to_numpy(dtype=np.float32)
    ohlcv_cols = ["open", "high", "low", "close", "volume"]
    ohlcv = df[ohlcv_cols].to_numpy(dtype=np.float32) if all(c in df.columns for c in ohlcv_cols) else None

    feature_names = get_feature_names(args.feature_set)
    n_samples = len(prices) - args.context_len - args.horizon_len + 1
    if n_samples <= 0:
        raise ValueError("数据量不足以进行微调训练")

    samples = []
    targets = []
    base_preds = []
    last_prices = []

    for i in range(n_samples):
        context = prices[i : i + args.context_len]
        target = float(prices[i + args.context_len + args.horizon_len - 1])
        base_pred = float(context[-1])
        if not np.isfinite(target) or target <= 0 or not np.isfinite(base_pred) or base_pred <= 0:
            continue
        ohlcv_context = ohlcv[i : i + args.context_len] if ohlcv is not None else None
        feats = FeatureExtractor.compute(context, base_pred, ohlcv_context=ohlcv_context, feature_names=feature_names)
        samples.append(feats)
        targets.append(target)
        base_preds.append(base_pred)
        last_prices.append(base_pred)

    if not samples:
        raise ValueError("过滤异常价格后无有效微调样本")

    train_x = np.array(samples, dtype=np.float32)
    train_y = np.array(targets, dtype=np.float32)
    train_base = np.array(base_preds, dtype=np.float32)
    # 本 CLI 以最后观测价为基准（不依赖 TimesFM），语义显式写入 adapter。
    train_last = np.array(last_prices, dtype=np.float32)

    weights = train_linear_adapter(
        train_X=train_x,
        train_y=train_y,
        train_base=train_base,
        context_len=args.context_len,
        horizon_len=args.horizon_len,
        feature_names=feature_names,
        stock_code=stock_code,
        model_type=args.model_type,
        ridge_alpha=args.ridge_alpha,
        huber_epsilon=args.huber_epsilon,
        train_last=train_last,
        target_mode=TARGET_MODE_RETURN,
        base_mode=BASE_MODE_LAST_OBSERVED,
    )

    save_adapter(weights, str(save_path))
    print(f"适配器权重已保存至: {save_path}")


if __name__ == "__main__":
    main()
