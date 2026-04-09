"""
RL 观测用技术指标（纯 pandas/numpy，不依赖 TA-Lib），供 Freqtrade 策略与控制台图表共用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.fillna(50.0)


def parabolic_sar(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    af_start: float = 0.02,
    af_step: float = 0.02,
    af_max: float = 0.2,
) -> pd.Series:
    """经典 PSAR（与常见平台近似，非分笔撮合级一致）。"""
    h = high.astype(float).values
    l = low.astype(float).values
    n = len(h)
    sar = np.full(n, np.nan, dtype=np.float64)
    if n < 2:
        return pd.Series(sar, index=close.index)

    bull = True
    sar[0] = l[0]
    ep = h[0]
    af = af_start

    for i in range(1, n):
        prev_sar = sar[i - 1]
        if bull:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = min(sar[i], l[i - 1], l[i])
            if h[i] > ep:
                ep = h[i]
                af = min(af + af_step, af_max)
            if l[i] < sar[i]:
                bull = False
                sar[i] = ep
                ep = l[i]
                af = af_start
        else:
            sar[i] = prev_sar + af * (ep - prev_sar)
            sar[i] = max(sar[i], h[i - 1], h[i])
            if l[i] < ep:
                ep = l[i]
                af = min(af + af_step, af_max)
            if h[i] > sar[i]:
                bull = True
                sar[i] = ep
                ep = h[i]
                af = af_start

    return pd.Series(sar, index=close.index)


KNOWN_INDICATOR_IDS = ("rsi_14", "ema_20", "atr_14", "sar")


def apply_indicators(dataframe: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """按勾选向 dataframe 写入列 rl__rsi_14 等。"""
    df = dataframe
    for iid in ids:
        if iid not in KNOWN_INDICATOR_IDS:
            continue
        if iid == "rsi_14":
            df["rl__rsi_14"] = rsi(df["close"], 14)
        elif iid == "ema_20":
            df["rl__ema_20"] = ema(df["close"], 20)
        elif iid == "atr_14":
            df["rl__atr_14"] = atr(df, 14)
        elif iid == "sar":
            df["rl__sar"] = parabolic_sar(df["high"], df["low"], df["close"])
    return df


def indicator_feature_columns(ids: list[str]) -> list[str]:
    cols: list[str] = []
    for iid in ids:
        if iid == "rsi_14":
            cols.append("rl__rsi_14")
        elif iid == "ema_20":
            cols.append("rl__ema_20")
        elif iid == "atr_14":
            cols.append("rl__atr_14")
        elif iid == "sar":
            cols.append("rl__sar")
    return cols


def zscore_window(mat: np.ndarray) -> np.ndarray:
    """mat: (window, n_feat)，按列 z-score；常数列置 0。"""
    out = np.zeros_like(mat, dtype=np.float64)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        m = np.nanmean(col)
        s = np.nanstd(col) + 1e-8
        out[:, j] = np.nan_to_num((col - m) / s, nan=0.0)
    return out.astype(np.float32)


def build_observation_matrix(
    dataframe: pd.DataFrame,
    *,
    base_cols: list[str],
    indicator_cols: list[str],
    window: int,
) -> tuple[np.ndarray, list[str]]:
    """
    将最近 window 根 K 的 OHLCV + 指标拼成矩阵并逐列正则化，供 Agent 观测。
    返回 (matrix float32 [window, n_feat], feature_names)。
    """
    feat_names = list(base_cols) + list(indicator_cols)
    use = [c for c in feat_names if c in dataframe.columns]
    if not use:
        return np.zeros((0, 0), dtype=np.float32), []
    tail = dataframe[use].tail(window).astype(np.float64)
    raw = tail.values
    if raw.size == 0:
        return np.zeros((0, len(use)), dtype=np.float32), use
    normed = zscore_window(raw)
    return normed, use
