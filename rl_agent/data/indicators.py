"""不依赖 TA-Lib 的简单指标（pandas）。"""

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
    """经典 PSAR（与 user_data/strategies/rl_indicators 保持同一实现思路）。"""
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
