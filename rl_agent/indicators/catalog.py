"""
扩展技术指标：与训练环境宽表列名（suffix）及策略侧 rl__ 前缀列对齐。

多时间框架列由 mtf 模块写入 ``mtf_<tf>_...``；可选加密列若存在于 OHLCV DataFrame 则透传。
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

from rl_agent.data.indicators import atr as atr_fn
from rl_agent.data.indicators import ema as ema_fn
from rl_agent.data.indicators import parabolic_sar
from rl_agent.data.indicators import rsi as rsi_fn

# 逻辑 ID（控制台/兼容）；实际特征以 FEATURE_COLUMN_SUFFIXES 为准
RL_INDICATOR_IDS: Final[tuple[str, ...]] = (
    "rsi_14",
    "ema_20",
    "ema_50",
    "atr_14",
    "sar",
    "macd",
    "bollinger",
    "volatility",
    "volume_z",
    "obv",
    "stoch",
    "cci",
    "williams_r",
    "mfi",
    "crypto_extras",
)

# 宽表 / rl__ 观测列顺序（不含 open/high/low/close/volume）
FEATURE_COLUMN_SUFFIXES: Final[tuple[str, ...]] = (
    "rsi_14",
    "ema_20",
    "ema_50",
    "atr_14",
    "sar",
    "macd",
    "macd_signal",
    "macd_hist",
    "bb_mid_20",
    "bb_upper_20",
    "bb_lower_20",
    "bb_pctb_20",
    "bb_width_20",
    "vol_logret_std_20",
    "volume_z_20",
    "log_volume",
    "obv",
    "stoch_k_14",
    "stoch_d_14",
    "cci_20",
    "williams_r_14",
    "mfi_14",
    "funding_rate",
    "open_interest",
    "ob_imbalance",
    "btc_dominance",
    "bench_close_ratio",
)


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_f = ema_fn(close, fast)
    ema_s = ema_fn(close, slow)
    line = ema_f - ema_s
    sig = ema_fn(line, signal)
    hist = line - sig
    return line, sig, hist


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series, k: int = 14, d: int = 3):
    lo = low.rolling(k).min()
    hi = high.rolling(k).max()
    sk = 100.0 * (close - lo) / (hi - lo + 1e-12)
    sd = sk.rolling(d).mean()
    return sk, sd


def _cci(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 20) -> pd.Series:
    tp = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    sma = tp.rolling(period).mean()
    mad = tp.rolling(period).apply(
        lambda x: float(np.mean(np.abs(x - np.mean(x)))) if len(x) == period else np.nan,
        raw=False,
    )
    return (tp - sma) / (0.015 * mad + 1e-12)


def _williams_r(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return -100.0 * (hh - close) / (hh - ll + 1e-12)


def _mfi(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 14) -> pd.Series:
    tp = (high.astype(float) + low.astype(float) + close.astype(float)) / 3.0
    rmf = tp * volume.astype(float)
    up = tp > tp.shift(1)
    down = tp < tp.shift(1)
    pos = np.where(up, rmf, 0.0)
    neg = np.where(down, rmf, 0.0)
    pos_s = pd.Series(pos, index=close.index).rolling(period).sum()
    neg_s = pd.Series(neg, index=close.index).rolling(period).sum()
    ratio = pos_s / (neg_s + 1e-12)
    return 100.0 - 100.0 / (1.0 + ratio)


def _obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.astype(float).diff().fillna(0.0))
    return (direction * volume.astype(float)).fillna(0.0).cumsum()


def compute_feature_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    输入须含 open, high, low, close, volume（单品种 OHLCV）。
    返回仅含新增特征列的 DataFrame（与 df 同索引）。
    """
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    ohlc = pd.DataFrame({"high": h, "low": l, "close": c})

    out: dict[str, pd.Series] = {}
    out["rsi_14"] = rsi_fn(c, 14)
    out["ema_20"] = ema_fn(c, 20)
    out["ema_50"] = ema_fn(c, 50)
    out["atr_14"] = atr_fn(ohlc, 14)
    out["sar"] = parabolic_sar(h, l, c)
    m, ms, mh = _macd(c)
    out["macd"] = m
    out["macd_signal"] = ms
    out["macd_hist"] = mh

    mid = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    out["bb_mid_20"] = mid
    out["bb_upper_20"] = mid + 2.0 * std20
    out["bb_lower_20"] = mid - 2.0 * std20
    bu, bl = out["bb_upper_20"], out["bb_lower_20"]
    out["bb_pctb_20"] = (c - bl) / (bu - bl + 1e-12)
    out["bb_width_20"] = (bu - bl) / (c.abs() + 1e-12)

    lr = np.log(c / c.shift(1).replace(0, np.nan) + 1e-12)
    out["vol_logret_std_20"] = lr.rolling(20).std()

    vm = v.rolling(20).mean()
    vs = v.rolling(20).std() + 1e-8
    out["volume_z_20"] = (v - vm) / vs
    out["log_volume"] = np.log1p(v.clip(lower=0.0))

    out["obv"] = _obv(c, v)
    sk, sd = _stochastic(h, l, c, 14, 3)
    out["stoch_k_14"] = sk
    out["stoch_d_14"] = sd
    out["cci_20"] = _cci(h, l, c, 20)
    out["williams_r_14"] = _williams_r(h, l, c, 14)
    out["mfi_14"] = _mfi(h, l, c, v, 14)

    for opt in (
        "funding_rate",
        "open_interest",
        "ob_imbalance",
        "btc_dominance",
        "bench_close",
    ):
        if opt in df.columns:
            s = pd.to_numeric(df[opt], errors="coerce").fillna(0.0)
            if opt == "bench_close":
                out["bench_close_ratio"] = c / (s + 1e-12)
            else:
                out[opt] = s

    zero_if_missing = frozenset(
        {
            "funding_rate",
            "open_interest",
            "ob_imbalance",
            "btc_dominance",
            "bench_close_ratio",
        }
    )
    rows: dict[str, pd.Series] = {}
    for name in FEATURE_COLUMN_SUFFIXES:
        if name in out:
            rows[name] = out[name]
        elif name in zero_if_missing:
            rows[name] = pd.Series(0.0, index=c.index, dtype=float)
        else:
            rows[name] = pd.Series(0.0, index=c.index, dtype=float)
    return pd.DataFrame(rows, index=c.index)


def add_rl_prefixed_features(dataframe: pd.DataFrame, *, col_prefix: str = "rl__") -> pd.DataFrame:
    """向单品种 df 写入 ``rl__*`` 列。"""
    block = compute_feature_columns(dataframe)
    out = dataframe
    for c in block.columns:
        out[f"{col_prefix}{c}"] = block[c]
    return out


def rl_prefixed_column_names(col_prefix: str = "rl__") -> list[str]:
    return [f"{col_prefix}{c}" for c in FEATURE_COLUMN_SUFFIXES]


def add_pair_prefixed_features(wide: pd.DataFrame, col_prefix: str) -> None:
    """就地向多品种宽表写入 ``{prefix}__{suffix}``。"""
    sub = pd.DataFrame(
        {
            "open": wide[f"{col_prefix}__open"],
            "high": wide[f"{col_prefix}__high"],
            "low": wide[f"{col_prefix}__low"],
            "close": wide[f"{col_prefix}__close"],
            "volume": wide[f"{col_prefix}__volume"],
        }
    )
    for opt in (
        "funding_rate",
        "open_interest",
        "ob_imbalance",
        "btc_dominance",
        "bench_close",
    ):
        c = f"{col_prefix}__{opt}"
        if c in wide.columns:
            sub[opt] = wide[c]
    block = compute_feature_columns(sub)
    for c in block.columns:
        wide[f"{col_prefix}__{c}"] = block[c].values
