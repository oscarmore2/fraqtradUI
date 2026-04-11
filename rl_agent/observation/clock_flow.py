"""
时间与「买卖量」观测辅助：与 Gym 环境、Freqtrade 策略共用。

买卖量说明
----------
默认无逐笔数据时，用 K 线内收盘价在 high–low 区间的位置把 ``volume`` 拆成
``buy_vol`` / ``sell_vol`` 代理量（常见近似，**非**交易所真实主动买/卖量）。
若 feather 含 ``buy_volume``（与 ``volume`` 同单位、同资产），将优先使用。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


CLOCK_FEATURE_NAMES = (
    "clock_sin_h",
    "clock_cos_h",
    "clock_sin_dow",
    "clock_cos_dow",
    "clock_sin_dom",
    "clock_cos_dom",
)


def clock_features_sin_cos(utc_ts: pd.Timestamp) -> np.ndarray:
    """当前 K 线 UTC 时刻 → 周期特征：时角、星期、月内日（均 sin/cos）。"""
    ts = utc_ts
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    hour_frac = float(ts.hour) + float(ts.minute) / 60.0 + float(ts.second) / 3600.0
    dow = float(ts.weekday())
    dom = float(ts.day) - 0.5
    h = 2.0 * np.pi * hour_frac / 24.0
    d = 2.0 * np.pi * dow / 7.0
    dm = 2.0 * np.pi * dom / 31.0
    return np.array(
        [
            np.sin(h),
            np.cos(h),
            np.sin(d),
            np.cos(d),
            np.sin(dm),
            np.cos(dm),
        ],
        dtype=np.float32,
    )


def _split_volume_buy_sell(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    rng = (high.astype(float) - low.astype(float)).clip(lower=1e-12)
    v = volume.astype(float)
    c = close.astype(float)
    l = low.astype(float)
    h = high.astype(float)
    buy_v = v * (c - l) / rng
    sell_v = v * (h - c) / rng
    return buy_v, sell_v


def add_flow_volume_proxy_single_pair_df(df: pd.DataFrame) -> pd.DataFrame:
    """单品种 OHLCV：写入 ``rl__buy_vol`` / ``rl__sell_vol``（或来自 buy_volume 列）。"""
    out = df.copy()
    if "buy_volume" in out.columns and "volume" in out.columns:
        bv = out["buy_volume"].astype(float).clip(lower=0.0)
        vol = out["volume"].astype(float)
        out["rl__buy_vol"] = np.minimum(bv, vol)
        out["rl__sell_vol"] = np.maximum(vol - out["rl__buy_vol"], 0.0)
        return out
    buy_v, sell_v = _split_volume_buy_sell(out["high"], out["low"], out["close"], out["volume"])
    out["rl__buy_vol"] = buy_v
    out["rl__sell_vol"] = sell_v
    return out


def add_flow_volume_proxy_wide_df(df: pd.DataFrame, col_prefixes: list[str]) -> None:
    """多品种宽表（列名 ``PREFIX__high`` 等）：就地增加 ``PREFIX__buy_vol`` / ``PREFIX__sell_vol``。"""
    for prefix in col_prefixes:
        buy_col = f"{prefix}__buy_volume"
        vol_c = f"{prefix}__volume"
        if buy_col in df.columns and vol_c in df.columns:
            bv = df[buy_col].astype(float).clip(lower=0.0)
            vol = df[vol_c].astype(float)
            df[f"{prefix}__buy_vol"] = np.minimum(bv, vol)
            df[f"{prefix}__sell_vol"] = np.maximum(vol - df[f"{prefix}__buy_vol"], 0.0)
            continue
        buy_v, sell_v = _split_volume_buy_sell(
            df[f"{prefix}__high"],
            df[f"{prefix}__low"],
            df[f"{prefix}__close"],
            df[f"{prefix}__volume"],
        )
        df[f"{prefix}__buy_vol"] = buy_v
        df[f"{prefix}__sell_vol"] = sell_v


def stack_clock_features_for_dates(dates: pd.Series) -> np.ndarray:
    """与 ``dates`` 等长的 (n, 4) clock 特征。"""
    rows: list[np.ndarray] = []
    for t in dates:
        rows.append(clock_features_sin_cos(pd.Timestamp(t)))
    return np.stack(rows, axis=0).astype(np.float32)
