"""
RL 观测用技术指标：全量特征由 rl_agent.indicators.catalog 统一计算（与训练环境对齐）。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from rl_agent.indicators.catalog import (
        RL_INDICATOR_IDS as KNOWN_INDICATOR_IDS,
        add_rl_prefixed_features,
        rl_prefixed_column_names,
    )
except ImportError:
    KNOWN_INDICATOR_IDS = ("rsi_14", "ema_20", "atr_14", "sar")

    def add_rl_prefixed_features(dataframe: pd.DataFrame, *, col_prefix: str = "rl__") -> pd.DataFrame:
        return dataframe

    def rl_prefixed_column_names(col_prefix: str = "rl__") -> list[str]:
        return []


def apply_indicators(dataframe: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """兼容旧接口；忽略 ids，始终写入全量 ``rl__*`` 列。"""
    _ = ids
    return add_rl_prefixed_features(dataframe, col_prefix="rl__")


def indicator_feature_columns(ids: list[str]) -> list[str]:
    _ = ids
    return rl_prefixed_column_names("rl__")


def zscore_window(mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float64)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        m = np.nanmean(col)
        s = np.nanstd(col) + 1e-8
        out[:, j] = np.nan_to_num((col - m) / s, nan=0.0)
    return out.astype(np.float32)


def minmax_window(mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float64)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        lo = float(np.nanmin(col))
        hi = float(np.nanmax(col))
        span = hi - lo + 1e-8
        out[:, j] = np.nan_to_num((col - lo) / span * 2.0 - 1.0, nan=0.0)
    return out.astype(np.float32)


def build_observation_matrix(
    dataframe: pd.DataFrame,
    *,
    base_cols: list[str],
    indicator_cols: list[str],
    window: int,
    include_clock_features: bool = False,
    normalization: str = "zscore",
) -> tuple[np.ndarray, list[str]]:
    feat_names = list(base_cols) + list(indicator_cols)
    use = [c for c in feat_names if c in dataframe.columns]
    if not use:
        return np.zeros((0, 0), dtype=np.float32), []
    tail = dataframe[use].tail(window).astype(np.float64)
    raw = tail.values
    if raw.size == 0:
        return np.zeros((0, len(use)), dtype=np.float32), use
    if str(normalization).lower() == "minmax":
        normed = minmax_window(raw)
    else:
        normed = zscore_window(raw)
    names_out = list(use)
    if include_clock_features and "date" in dataframe.columns:
        try:
            from rl_agent.observation.clock_flow import (
                CLOCK_FEATURE_NAMES,
                stack_clock_features_for_dates,
            )

            dates_tail = dataframe["date"].tail(window)
            if len(dates_tail) == normed.shape[0]:
                clk = stack_clock_features_for_dates(dates_tail)
                normed = np.hstack([normed, clk]).astype(np.float32)
                names_out = names_out + list(CLOCK_FEATURE_NAMES)
        except ImportError:
            pass
    return normed, names_out


def mtf_rl_column_names(timeframes: tuple[str, ...] = ("1m", "15m", "1h")) -> list[str]:
    out: list[str] = []
    for tf in timeframes:
        out.append(f"rl__mtf_{tf}_rsi_14")
        out.append(f"rl__mtf_{tf}_logret_1")
    return out
