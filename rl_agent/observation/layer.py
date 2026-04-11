"""
观测层：在单品种 OHLCV DataFrame 上挂载指标列，取窗口矩阵并 z-score 正则化。

列名与 ``user_data/strategies/rl_indicators.py`` 一致（``rl__*``），便于训练环境与实盘策略对齐。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rl_agent.data.indicators import atr, ema, parabolic_sar, rsi

KNOWN_INDICATOR_IDS = ("rsi_14", "ema_20", "atr_14", "sar")


def indicator_columns_for_ids(ids: list[str]) -> list[str]:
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


def apply_indicator_columns(df: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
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


def _zscore_window(mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float64)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        m = np.nanmean(col)
        s = np.nanstd(col) + 1e-8
        out[:, j] = np.nan_to_num((col - m) / s, nan=0.0)
    return out.astype(np.float32)


def _minmax_window(mat: np.ndarray) -> np.ndarray:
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
        normed = _minmax_window(raw)
    else:
        normed = _zscore_window(raw)
    names_out = list(use)
    if include_clock_features and "date" in dataframe.columns:
        from rl_agent.observation.clock_flow import (
            CLOCK_FEATURE_NAMES,
            stack_clock_features_for_dates,
        )

        dates_tail = dataframe["date"].tail(window)
        if len(dates_tail) == normed.shape[0]:
            clk = stack_clock_features_for_dates(dates_tail)
            normed = np.hstack([normed, clk]).astype(np.float32)
            names_out = names_out + list(CLOCK_FEATURE_NAMES)
    return normed, names_out


def observation_layer_summary(
    matrix: np.ndarray,
    feature_names: list[str],
    *,
    pair: str,
    max_preview: int = 8,
) -> dict[str, Any]:
    """写入 state.json 的轻量摘要（不整表上传）。"""
    if matrix.size == 0:
        return {
            "pair": pair,
            "shape": [0, 0],
            "feature_names": [],
            "last_row": [],
        }
    flat = matrix[-1]
    preview = flat[:max_preview].tolist()
    return {
        "pair": pair,
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "feature_names": feature_names,
        "last_row_preview": preview,
        "last_row_min": float(np.min(flat)),
        "last_row_max": float(np.max(flat)),
    }
