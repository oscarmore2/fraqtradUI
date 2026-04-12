"""将更高周期 K 线特征按时间对齐并入多品种宽表（训练用）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rl_agent.data.ohlcv_loader import load_futures_feather_by_pair
from rl_agent.data.paths import pair_to_filename
from rl_agent.data.indicators import rsi as rsi_fn


def _tf_tag(tf: str) -> str:
    return str(tf).strip().replace("/", "_")


def add_mtf_features_to_wide(
    wide: pd.DataFrame,
    *,
    datadir: Path,
    exchange: str,
    pair_keys: list[str],
    col_prefixes: list[str],
    base_timeframe: str,
    mtf_timeframes: tuple[str, ...],
) -> None:
    """
    就地增加列 ``{prefix}__mtf_{tf}_rsi_14``、``{prefix}__mtf_{tf}_logret_1``。
    缺失数据文件时该 TF 列填 0。
    """
    if not mtf_timeframes or "date" not in wide.columns:
        return
    dates = wide["date"].values
    n = len(wide)
    for pair, prefix in zip(pair_keys, col_prefixes):
        for tf in mtf_timeframes:
            rsi_col = f"{prefix}__mtf_{_tf_tag(tf)}_rsi_14"
            lr_col = f"{prefix}__mtf_{_tf_tag(tf)}_logret_1"
            try:
                htf = load_futures_feather_by_pair(datadir, exchange, pair, tf)
            except (FileNotFoundError, OSError, ValueError):
                wide[rsi_col] = np.zeros(n, dtype=np.float64)
                wide[lr_col] = np.zeros(n, dtype=np.float64)
                continue
            if len(htf) < 5:
                wide[rsi_col] = np.zeros(n, dtype=np.float64)
                wide[lr_col] = np.zeros(n, dtype=np.float64)
                continue
            htf = htf.sort_values("date").reset_index(drop=True)
            htf["rsi_14"] = rsi_fn(htf["close"].astype(float), 14)
            c = htf["close"].astype(float)
            htf["logret_1"] = np.log(c / c.shift(1).replace(0, np.nan) + 1e-12)
            right = htf[["date", "rsi_14", "logret_1"]].copy()
            right["date"] = pd.to_datetime(right["date"], utc=True)
            base = pd.DataFrame({"date": pd.to_datetime(dates, utc=True)})
            base = base.sort_values("date", kind="mergesort")
            right = right.sort_values("date", kind="mergesort")
            merged = pd.merge_asof(
                base,
                right,
                on="date",
                direction="backward",
            )
            wide[rsi_col] = merged["rsi_14"].fillna(0.0).values
            wide[lr_col] = merged["logret_1"].fillna(0.0).values
