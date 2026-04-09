"""从 user_data 风格目录装配训练用 DataFrame。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_agent.data.align_timeframes import build_multi_pair_feature_frame
from rl_agent.data.ohlcv_loader import load_futures_feather_by_pair


def load_aligned_multi_pair_ohlcv(
    datadir: Path,
    exchange: str,
    pairs: list[str],
    timeframe: str,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    加载多个期货 feather，按日期对齐，合并为单表（列名 ``PAIR__open`` 等）。

    Returns
    -------
    df, pairs
        合并后的 DataFrame 与交易对列表（顺序与传入一致）。
    """
    if not pairs:
        raise ValueError("pairs 不能为空")
    cols = feature_cols or ["open", "high", "low", "close", "volume"]
    frames: dict[str, pd.DataFrame] = {}
    for p in pairs:
        frames[p] = load_futures_feather_by_pair(datadir, exchange, p, timeframe)
    from rl_agent.data.align_timeframes import align_pairs_on_date

    aligned = align_pairs_on_date(frames)
    merged = build_multi_pair_feature_frame(aligned, cols)
    return merged, pairs
