"""合成 OHLCV，供测试与无数据环境冒烟。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_agent.data.align_timeframes import build_multi_pair_feature_frame


def synthetic_multi_pair_ohlcv(
    n_bars: int = 300,
    pairs: tuple[str, ...] = ("XAU/USDT:USDT",),
    freq: str = "5min",
    seed: int = 0,
) -> tuple[pd.DataFrame, list[str]]:
    """生成对齐的多品种 OHLCV 宽表。"""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_bars, freq=freq, tz="UTC")
    frames: dict[str, pd.DataFrame] = {}
    for p in pairs:
        close = 2000.0 + np.cumsum(rng.normal(0, 1.0, size=n_bars))
        noise = rng.uniform(0.5, 2.0, size=n_bars)
        high = close + noise
        low = close - noise
        open_ = np.roll(close, 1)
        open_[0] = close[0]
        vol = rng.uniform(10.0, 100.0, size=n_bars)
        frames[p] = pd.DataFrame(
            {
                "date": dates,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
            }
        )
    aligned = {k: frames[k] for k in pairs}
    merged = build_multi_pair_feature_frame(aligned, ["open", "high", "low", "close", "volume"])
    return merged, list(pairs)
