"""从 Freqtrade 下载的 feather 文件加载 OHLCV。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_agent.data.paths import futures_ohlcv_path, pair_to_filename

__all__ = ["load_futures_feather", "pair_to_filename"]


def load_futures_feather(path: Path) -> pd.DataFrame:
    """
    读取单交易对 feather；列与 Freqtrade 默认 OHLCV 一致。
    """
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    df = pd.read_feather(path)
    cols = ["date", "open", "high", "low", "close", "volume"]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"{path} 缺少列: {missing}")
    take = list(cols)
    if "buy_volume" in df.columns:
        take.append("buy_volume")
    df = df[take].copy()
    # 一律 UTC，避免与 observation_step 加密后的行（UTC）在 merge_asof 等处 dtype 不一致
    df["date"] = pd.to_datetime(df["date"], utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype("float64")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_futures_feather_by_pair(
    datadir: Path,
    exchange: str,
    pair: str,
    timeframe: str,
) -> pd.DataFrame:
    """按交易所 + 交易对 + 周期加载。"""
    path = futures_ohlcv_path(datadir, exchange, pair, timeframe)
    return load_futures_feather(path)
