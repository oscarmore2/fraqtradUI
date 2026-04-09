"""Freqtrade 风格数据路径（与 featherdatahandler 命名一致）。"""

from __future__ import annotations

from pathlib import Path


def pair_to_filename(pair: str) -> str:
    """与 freqtrade.misc.pair_to_filename 一致。"""
    for ch in ["/", " ", ".", "@", "$", "+", ":"]:
        pair = pair.replace(ch, "_")
    return pair


def timeframe_to_file(timeframe: str) -> str:
    """与 IDataHandler.timeframe_to_file 一致（避免月份与分钟混淆）。"""
    return timeframe.replace("M", "Mo")


def futures_ohlcv_path(
    datadir: Path,
    exchange: str,
    pair: str,
    timeframe: str,
) -> Path:
    """
    期货 K 线路径：``user_data/data/<exchange>/futures/<PAIR>-<tf>-futures.feather``
    """
    pair_s = pair_to_filename(pair)
    tf_s = timeframe_to_file(timeframe)
    return datadir / exchange / "futures" / f"{pair_s}-{tf_s}-futures.feather"
