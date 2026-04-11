"""决策周期（细）与 K 线特征周期（粗）分离：在决策时间轴上用「进行中」粗 K 线作特征。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from rl_agent.data.align_timeframes import align_pairs_on_date, build_multi_pair_feature_frame
from rl_agent.data.datasets import load_aligned_multi_pair_ohlcv
from rl_agent.data.ohlcv_loader import load_futures_feather_by_pair
from rl_agent.data.paths import pair_to_filename
from rl_agent.data.timeframe_minutes import timeframe_to_minutes


def _forming_coarse_ohlcv(
    df_pair: pd.DataFrame,
    coarse_tf: str,
    cols: list[str],
) -> pd.DataFrame:
    """
    用细周期 OHLCV 聚合出当前粗周期「未收盘」棒：每行的 open/high/low/close/volume
    表示截至该细周期时刻、当前粗 bucket 内的部分棒（实盘语义）。
    """
    d = df_pair.sort_values("date").reset_index(drop=True)
    td_ns = int(pd.Timedelta(minutes=timeframe_to_minutes(coarse_tf)).value)
    if td_ns <= 0:
        raise ValueError(f"无效的粗周期: {coarse_tf!r}")
    idx = pd.DatetimeIndex(pd.to_datetime(d["date"], utc=True))
    bucket = (idx.asi8 // td_ns) * td_ns
    d["_bk"] = bucket
    gb = d.groupby("_bk", sort=False)
    out = pd.DataFrame({"date": d["date"]})
    if "open" in cols:
        out["open"] = gb["open"].transform("first").astype("float64")
    if "high" in cols:
        out["high"] = gb["high"].cummax().astype("float64")
    if "low" in cols:
        out["low"] = gb["low"].cummin().astype("float64")
    if "close" in cols:
        out["close"] = d["close"].astype("float64")
    if "volume" in cols:
        out["volume"] = gb["volume"].cumsum().astype("float64")
    return out


def load_decision_candle_merged_ohlcv(
    datadir: Path,
    exchange: str,
    pairs: list[str],
    decision_tf: str,
    candle_tf: str,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    - 行索引：各品种在 ``decision_tf`` 上对齐后的公共 ``date``（每步 env 前进一步）。
    - ``{{prefix}}__open/high/low/close/volume``：由细周期数据聚合的 **进行中** ``candle_tf`` 棒
     （当前粗 bucket 内：open=首根细 open、high/low 为累计极值、close=最新细 close、volume 为累计量）。
    - ``{{prefix}}__*_exec``：``decision_tf`` 上的真实 OHLCV（成交价、细周期 high/low）。

    要求 ``timeframe_to_minutes(decision_tf) <= timeframe_to_minutes(candle_tf)``，
    且决策须 **严格细于** 特征周期才会走双周期路径（相等则单周期加载）。
    """
    cols = feature_cols or ["open", "high", "low", "close", "volume"]
    dmin = timeframe_to_minutes(decision_tf)
    cmin = timeframe_to_minutes(candle_tf)
    if dmin > cmin:
        raise ValueError(
            f"决策周期不能长于 K 线周期：decision={decision_tf!r} ({dmin} min) "
            f"须 ≤ candle={candle_tf!r} ({cmin} min)；若需双周期请令决策更细。"
        )
    if decision_tf == candle_tf or dmin >= cmin:
        return load_aligned_multi_pair_ohlcv(
            datadir, exchange, pairs, decision_tf, feature_cols=cols
        )

    frames_d = {
        p: load_futures_feather_by_pair(datadir, exchange, p, decision_tf) for p in pairs
    }
    aligned_d = align_pairs_on_date(frames_d)
    merged_exec = build_multi_pair_feature_frame(aligned_d, cols)
    out = merged_exec[["date"]].copy()
    for p in pairs:
        key = pair_to_filename(p)
        fine = aligned_d[p][["date"] + cols].sort_values("date").reset_index(drop=True)
        formed = _forming_coarse_ohlcv(fine, candle_tf, cols)
        for c in cols:
            out[f"{key}__{c}"] = formed[c].astype("float64").values
            out[f"{key}__{c}_exec"] = merged_exec[f"{key}__{c}"].astype(float).values
    return out.sort_values("date").reset_index(drop=True), pairs
