"""多交易对按时间戳内连接对齐。"""

from __future__ import annotations

import pandas as pd


def align_pairs_on_date(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    将多个 OHLCV DataFrame 按 ``date`` 求交集，只保留所有品种都存在的时刻。
    """
    if not frames:
        return {}
    common: set | None = None
    for df in frames.values():
        s = set(df["date"].values)
        common = s if common is None else common & s
    if not common:
        raise ValueError("多品种日期交集为空")
    dates = sorted(common)
    ref_col = next(iter(frames.values()))["date"]
    tz = getattr(ref_col.dtype, "tz", None)
    idx = pd.DatetimeIndex(dates)
    if tz is not None and idx.tz is None:
        idx = idx.tz_localize(tz)
    base = pd.DataFrame({"date": idx})
    out: dict[str, pd.DataFrame] = {}
    for name, df in frames.items():
        sub = base.merge(df, on="date", how="inner").sort_values("date").reset_index(drop=True)
        if len(sub) != len(dates):
            raise ValueError(f"品种 {name} 与公共时间轴行数不一致")
        out[name] = sub
    return out


def build_multi_pair_feature_frame(
    aligned: dict[str, pd.DataFrame],
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    将多品种对齐后的 OHLCV 合并为单表，列名为 ``{pair}__{col}``（pair 中的特殊字符已替换）。
    """
    from rl_agent.data.paths import pair_to_filename

    first = True
    result: pd.DataFrame | None = None
    for pair, df in aligned.items():
        key = pair_to_filename(pair)
        sub = df[["date"] + feature_cols].copy()
        rename = {c: f"{key}__{c}" for c in feature_cols}
        sub = sub.rename(columns=rename)
        if first:
            result = sub
            first = False
        else:
            result = result.merge(sub, on="date", how="inner")
    if result is None:
        raise ValueError("aligned 为空")
    return result.sort_values("date").reset_index(drop=True)
