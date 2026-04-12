"""在内存中加密决策时间轴（如 10s），用于更高频观察；细于本地 feather 时以前一行 OHLC 前向填充。"""

from __future__ import annotations

import pandas as pd

from rl_agent.data.paths import pair_to_filename
from rl_agent.data.timeframe_minutes import timeframe_to_minutes


def _native_bar_median_seconds(dates: pd.Series) -> float:
    d = pd.to_datetime(dates, utc=True).sort_values()
    if len(d) < 2:
        return 60.0
    deltas = d.diff().dropna().dt.total_seconds().astype(float)
    return float(deltas.median()) if len(deltas) else 60.0


def expand_observation_axis(
    df: pd.DataFrame,
    pairs: list[str],
    step_tf: str,
) -> tuple[pd.DataFrame, list[str]]:
    """
    在相邻两行 ``date`` 之间按 ``step_tf``（如 ``10s``）插入行。

    - 非 ``date`` 列：从前一条「原生」行前向填充（与 1m 内价格未更新一致）。
    - ``*__volume_exec``：合成行置 0，避免虚构成交量。
    """
    step_s = timeframe_to_minutes(step_tf) * 60.0
    if step_s <= 0:
        return df, pairs

    native_s = _native_bar_median_seconds(df["date"])
    if step_s >= native_s * 0.99:
        return df, pairs

    prefixes = [pair_to_filename(p) for p in pairs]
    vol_exec_cols = [c for c in df.columns if c.endswith("__volume_exec")]

    d = df.sort_values("date").reset_index(drop=True)
    rows: list[pd.Series] = []
    for i in range(len(d)):
        rows.append(d.iloc[i].copy())
        if i + 1 >= len(d):
            break
        t0 = pd.Timestamp(d["date"].iloc[i])
        t1 = pd.Timestamp(d["date"].iloc[i + 1])
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        if t1.tzinfo is None:
            t1 = t1.tz_localize("UTC")
        delta_s = (t1 - t0).total_seconds()
        if delta_s <= step_s * 1.01:
            continue
        n_ins = int(delta_s // step_s) - 1
        for k in range(1, n_ins + 1):
            t_new = t0 + pd.Timedelta(seconds=step_s * k)
            if t_new >= t1:
                break
            row = d.iloc[i].copy()
            row["date"] = t_new
            for c in vol_exec_cols:
                if c in row.index:
                    row[c] = 0.0
            rows.append(row)

    out = pd.DataFrame(rows).reset_index(drop=True)
    out = out.sort_values("date").reset_index(drop=True)
    out["date"] = pd.to_datetime(out["date"], utc=True)
    return out, pairs
