"""将 Freqtrade 风格 timeframe 字符串转为「分钟」用于比较周期长短。"""

from __future__ import annotations

import re


def timeframe_to_minutes(tf: str) -> float:
    """
    支持常见后缀：m / h / d / w；``1Mo`` / ``1M`` 按约 30 天计。
    未知或空串时返回 ``5.0``（与历史默认 5m 一致）。
    """
    s = str(tf or "").strip().lower().replace(" ", "")
    if not s:
        return 5.0
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([a-z]+)$", s, re.I)
    if not m:
        return 5.0
    num = float(m.group(1))
    unit = m.group(2).lower()
    if unit in ("mo", "month", "months"):
        return num * 30.0 * 24.0 * 60.0
    if unit in ("w", "week", "weeks"):
        return num * 7.0 * 24.0 * 60.0
    if unit in ("d", "day", "days"):
        return num * 24.0 * 60.0
    if unit in ("h", "hour", "hours"):
        return num * 60.0
    if unit in ("m", "min", "minute", "minutes"):
        return num
    if unit in ("s", "sec", "second", "seconds"):
        return num / 60.0
    return 5.0


def native_ohlcv_timeframe_for_feather(decision_tf: str) -> tuple[str, bool]:
    """
    Freqtrade / 常见交易所仅提供分钟及以上 OHLCV；亚分钟决策（如 10s）无对应 feather。
    返回 (用于 load/download 的周期, 是否应将原字符串写入 observation_step)。
    """
    d = str(decision_tf or "").strip() or "5m"
    minutes = timeframe_to_minutes(d)
    if 0 < minutes < 1.0:
        return "1m", True
    return d, False
