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
