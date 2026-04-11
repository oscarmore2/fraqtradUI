"""rl_agent.data.timeframe_minutes 冒烟。"""

from rl_agent.data.timeframe_minutes import timeframe_to_minutes


def test_timeframe_to_minutes_ordering():
    assert timeframe_to_minutes("1m") < timeframe_to_minutes("5m")
    assert timeframe_to_minutes("5m") < timeframe_to_minutes("1h")
    assert timeframe_to_minutes("1h") < timeframe_to_minutes("1d")
