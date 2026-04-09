"""环境与训练相关的配置数据类。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


EpisodeMode = Literal["single", "loop"]
ExecutionModel = Literal["level_a", "level_b"]


@dataclass
class EnvConfig:
    """期货组合模拟环境配置。"""

    pairs: list[str]
    timeframe: str = "5m"
    window: int = 64
    initial_equity: float = 10_000.0
    stake_fraction: float = 0.1
    """开仓时名义本金占当前权益的比例（再受杠杆放大）。"""
    leverage_min: float = 1.0
    leverage_max: float = 10.0
    leverage_bins: int = 5
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    min_equity: float = 1e-6
    """低于此视为爆仓/终止（单次模式）。"""
    min_notional_usdt: float = 5.0
    """低于此无法开仓（与交易所最小名义类似）。"""
    episode_mode: EpisodeMode = "single"
    reward_decay_rho: float = 1.0
    """循环模式下 reward 乘以 rho**refill_count（rho=1 表示不衰减）。"""
    reward_type: Literal["equity_delta", "log_equity_delta"] = "equity_delta"
    reward_clip: float | None = None
    """若设置，将每步 reward clip 到 [-reward_clip, reward_clip]。"""
    max_episode_steps: int | None = None
    """截断长度；None 表示仅数据用尽时 truncated。"""
    features: list[str] = field(
        default_factory=lambda: ["open", "high", "low", "close", "volume"]
    )
    include_indicators: bool = True
    random_start: bool = True
    """reset 时是否在合法范围内随机起点。"""
    seed: int | None = None
    execution_model: ExecutionModel = "level_a"
    """level_a：下一根 K 的 open 成交（taker）；level_b：限价单，后续 K 线 high/low 触及则 maker 成交，否则按 TTL 过期。"""
    limit_offset_bins: int = 5
    """Level B：限价位相对参考价（上一根 K 收盘价）的档位数，映射为 [-2,-1,0,1,2] 倍 ATR（线性）。"""
    order_ttl_bars: int = 3
    """Level B：挂单自可成交的首根 K 起最多尝试多少根 K（每根未成交则 TTL-1，归零则撤单退保证金）。"""
