"""环境与训练相关的配置数据类。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


EpisodeMode = Literal["single", "loop"]
ExecutionModel = Literal["level_a", "level_b"]
RewardRiskMode = Literal["standard", "pnl_minus_drawdown", "sortino_step", "diff_sharpe_step"]
RewardBasis = Literal["equity_step", "trade_close_realized"]
ActionKind = Literal["discrete", "continuous_bracket"]


def continuous_bracket_flat_dim(n_pairs: int) -> int:
    """连续 bracket 动作展平维度：每品种 3 维 ``(position, tp_head, sl_head)``，顺序为
    ``[p0,tp0,sl0, p1,tp1,sl1, ...]``。单品种时 ``n_pairs==1`` → 维度为 3。"""
    return 3 * max(int(n_pairs), 1)


@dataclass
class EnvConfig:
    """期货组合模拟环境配置。"""

    pairs: list[str]
    timeframe: str = "5m"
    candle_timeframe: str | None = None
    window: int = 64
    initial_equity: float = 10_000.0
    stake_fraction: float = 0.1
    """开仓时名义本金占当前权益的比例（再受杠杆放大）。"""
    leverage_min: float = 1.0
    leverage_max: float = 10.0
    leverage_bins: int = 5
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    slippage_bps: float = 0.0
    """成交滑点（bps）：买价上浮、卖价下浮；0 表示关闭。"""
    min_equity: float = 1e-6
    """低于此视为爆仓/终止（单次模式）。"""
    min_notional_usdt: float = 5.0
    """低于此无法开仓（与交易所最小名义类似）。"""
    episode_mode: EpisodeMode = "single"
    reward_decay_rho: float = 1.0
    """循环模式下 reward 乘以 rho**refill_count（rho=1 表示不衰减）。"""
    reward_type: Literal["equity_delta", "log_equity_delta"] = "equity_delta"
    reward_clip: float | None = None
    """若设置，将每步 reward clip 到 [-reward_clip, reward_clip]（常用 1.0 抑制 PPO value 爆炸）。"""
    reward_running_norm: bool = False
    """True 时对 scalar reward 做指数滑动 mean/std 标准化 (r-mean)/std，再应用 reward_clip。"""
    reward_norm_ema_alpha: float = 0.05
    """滑动统计 EMA 系数；越大越跟近期 reward，越小越平滑。"""
    reward_norm_eps: float = 1e-8
    """标准化分母下限，避免除零。"""
    reward_norm_reset_each_episode: bool = False
    """True 时每次 env.reset 清零滑动 mean/msq（默认跨 episode 累积，更接近 VecNormalize 行为）。"""
    reward_drawdown_penalty_coef: float = 0.0
    """>0 时每步按「相对本局历史峰值的回撤」扣分：coef × max(0, peak−equity)/peak，鼓励控回撤。"""
    reward_position_carry_bps: float = 0.0
    """>0 且存在已成交持仓时，每步扣 (bps/1e4)×当前权益，模拟资金占用与促成交。"""
    reward_win_time_efficiency_coef: float = 0.0
    """>0 时在平仓步额外奖励 coef×max(0,已实现pnl)/持仓K线数，鼓励更快兑现同等盈利。"""
    reward_loss_fast_penalty_coef: float = 0.0
    """>0 时在亏损平仓步额外扣 coef×|已实现pnl|/持仓K线数；同等亏损越快惩罚越大（强调勿「秒亏」莽撞）。"""
    reward_risk_mode: RewardRiskMode = "standard"
    """standard：权益差分 + 可选塑形；pnl_minus_drawdown：Δ权益 − λ×回撤比例；sortino_step / diff_sharpe_step：逐步风险调整。"""
    risk_lambda_dd: float = 1.0
    """pnl_minus_drawdown 的 λ（常见 0.5–2.0）。"""
    risk_lambda_bear_multiplier: float = 1.5
    """熊市时 λ 乘以该系数。"""
    bear_regime_lookback: int = 20
    """牛熊：参考品种收盘 log 收益窗口长度。"""
    bear_regime_log_return_threshold: float = 0.0
    """窗口累计 log 收益低于该阈值视为熊市。"""
    regime_reference_pair_index: int = 0
    """牛熊判定所用品种下标。"""
    sortino_window: int = 20
    """sortino_step：下行波动窗口长度。"""
    diff_sharpe_ema_alpha: float = 0.05
    """diff_sharpe_step：权益收益率 EMA α。"""
    bull_hold_reward_bps: float = 0.0
    """牛市且持有多头时每步奖励（bps×equity）。"""
    bear_hold_long_penalty_bps: float = 0.0
    """熊市持有多头时每步惩罚。"""
    bear_close_long_bonus: float = 0.0
    """熊市平多一次性加成。"""
    reward_trade_close_only: bool = False
    """True：仅在有平仓的步保留 dense Δ权益，否则为 0（稀疏，慎用）。"""
    reward_basis: RewardBasis = "equity_step"
    """equity_step：主奖励用本步组合权益变化 ``d_eq``（含浮盈变动）；trade_close_realized：主奖励仅用
    本步已平仓的「已实现净盈亏」累加（``pnl - 平仓手续费 - 开仓手续费``），无平仓步为 0；须配合
    ``reward_type=equity_delta``。与 ``reward_risk_mode``、平仓 TP/SL 塑形兼容。"""
    take_profit_pct: float | None = None
    """平仓盈利比例阈值（如 0.02）；触发 reward_take_profit_bonus。"""
    stop_loss_pct: float | None = None
    """平仓亏损比例阈值；触发 reward_stop_loss_penalty。"""
    reward_take_profit_bonus: float = 0.0
    reward_stop_loss_penalty: float = 0.0
    max_episode_steps: int | None = None
    """截断长度；None 表示仅数据用尽时 truncated。"""
    features: list[str] = field(
        default_factory=lambda: ["open", "high", "low", "close", "volume"]
    )
    include_indicators: bool = True
    include_clock_features: bool = False
    """为窗口内每根 K 追加 6 维 UTC 时间编码（时、星期、月内日的 sin/cos）。"""
    include_flow_volume_features: bool = False
    """为每品种追加 buy_vol/sell_vol：优先 buy_volume，否则 OHLC 近似拆 volume。"""
    mtf_timeframes: tuple[str, ...] = ()
    """更高周期特征（须本地有 feather）；列如 mtf_15m_rsi_14。默认空以兼容无 MTF 数据。"""
    data_datadir: str | None = None
    """MTF 合并时的 user_data/data 根路径（train_ppo 注入）。"""
    data_exchange: str | None = None
    obs_normalization: Literal["zscore", "minmax"] = "zscore"
    """观测窗口内列标准化方式。"""
    random_start: bool = True
    """reset 时是否在合法范围内随机起点。"""
    seed: int | None = None
    action_kind: ActionKind = "discrete"
    """``discrete``：``MultiDiscrete`` 意图/品种档/杠杆档；``continuous_bracket``：展平
    ``Box(-1,1)^(3×N)``，每品种 ``position∈[-1,1]``（空头→多头）与 TP/SL 两个 head（见
    ``continuous_tp_sl_max_pct``）。先单品种训练时令 ``pairs`` 仅 1 个即可得到 3 维动作；
    多品种时同一套语义按品种展开，无需改代码结构。"""
    continuous_position_deadzone: float = 0.05
    """连续仓位：|position| 小于此阈值视为目标空仓（先平仓）。"""
    continuous_tp_sl_max_pct: float = 0.2
    """TP/SL head 各自从 ``[-1,1]`` 线性映射到 ``[0, max]`` 的止盈/止损距离（相对入场价的比例）：
    ``pct = (head + 1) / 2 * continuous_tp_sl_max_pct``。"""
    execution_model: ExecutionModel = "level_a"
    """level_a：下一根 K 的 open 成交（taker）；level_b：限价单，后续 K 线 high/low 触及则 maker 成交，否则按 TTL 过期。"""
    limit_offset_bins: int = 5
    """Level B：限价位相对参考价（上一根 K 收盘价）的档位数，映射为 [-2,-1,0,1,2] 倍 ATR（线性）。"""
    order_ttl_bars: int = 3
    """Level B：挂单自可成交的首根 K 起最多尝试多少根 K（每根未成交则 TTL-1，归零则撤单退保证金）。"""
