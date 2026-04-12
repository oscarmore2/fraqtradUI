"""从训练 YAML 构造 EnvConfig（供 train_ppo 与 Freqtrade 策略共用）。"""

from __future__ import annotations

from typing import Any

from rl_agent.config import EnvConfig


def build_env_config_from_train_yaml_dict(raw: dict[str, Any]) -> EnvConfig:
    """解析根级 ``raw``（含 ``env`` / ``training``），不含 ``pairs`` / 数据路径注入。"""
    e = raw.get("env", {}) or {}
    d = raw.get("data", {}) or {}
    train = raw.get("training", {}) or {}
    return EnvConfig(
        pairs=[],
        timeframe=str(d.get("decision_timeframe") or d.get("timeframe") or "5m"),
        window=int(e.get("window", 64)),
        initial_equity=float(e.get("initial_equity", 10_000.0)),
        stake_fraction=float(e.get("stake_fraction", 0.1)),
        leverage_min=float(e.get("leverage_min", 1.0)),
        leverage_max=float(e.get("leverage_max", 10.0)),
        leverage_bins=int(e.get("leverage_bins", 5)),
        maker_fee_bps=float(e.get("maker_fee_bps", 2.0)),
        taker_fee_bps=float(e.get("taker_fee_bps", 5.0)),
        slippage_bps=float(e.get("slippage_bps", 0.0)),
        episode_mode=e.get("episode_mode", "single"),
        reward_decay_rho=float(e.get("reward_decay_rho", 1.0)),
        reward_type=e.get("reward_type") or "equity_delta",
        reward_clip=e.get("reward_clip"),
        reward_running_norm=bool(e.get("reward_running_norm", False)),
        reward_norm_ema_alpha=float(e.get("reward_norm_ema_alpha", 0.05)),
        reward_norm_eps=float(e.get("reward_norm_eps", 1e-8)),
        reward_norm_reset_each_episode=bool(
            e.get("reward_norm_reset_each_episode", False)
        ),
        reward_drawdown_penalty_coef=float(e.get("reward_drawdown_penalty_coef", 0.0)),
        reward_position_carry_bps=float(e.get("reward_position_carry_bps", 0.0)),
        reward_win_time_efficiency_coef=float(
            e.get("reward_win_time_efficiency_coef", 0.0)
        ),
        reward_loss_fast_penalty_coef=float(
            e.get("reward_loss_fast_penalty_coef", 0.0)
        ),
        reward_risk_mode=str(e.get("reward_risk_mode", "standard")),
        risk_lambda_dd=float(e.get("risk_lambda_dd", 1.0)),
        risk_lambda_bear_multiplier=float(e.get("risk_lambda_bear_multiplier", 1.5)),
        bear_regime_lookback=int(e.get("bear_regime_lookback", 20)),
        bear_regime_log_return_threshold=float(
            e.get("bear_regime_log_return_threshold", 0.0)
        ),
        regime_reference_pair_index=int(e.get("regime_reference_pair_index", 0)),
        sortino_window=int(e.get("sortino_window", 20)),
        diff_sharpe_ema_alpha=float(e.get("diff_sharpe_ema_alpha", 0.05)),
        bull_hold_reward_bps=float(e.get("bull_hold_reward_bps", 0.0)),
        bear_hold_long_penalty_bps=float(e.get("bear_hold_long_penalty_bps", 0.0)),
        bear_close_long_bonus=float(e.get("bear_close_long_bonus", 0.0)),
        reward_trade_close_only=bool(e.get("reward_trade_close_only", False)),
        reward_basis=str(e.get("reward_basis", "equity_step")),
        take_profit_pct=e.get("take_profit_pct"),
        stop_loss_pct=e.get("stop_loss_pct"),
        reward_take_profit_bonus=float(e.get("reward_take_profit_bonus", 0.0)),
        reward_stop_loss_penalty=float(e.get("reward_stop_loss_penalty", 0.0)),
        max_episode_steps=e.get("max_episode_steps"),
        include_indicators=bool(e.get("include_indicators", True)),
        include_clock_features=bool(e.get("include_clock_features", False)),
        include_flow_volume_features=bool(e.get("include_flow_volume_features", False)),
        random_start=bool(e.get("random_start", True)),
        seed=int(train.get("seed", 0)) or None,
        action_kind=e.get("action_kind", "discrete"),
        continuous_position_deadzone=float(e.get("continuous_position_deadzone", 0.05)),
        continuous_tp_sl_max_pct=float(e.get("continuous_tp_sl_max_pct", 0.2)),
        execution_model=e.get("execution_model", "level_a"),
        limit_offset_bins=int(e.get("limit_offset_bins", 5)),
        order_ttl_bars=int(e.get("order_ttl_bars", 3)),
        mtf_timeframes=tuple(
            str(x).strip() for x in (e.get("mtf_timeframes") or []) if str(x).strip()
        ),
        obs_normalization=str(e.get("obs_normalization", "zscore")),
        candle_timeframe=e.get("candle_timeframe"),
    )
