"""rl_agent 环境与数据管线测试（合成数据）。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_agent.baseline.random_agent import run_random_episode
from rl_agent.config import EnvConfig
from rl_agent.data.align_timeframes import align_pairs_on_date
from rl_agent.data.paths import pair_to_filename
from rl_agent.data.synthetic import synthetic_multi_pair_ohlcv
from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv


def test_align_pairs_intersection():
    dates = pd.date_range("2024-01-01", periods=12, freq="1h", tz="UTC")
    base = pd.DataFrame(
        {
            "date": dates,
            "open": 1.0,
            "high": 1.1,
            "low": 0.9,
            "close": 1.0,
            "volume": 10.0,
        }
    )
    short = base.iloc[3:9].copy()
    aligned = align_pairs_on_date({"A": base, "B": short})
    assert len(aligned["A"]) == len(aligned["B"]) == 6


def test_env_reset_step_shape():
    df, pairs = synthetic_multi_pair_ohlcv(n_bars=200, pairs=("XAU/USDT:USDT",), seed=0)
    cfg = EnvConfig(
        pairs=pairs,
        window=32,
        initial_equity=10_000.0,
        stake_fraction=0.05,
        leverage_bins=3,
        include_indicators=False,
        random_start=False,
        seed=0,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape
    a = np.array([0, 0, 0, 0], dtype=np.int64)
    obs2, _r, term, trunc, _ = env.step(a)
    assert obs2.shape == env.observation_space.shape
    assert not term


def test_env_clock_and_flow_expands_obs():
    df, pairs = synthetic_multi_pair_ohlcv(n_bars=200, pairs=("XAU/USDT:USDT",), seed=0)
    cfg = EnvConfig(
        pairs=pairs,
        window=16,
        initial_equity=10_000.0,
        stake_fraction=0.05,
        leverage_bins=3,
        include_indicators=False,
        include_clock_features=True,
        include_flow_volume_features=True,
        random_start=False,
        seed=0,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    obs, _ = env.reset(seed=0)
    # 每 bar: OHLCV(5) + buy+sell(2) + clock(6) = 13；+ account 4
    assert env._n_feat_per_bar == 13
    assert obs.shape == (cfg.window * 13 + 4,)
    assert obs.shape == env.observation_space.shape


def test_open_pays_taker_fee():
    df, pairs = synthetic_multi_pair_ohlcv(n_bars=200, pairs=("XAU/USDT:USDT",), seed=1)
    cfg = EnvConfig(
        pairs=pairs,
        window=16,
        initial_equity=50_000.0,
        stake_fraction=0.2,
        leverage_bins=2,
        taker_fee_bps=5.0,
        include_indicators=False,
        random_start=False,
        seed=0,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    env.reset(seed=0)
    _obs, _r, _t, _tr, info = env.step(np.array([1, 0, 1, 0], dtype=np.int64))
    assert info.get("fee_paid_step", 0.0) > 0.0


def test_random_baseline_runs():
    df, pairs = synthetic_multi_pair_ohlcv(n_bars=150, pairs=("XAU/USDT:USDT",), seed=4)
    cfg = EnvConfig(
        pairs=pairs,
        window=16,
        include_indicators=False,
        random_start=False,
        seed=0,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    out = run_random_episode(env, max_steps=20, seed=0)
    assert out["steps"] >= 1.0


def _level_b_test_df(n: int = 40, touch_bar: int | None = 6) -> tuple[pd.DataFrame, list[str]]:
    """單品種寬表：可精確控制某根 K 的 high/low（touch_bar 為可撮合根索引）。"""
    pair = "XAU/USDT:USDT"
    prefix = pair_to_filename(pair)
    dates = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    close = np.full(n, 100.0, dtype=np.float64)
    high = np.full(n, 101.0, dtype=np.float64)
    low = np.full(n, 99.0, dtype=np.float64)
    open_ = np.full(n, 100.0, dtype=np.float64)
    vol = np.full(n, 10.0, dtype=np.float64)
    if touch_bar is not None:
        low[touch_bar] = 95.0
        high[touch_bar] = 105.0
    df = pd.DataFrame(
        {
            "date": dates,
            f"{prefix}__open": open_,
            f"{prefix}__high": high,
            f"{prefix}__low": low,
            f"{prefix}__close": close,
            f"{prefix}__volume": vol,
        }
    )
    return df, [pair]


def _level_b_ttl_df(n: int = 40) -> tuple[pd.DataFrame, list[str]]:
    """第 6、7 根 K 線區間均 >105，不含限價 105，TTL 2 後撤單。"""
    pair = "XAU/USDT:USDT"
    prefix = pair_to_filename(pair)
    dates = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    close = np.full(n, 105.0, dtype=np.float64)
    high = np.full(n, 108.0, dtype=np.float64)
    low = np.full(n, 106.0, dtype=np.float64)
    open_ = np.full(n, 105.0, dtype=np.float64)
    vol = np.full(n, 10.0, dtype=np.float64)
    df = pd.DataFrame(
        {
            "date": dates,
            f"{prefix}__open": open_,
            f"{prefix}__high": high,
            f"{prefix}__low": low,
            f"{prefix}__close": close,
            f"{prefix}__volume": vol,
        }
    )
    return df, [pair]


def test_level_b_limit_fill_uses_maker_fee():
    df, pairs = _level_b_test_df(touch_bar=6)
    cfg = EnvConfig(
        pairs=pairs,
        window=5,
        initial_equity=50_000.0,
        stake_fraction=0.2,
        leverage_bins=2,
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        include_indicators=False,
        random_start=False,
        seed=0,
        execution_model="level_b",
        limit_offset_bins=5,
        order_ttl_bars=5,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    env.reset(seed=0)
    # cursor 4->5：掛單，參考 row4 close=100，檔位 index 2 => 倍數 0 => 限價 100；eligible 從 cursor 6 起
    env.step(np.array([1, 0, 1, 2], dtype=np.int64))
    assert len(env._pending_limits) == 1
    assert 0 not in env._positions
    # cursor 5->6：可撮合，row6 含價 100 => maker 成交
    _o, _r, _t, _tr, info = env.step(np.array([0, 0, 0, 0], dtype=np.int64))
    assert 0 in env._positions
    assert info.get("fee_paid_step", 0.0) > 0.0
    assert info.get("execution_model") == "level_b"


def test_level_b_ttl_expire_refunds_margin():
    df, pairs = _level_b_ttl_df()
    cfg = EnvConfig(
        pairs=pairs,
        window=5,
        initial_equity=50_000.0,
        stake_fraction=0.2,
        leverage_bins=2,
        include_indicators=False,
        random_start=False,
        seed=0,
        execution_model="level_b",
        limit_offset_bins=5,
        order_ttl_bars=2,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    env.reset(seed=0)
    free_after_reset = env._free_collateral
    # 參考 row4 close=105，檔位 2 => 倍數 0 => 限價 105；第 6、7 根區間 [106,108]，不含 105
    env.step(np.array([1, 0, 1, 2], dtype=np.int64))
    assert len(env._pending_limits) == 1
    assert env._free_collateral < free_after_reset
    env.step(np.array([0, 0, 0, 0], dtype=np.int64))
    assert len(env._pending_limits) == 1
    env.step(np.array([0, 0, 0, 0], dtype=np.int64))
    assert len(env._pending_limits) == 0
    assert abs(env._free_collateral - free_after_reset) < 1e-4


def test_continuous_bracket_action_space_single_pair():
    from rl_agent.config import continuous_bracket_flat_dim

    df, pairs = synthetic_multi_pair_ohlcv(
        n_bars=200, pairs=("XAU/USDT:USDT",), seed=0
    )
    cfg = EnvConfig(
        pairs=pairs,
        window=32,
        include_indicators=False,
        random_start=False,
        seed=0,
        action_kind="continuous_bracket",
        execution_model="level_a",
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    assert continuous_bracket_flat_dim(1) == 3
    assert env.action_space.shape == (3,)
    env.reset(seed=0)
    a = np.array([0.5, 0.0, 0.0], dtype=np.float32)
    obs2, _r, term, trunc, _ = env.step(a)
    assert obs2.shape == env.observation_space.shape
    assert not term


def test_continuous_bracket_action_space_two_pairs():
    df, pairs = synthetic_multi_pair_ohlcv(
        n_bars=200, pairs=("XAU/USDT:USDT", "ETH/USDT:USDT"), seed=0
    )
    cfg = EnvConfig(
        pairs=pairs,
        window=32,
        include_indicators=False,
        random_start=False,
        seed=0,
        action_kind="continuous_bracket",
        execution_model="level_a",
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    assert env.action_space.shape == (6,)


def test_continuous_bracket_rejects_level_b():
    df, pairs = synthetic_multi_pair_ohlcv(
        n_bars=200, pairs=("XAU/USDT:USDT",), seed=0
    )
    cfg = EnvConfig(
        pairs=pairs,
        window=32,
        include_indicators=False,
        random_start=False,
        seed=0,
        action_kind="continuous_bracket",
        execution_model="level_b",
    )
    with pytest.raises(ValueError, match="continuous_bracket"):
        FuturesPortfolioEnv(df, pairs, cfg)


def test_reward_basis_trade_close_realized_sparse():
    """无平仓步主奖励为 0；平仓步主奖励为已实现净盈亏（含开平手续费）。"""
    df, pairs = synthetic_multi_pair_ohlcv(
        n_bars=200, pairs=("XAU/USDT:USDT",), seed=1
    )
    cfg = EnvConfig(
        pairs=pairs,
        window=16,
        initial_equity=50_000.0,
        stake_fraction=0.2,
        leverage_bins=2,
        taker_fee_bps=5.0,
        reward_basis="trade_close_realized",
        reward_risk_mode="standard",
        include_indicators=False,
        random_start=False,
        seed=0,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    env.reset(seed=0)
    _o, r_open, *_rest = env.step(np.array([1, 0, 1, 0], dtype=np.int64))
    assert abs(float(r_open)) < 1e-6
    _o, r_hold, *_rest2 = env.step(np.array([0, 0, 0, 0], dtype=np.int64))
    assert abs(float(r_hold)) < 1e-6
    _o, r_close, _t, _tr, info = env.step(
        np.array([3, 0, 0, 0], dtype=np.int64)
    )
    tnet = float(info.get("trade_close_pnl_net", 0.0))
    assert tnet != 0.0
    assert abs(float(r_close) - float(info.get("reward_pre_norm", 0.0))) < 1e-5
    assert abs(float(info.get("raw_reward", 0.0)) - tnet) < 1e-5


def test_reward_basis_trade_close_requires_equity_delta():
    df, pairs = synthetic_multi_pair_ohlcv(
        n_bars=80, pairs=("XAU/USDT:USDT",), seed=0
    )
    cfg = EnvConfig(
        pairs=pairs,
        window=16,
        reward_basis="trade_close_realized",
        reward_type="log_equity_delta",
        include_indicators=False,
        random_start=False,
        seed=0,
    )
    with pytest.raises(ValueError, match="trade_close_realized"):
        FuturesPortfolioEnv(df, pairs, cfg)
