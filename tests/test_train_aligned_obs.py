"""训练对齐观测：单品种宽表 → Freqtrade 风格列 → 与 FuturesPortfolioEnv 一致。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rl_agent.config import EnvConfig
from rl_agent.data.paths import pair_to_filename
from rl_agent.data.synthetic import synthetic_multi_pair_ohlcv
from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv
from rl_agent.indicators.catalog import FEATURE_COLUMN_SUFFIXES
from rl_agent.observation.train_aligned_obs import (
    build_train_aligned_obs_vector,
    env_feature_columns_ordered,
)


def _wide_to_strategy_df(wide: pd.DataFrame, pair: str) -> pd.DataFrame:
    prefix = pair_to_filename(pair)
    out = pd.DataFrame()
    for fk in ("open", "high", "low", "close", "volume"):
        out[fk] = wide[f"{prefix}__{fk}"]
    for sfx in FEATURE_COLUMN_SUFFIXES:
        c = f"{prefix}__{sfx}"
        if c in wide.columns:
            out[f"rl__{sfx}"] = wide[c]
        else:
            out[f"rl__{sfx}"] = 0.0
    out["date"] = wide["date"]
    return out


def test_train_aligned_obs_matches_env_single_pair():
    df, pairs = synthetic_multi_pair_ohlcv(n_bars=200, pairs=("XAU/USDT:USDT",), seed=7)
    cfg = EnvConfig(
        pairs=pairs,
        window=48,
        initial_equity=10_000.0,
        stake_fraction=0.05,
        leverage_bins=3,
        include_indicators=True,
        include_clock_features=False,
        include_flow_volume_features=False,
        random_start=False,
        seed=0,
        mtf_timeframes=(),
        obs_normalization="zscore",
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    obs_env, _ = env.reset(seed=0)

    strat_df = _wide_to_strategy_df(env._df, pairs[0])
    strat_slice = strat_df.iloc[: env._cursor + 1].copy()
    obs_ft = build_train_aligned_obs_vector(
        strat_slice,
        cfg,
        train_pairs=list(pairs),
        trade_pair=pairs[0],
        window=cfg.window,
        equity=float(cfg.initial_equity),
        initial_equity=float(cfg.initial_equity),
        open_trades=[],
        refill_count=0,
    )
    assert obs_ft is not None
    assert obs_ft.shape == obs_env.shape
    np.testing.assert_allclose(obs_ft, obs_env, rtol=1e-5, atol=1e-5)


def test_env_feature_column_order_ohlcv_before_flow():
    pairs = ["BTC/USDT:USDT"]
    cfg = EnvConfig(
        pairs=pairs,
        include_indicators=False,
        include_flow_volume_features=True,
        mtf_timeframes=(),
    )
    names = env_feature_columns_ordered(cfg, pairs)
    assert names[:5] == [
        "BTC_USDT_USDT__open",
        "BTC_USDT_USDT__high",
        "BTC_USDT_USDT__low",
        "BTC_USDT_USDT__close",
        "BTC_USDT_USDT__volume",
    ]
    assert names[-2:] == ["BTC_USDT_USDT__buy_vol", "BTC_USDT_USDT__sell_vol"]
