"""M3 冒烟：合成数据上跑随机 baseline。仓库根目录：PYTHONPATH=. python -m rl_agent.baseline"""

from __future__ import annotations

from rl_agent.baseline.random_agent import run_random_episode
from rl_agent.config import EnvConfig
from rl_agent.data.synthetic import synthetic_multi_pair_ohlcv
from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv


def main() -> None:
    df, pairs = synthetic_multi_pair_ohlcv(n_bars=200, pairs=("XAU/USDT:USDT",), seed=0)
    cfg = EnvConfig(
        pairs=pairs,
        window=32,
        include_indicators=False,
        random_start=False,
        seed=0,
    )
    env = FuturesPortfolioEnv(df, pairs, cfg)
    out = run_random_episode(env, max_steps=100, seed=0)
    print(out)


if __name__ == "__main__":
    main()
