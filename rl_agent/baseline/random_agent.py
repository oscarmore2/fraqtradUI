"""随机动作 baseline，用于检查奖励量级。"""

from __future__ import annotations

import numpy as np

from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv


def run_random_episode(
    env: FuturesPortfolioEnv,
    max_steps: int = 500,
    seed: int | None = None,
) -> dict[str, float]:
    """跑一条轨迹，返回累计奖励与步数。"""
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated) and steps < max_steps:
        action = env.action_space.sample()
        obs, r, terminated, truncated, info = env.step(action)
        total += r
        steps += 1
    return {"total_reward": total, "steps": float(steps), "last_equity": info.get("equity", 0.0)}
