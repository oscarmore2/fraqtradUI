# 推理与 checkpoint

## 加载模型

```python
from pathlib import Path
from stable_baselines3 import PPO

model = PPO.load(Path("rl_agent/training/checkpoints/ppo_futures_final.zip"))
```

训练时若启用 `VecNormalize`，需同时加载统计（与 `train_ppo.py` 写入的 `checkpoint_dir/vec_normalize.pkl` 一致；**resume 训练**时脚本会在 `vec_normalize: true` 且存在该文件时自动 `VecNormalize.load`）：

```python
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

venv = DummyVecEnv([lambda: your_env])
venv = VecNormalize.load("rl_agent/training/checkpoints/vec_normalize.pkl", venv)
```

## 观测一致性

推理侧构造的观测向量必须与训练时 `FuturesPortfolioEnv` 一致：同一组 `pairs` 顺序、同一 `window`、同一特征列（含 `include_indicators` 产生的 `ema`/`atr` 列），以及对 OHLCV 的按列标准化逻辑（见 `futures_portfolio_env._observation`）。

## Freqtrade 策略

见 `user_data/strategies/RlSarStrategy.py`：通过 `strategy_parameters.rl_model_path` 指向 `.zip` checkpoint。
