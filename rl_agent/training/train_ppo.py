"""使用 Stable-Baselines3 PPO 训练 FuturesPortfolioEnv。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from rl_agent.config import EnvConfig
from rl_agent.data.datasets import load_aligned_multi_pair_ohlcv
from rl_agent.data.synthetic import synthetic_multi_pair_ohlcv
from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv


def _build_env_cfg(raw: dict) -> EnvConfig:
    e = raw.get("env", {})
    return EnvConfig(
        pairs=[],  # filled later
        timeframe=raw.get("data", {}).get("timeframe", "5m"),
        window=int(e.get("window", 64)),
        initial_equity=float(e.get("initial_equity", 10_000.0)),
        stake_fraction=float(e.get("stake_fraction", 0.1)),
        leverage_min=float(e.get("leverage_min", 1.0)),
        leverage_max=float(e.get("leverage_max", 10.0)),
        leverage_bins=int(e.get("leverage_bins", 5)),
        maker_fee_bps=float(e.get("maker_fee_bps", 2.0)),
        taker_fee_bps=float(e.get("taker_fee_bps", 5.0)),
        episode_mode=e.get("episode_mode", "single"),
        reward_decay_rho=float(e.get("reward_decay_rho", 1.0)),
        reward_type=e.get("reward_type") or "equity_delta",
        reward_clip=e.get("reward_clip"),
        max_episode_steps=e.get("max_episode_steps"),
        include_indicators=bool(e.get("include_indicators", True)),
        random_start=bool(e.get("random_start", True)),
        seed=int(raw.get("training", {}).get("seed", 0)) or None,
        execution_model=e.get("execution_model", "level_a"),
        limit_offset_bins=int(e.get("limit_offset_bins", 5)),
        order_ttl_bars=int(e.get("order_ttl_bars", 3)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train PPO on FuturesPortfolioEnv")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("rl_agent/training/config.example.yaml"),
        help="YAML 配置路径",
    )
    args = parser.parse_args(argv)
    if not args.config.exists():
        print(f"配置文件不存在: {args.config}", file=sys.stderr)
        return 1

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_cfg = raw.get("data", {})
    train_cfg = raw.get("training", {})

    pairs: list[str] = list(data_cfg.get("pairs") or [])
    if not pairs:
        print("data.pairs 不能为空", file=sys.stderr)
        return 1

    repo_root = Path.cwd()
    datadir = repo_root / data_cfg.get("datadir", "user_data/data")
    exchange = str(data_cfg.get("exchange", "binance"))
    timeframe = str(data_cfg.get("timeframe", "5m"))

    if data_cfg.get("use_synthetic"):
        nbar = int(data_cfg.get("synthetic_bars", 800))
        df, plist = synthetic_multi_pair_ohlcv(
            n_bars=nbar,
            pairs=tuple(pairs),
            freq="5min",
            seed=int(train_cfg.get("seed", 0) or 0),
        )
    else:
        df, plist = load_aligned_multi_pair_ohlcv(
            datadir, exchange, pairs, timeframe
        )

    cfg = _build_env_cfg(raw)
    cfg.pairs = plist
    cfg.timeframe = timeframe

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    except ImportError as err:
        print("请安装: pip install -r rl_agent/requirements-rl.txt", file=sys.stderr)
        raise err

    def _make():
        return FuturesPortfolioEnv(df, plist, cfg)

    ckpt_dir = repo_root / train_cfg.get("checkpoint_dir", "rl_agent/training/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_freq = int(train_cfg.get("save_freq", 10_000))

    resume = train_cfg.get("resume_path")
    resume_path: Path | None = None
    if resume:
        resume_path = Path(resume)
        if not resume_path.is_absolute():
            resume_path = repo_root / resume_path

    venv = DummyVecEnv([_make])
    use_norm = bool(train_cfg.get("vec_normalize"))
    norm_pkl = ckpt_dir / "vec_normalize.pkl"
    if use_norm:
        if resume_path is not None and norm_pkl.exists():
            venv = VecNormalize.load(str(norm_pkl), venv)
        else:
            venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if resume_path is not None:
        print(f"从 checkpoint 恢复: {resume_path}")
        model = PPO.load(str(resume_path), env=venv)
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            verbose=1,
            learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
            n_steps=int(train_cfg.get("n_steps", 2048)),
            batch_size=int(train_cfg.get("batch_size", 64)),
            seed=int(train_cfg.get("seed", 0) or 0),
        )

    cb = CheckpointCallback(
        save_freq=max(save_freq // venv.num_envs, 1),
        save_path=str(ckpt_dir),
        name_prefix="ppo_futures",
    )
    total = int(train_cfg.get("total_timesteps", 50_000))
    model.learn(total_timesteps=total, callback=cb, progress_bar=True)

    final_path = ckpt_dir / "ppo_futures_final.zip"
    model.save(str(final_path))
    print(f"已保存: {final_path}")

    if train_cfg.get("vec_normalize"):
        venv.save(str(ckpt_dir / "vec_normalize.pkl"))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
