"""使用 Stable-Baselines3 PPO 训练 FuturesPortfolioEnv。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

from rl_agent.config import EnvConfig
from rl_agent.data.datasets import load_aligned_multi_pair_ohlcv
from rl_agent.data.decision_candle_merge import load_decision_candle_merged_ohlcv
from rl_agent.data.synthetic import synthetic_multi_pair_ohlcv
from rl_agent.data.timeframe_minutes import timeframe_to_minutes
from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv
from rl_agent.training.loss_log_callback import LossHistoryJsonCallback


def _build_env_cfg(raw: dict) -> EnvConfig:
    e = raw.get("env", {})
    d = raw.get("data", {}) or {}
    return EnvConfig(
        pairs=[],  # filled later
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
        reward_win_time_efficiency_coef=float(e.get("reward_win_time_efficiency_coef", 0.0)),
        reward_loss_fast_penalty_coef=float(e.get("reward_loss_fast_penalty_coef", 0.0)),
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
        seed=int(raw.get("training", {}).get("seed", 0)) or None,
        action_kind=e.get("action_kind", "discrete"),
        continuous_position_deadzone=float(e.get("continuous_position_deadzone", 0.05)),
        continuous_tp_sl_max_pct=float(e.get("continuous_tp_sl_max_pct", 0.2)),
        execution_model=e.get("execution_model", "level_a"),
        limit_offset_bins=int(e.get("limit_offset_bins", 5)),
        order_ttl_bars=int(e.get("order_ttl_bars", 3)),
        mtf_timeframes=tuple(
            str(x).strip()
            for x in (e.get("mtf_timeframes") or [])
            if str(x).strip()
        ),
        obs_normalization=str(e.get("obs_normalization", "zscore")),
        candle_timeframe=e.get("candle_timeframe"),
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
    decision_tf = str(
        data_cfg.get("decision_timeframe") or data_cfg.get("timeframe") or "5m"
    )
    candle_tf = str(
        data_cfg.get("candle_timeframe")
        or (raw.get("env", {}) or {}).get("candle_timeframe")
        or data_cfg.get("timeframe")
        or decision_tf
    )

    def _synthetic_freq(tf: str) -> str:
        m = timeframe_to_minutes(tf)
        if m <= 1.0:
            return "1min"
        if m <= 5.0:
            return "5min"
        if m <= 15.0:
            return "15min"
        if m <= 60.0:
            return "60min"
        return "5min"

    if data_cfg.get("use_synthetic"):
        if decision_tf != candle_tf:
            print(
                "警告: use_synthetic 仅生成单一周期数据，已按 decision_timeframe 忽略 candle_timeframe",
                flush=True,
            )
            candle_tf = decision_tf
        nbar = int(data_cfg.get("synthetic_bars", 800))
        df, plist = synthetic_multi_pair_ohlcv(
            n_bars=nbar,
            pairs=tuple(pairs),
            freq=_synthetic_freq(decision_tf),
            seed=int(train_cfg.get("seed", 0) or 0),
        )
    elif decision_tf == candle_tf:
        df, plist = load_aligned_multi_pair_ohlcv(
            datadir, exchange, pairs, decision_tf
        )
    else:
        df, plist = load_decision_candle_merged_ohlcv(
            datadir, exchange, pairs, decision_tf, candle_tf
        )

    obs_step = str(data_cfg.get("observation_step") or "").strip()
    effective_tf = decision_tf
    if obs_step:
        from rl_agent.data.decision_axis_expand import expand_observation_axis

        n0 = len(df)
        df, plist = expand_observation_axis(df, plist, obs_step)
        if len(df) != n0:
            effective_tf = obs_step
            print(
                f"observation_step={obs_step!r}: 决策轴 {n0} → {len(df)} 行（在内存中加密，"
                f"细于本地 {decision_tf!r} 处以 OHLC 前向填充；需已有 {decision_tf!r} feather）",
                flush=True,
            )

    cfg = _build_env_cfg(raw)
    cfg.pairs = plist
    cfg.timeframe = effective_tf
    cfg.candle_timeframe = None if decision_tf == candle_tf else candle_tf
    cfg.data_datadir = str(datadir.resolve())
    cfg.data_exchange = exchange

    _llp = train_cfg.get("loss_log_path")
    loss_log_path = repo_root / str(
        _llp if _llp not in (None, "") else "user_data/rl_dashboard/train_losses.json"
    )
    loss_log_append = bool(train_cfg.get("loss_log_append", False))
    _lmp = train_cfg.get("loss_log_max_points")
    loss_max_points = int(_lmp) if _lmp is not None else 12_000
    if not loss_log_append:
        loss_log_path.parent.mkdir(parents=True, exist_ok=True)
        loss_log_path.write_text(
            json.dumps(
                {"schema_version": 1, "points": [], "updated_at": None},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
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

    continue_learning = bool(train_cfg.get("continue_learning", False))
    if continue_learning and resume_path is None:
        print(
            "警告: training.continue_learning=true 但未设置 resume_path，将从头训练新模型",
            flush=True,
        )

    try:
        epochs = max(1, int(train_cfg.get("epochs", 1)))
    except (TypeError, ValueError):
        epochs = 1
    tpe_raw = train_cfg.get("timesteps_per_epoch")
    if tpe_raw is None:
        timesteps_per_epoch = int(train_cfg.get("total_timesteps", 50_000))
    else:
        timesteps_per_epoch = max(1, int(tpe_raw))
    base_seed = int(train_cfg.get("seed", 0) or 0)
    use_norm = bool(train_cfg.get("vec_normalize"))
    norm_pkl = ckpt_dir / "vec_normalize.pkl"
    clip_reward = float(train_cfg.get("vec_normalize_clip_reward", 10.0))
    lr = float(train_cfg.get("learning_rate", 3e-4))
    n_steps = int(train_cfg.get("n_steps", 2048))
    batch_size = int(train_cfg.get("batch_size", 64))

    last_ep_final: Path | None = None
    last_norm_ep: Path | None = None

    for epoch in range(epochs):
        cfg.seed = (base_seed + epoch) & 0x7FFFFFFF
        print(
            f"\n========== Epoch {epoch + 1}/{epochs} "
            f"(每轮 {timesteps_per_epoch} steps, env seed={cfg.seed}) ==========\n",
            flush=True,
        )

        venv = DummyVecEnv([_make])
        if use_norm:
            if epoch == 0 and resume_path is not None and norm_pkl.exists():
                venv = VecNormalize.load(str(norm_pkl), venv)
            else:
                venv = VecNormalize(
                    venv,
                    norm_obs=True,
                    norm_reward=True,
                    clip_obs=10.0,
                    clip_reward=clip_reward,
                )

        resume_this_epoch = resume_path if epoch == 0 else None
        if resume_this_epoch is not None:
            print(f"从 checkpoint 恢复（仅 epoch 0）: {resume_this_epoch}", flush=True)
            model = PPO.load(str(resume_this_epoch), env=venv)
        else:
            model = PPO(
                "MlpPolicy",
                venv,
                verbose=1,
                learning_rate=lr,
                n_steps=n_steps,
                batch_size=batch_size,
                seed=cfg.seed,
            )

        cb_ckpt = CheckpointCallback(
            save_freq=max(save_freq // venv.num_envs, 1),
            save_path=str(ckpt_dir),
            name_prefix=f"ppo_futures_ep{epoch}_",
        )
        cb_loss = LossHistoryJsonCallback(
            loss_log_path,
            epoch=epoch,
            max_points=loss_max_points,
        )
        cb = CallbackList([cb_ckpt, cb_loss])
        # 从 checkpoint 加载时须 False，否则 SB3 重置 timestep/调度，与「续训微调」语义不一致
        reset_num_timesteps = resume_this_epoch is None
        if not reset_num_timesteps:
            print(
                "续训: learn(reset_num_timesteps=False)，与预训练 checkpoint 衔接",
                flush=True,
            )
        model.learn(
            total_timesteps=timesteps_per_epoch,
            callback=cb,
            progress_bar=True,
            reset_num_timesteps=reset_num_timesteps,
        )

        ep_final = ckpt_dir / f"ppo_futures_ep{epoch}_final.zip"
        model.save(str(ep_final))
        print(f"Epoch {epoch + 1} 已保存: {ep_final}", flush=True)
        last_ep_final = ep_final

        if use_norm:
            ep_norm = ckpt_dir / f"vec_normalize_ep{epoch}.pkl"
            venv.save(str(ep_norm))
            print(f"Epoch {epoch + 1} VecNormalize: {ep_norm}", flush=True)
            last_norm_ep = ep_norm

    if last_ep_final is not None:
        final_path = ckpt_dir / "ppo_futures_final.zip"
        shutil.copy2(last_ep_final, final_path)
        print(f"已复制最后一轮至: {final_path}", flush=True)

    if use_norm and last_norm_ep is not None:
        shutil.copy2(last_norm_ep, norm_pkl)
        print(f"已复制最后一轮 VecNormalize 至: {norm_pkl}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
