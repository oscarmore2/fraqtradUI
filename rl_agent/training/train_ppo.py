"""使用 Stable-Baselines3 PPO 训练 FuturesPortfolioEnv。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import yaml

from rl_agent.data.datasets import load_aligned_multi_pair_ohlcv
from rl_agent.data.decision_candle_merge import load_decision_candle_merged_ohlcv
from rl_agent.data.synthetic import synthetic_multi_pair_ohlcv
from rl_agent.data.timeframe_minutes import (
    native_ohlcv_timeframe_for_feather,
    timeframe_to_minutes,
)
from rl_agent.envs.futures_portfolio_env import FuturesPortfolioEnv
from rl_agent.training.account_stats_callback import AccountStatsJsonCallback
from rl_agent.training.env_yaml import build_env_config_from_train_yaml_dict
from rl_agent.training.loss_log_callback import LossHistoryJsonCallback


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

    _dec_raw = str(
        data_cfg.get("decision_timeframe") or data_cfg.get("timeframe") or "5m"
    ).strip()
    _native_dec, _submin_dec = native_ohlcv_timeframe_for_feather(_dec_raw)
    if _submin_dec:
        data_cfg["decision_timeframe"] = _native_dec
        if data_cfg.get("timeframe"):
            data_cfg["timeframe"] = _native_dec
        data_cfg["observation_step"] = _dec_raw
        print(
            f"提示: decision_timeframe={_dec_raw!r} 无 Freqtrade 秒级 K 线，已改用 "
            f"decision_timeframe={_native_dec!r} + observation_step={_dec_raw!r}。",
            flush=True,
        )

    repo_root = Path.cwd()
    datadir = repo_root / data_cfg.get("datadir", "user_data/data")
    # 与 Freqtrade 数据目录一致：user_data/data/<exchange>/… 使用小写交易所名
    exchange = str(data_cfg.get("exchange", "binance")).strip().lower() or "binance"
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

    cfg = build_env_config_from_train_yaml_dict(raw)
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

    _asp = train_cfg.get("account_stats_log_path")
    account_stats_path = repo_root / str(
        _asp if _asp not in (None, "") else "user_data/rl_dashboard/train_account_stats.json"
    )
    account_stats_append = bool(train_cfg.get("account_stats_log_append", False))
    account_stats_enabled = bool(train_cfg.get("account_stats_log", True))
    _asmp = train_cfg.get("account_stats_max_points")
    account_stats_max_points = int(_asmp) if _asmp is not None else 4000
    try:
        account_stats_every = max(1, int(train_cfg.get("account_stats_every_rollouts", 1)))
    except (TypeError, ValueError):
        account_stats_every = 1
    if account_stats_enabled and not account_stats_append:
        account_stats_path.parent.mkdir(parents=True, exist_ok=True)
        account_stats_path.write_text(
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
            if epoch > 0:
                prev_norm = ckpt_dir / f"vec_normalize_ep{epoch - 1}.pkl"
                if not prev_norm.is_file():
                    raise RuntimeError(
                        f"缺少上一轮 VecNormalize，无法接续训练: {prev_norm}"
                    )
                venv = VecNormalize.load(str(prev_norm), venv)
            elif resume_path is not None and norm_pkl.exists():
                venv = VecNormalize.load(str(norm_pkl), venv)
            else:
                venv = VecNormalize(
                    venv,
                    norm_obs=True,
                    norm_reward=True,
                    clip_obs=10.0,
                    clip_reward=clip_reward,
                )

        prev_final = ckpt_dir / f"ppo_futures_ep{epoch - 1}_final.zip"
        if epoch == 0 and resume_path is not None:
            ckpt_to_load: Path | None = resume_path
        elif epoch > 0:
            ckpt_to_load = prev_final
        else:
            ckpt_to_load = None

        if ckpt_to_load is not None:
            if not ckpt_to_load.is_file():
                raise RuntimeError(
                    f"找不到 checkpoint，无法开始 epoch {epoch + 1}: {ckpt_to_load}"
                )
            print(f"从 checkpoint 接续训练: {ckpt_to_load}", flush=True)
            model = PPO.load(str(ckpt_to_load), env=venv)
            model.set_random_seed(cfg.seed)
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
        cbs = [cb_ckpt, cb_loss]
        if account_stats_enabled:
            cbs.append(
                AccountStatsJsonCallback(
                    account_stats_path,
                    epoch=epoch,
                    max_points=account_stats_max_points,
                    every_rollouts=account_stats_every,
                )
            )
        cb = CallbackList(cbs)
        # 仅从随机初始化起步时 True；从 resume 或上一轮 *_final 接续时 False，保持 num_timesteps 与策略状态连续
        reset_num_timesteps = ckpt_to_load is None
        if not reset_num_timesteps:
            print(
                "learn(reset_num_timesteps=False)，与 checkpoint 时间步连续衔接",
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
