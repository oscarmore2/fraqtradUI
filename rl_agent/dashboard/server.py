from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rl_agent.data.paths import futures_ohlcv_path
from rl_agent.data.timeframe_minutes import native_ohlcv_timeframe_for_feather

logger = logging.getLogger(__name__)


def _coerce_bool(v: object) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _import_rl_dashboard_helpers(strategies_dir: Path):
    """从 user_data/strategies 加载 rl_dashboard（与 RlSarStrategy 共用逻辑）。"""
    if not strategies_dir.is_dir():
        raise RuntimeError(f"策略目录不存在: {strategies_dir}")
    p = str(strategies_dir.resolve())
    if p not in sys.path:
        sys.path.insert(0, p)
    import rl_dashboard as rd

    return rd


def build_app(user_data_dir: Path) -> FastAPI:
    strategies_dir = user_data_dir / "strategies"
    rd = _import_rl_dashboard_helpers(strategies_dir)

    cfg = {"user_data_dir": user_data_dir.resolve()}
    rd.ensure_default_control(cfg)
    project_root = user_data_dir.resolve().parent
    example_train = project_root / "rl_agent" / "training" / "config.example.yaml"
    try:
        rd.ensure_train_config_file(cfg, project_root, example_train)
    except OSError as e:
        logger.warning("初始化 train.config.yaml 失败: %s", e)

    static_dir = Path(__file__).resolve().parent / "static"
    if not static_dir.is_dir():
        raise RuntimeError(f"静态目录缺失: {static_dir}")

    app = FastAPI(title="VN-Freq RL Console", version="1.0")
    train_python = (
        str(os.environ.get("VN_FREQ_RL_TRAIN_PYTHON") or "").strip()
        or sys.executable
        or "python3"
    )
    train_python = train_python.strip() or "python3"
    train_state: dict[str, object] = {
        "proc": None,
        "started_at": None,
        "config_path": "",
        "train_mode": "",
        "checkpoint_dir": "",
    }
    train_log_path = user_data_dir / "rl_dashboard" / "train.log"
    train_losses_path = user_data_dir / "rl_dashboard" / "train_losses.json"
    train_account_stats_path = user_data_dir / "rl_dashboard" / "train_account_stats.json"
    path_history_path = user_data_dir / "rl_dashboard" / "path_history.json"

    def _utc_now_iso() -> str:
        return datetime.now(UTC).replace(microsecond=0).isoformat()

    def _resolve_train_config(path_raw: str | None) -> Path:
        s = str(path_raw or "").strip()
        if not s:
            c = rd.merged_control_disk(cfg)
            rel = str(c.get("train_config_path") or "").strip()
            if rel:
                p = Path(rel).expanduser()
                return p.resolve() if p.is_absolute() else (project_root / p).resolve()
            return project_root / "rl_agent" / "training" / "config.example.yaml"
        p = Path(s).expanduser()
        if p.is_absolute():
            return p
        return (project_root / p).resolve()

    def _read_path_history() -> dict[str, list[str]]:
        if not path_history_path.exists():
            return {
                "inference_model_paths": [],
                "train_config_paths": [],
                "train_checkpoint_dirs": [],
            }
        try:
            raw = yaml.safe_load(path_history_path.read_text(encoding="utf-8")) or {}
        except Exception:
            raw = {}
        out = {
            "inference_model_paths": [],
            "train_config_paths": [],
            "train_checkpoint_dirs": [],
        }
        for k in out.keys():
            v = raw.get(k) if isinstance(raw, dict) else []
            if isinstance(v, list):
                out[k] = [str(x) for x in v if str(x).strip()][:10]
        return out

    def _write_path_history(h: dict[str, list[str]]) -> None:
        path_history_path.parent.mkdir(parents=True, exist_ok=True)
        path_history_path.write_text(
            yaml.safe_dump(h, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def _push_history(key: str, value_raw: str | None) -> None:
        v = str(value_raw or "").strip()
        if not v:
            return
        h = _read_path_history()
        arr = [x for x in h.get(key, []) if x != v]
        arr.insert(0, v)
        h[key] = arr[:10]
        _write_path_history(h)

    def _build_train_config_from_control(
        base_cfg_path: Path | None,
        control_snapshot: dict | None,
        checkpoint_dir_raw: str | None,
        train_mode: str,
        resume_checkpoint_raw: str | None,
    ) -> tuple[Path, list[str]]:
        """用页面当前控制参数覆写训练 YAML，落盘为临时配置。"""
        notes: list[str] = []
        raw: dict
        if base_cfg_path is not None and base_cfg_path.is_file():
            loaded = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
            raw = loaded if isinstance(loaded, dict) else {}
        else:
            raw = {
                "data": {
                    "datadir": "user_data/data",
                    "exchange": "binance",
                    "pairs": [],
                    "decision_timeframe": "1m",
                    "candle_timeframe": "5m",
                    "timeframe": "1m",
                    "use_synthetic": False,
                    "synthetic_bars": 800,
                },
                "env": {
                    "window": 64,
                    "initial_equity": 10000.0,
                    "stake_fraction": 0.1,
                    "leverage_min": 1.0,
                    "leverage_max": 10.0,
                    "leverage_bins": 5,
                    "maker_fee_bps": 2.0,
                    "taker_fee_bps": 5.0,
                    "episode_mode": "single",
                    "reward_decay_rho": 1.0,
                    "reward_type": "equity_delta",
                    "reward_clip": None,
                    "max_episode_steps": None,
                    "include_indicators": True,
                    "random_start": True,
                    "execution_model": "level_a",
                    "limit_offset_bins": 5,
                    "order_ttl_bars": 3,
                    "include_clock_features": False,
                    "include_flow_volume_features": False,
                },
                "training": {
                    "algorithm": "PPO",
                    "epochs": 1,
                    "timesteps_per_epoch": None,
                    "total_timesteps": 50000,
                    "learning_rate": 0.0003,
                    "n_steps": 2048,
                    "batch_size": 64,
                    "seed": 42,
                    "checkpoint_dir": "rl_agent/training/checkpoints",
                    "save_freq": 10000,
                    "vec_normalize": False,
                    "resume_path": None,
                },
            }
            notes.append("base_config 缺失，已使用内置默认模板")
        data = raw.setdefault("data", {})
        env_cfg = raw.setdefault("env", {})
        if not isinstance(data, dict):
            data = {}
            raw["data"] = data
        if not isinstance(env_cfg, dict):
            env_cfg = {}
            raw["env"] = env_cfg

        c = control_snapshot or {}
        pairs = c.get("selected_pairs") or []
        if not isinstance(pairs, list):
            pairs = []
        pairs = [str(x).strip() for x in pairs if str(x).strip()]
        ps = c.get("pair_settings") or {}
        tf_by_pair: dict[str, str] = {}
        if isinstance(ps, dict):
            for p in pairs:
                row = ps.get(p)
                if isinstance(row, dict):
                    tfp = str(row.get("candle_timeframe") or "").strip()
                    if tfp:
                        tf_by_pair[p] = tfp
        candle_default = str(c.get("candle_timeframe") or "").strip() or "5m"
        # 训练仅支持单一 K 线（特征）周期；对混合 candle_timeframe 按多数决过滤标的
        tf_counts: dict[str, int] = {}
        for p in pairs:
            t = tf_by_pair.get(p) or candle_default
            tf_counts[t] = tf_counts.get(t, 0) + 1
        chosen_candle = max(tf_counts.items(), key=lambda x: x[1])[0] if tf_counts else candle_default
        train_pairs = [
            p for p in pairs
            if (tf_by_pair.get(p) or candle_default) == chosen_candle
        ]
        if not train_pairs:
            train_pairs = pairs
        if pairs and len(train_pairs) < len(pairs):
            notes.append(
                f"检测到混合 K 线周期，训练使用 candle_timeframe={chosen_candle}，"
                f"仅保留同周期标的: {', '.join(train_pairs)}"
            )
        if train_pairs:
            data["pairs"] = train_pairs
        decision_tf = str(c.get("decision_timeframe") or "").strip() or "1m"
        from rl_agent.data.timeframe_minutes import timeframe_to_minutes as _tfm

        ctrl_decision_raw = decision_tf
        native_dec, submin = native_ohlcv_timeframe_for_feather(ctrl_decision_raw)
        if submin:
            data["observation_step"] = ctrl_decision_raw
            decision_tf = native_dec
            notes.append(
                f"控制台 decision 为秒级（{ctrl_decision_raw}），已映射为 "
                f"data.decision_timeframe={decision_tf} + data.observation_step={ctrl_decision_raw} "
                "（交易所无秒级 K 线；训练用 1m feather + 内存步长对齐实盘节拍）。"
            )
        dmin = _tfm(decision_tf)
        cmin = _tfm(chosen_candle)
        if dmin > cmin:
            notes.append(
                f"决策周期长于 K 线周期：decision={decision_tf} candle={chosen_candle}，"
                "train_ppo 将无法加载双周期数据。"
            )
        data["decision_timeframe"] = decision_tf
        data["candle_timeframe"] = chosen_candle
        data["timeframe"] = decision_tf
        if decision_tf != chosen_candle:
            env_cfg["candle_timeframe"] = chosen_candle
        else:
            env_cfg.pop("candle_timeframe", None)
        if c.get("initial_equity") is not None:
            try:
                env_cfg["initial_equity"] = float(c.get("initial_equity"))
            except (TypeError, ValueError):
                pass
        mode = str(c.get("episode_mode") or "").strip().lower()
        if mode in ("single", "loop"):
            env_cfg["episode_mode"] = mode
        if c.get("reward_decay_rho") is not None:
            try:
                env_cfg["reward_decay_rho"] = float(c.get("reward_decay_rho"))
            except (TypeError, ValueError):
                pass
        for obs_k in ("include_clock_features", "include_flow_volume_features"):
            if obs_k in c:
                env_cfg[obs_k] = bool(c.get(obs_k))
        env_cfg["include_indicators"] = True
        on = str(c.get("obs_normalization") or "").strip().lower()
        if on in ("zscore", "minmax"):
            env_cfg["obs_normalization"] = on
        if c.get("observation_window") is not None:
            try:
                ow = int(c.get("observation_window"))
                if 20 <= ow <= 512:
                    env_cfg["window"] = ow
            except (TypeError, ValueError):
                pass
        if not env_cfg.get("mtf_timeframes"):
            env_cfg["mtf_timeframes"] = ["1m", "15m", "1h"]
        tr = raw.setdefault("training", {})
        if not isinstance(tr, dict):
            tr = {}
            raw["training"] = tr
        ckd = str(checkpoint_dir_raw or "").strip()
        if ckd:
            tr["checkpoint_dir"] = ckd
        # 历史预训练/实盘增量训练 两模式
        mode = str(train_mode or "historical").strip().lower()
        tr["run_mode"] = "live_incremental" if mode == "live" else "historical_pretrain"
        resume_in = str(resume_checkpoint_raw or "").strip()
        c_model = str((c.get("rl_model_path") or "")).strip()
        # live 模式默认优先：显式输入 > 当前执行模型路径 > 训练目录最新zip
        if mode == "live":
            chosen_resume = resume_in or c_model
            if not chosen_resume:
                ckpt_dir_guess = project_root / str(tr.get("checkpoint_dir") or "")
                if ckpt_dir_guess.is_dir():
                    zips = sorted(ckpt_dir_guess.rglob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if zips:
                        try:
                            chosen_resume = str(zips[0].resolve().relative_to(project_root.resolve()))
                        except Exception:
                            chosen_resume = str(zips[0].resolve())
            tr["resume_path"] = chosen_resume or None
            if tr["resume_path"]:
                notes.append(f"live 模式续训 checkpoint: {tr['resume_path']}")
            else:
                notes.append("live 模式未找到可续训 checkpoint，将从头训练")
        else:
            tr["resume_path"] = resume_in or tr.get("resume_path")
            if tr.get("resume_path"):
                notes.append(f"historical 模式使用 resume_path: {tr['resume_path']}")
        if mode == "live":
            tr["total_timesteps"] = int(tr.get("total_timesteps") or 100000)

        out_path = train_log_path.parent / "train.generated.yaml"
        out_path.write_text(
            yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return out_path, notes

    def _missing_data_files_from_config(effective_cfg: Path) -> tuple[list[str], dict]:
        raw = yaml.safe_load(effective_cfg.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raw = {}
        data = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        use_synth = bool(data.get("use_synthetic"))
        if use_synth:
            return [], {"use_synthetic": True}
        datadir = project_root / str(data.get("datadir", "user_data/data"))
        # 与 Freqtrade create_datadir 一致：交易所子目录名为小写（如 okx、binance）
        exchange = str(data.get("exchange", "binance")).strip().lower() or "binance"
        decision_tf = str(
            data.get("decision_timeframe") or data.get("timeframe") or "5m"
        ).strip() or "5m"
        candle_tf = str(
            data.get("candle_timeframe") or data.get("timeframe") or "5m"
        ).strip() or "5m"
        from rl_agent.data.timeframe_minutes import timeframe_to_minutes as _tfm

        decision_native, _ = native_ohlcv_timeframe_for_feather(decision_tf)
        _dmin, _cmin = _tfm(decision_native), _tfm(candle_tf)
        if candle_tf != decision_native and _dmin < _cmin:
            timeframes = [decision_native]
        else:
            timeframes = sorted({decision_native, candle_tf})
        pairs = data.get("pairs") if isinstance(data.get("pairs"), list) else []
        miss: list[str] = []
        for p in [str(x).strip() for x in pairs if str(x).strip()]:
            lacking = False
            for tf in timeframes:
                path = futures_ohlcv_path(datadir, exchange, p, tf)
                if not path.is_file():
                    lacking = True
                    break
            if lacking:
                miss.append(p)
        return miss, {
            "use_synthetic": False,
            "datadir": str(datadir),
            "exchange": exchange,
            "timeframe": decision_native,
            "timeframes": timeframes,
            "pairs": [str(x).strip() for x in pairs if str(x).strip()],
        }

    def _auto_download_missing_data(
        *,
        missing_pairs: list[str],
        data_info: dict,
        logf,
    ) -> None:
        if not missing_pairs:
            return
        cfg_file = user_data_dir / "config.json"
        if not cfg_file.is_file():
            raise RuntimeError(f"无法自动下载：未找到 freqtrade 配置 {cfg_file}")
        tfs = data_info.get("timeframes")
        if isinstance(tfs, list) and tfs:
            tf_args = [str(x).strip() for x in tfs if str(x).strip()]
        else:
            tf_args = [str(data_info.get("timeframe") or "5m")]
        ex = str(data_info.get("exchange") or "binance").strip().lower() or "binance"
        cmd = [
            "freqtrade",
            "download-data",
            "--config",
            str(cfg_file),
            "--exchange",
            ex,
            "--timeframes",
            *tf_args,
            "--pairs",
            *missing_pairs,
            "--trading-mode",
            "futures",
            "--data-format-ohlcv",
            "feather",
        ]
        logf.write(f"auto_download=true exchange={ex} missing_pairs={','.join(missing_pairs)}\n")
        logf.write("auto_download_cmd=" + " ".join(cmd) + "\n")
        logf.flush()
        res = subprocess.run(
            cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=logf,
            env=dict(os.environ),
        )
        if res.returncode != 0:
            raise RuntimeError(f"自动下载失败，退出码 {res.returncode}")

    def _ensure_training_dependencies(logf) -> None:
        """训练前检查并自动安装 RL 依赖（stable_baselines3 等）。"""
        check_cmd = [
            train_python,
            "-c",
            (
                "import stable_baselines3, gymnasium, yaml, numpy as np, torch, pandas, pyarrow, tqdm, rich; "
                "assert int(np.__version__.split('.')[0]) >= 2; "
                "assert int(torch.__version__.split('.')[0]) >= 2; "
                "print('deps_ok')"
            ),
        ]
        check = subprocess.run(
            check_cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=logf,
            env=dict(os.environ),
        )
        if check.returncode == 0:
            return
        req = project_root / "rl_agent" / "requirements-rl.txt"
        if not req.is_file():
            raise RuntimeError(f"缺少训练依赖文件: {req}")
        install_cmd = [
            train_python,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--upgrade-strategy",
            "only-if-needed",
            "-r",
            str(req),
        ]
        logf.write("auto_install_deps=true\n")
        logf.write("auto_install_cmd=" + " ".join(install_cmd) + "\n")
        logf.flush()
        ins = subprocess.run(
            install_cmd,
            cwd=str(project_root),
            stdout=logf,
            stderr=logf,
            env=dict(os.environ),
        )
        if ins.returncode != 0:
            raise RuntimeError(f"自动安装训练依赖失败，退出码 {ins.returncode}")

    def _train_status() -> dict:
        proc = train_state.get("proc")
        running = bool(proc is not None and proc.poll() is None)
        exit_code = None if running or proc is None else proc.poll()
        log_tail: list[str] = []
        if train_log_path.exists():
            try:
                lines = train_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                log_tail = lines[-120:]
            except OSError:
                log_tail = []
        return {
            "running": running,
            "pid": int(proc.pid) if running else None,
            "started_at": train_state.get("started_at"),
            "config_path": train_state.get("config_path") or "",
            "train_mode": train_state.get("train_mode") or "",
            "checkpoint_dir": train_state.get("checkpoint_dir") or "",
            "train_python": train_python,
            "exit_code": exit_code,
            "log_tail": log_tail,
            "log_path": str(train_log_path),
        }

    ft_config_path = (user_data_dir / "config.json").resolve()

    def _freqtrade_execution_summary() -> dict[str, object]:
        """
        从 Freqtrade 配置文件读取 dry_run 等，供网页说明：
        dry_run=true 时官方不要求填写 exchange API 密钥即可模拟撮合。
        """
        out: dict[str, object] = {
            "config_path": str(ft_config_path),
            "config_exists": ft_config_path.is_file(),
            "dry_run": True,
            "exchange_name": "",
            "api_key_configured": False,
            "simulated_orders_without_api_keys": True,
            "hint_zh": "",
        }
        if not ft_config_path.is_file():
            out["hint_zh"] = (
                "未找到 user_data/config.json，无法判断 dry-run。"
                "请使用与 Freqtrade 相同的 --user-data 目录启动本控制台。"
            )
            out["simulated_orders_without_api_keys"] = False
            return out
        try:
            raw = json.loads(ft_config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            out["hint_zh"] = f"无法解析 config.json：{e}"
            out["simulated_orders_without_api_keys"] = False
            return out
        if not isinstance(raw, dict):
            out["hint_zh"] = "config.json 格式异常。"
            return out
        dry = bool(raw.get("dry_run", True))
        ex = raw.get("exchange")
        ex = ex if isinstance(ex, dict) else {}
        key = str(ex.get("key") or "").strip()
        secret = str(ex.get("secret") or "").strip()
        out["dry_run"] = dry
        out["exchange_name"] = str(ex.get("name") or "").strip()
        out["api_key_configured"] = bool(key and secret)
        if dry:
            out["simulated_orders_without_api_keys"] = True
            out["hint_zh"] = (
                "当前 Freqtrade 为模拟盘（dry_run=true）：RL 开启后仅驱动"
                "模拟撮合与 dry_run_wallet，无需填写交易所 API key/secret。"
                "（仍需网络拉取公开 K 线；交易所名称仅用于 CCXT 行情与规则。）"
            )
        else:
            out["simulated_orders_without_api_keys"] = False
            out["hint_zh"] = (
                "当前为实盘（dry_run=false）：必须在 config.json 的 exchange 中填写"
                "有效 API 密钥，否则无法真实下单。"
            )
        return out

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/state")
    def api_state() -> JSONResponse:
        control = rd.merged_control_for_api(cfg, project_root)
        data = rd.read_json(rd.state_path(cfg))
        if not data:
            rp = rd.rl_params_from_control(control)
            return JSONResponse(
                {
                    "pending_strategy": True,
                    "status_hint": (
                        "控制台已连接，但尚未收到 Freqtrade 写回的 state.json。"
                        "请点击「启动 RL」只会保存 control.json；必须在本机运行 "
                        "`freqtrade trade`，且 config 里 `strategy` 设为 `RlSarStrategy`，"
                        "并使用与启动本页相同的 `--user-data` 路径。"
                        "策略每分析完一根 K 线后才会出现 K 线与观测层。"
                    ),
                    "updated_at": None,
                    "agent_enabled": bool(control.get("agent_enabled")),
                    "rl_params": rp,
                    "last_action": {
                        "label": "等待机器人推送",
                        "detail": (
                            "若机器人已运行仍无数据：核对 user_data 是否一致；"
                            "当前 config 的 strategy 是否为 RlSarStrategy（不是 SarStrategy）。"
                        ),
                    },
                    "candles": [],
                    "indicator_overlays": {},
                    "candles_by_pair": {},
                    "indicator_overlays_by_pair": {},
                    "chart_window_by_pair": {},
                    "wallet": {},
                    "positions": [],
                    "open_stake_total": 0,
                    "observation_layer": {},
                    "logs": [],
                    "model_loaded": False,
                    "model_path": (control.get("rl_model_path") or ""),
                    "freqtrade_execution": _freqtrade_execution_summary(),
                }
            )
        # 以 control.json 为准覆盖开关：中止/启动立即反映在页面，不必等下一根 K
        out = dict(data)
        live_en = bool(control.get("agent_enabled"))
        out["agent_enabled"] = live_en
        out["agent_enabled_requested"] = live_en
        if not live_en:
            out["last_action"] = {
                "label": "已暂停",
                "detail": "网页已关闭 RL 代理（control.json）；策略不再发入场信号。K 线与观测仍随机器人刷新。",
            }
        # 顶部参数区与 control.json 同步，不必等下一根 K 由策略写回 state.json
        out["rl_params"] = rd.rl_params_from_control(control)
        out.setdefault("candles_by_pair", {})
        out.setdefault("indicator_overlays_by_pair", {})
        out.setdefault("chart_window_by_pair", {})
        # 兼容旧状态：若只有顶层 candles，则按 chart_pair 回填到 by_pair
        cp = str(out.get("chart_pair") or out.get("pair") or "").strip()
        top_c = out.get("candles") or []
        top_io = out.get("indicator_overlays") or {}
        if cp and isinstance(top_c, list) and top_c:
            out["candles_by_pair"].setdefault(cp, top_c)
        if cp and isinstance(top_io, dict) and top_io:
            out["indicator_overlays_by_pair"].setdefault(cp, top_io)
        # 策略仅在每根 K 后写回 last_action；开启 RL 后可能仍为上一根的「已暂停」造成矛盾
        if live_en:
            la = out.get("last_action") or {}
            if str(la.get("label") or "").strip() == "已暂停":
                rp = out["rl_params"]
                pairs = rp.get("selected_pairs") or []
                sel_txt = "、".join(str(x) for x in pairs) if pairs else "（未选）"
                mode = str(rp.get("episode_mode") or "—")
                out["last_action"] = {
                    "label": "RL 已启用（控制台）",
                    "detail": (
                        f"control.json 已为开启状态；决策间隔 "
                        f"{rp.get('decision_timeframe') or rp.get('step_timeframe') or '—'}；"
                        f"已选品种：{sel_txt}；初始权益 {rp.get('initial_equity', '—')}；"
                        f"模式 {mode}。"
                        f"详细状态将在下一根 K 由 RlSarStrategy 刷新；"
                        f"请确认 freqtrade 与本页使用同一 --user-data。"
                    ),
                }
        out["freqtrade_execution"] = _freqtrade_execution_summary()
        return JSONResponse(out)

    @app.get("/api/pairs")
    def api_pairs() -> JSONResponse:
        wl = rd.load_whitelist_pairs(cfg)
        catalog = rd.merged_pair_catalog(wl)
        return JSONResponse(
            {"pairs": wl, "catalog": catalog, "max_select": rd.MAX_SELECTED_PAIRS}
        )

    @app.get("/api/models")
    def api_models() -> JSONResponse:
        """扫描本地可用 PPO checkpoint（.zip），供前端下拉选择。"""
        roots = [
            project_root / "rl_agent" / "training" / "checkpoints",
            project_root / "user_data" / "models",
        ]
        out: list[str] = []
        seen: set[str] = set()
        for r in roots:
            if not r.is_dir():
                continue
            for p in sorted(r.rglob("*.zip")):
                try:
                    rel = p.resolve().relative_to(project_root.resolve())
                    s = str(rel)
                except Exception:
                    s = str(p.resolve())
                if s not in seen:
                    seen.add(s)
                    out.append(s)
        return JSONResponse({"models": out})

    @app.get("/api/path-history")
    def api_path_history() -> JSONResponse:
        return JSONResponse(_read_path_history())

    @app.get("/api/train/status")
    def api_train_status() -> JSONResponse:
        return JSONResponse(_train_status())

    @app.get("/api/train/losses")
    def api_train_losses() -> JSONResponse:
        data: dict[str, object] = {
            "path": str(train_losses_path),
            "schema_version": 1,
            "updated_at": None,
            "points": [],
            "metric_keys": [],
        }
        if train_losses_path.is_file():
            try:
                raw = json.loads(train_losses_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                raw = None
            if isinstance(raw, dict):
                data["schema_version"] = int(raw.get("schema_version") or 1)
                if raw.get("updated_at") is not None:
                    data["updated_at"] = raw.get("updated_at")
                pts = raw.get("points")
                if isinstance(pts, list):
                    data["points"] = pts
        key_set: set[str] = set()
        for row in data["points"]:
            if not isinstance(row, dict):
                continue
            for k, v in row.items():
                if k in ("timestep", "epoch"):
                    continue
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    key_set.add(str(k))
        data["metric_keys"] = sorted(key_set)
        return JSONResponse(data)

    @app.get("/api/train/account-stats")
    def api_train_account_stats() -> JSONResponse:
        data: dict[str, object] = {
            "path": str(train_account_stats_path),
            "schema_version": 1,
            "updated_at": None,
            "points": [],
        }
        if train_account_stats_path.is_file():
            try:
                raw = json.loads(train_account_stats_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                raw = None
            if isinstance(raw, dict):
                data["schema_version"] = int(raw.get("schema_version") or 1)
                if raw.get("updated_at") is not None:
                    data["updated_at"] = raw.get("updated_at")
                pts = raw.get("points")
                if isinstance(pts, list):
                    data["points"] = pts
        return JSONResponse(data)

    @app.post("/api/train/start")
    async def api_train_start(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        st = _train_status()
        if st["running"]:
            raise HTTPException(status_code=409, detail="训练任务已在运行")
        cfg_path = _resolve_train_config(
            body.get("config_path") or body.get("train_config_path")
        )
        cfg_path_for_load: Path | None = cfg_path if cfg_path.is_file() else None
        train_mode = str(body.get("train_mode") or "historical").strip().lower()
        if train_mode not in ("historical", "live"):
            raise HTTPException(status_code=400, detail="train_mode 须为 historical 或 live")
        train_checkpoint_dir = str(body.get("train_checkpoint_dir") or "").strip() or None
        resume_checkpoint = str(body.get("resume_checkpoint") or "").strip() or None
        cfg_effective, cfg_notes = _build_train_config_from_control(
            cfg_path_for_load,
            body.get("control_snapshot") if isinstance(body.get("control_snapshot"), dict) else None,
            train_checkpoint_dir,
            train_mode,
            resume_checkpoint,
        )
        _push_history("train_config_paths", str(cfg_path))
        _push_history("train_checkpoint_dirs", train_checkpoint_dir)
        cs = body.get("control_snapshot") if isinstance(body.get("control_snapshot"), dict) else {}
        _push_history("inference_model_paths", str((cs or {}).get("rl_model_path") or ""))
        _push_history("inference_model_paths", resume_checkpoint)
        train_log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(train_log_path, "a", encoding="utf-8")
        logf.write(f"\n[{_utc_now_iso()}] === start training ===\n")
        logf.write(f"train_mode={train_mode}\n")
        logf.write(f"base_config={cfg_path}\n")
        logf.write(f"effective_config={cfg_effective}\n")
        for n in cfg_notes:
            logf.write(f"note={n}\n")
        logf.flush()
        # 训练前自动补数据：若缺失对应 pair/timeframe 的 feather，则先 download-data
        try:
            miss0, data_info = _missing_data_files_from_config(cfg_effective)
            if not data_info.get("use_synthetic"):
                if miss0:
                    _auto_download_missing_data(
                        missing_pairs=miss0,
                        data_info=data_info,
                        logf=logf,
                    )
                miss1, _ = _missing_data_files_from_config(cfg_effective)
                if miss1:
                    raise RuntimeError(
                        "自动下载后仍缺少数据文件: " + ", ".join(miss1)
                    )
            _ensure_training_dependencies(logf)
        except Exception as e:
            logf.write(f"auto_download_error={e}\n")
            logf.flush()
            logf.close()
            raise HTTPException(status_code=400, detail=str(e)) from e
        env = dict(os.environ)
        py_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(project_root) if not py_path else f"{project_root}:{py_path}"
        cmd = [
            train_python,
            "-m",
            "rl_agent.training.train_ppo",
            "--config",
            str(cfg_effective),
        ]
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(project_root),
                stdout=logf,
                stderr=logf,
                env=env,
            )
        except OSError as e:
            logf.close()
            raise HTTPException(status_code=500, detail=f"启动训练失败: {e}") from e
        train_state["proc"] = proc
        train_state["started_at"] = _utc_now_iso()
        train_state["config_path"] = str(cfg_effective)
        train_state["train_mode"] = train_mode
        train_state["checkpoint_dir"] = (
            str(train_checkpoint_dir)
            if train_checkpoint_dir
            else str((yaml.safe_load(cfg_effective.read_text(encoding="utf-8")) or {}).get("training", {}).get("checkpoint_dir", ""))
        )
        return JSONResponse(_train_status())

    @app.post("/api/train/stop")
    def api_train_stop() -> JSONResponse:
        proc = train_state.get("proc")
        if proc is None or proc.poll() is not None:
            return JSONResponse(_train_status())
        try:
            proc.terminate()
        except OSError:
            pass
        return JSONResponse(_train_status())

    @app.post("/api/train/logs/clear")
    def api_train_logs_clear() -> JSONResponse:
        st = _train_status()
        if st.get("running"):
            raise HTTPException(status_code=409, detail="训练运行中，停止后才能清空日志")
        try:
            train_log_path.parent.mkdir(parents=True, exist_ok=True)
            train_log_path.write_text("", encoding="utf-8")
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"清空日志失败: {e}") from e
        return JSONResponse(_train_status())

    @app.post("/api/runtime/logs/clear")
    def api_runtime_logs_clear() -> JSONResponse:
        """清空策略写回的运行日志（state.json 中的 logs 列表）。"""
        sp = rd.state_path(cfg)
        data = rd.read_json(sp)
        if not isinstance(data, dict):
            data = {}
        data["logs"] = []
        try:
            rd.write_json_atomic(sp, data)
        except OSError as e:
            raise HTTPException(status_code=500, detail=f"清空运行日志失败: {e}") from e
        return JSONResponse({"ok": True})

    @app.get("/api/control")
    def api_control_get() -> JSONResponse:
        return JSONResponse(rd.merged_control_for_api(cfg, project_root))

    @app.post("/api/control")
    async def api_control_post(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="JSON 无效") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="请求体须为 JSON 对象")

        updates: dict = {}

        if "agent_enabled" in body:
            updates["agent_enabled"] = _coerce_bool(body["agent_enabled"])
        if "rl_model_path" in body:
            v = body["rl_model_path"]
            updates["rl_model_path"] = str(v).strip() if v is not None else ""
            _push_history("inference_model_paths", updates["rl_model_path"])
        if "max_candles_publish" in body:
            try:
                updates["max_candles_publish"] = int(body["max_candles_publish"])
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail="max_candles_publish 须为整数"
                ) from None
            if not (20 <= updates["max_candles_publish"] <= 500):
                raise HTTPException(
                    status_code=400, detail="max_candles_publish 须在 20–500 之间"
                )
        if "max_log_lines" in body:
            try:
                updates["max_log_lines"] = int(body["max_log_lines"])
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail="max_log_lines 须为整数"
                ) from None
            if not (50 <= updates["max_log_lines"] <= 2000):
                raise HTTPException(
                    status_code=400, detail="max_log_lines 须在 50–2000 之间"
                )

        if "include_clock_features" in body:
            updates["include_clock_features"] = _coerce_bool(
                body["include_clock_features"]
            )
        if "include_flow_volume_features" in body:
            updates["include_flow_volume_features"] = _coerce_bool(
                body["include_flow_volume_features"]
            )
        if "obs_normalization" in body:
            on = str(body["obs_normalization"] or "").strip().lower()
            if on not in ("zscore", "minmax"):
                raise HTTPException(
                    status_code=400,
                    detail="obs_normalization 须为 zscore 或 minmax",
                ) from None
            updates["obs_normalization"] = on

        if "observation_window" in body:
            try:
                ow = int(body["observation_window"])
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400,
                    detail="observation_window 须为整数",
                ) from None
            if ow < 20 or ow > 512:
                raise HTTPException(
                    status_code=400,
                    detail="observation_window 须在 20–512 之间",
                ) from None
            updates["observation_window"] = ow

        if "train_config_path" in body:
            tp = str(body["train_config_path"] or "").strip()
            if tp:
                if ".." in tp.replace("\\", "/"):
                    raise HTTPException(
                        status_code=400, detail="train_config_path 非法",
                    )
                updates["train_config_path"] = tp
                _push_history("train_config_paths", tp)

        if "decision_timeframe" in body:
            tf = str(body["decision_timeframe"] or "").strip()
            if not tf:
                raise HTTPException(
                    status_code=400, detail="decision_timeframe 不能为空"
                ) from None
            updates["decision_timeframe"] = tf
            updates["step_timeframe"] = tf
        elif "step_timeframe" in body:
            tf = str(body["step_timeframe"] or "").strip()
            if not tf:
                raise HTTPException(
                    status_code=400, detail="step_timeframe 不能为空"
                ) from None
            updates["decision_timeframe"] = tf
            updates["step_timeframe"] = tf

        if "candle_timeframe" in body:
            ctf = str(body["candle_timeframe"] or "").strip()
            if not ctf:
                raise HTTPException(
                    status_code=400, detail="candle_timeframe 不能为空"
                ) from None
            updates["candle_timeframe"] = ctf

        if "selected_pairs" in body:
            sp = body["selected_pairs"]
            if not isinstance(sp, list):
                raise HTTPException(
                    status_code=400, detail="selected_pairs 须为字符串数组"
                ) from None
            sp = [str(x).strip() for x in sp if str(x).strip()]
            seen_sp: set[str] = set()
            sp = [p for p in sp if not (p in seen_sp or seen_sp.add(p))]
            if len(sp) > rd.MAX_SELECTED_PAIRS:
                raise HTTPException(
                    status_code=400,
                    detail=f"最多选择 {rd.MAX_SELECTED_PAIRS} 个交易对",
                )
            whitelist = rd.load_whitelist_pairs(cfg)
            missing = [p for p in sp if p not in whitelist]
            if missing:
                try:
                    rd.append_pairs_to_config_whitelist(cfg, missing)
                except FileNotFoundError as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=str(e)) from e
                except OSError as e:
                    raise HTTPException(
                        status_code=500, detail=f"写入 config.json 失败: {e}"
                    ) from e
                whitelist = rd.load_whitelist_pairs(cfg)
            for p in sp:
                if p not in whitelist:
                    raise HTTPException(
                        status_code=400, detail=f"交易对无法加入白名单: {p}"
                    )
            updates["selected_pairs"] = sp

        if "pair_settings" in body:
            ps = body["pair_settings"]
            if not isinstance(ps, dict):
                raise HTTPException(
                    status_code=400, detail="pair_settings 须为对象"
                ) from None
            cur = rd.merged_control_disk(cfg)
            sel = updates.get("selected_pairs", cur.get("selected_pairs", []))
            if "selected_pairs" in updates:
                sel = updates["selected_pairs"]
            whitelist = rd.load_whitelist_pairs(cfg)
            updates["pair_settings"] = rd.validate_pair_settings(
                list(sel), ps, whitelist
            )

        if "initial_equity" in body:
            try:
                eq = float(body["initial_equity"])
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail="initial_equity 须为数字"
                ) from None
            if eq <= 0:
                raise HTTPException(
                    status_code=400, detail="initial_equity 须大于 0"
                )
            updates["initial_equity"] = eq

        if "episode_mode" in body:
            mode = str(body["episode_mode"] or "").strip().lower()
            if mode not in ("single", "loop"):
                raise HTTPException(
                    status_code=400,
                    detail="episode_mode 须为 single（单次）或 loop（循环）",
                )
            updates["episode_mode"] = mode

        if "reward_decay_rho" in body:
            try:
                rho = float(body["reward_decay_rho"])
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400, detail="reward_decay_rho 须为数字"
                ) from None
            if rho <= 0 or rho > 10:
                raise HTTPException(
                    status_code=400, detail="reward_decay_rho 须在 (0, 10] 内"
                )
            updates["reward_decay_rho"] = rho

        preview = {**rd.merged_control_disk(cfg), **updates}
        try:
            rd.validate_decision_shorter_than_candle(preview)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        merged = rd.merge_control(cfg, updates)
        try:
            rd.sync_control_to_train_yaml(cfg, project_root)
        except OSError as e:
            logger.warning("同步 control -> train.config.yaml 失败: %s", e)
        if bool(merged.get("agent_enabled")) and updates.get("agent_enabled") is True:
            try:
                rd.hydrate_state_from_local_history(cfg, merged)
            except Exception as e:
                logger.warning("启动后立即补历史K线失败: %s", e)
        return JSONResponse(rd.merged_control_for_api(cfg, project_root))

    @app.get("/api/train-config")
    def api_train_config_get() -> JSONResponse:
        path = rd.train_config_absolute_path(cfg, project_root)
        if not path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"训练配置不存在: {path}",
            )
        raw = rd.load_train_yaml_raw(cfg, project_root)
        c = rd.merged_control_disk(cfg)
        rel = str(c.get("train_config_path") or rd.DEFAULT_TRAIN_CONFIG_RELPATH)
        return JSONResponse(
            {
                "train_config_path": rel,
                "data": raw.get("data") if isinstance(raw.get("data"), dict) else {},
                "env": raw.get("env") if isinstance(raw.get("env"), dict) else {},
                "training": raw.get("training")
                if isinstance(raw.get("training"), dict)
                else {},
            }
        )

    @app.post("/api/train-config")
    async def api_train_config_post(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="JSON 无效") from None
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="请求体须为 JSON 对象")

        path_rel = str(body.get("train_config_path") or "").strip()
        if path_rel:
            if ".." in path_rel.replace("\\", "/"):
                raise HTTPException(
                    status_code=400, detail="train_config_path 非法",
                )
            rd.merge_control(cfg, {"train_config_path": path_rel})
            _push_history("train_config_paths", path_rel)

        raw_existing = rd.load_train_yaml_raw(cfg, project_root)
        raw: dict = {**raw_existing} if raw_existing else {}
        if isinstance(body.get("data"), dict):
            raw["data"] = body["data"]
        if isinstance(body.get("env"), dict):
            raw["env"] = body["env"]
        if isinstance(body.get("training"), dict):
            raw["training"] = body["training"]
        rd.write_train_yaml_raw(cfg, project_root, raw)
        c_disk = rd.merged_control_disk(cfg)
        rel_out = str(c_disk.get("train_config_path") or rd.DEFAULT_TRAIN_CONFIG_RELPATH)
        rd.merge_control(cfg, rd.updates_from_train_yaml_for_control(raw, rel_out))
        _push_history("train_config_paths", rel_out)
        return JSONResponse(
            {
                "ok": True,
                "train_config_path": rel_out,
                "control": rd.merged_control_for_api(cfg, project_root),
            }
        )

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    return app
