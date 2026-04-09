"""
RL 策略骨架：可从 checkpoint 加载 Stable-Baselines3 模型（若已安装 rl_agent 依赖）。

与 user_data/rl_dashboard/ 控制台联动：交易对多选、决策步长与每品种 K 线周期、指标勾选、观测层矩阵。
完整「观测构造 = 训练时一致」与下单映射见 docs/RL_AGENT_MODULE_PLAN.md（M5/M7）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pandas import DataFrame

from freqtrade.strategy import IStrategy

from rl_dashboard import (
    RlDashboardConnector,
    chart_frame_n,
    indicator_overlays_from_tail,
    slice_chart_tail,
    timeframe_to_seconds,
)
from rl_indicators import (
    KNOWN_INDICATOR_IDS,
    apply_indicators,
    build_observation_matrix,
    indicator_feature_columns,
)


class RlSarStrategy(IStrategy):
    INTERFACE_VERSION = 3
    can_short = True
    timeframe = "5m"
    process_only_new_candles = True
    startup_candle_count = 64

    # 可在 config 的 strategy_parameters 中覆盖
    rl_model_path: str = ""

    minimal_roi = {"0": 0.5}
    stoploss = -0.5

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._rl_model = None
        self._dash = RlDashboardConnector(config)
        self._prev_agent_enabled: bool | None = None
        self._last_loaded_model_path: str | None = None
        self._last_model_attempt_key: str | None = None
        self._decision_anchor_ts: int | None = None
        self._decision_cycle_ts: int | None = None
        self._bootstrap_observation_done: bool = False
        self._last_observation_ts: int | None = None

    def bot_start(self, **kwargs) -> None:
        extra = self.config.get("strategy_parameters") or {}
        path = extra.get("rl_model_path") or self.rl_model_path
        self._try_load_model(self._dash.effective_model_path(path))
        self._dash.log("RlSarStrategy 已启动（RL 控制台：见 rl_agent/README）")

    def _resolve_model_path(self, path: str) -> Path:
        p = Path(path).expanduser()
        if p.is_absolute():
            return p
        user_data = Path(str(self.config.get("user_data_dir") or "user_data")).expanduser()
        candidates = [
            Path.cwd() / p,
            user_data / p,
            user_data.parent / p,
        ]
        for c in candidates:
            if c.is_file():
                return c
        # 默认返回 repo 根候选，便于日志可读
        return (user_data.parent / p).resolve()

    def _try_load_model(self, path: str) -> None:
        self._rl_model = None
        self._last_loaded_model_path = None
        if not path:
            self._last_model_attempt_key = None
            return
        p = self._resolve_model_path(path)
        attempt_key = str(p)
        if self._last_model_attempt_key == attempt_key:
            return
        self._last_model_attempt_key = attempt_key
        if not p.is_file():
            self._dash.log(f"模型文件不存在: {p}")
            return
        try:
            from stable_baselines3 import PPO

            self._rl_model = PPO.load(str(p))
            self._last_loaded_model_path = str(p)
            self._last_model_attempt_key = str(p)
            self._dash.log(f"已加载 PPO: {p}")
        except ImportError:
            self._dash.log("未安装 stable_baselines3，跳过加载模型")
        except Exception as e:
            self._dash.log(f"加载模型失败: {e}")

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        extra = self.config.get("strategy_parameters") or {}
        cfg_default = extra.get("rl_model_path") or self.rl_model_path
        eff_path = self._dash.effective_model_path(str(cfg_default or ""))
        if eff_path != (self._last_loaded_model_path or ""):
            self._try_load_model(eff_path)

        en = self._dash.agent_enabled()
        if en != self._prev_agent_enabled:
            self._prev_agent_enabled = en
            if en:
                # 每次重新启动 RL，都先做一次“初始观察”预热，再进入可动作阶段
                self._decision_anchor_ts = None
                self._decision_cycle_ts = None
                self._bootstrap_observation_done = False
                self._last_observation_ts = None
                self._dash.log("RL 代理已开启（先执行首轮观察预热，下一决策周期起可执行动作）")
            else:
                self._dash.log("RL 代理已暂停（不发出入场信号）")

        c = self._dash.read_control()
        pair = metadata.get("pair", "")
        selected = c.get("selected_pairs") or []
        if not isinstance(selected, list):
            selected = []

        pset = (c.get("pair_settings") or {}).get(pair, {})
        if not isinstance(pset, dict):
            pset = {}
        inds = [x for x in pset.get("indicators", []) if x in KNOWN_INDICATOR_IDS]

        # 决策步长作为观察/刷新 loop 的节拍；同一周期内所有交易对都可更新。
        cur_ts = None
        if dataframe is not None and len(dataframe) > 0:
            t = dataframe.iloc[-1]["date"]
            if hasattr(t, "timestamp"):
                cur_ts = int(t.timestamp())
        base_tf = str(self.timeframe or "5m")
        base_sec = timeframe_to_seconds(base_tf, 300)
        dec_sec_raw = timeframe_to_seconds(c.get("decision_timeframe"), base_sec)
        dec_sec = max(base_sec, dec_sec_raw)
        decision_due = False
        decision_reason = ""
        if cur_ts is None:
            decision_due = True
            decision_reason = "当前K线时间戳缺失，放行本次观察"
        elif self._decision_anchor_ts is None:
            self._decision_anchor_ts = cur_ts
            self._decision_cycle_ts = cur_ts
            decision_due = True
            decision_reason = "首次决策周期"
        elif self._decision_cycle_ts is not None and cur_ts == self._decision_cycle_ts:
            decision_due = True
            decision_reason = "同一决策周期内多交易对刷新"
        elif cur_ts - self._decision_anchor_ts >= dec_sec:
            self._decision_anchor_ts = cur_ts
            self._decision_cycle_ts = cur_ts
            decision_due = True
            decision_reason = "达到决策步长，进入新周期"
        else:
            wait_left = dec_sec - (cur_ts - self._decision_anchor_ts)
            decision_due = False
            decision_reason = f"未到决策步长，剩余约 {max(wait_left, 0)} 秒"

        pre_obs_layer: dict[str, Any] | None = None

        if selected and pair not in selected:
            df_rl = dataframe
            overlays: dict[str, list[dict[str, Any]]] = {}
            obs_layer: dict[str, Any] = {
                "pair": pair,
                "skipped": True,
                "stage": "filtered_out",
                "reason": "未在控制台所选交易对中",
            }
        elif not decision_due:
            df_rl = dataframe
            overlays = {}
            obs_layer = {
                "pair": pair,
                "skipped": True,
                "stage": "waiting_decision_tick",
                "reason": decision_reason,
                "decision_timeframe": c.get("decision_timeframe"),
                "strategy_timeframe": base_tf,
                "decision_seconds_effective": dec_sec,
            }
        else:
            # 1) 先刷新数据并准备图表窗口（K线/指标）
            df_rl = apply_indicators(dataframe.copy(), inds)
            max_c_raw = c.get("max_candles_publish")
            tw_chart = slice_chart_tail(df_rl, max_c_raw)
            overlays = (
                indicator_overlays_from_tail(tw_chart)
                if tw_chart is not None
                else {}
            )
            cw_req = chart_frame_n(max_c_raw)
            cw_act = len(tw_chart) if tw_chart is not None else 0
            candle_tf = str(pset.get("candle_timeframe") or c.get("decision_timeframe") or "5m")

            # 2) 先发布图表状态，再进入观测计算
            pre_obs_layer = {
                "pair": pair,
                "skipped": False,
                "stage": "chart_refreshed",
                "decision_timeframe": c.get("decision_timeframe"),
                "candle_timeframe": candle_tf,
                "indicators": inds,
                "chart_window": {
                    "requested_n": cw_req,
                    "actual_n": cw_act,
                },
                "note": "图表已按最新窗口刷新，正在计算观测矩阵…",
            }

            # 3) 再做观察（基于同一份已刷新的 df_rl）
            window = int(self.startup_candle_count)
            base_cols = ["open", "high", "low", "close", "volume"]
            ind_cols = indicator_feature_columns(inds)
            mat, names = build_observation_matrix(
                df_rl,
                base_cols=base_cols,
                indicator_cols=ind_cols,
                window=window,
            )
            last_row = mat[-1].tolist() if mat.size else []
            expected_cols = indicator_feature_columns(inds)
            present_cols = [c for c in expected_cols if c in names]
            missing_cols = [c for c in expected_cols if c not in names]
            obs_layer = {
                "pair": pair,
                "skipped": False,
                "stage": "observation_ready",
                "window": window,
                "decision_timeframe": c.get("decision_timeframe"),
                "candle_timeframe": candle_tf,
                "indicators": inds,
                "shape": [int(mat.shape[0]), int(mat.shape[1])] if mat.size else [0, 0],
                "feature_names": names,
                "last_row": last_row,
                "chart_window": {
                    "requested_n": cw_req,
                    "actual_n": cw_act,
                },
                "decision_loop": {
                    "due": True,
                    "reason": decision_reason,
                    "decision_timeframe": c.get("decision_timeframe"),
                    "strategy_timeframe": base_tf,
                    "decision_seconds_effective": dec_sec,
                },
                "bootstrap_phase": (
                    "initial_observation_only"
                    if not self._bootstrap_observation_done
                    else "action_eligible"
                ),
                "indicator_debug": {
                    "selected_indicators": inds,
                    "overlay_keys": list(overlays.keys()),
                    "expected_feature_cols": expected_cols,
                    "present_feature_cols": present_cols,
                    "missing_feature_cols": missing_cols,
                },
                "note": (
                    "z-score 正则化后的观测矩阵末行，全量见 feature_names 顺序；"
                    "K 线推送窗口与图表、指标为同一滑动 n 根，每步观测后整窗刷新。"
                ),
            }
            if cur_ts is not None:
                self._last_observation_ts = cur_ts

        rp = self._dash.rl_params()
        rho_note = (
            f"，ρ={rp['reward_decay_rho']}" if rp.get("reward_decay_active") else ""
        )
        sel_note = (
            f"已选 {len(rp['selected_pairs'])} 个品种"
            if rp["selected_pairs"]
            else "未限定品种（图表默认主品种）"
        )
        env_note = (
            f"决策间隔 {rp['decision_timeframe']}；{sel_note}；"
            f"初始权益 {rp['initial_equity']}；模式 {rp['episode_mode']}{rho_note}。"
        )
        last_action: dict[str, Any]
        if not en:
            last_action = {"label": "已暂停", "detail": "控制台已关闭 RL 代理。" + env_note}
        elif not self._bootstrap_observation_done:
            last_action = {
                "label": "观测预热",
                "detail": (
                    env_note
                    + " 已完成/正在进行首轮观察（历史窗口+指标）；本轮不执行动作。"
                    " 下一决策时刻观察后才进入可动作阶段。"
                ),
            }
        elif self._rl_model is None:
            last_action = {
                "label": "待机",
                "detail": env_note + " 未加载模型或路径无效；请填写 rl_model_path。",
            }
        else:
            last_action = {
                "label": "模型已加载",
                "detail": env_note + " 待 M5/M7 与训练观测对齐后再输出离散动作。",
            }

        if pre_obs_layer is not None:
            self._dash.publish(
                strategy=self,
                dataframe=df_rl,
                metadata=metadata,
                last_action=last_action,
                model_loaded=self._rl_model is not None,
                model_path=eff_path or str(cfg_default or ""),
                indicator_overlays=overlays,
                observation_layer=pre_obs_layer,
            )

        self._dash.publish(
            strategy=self,
            dataframe=df_rl,
            metadata=metadata,
            last_action=last_action,
            model_loaded=self._rl_model is not None,
            model_path=eff_path or str(cfg_default or ""),
            indicator_overlays=overlays,
            observation_layer=obs_layer,
        )
        if en and decision_due and (not self._bootstrap_observation_done) and (not obs_layer.get("skipped")):
            self._bootstrap_observation_done = True
        return df_rl

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_short"] = 0
        if not self._dash.agent_enabled():
            return dataframe
        # TODO: 与 Gym 观测一致后，在此写入模型推理结果
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_short"] = 0
        return dataframe
