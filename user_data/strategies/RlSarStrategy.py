"""
RL 策略骨架：可从 checkpoint 加载 Stable-Baselines3 模型（若已安装 rl_agent 依赖）。

与 user_data/rl_dashboard/ 控制台联动：交易对多选、决策步长与每品种 K 线周期、全量指标与观测层矩阵。
完整「观测构造 = 训练时一致」与下单映射见 docs/RL_AGENT_MODULE_PLAN.md（M5/M7）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.exchange import timeframe_to_minutes
from freqtrade.strategy import IStrategy, merge_informative_pair

from rl_dashboard import (
    RlDashboardConnector,
    append_rl_finetune_log_line,
    chart_frame_n,
    indicator_overlays_from_tail,
    slice_chart_tail,
    timeframe_to_seconds,
)
from rl_agent.data.indicators import rsi as rsi_fn

from rl_indicators import (
    KNOWN_INDICATOR_IDS,
    apply_indicators,
    build_observation_matrix,
    indicator_feature_columns,
    mtf_rl_column_names,
)


class RlSarStrategy(IStrategy):
    INTERFACE_VERSION = 3
    can_short = True
    # 主周期 = 决策周期（须为较细粒度）；图表/特征用 K 线周期来自 informative 合并后的列
    timeframe = "1m"
    process_only_new_candles = True
    # Freqtrade 预热根数，须 ≥ 控制台 observation_window；观测实际窗口由 control.json 决定
    startup_candle_count = 512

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
        # 与 control.json 里 rl_model_path 原始字符串对齐，仅在其变化时重新加载
        self._last_control_model_path: str | None = None
        # 避免对同一「不存在路径」每根 K 线刷屏
        self._last_missing_log_key: str | None = None
        self._decision_anchor_ts: int | None = None
        self._decision_cycle_ts: int | None = None
        self._bootstrap_observation_done: bool = False
        self._last_observation_ts: int | None = None

    def informative_pairs(self):
        """为 MTF 合并加载更高周期 K 线（Freqtrade 禁止将更快周期 merge 进更慢主周期）。"""
        dp = getattr(self, "dp", None)
        if dp is None:
            return []
        pairs = dp.current_whitelist()
        base_m = timeframe_to_minutes(self.timeframe)
        out: list[tuple[str, str]] = []
        for tf in ("5m", "15m", "30m", "1h", "4h", "1d"):
            try:
                inf_m = timeframe_to_minutes(tf)
            except ValueError:
                continue
            if inf_m <= base_m:
                continue
            for p in pairs:
                out.append((p, tf))
        return out

    def bot_start(self, **kwargs) -> None:
        extra = self.config.get("strategy_parameters") or {}
        path = extra.get("rl_model_path") or self.rl_model_path
        eff = self._dash.effective_model_path(path)
        self._last_control_model_path = eff
        self._try_load_model(eff)
        self._dash.log("RlSarStrategy 已启动（RL 控制台：见 rl_agent/README）")

    def _repo_root(self) -> Path:
        ud = Path(str(self.config.get("user_data_dir") or "user_data")).resolve()
        return ud.parent

    def _maybe_append_finetune_log(
        self,
        metadata: dict,
        obs_layer: dict[str, Any],
        model_path_disp: str,
    ) -> None:
        if obs_layer.get("skipped") or obs_layer.get("stage") != "observation_ready":
            return
        try:
            from datetime import UTC, datetime

            pair = str(metadata.get("pair") or obs_layer.get("pair") or "")
            c = self._dash.read_control()
            record = {
                "ts": datetime.now(UTC).replace(microsecond=0).isoformat().replace(
                    "+00:00", "Z"
                ),
                "pair": pair,
                "decision_timeframe": c.get("decision_timeframe"),
                "candle_timeframe": obs_layer.get("candle_timeframe"),
                "obs_shape": obs_layer.get("shape"),
                "bootstrap_phase": obs_layer.get("bootstrap_phase"),
                "model_path": model_path_disp,
            }
            append_rl_finetune_log_line(
                self._dash._path_cfg,
                self._repo_root(),
                record,
            )
        except Exception:
            pass

    def _resolve_model_path(self, path: str) -> Path:
        p = Path(path).expanduser()
        if p.is_absolute():
            return p
        user_data = Path(str(self.config.get("user_data_dir") or "user_data")).expanduser()
        try:
            repo_via_strategy = Path(__file__).resolve().parent.parent.parent
        except NameError:
            repo_via_strategy = None
        candidates = [
            Path.cwd() / p,
            user_data / p,
            user_data.parent / p,
        ]
        if repo_via_strategy is not None:
            candidates.append(repo_via_strategy / p)
        for c in candidates:
            if c.is_file():
                return c
        # 默认返回 repo 根候选，便于日志可读
        return (user_data.parent / p).resolve()

    def _try_load_model(self, path: str) -> None:
        if not path:
            self._rl_model = None
            self._last_loaded_model_path = None
            self._last_missing_log_key = None
            return
        p = self._resolve_model_path(path)
        try:
            resolved = str(p.resolve()) if p.is_file() else str(p)
        except OSError:
            resolved = str(p)

        if not p.is_file():
            self._rl_model = None
            self._last_loaded_model_path = None
            if self._last_missing_log_key != resolved:
                self._last_missing_log_key = resolved
                self._dash.log(f"模型文件不存在: {p}")
            return

        self._last_missing_log_key = None
        if self._rl_model is not None and self._last_loaded_model_path == resolved:
            return

        try:
            from stable_baselines3 import PPO

            self._rl_model = PPO.load(str(p))
            self._last_loaded_model_path = resolved
            self._dash.log(f"已加载 PPO: {p}")
        except ImportError:
            self._rl_model = None
            self._last_loaded_model_path = None
            self._dash.log(
                "未安装 stable_baselines3，无法加载模型。"
                " 推理需在交易环境 vn_freq 中安装与训练兼容的 SB3（见 rl_agent/requirements-rl.txt 或 pip install stable-baselines3）。"
            )
        except Exception as e:
            self._rl_model = None
            self._last_loaded_model_path = None
            self._dash.log(f"加载模型失败: {e}")

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        extra = self.config.get("strategy_parameters") or {}
        cfg_default = extra.get("rl_model_path") or self.rl_model_path
        eff_path = self._dash.effective_model_path(str(cfg_default or ""))
        if eff_path != self._last_control_model_path:
            self._last_control_model_path = eff_path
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
        inds = list(KNOWN_INDICATOR_IDS)

        # 决策步长作为观察/刷新 loop 的节拍；同一周期内所有交易对都可更新。
        cur_ts = None
        if dataframe is not None and len(dataframe) > 0:
            t = dataframe.iloc[-1]["date"]
            if hasattr(t, "timestamp"):
                cur_ts = int(t.timestamp())
        base_tf = str(self.timeframe or "1m")
        base_sec = timeframe_to_seconds(base_tf, 60)
        dec_sec_raw = timeframe_to_seconds(c.get("decision_timeframe"), base_sec)
        dec_sec = max(1, int(dec_sec_raw))
        if dec_sec > base_sec:
            self._dash.log(
                "提示: decision_timeframe 不应长于策略主周期（RlSarStrategy.timeframe / freqtrade 主 K 线）。"
            )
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
            candle_tf = str(
                pset.get("candle_timeframe") or c.get("candle_timeframe") or "5m"
            )
            df_work = dataframe.copy()
            if self.dp and pair:
                for tf in ("5m", "15m", "30m", "1h", "4h", "1d"):
                    try:
                        inf_m = timeframe_to_minutes(tf)
                    except ValueError:
                        continue
                    if inf_m <= timeframe_to_minutes(self.timeframe):
                        continue
                    try:
                        inf_df = self.dp.get_pair_dataframe(pair=pair, timeframe=tf)
                    except Exception:
                        inf_df = None
                    if inf_df is not None and len(inf_df) > 0:
                        df_work = merge_informative_pair(
                            df_work, inf_df, self.timeframe, tf, ffill=True
                        )
            for x in ("open", "high", "low", "close", "volume"):
                col = f"{x}_{candle_tf}"
                if col in df_work.columns:
                    df_work[x] = df_work[col]
            df_rl = apply_indicators(df_work, inds)
            for tf in ("1m", "15m", "1h"):
                rsi_c = f"rl__mtf_{tf}_rsi_14"
                lr_c = f"rl__mtf_{tf}_logret_1"
                if f"close_{tf}" in df_rl.columns:
                    cser = pd.to_numeric(df_rl[f"close_{tf}"], errors="coerce").astype(
                        np.float64
                    ).ffill()
                elif tf == base_tf:
                    cser = pd.to_numeric(df_rl["close"], errors="coerce").astype(
                        np.float64
                    ).ffill()
                else:
                    df_rl[rsi_c] = 0.0
                    df_rl[lr_c] = 0.0
                    continue
                df_rl[rsi_c] = rsi_fn(cser, 14).fillna(0.0)
                lr = np.log(cser / cser.shift(1).replace(0, np.nan) + 1e-12)
                df_rl[lr_c] = lr.fillna(0.0)
            inc_flow = bool(c.get("include_flow_volume_features"))
            inc_clk = bool(c.get("include_clock_features"))
            if inc_flow:
                try:
                    from rl_agent.observation.clock_flow import (
                        add_flow_volume_proxy_single_pair_df,
                    )

                    df_rl = add_flow_volume_proxy_single_pair_df(df_rl)
                except ImportError:
                    pass
            max_c_raw = c.get("max_candles_publish")
            tw_chart = slice_chart_tail(df_rl, max_c_raw)
            overlays = (
                indicator_overlays_from_tail(tw_chart)
                if tw_chart is not None
                else {}
            )
            cw_req = chart_frame_n(max_c_raw)
            cw_act = len(tw_chart) if tw_chart is not None else 0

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
            try:
                ow = int(c.get("observation_window"))
            except (TypeError, ValueError):
                ow = 0
            if ow < 1:
                ow = 64
            window = max(20, min(ow, 512))
            if df_rl is not None and len(df_rl) > 0:
                window = min(window, len(df_rl))
            base_cols = ["open", "high", "low", "close", "volume"]
            if inc_flow:
                base_cols = base_cols + ["rl__buy_vol", "rl__sell_vol"]
            ind_cols = indicator_feature_columns(inds) + mtf_rl_column_names()
            norm_mode = str(c.get("obs_normalization") or "zscore")
            mat, names = build_observation_matrix(
                df_rl,
                base_cols=base_cols,
                indicator_cols=ind_cols,
                window=window,
                include_clock_features=inc_clk and "date" in df_rl.columns,
                normalization=norm_mode,
            )
            last_row = mat[-1].tolist() if mat.size else []
            expected_cols = list(ind_cols)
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
                "obs_extras": {
                    "include_clock_features": inc_clk,
                    "include_flow_volume_features": inc_flow,
                },
                "note": (
                    "窗口内标准化（obs_normalization）后的观测矩阵末行，全量见 feature_names 顺序；"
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
            f"决策间隔 {rp['decision_timeframe']}；观测窗口 {rp.get('observation_window', '—')} 根；"
            f"{sel_note}；初始权益 {rp['initial_equity']}；模式 {rp['episode_mode']}{rho_note}。"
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
        if en and decision_due:
            self._maybe_append_finetune_log(
                metadata,
                obs_layer,
                eff_path or str(cfg_default or ""),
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
