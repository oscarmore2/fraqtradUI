"""
RL 控制台与 Freqtrade 策略之间的 IPC（JSON 文件）。

仪表板服务读写 user_data/rl_dashboard/*.json；策略在每根 K 线更新 state。
策略目录需在 Python path 中（Freqtrade 加载策略时通常如此），故可与 RlSarStrategy 同目录引用。
"""

from __future__ import annotations

import json
import logging
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

KNOWN_INDICATOR_IDS: tuple[str, ...] = ("rsi_14", "ema_20", "atr_14", "sar")
MAX_SELECTED_PAIRS = 5

# 控制台候选（与 pair_whitelist 合并去重后供下拉；实际交易仍以白名单为准）
PAIR_CATALOG: tuple[str, ...] = (
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "BNB/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "ADA/USDT:USDT",
    "AVAX/USDT:USDT",
    "LINK/USDT:USDT",
    "DOT/USDT:USDT",
    "MATIC/USDT:USDT",
    "LTC/USDT:USDT",
    "ATOM/USDT:USDT",
    "FIL/USDT:USDT",
    "OP/USDT:USDT",
    "ARB/USDT:USDT",
    "APT/USDT:USDT",
    "SUI/USDT:USDT",
    "TIA/USDT:USDT",
    "WLD/USDT:USDT",
    "INJ/USDT:USDT",
    "RENDER/USDT:USDT",
    "PAXG/USDT:USDT",
    "XAU/USDT:USDT",
)


def merged_pair_catalog(whitelist: list[str]) -> list[str]:
    return sorted(set(whitelist) | set(PAIR_CATALOG))


def is_plausible_freqtrade_pair(p: str) -> bool:
    s = p.strip()
    if not s or len(s) > 80 or len(s) < 4:
        return False
    if "/" not in s or "\n" in s or "\r" in s:
        return False
    return True


def append_pairs_to_config_whitelist(config: dict, new_pairs: list[str]) -> list[str]:
    """将 new_pairs 追加到 user_data/config.json 的 exchange.pair_whitelist（去重）。"""
    path = _user_data_resolved(config) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"未找到配置文件: {path}")
    raw = read_json(path)
    if not raw:
        raise ValueError(f"无法读取配置: {path}")
    ex = raw.setdefault("exchange", {})
    wl = ex.get("pair_whitelist")
    if not isinstance(wl, list):
        wl = []
    wl_out = [str(x) for x in wl]
    seen = set(wl_out)
    for p in new_pairs:
        pk = str(p).strip()
        if not pk:
            continue
        if not is_plausible_freqtrade_pair(pk):
            raise ValueError(f"非法交易对: {pk}")
        if pk not in seen:
            wl_out.append(pk)
            seen.add(pk)
    ex["pair_whitelist"] = wl_out
    write_json_atomic(path, raw)
    return wl_out

DEFAULT_CONTROL: dict[str, Any] = {
    "agent_enabled": False,
    "rl_model_path": "",
    "max_candles_publish": 200,
    "max_log_lines": 300,
    # 决策步长：每隔该周期观察盘面并决定 action（与 Freqtrade 主策略周期应对齐）
    "decision_timeframe": "5m",
    # 兼容旧版控制台字段，与 decision_timeframe 同步
    "step_timeframe": "5m",
    "initial_equity": 10_000.0,
    "episode_mode": "single",
    "reward_decay_rho": 1.0,
    # 最多 5 个；空列表表示未指定（图表默认用当前 K 线所属品种）
    "selected_pairs": [],
    # { "PAIR": { "candle_timeframe": "5m", "indicators": ["rsi_14", ...] } }
    "pair_settings": {},
}


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _user_data_resolved(config: dict) -> Path:
    """与 Freqtrade / 控制台统一为绝对路径，避免相对路径导致读写不同目录。"""
    return Path(config["user_data_dir"]).expanduser().resolve()


def _dashboard_dir(config: dict) -> Path:
    base = _user_data_resolved(config)
    d = base / "rl_dashboard"
    d.mkdir(parents=True, exist_ok=True)
    return d


def control_path(config: dict) -> Path:
    return _dashboard_dir(config) / "control.json"


def state_path(config: dict) -> Path:
    return _dashboard_dir(config) / "state.json"


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("读取 %s 失败: %s", path, e)
        return {}


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, indent=2)
    fd, tmp = tempfile.mkstemp(
        prefix="rl_dash_", suffix=".json", dir=str(path.parent)
    )
    try:
        import os

        with open(fd, "w", encoding="utf-8") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            Path(tmp).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def load_whitelist_pairs(config: dict) -> list[str]:
    """从 user_data/config.json 读取 exchange.pair_whitelist。"""
    p = _user_data_resolved(config) / "config.json"
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        wl = raw.get("exchange", {}).get("pair_whitelist") or []
        return [str(x) for x in wl] if isinstance(wl, list) else []
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("读取白名单失败 %s: %s", p, e)
        return []


def merged_control_disk(config: dict) -> dict[str, Any]:
    c = {**DEFAULT_CONTROL, **read_json(control_path(config))}
    if not str(c.get("decision_timeframe") or "").strip():
        c["decision_timeframe"] = str(c.get("step_timeframe") or "5m").strip() or "5m"
    if not isinstance(c.get("selected_pairs"), list):
        c["selected_pairs"] = []
    c["selected_pairs"] = [str(x) for x in c["selected_pairs"]][:MAX_SELECTED_PAIRS]
    if not isinstance(c.get("pair_settings"), dict):
        c["pair_settings"] = {}
    return c


def ensure_default_control(config: dict) -> None:
    p = control_path(config)
    if p.is_file():
        return
    write_json_atomic(p, dict(DEFAULT_CONTROL))


def merge_control(config: dict, updates: dict[str, Any]) -> dict[str, Any]:
    cur = merged_control_disk(config)
    cur.update({k: v for k, v in updates.items() if v is not None})
    cur["step_timeframe"] = cur.get("decision_timeframe", cur.get("step_timeframe", "5m"))
    cur["selected_pairs"] = [str(x) for x in cur.get("selected_pairs", [])][
        :MAX_SELECTED_PAIRS
    ]
    write_json_atomic(control_path(config), cur)
    return merged_control_disk(config)


def validate_pair_settings(
    selected_pairs: list[str],
    pair_settings: dict[str, Any],
    whitelist: list[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    sel_set = set(selected_pairs)
    wl_set = set(whitelist)
    for k, v in pair_settings.items():
        pk = str(k)
        if pk not in sel_set or pk not in wl_set:
            continue
        if not isinstance(v, dict):
            continue
        tf = str(v.get("candle_timeframe") or "").strip() or "5m"
        inds = v.get("indicators") or []
        if not isinstance(inds, list):
            inds = []
        inds = [str(x) for x in inds if str(x) in KNOWN_INDICATOR_IDS]
        out[pk] = {"candle_timeframe": tf, "indicators": inds}
    return out


def primary_chart_pair(control: dict[str, Any], current_pair: str, whitelist: list[str]) -> str:
    sel = control.get("selected_pairs") or []
    if isinstance(sel, list) and len(sel) > 0:
        return str(sel[0])
    if current_pair in whitelist:
        return current_pair
    return str(whitelist[0]) if whitelist else current_pair


def chart_frame_n(raw: object) -> int:
    """K 线推送条数：控制台原始值夹到 [20, 500]。"""
    try:
        v = int(raw)
    except (TypeError, ValueError):
        v = 200
    return max(20, min(v, 500))


def timeframe_to_seconds(tf_raw: object, default_seconds: int = 300) -> int:
    """将 1m/5m/1h/1d 解析为秒；非法值回退 default_seconds。"""
    s = str(tf_raw or "").strip().lower()
    if len(s) < 2:
        return int(default_seconds)
    unit = s[-1]
    try:
        n = int(s[:-1])
    except ValueError:
        return int(default_seconds)
    if n <= 0:
        return int(default_seconds)
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if unit not in mult:
        return int(default_seconds)
    return n * mult[unit]


def slice_chart_tail(dataframe: Any, max_candles_raw: object) -> Any:
    """
    取「当前时刻」之前至多 n 根 K 线（n=min(请求条数, dataframe 行数)），
    与指标、观测使用同一滑动窗口；每根新 K 闭合后整窗重算。
    """
    if dataframe is None:
        return None
    m = len(dataframe)
    if m == 0:
        return None
    n_req = chart_frame_n(max_candles_raw)
    n_take = min(n_req, m)
    return dataframe.tail(n_take)


def candles_list_from_tail(tail_df: Any) -> list[dict[str, Any]]:
    """将 tail DataFrame 转为控制台 OHLCV 列表（与指标时间对齐）。"""
    out: list[dict[str, Any]] = []
    if tail_df is None or len(tail_df) == 0:
        return out
    for _, row in tail_df.iterrows():
        ts = row["date"]
        t_unix = int(ts.timestamp()) if hasattr(ts, "timestamp") else 0
        out.append(
            {
                "time": t_unix,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )
    return out


def indicator_overlays_from_tail(tail_df: Any) -> dict[str, list[dict[str, Any]]]:
    """与 candles_list_from_tail 同一 tail 上的指标序列（每步随观测刷新）。"""
    import pandas as pd

    if tail_df is None or len(tail_df) == 0:
        return {}
    mapping = (
        ("rl__sar", "sar"),
        ("rl__ema_20", "ema_20"),
        ("rl__rsi_14", "rsi_14"),
        ("rl__atr_14", "atr_14"),
    )
    out: dict[str, list[dict[str, Any]]] = {}
    for col, key in mapping:
        if col not in tail_df.columns:
            continue
        pts: list[dict[str, Any]] = []
        for _, row in tail_df.iterrows():
            v = row[col]
            if pd.isna(v):
                continue
            ts = row["date"]
            t_unix = int(ts.timestamp()) if hasattr(ts, "timestamp") else 0
            pts.append({"time": t_unix, "value": float(v)})
        if pts:
            out[key] = pts
    return out


def _pair_to_ft_stem(pair: str) -> str:
    return str(pair).strip().replace("/", "_").replace(":", "_")


def _find_local_candle_file(config: dict, pair: str, timeframe: str) -> Path | None:
    """在 user_data/data 下查找对应 pair/timeframe 的 feather（优先 futures）。"""
    base = _user_data_resolved(config) / "data"
    if not base.is_dir():
        return None
    stem = _pair_to_ft_stem(pair)
    tf = str(timeframe or "").strip() or "5m"
    patterns = (
        f"{stem}-{tf}-futures.feather",
        f"{stem}-{tf}-spot.feather",
        f"{stem}-{tf}.feather",
    )
    candidates: list[Path] = []
    for pat in patterns:
        candidates.extend(base.rglob(pat))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def hydrate_state_from_local_history(config: dict, control: dict[str, Any]) -> bool:
    """
    立即用本地历史数据补图（用于“点启动后马上显示”）。
    数据源：user_data/data/**/<PAIR>-<TF>-*.feather
    """
    import pandas as pd

    from rl_indicators import apply_indicators

    if not bool(control.get("agent_enabled")):
        return False
    selected = [str(x) for x in (control.get("selected_pairs") or []) if str(x).strip()]
    if not selected:
        return False

    pset = control.get("pair_settings") or {}
    if not isinstance(pset, dict):
        pset = {}
    n_req = chart_frame_n(control.get("max_candles_publish"))

    state = read_json(state_path(config))
    candles_by_pair: dict[str, Any] = {}
    overlays_by_pair: dict[str, Any] = {}
    win_by_pair: dict[str, Any] = {}

    for pair in selected:
        row = pset.get(pair) if isinstance(pset.get(pair), dict) else {}
        tf = str(row.get("candle_timeframe") or control.get("decision_timeframe") or "5m")
        inds = [x for x in (row.get("indicators") or []) if str(x) in KNOWN_INDICATOR_IDS]
        feather = _find_local_candle_file(config, pair, tf)
        if feather is None:
            continue
        try:
            df = pd.read_feather(feather)
        except Exception:
            continue
        need_cols = {"date", "open", "high", "low", "close", "volume"}
        if not need_cols.issubset(set(df.columns)):
            continue
        try:
            df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
        except Exception:
            continue
        df = df.dropna(subset=["date"]).sort_values("date")
        if len(df) == 0:
            continue
        df_i = apply_indicators(df.copy(), inds)
        tail = slice_chart_tail(df_i, n_req)
        if tail is None or len(tail) == 0:
            continue
        cndl = candles_list_from_tail(tail)
        if not cndl:
            continue
        candles_by_pair[pair] = cndl
        overlays_by_pair[pair] = indicator_overlays_from_tail(tail)
        win_by_pair[pair] = {
            "requested_n": n_req,
            "actual_n": len(cndl),
            "source": "local_feather",
        }

    if not candles_by_pair:
        return False

    chart_pair = selected[0] if selected[0] in candles_by_pair else next(iter(candles_by_pair))
    state["updated_at"] = _utc_now_iso()
    state["chart_pair"] = chart_pair
    state["agent_enabled_requested"] = True
    state["agent_enabled"] = True
    state["candles_by_pair"] = candles_by_pair
    state["indicator_overlays_by_pair"] = overlays_by_pair
    state["chart_window_by_pair"] = win_by_pair
    state["candles"] = candles_by_pair.get(chart_pair, [])
    state["indicator_overlays"] = overlays_by_pair.get(chart_pair, {})
    write_json_atomic(state_path(config), state)
    return True


def rl_params_from_control(c: dict[str, Any]) -> dict[str, Any]:
    """从 control 解析与 EnvConfig / 观测层相关的参数，写入 state。"""
    decision_tf = str(c.get("decision_timeframe") or c.get("step_timeframe") or "").strip()
    if not decision_tf:
        decision_tf = "5m"
    legacy_tf = str(c.get("step_timeframe") or decision_tf).strip()
    try:
        eq = float(c.get("initial_equity"))
    except (TypeError, ValueError):
        eq = float(DEFAULT_CONTROL["initial_equity"])
    mode = str(c.get("episode_mode") or "single").strip().lower()
    if mode not in ("single", "loop"):
        mode = "single"
    try:
        rho = float(c.get("reward_decay_rho"))
    except (TypeError, ValueError):
        rho = float(DEFAULT_CONTROL["reward_decay_rho"])
    sel = c.get("selected_pairs") or []
    if not isinstance(sel, list):
        sel = []
    ps = c.get("pair_settings") or {}
    if not isinstance(ps, dict):
        ps = {}
    return {
        "decision_timeframe": decision_tf,
        "step_timeframe": legacy_tf,
        "initial_equity": eq,
        "episode_mode": mode,
        "reward_decay_rho": rho,
        "reward_decay_active": mode == "loop",
        "selected_pairs": [str(x) for x in sel][:MAX_SELECTED_PAIRS],
        "pair_settings": ps,
    }


class RlDashboardConnector:
    """在策略中实例化：读取控制台指令、发布状态。"""

    def __init__(self, config: dict) -> None:
        self._config = config
        self._path_cfg = {"user_data_dir": _user_data_resolved(config)}
        ensure_default_control(self._path_cfg)
        self._last_model_path: str | None = None
        self._buffer_logs: list[dict[str, str]] = []

    def read_control(self) -> dict[str, Any]:
        return merged_control_disk(self._path_cfg)

    def whitelist_pairs(self) -> list[str]:
        return load_whitelist_pairs(self._path_cfg)

    def agent_enabled(self) -> bool:
        return bool(self.read_control().get("agent_enabled"))

    def effective_model_path(self, strategy_default: str) -> str:
        c = self.read_control()
        p = (c.get("rl_model_path") or "").strip()
        if p:
            return p
        return (strategy_default or "").strip()

    def rl_params(self) -> dict[str, Any]:
        return rl_params_from_control(self.read_control())

    def log(self, message: str) -> None:
        entry = {"ts": _utc_now_iso(), "msg": message}
        self._buffer_logs.append(entry)
        max_lines = int(self.read_control().get("max_log_lines") or 300)
        if len(self._buffer_logs) > max_lines:
            self._buffer_logs = self._buffer_logs[-max_lines:]

    def publish(
        self,
        *,
        strategy: Any,
        dataframe: Any,
        metadata: dict,
        last_action: dict[str, Any],
        model_loaded: bool,
        model_path: str,
        indicator_overlays: dict[str, list[dict[str, Any]]] | None = None,
        observation_layer: dict[str, Any] | None = None,
    ) -> None:
        _ = indicator_overlays  # 与 dataframe 同源；绘图数据在下方由 tail 统一计算
        pair = metadata.get("pair", "")
        c = self.read_control()
        whitelist = load_whitelist_pairs(self._path_cfg)
        primary = primary_chart_pair(c, pair, whitelist)
        max_candles_raw = c.get("max_candles_publish")

        prev_state = read_json(state_path(self._path_cfg))

        sel = [
            str(x)
            for x in (c.get("selected_pairs") or [])
            if str(x).strip()
        ][:MAX_SELECTED_PAIRS]
        agent_on = bool(c.get("agent_enabled"))

        obs_layer = observation_layer if observation_layer is not None else {}
        obs_skipped = bool(obs_layer.get("skipped"))

        candles_by_pair: dict[str, list] = dict(
            prev_state.get("candles_by_pair") or {}
        )
        indicator_overlays_by_pair: dict[str, Any] = dict(
            prev_state.get("indicator_overlays_by_pair") or {}
        )
        chart_window_by_pair: dict[str, Any] = dict(
            prev_state.get("chart_window_by_pair") or {}
        )

        if not agent_on:
            candles: list = []
            ind_over: dict[str, Any] = {}
            chart_pair = ""
            # 暂停时仅清空当前展示，不清空各标的缓存；
            # 这样重新启动可立刻显示历史窗口（无需等待下一根K刷新）
            candles_by_pair = dict(prev_state.get("candles_by_pair") or {})
            indicator_overlays_by_pair = dict(
                prev_state.get("indicator_overlays_by_pair") or {}
            )
            chart_window_by_pair = dict(prev_state.get("chart_window_by_pair") or {})
        else:
            update_slot = (not obs_skipped) and (
                (bool(sel) and pair in sel) or (not sel and pair == primary)
            )
            if update_slot and dataframe is not None and len(dataframe) > 0:
                tw = slice_chart_tail(dataframe, max_candles_raw)
                n_req = chart_frame_n(max_candles_raw)
                if tw is not None:
                    new_candles = candles_list_from_tail(tw)
                    candles_by_pair[pair] = new_candles
                    indicator_overlays_by_pair[pair] = indicator_overlays_from_tail(tw)
                    chart_window_by_pair[pair] = {
                        "requested_n": n_req,
                        "actual_n": len(new_candles),
                    }

            main_chart = sel[0] if sel else primary
            chart_pair = main_chart
            candles = candles_by_pair.get(main_chart, [])
            ind_over = indicator_overlays_by_pair.get(main_chart, {})

        wallet_block: dict[str, Any] = {}
        positions: list[dict[str, Any]] = []
        open_stake_total = 0.0
        stake_currency = self._config.get("stake_currency", "USDT")

        w = getattr(strategy, "wallets", None)
        if w is not None:
            try:
                wallet_block = {
                    "stake_currency": stake_currency,
                    "total": float(w.get_total(stake_currency)),
                    "free": float(w.get_free(stake_currency)),
                    "used": float(w.get_used(stake_currency)),
                }
            except Exception as e:
                logger.debug("wallet 读取跳过: %s", e)

        try:
            from freqtrade.persistence import Trade

            for t in Trade.get_open_trades():
                is_short = getattr(t, "is_short", False)
                positions.append(
                    {
                        "pair": t.pair,
                        "side": "空" if is_short else "多",
                        "stake": float(t.stake_amount),
                        "open_rate": float(t.open_rate),
                        "leverage": float(getattr(t, "leverage", 1) or 1),
                    }
                )
                open_stake_total += float(t.stake_amount)
        except Exception as e:
            logger.debug("持仓列表读取跳过: %s", e)

        cfg_snap = {
            "dry_run": bool(self._config.get("dry_run", True)),
            "dry_run_wallet": self._config.get("dry_run_wallet"),
            "stake_amount": self._config.get("stake_amount"),
            "timeframe": self._config.get("timeframe"),
            "strategy": self._config.get("strategy"),
        }

        max_log_lines = int(c.get("max_log_lines") or 300)
        prev_logs = prev_state.get("logs") or []
        if not isinstance(prev_logs, list):
            prev_logs = []
        combined = prev_logs + self._buffer_logs
        logs = combined[-max_log_lines:]
        self._buffer_logs.clear()

        state: dict[str, Any] = {
            "updated_at": _utc_now_iso(),
            "pair": pair,
            "chart_pair": chart_pair,
            "agent_enabled_requested": bool(c.get("agent_enabled")),
            "agent_enabled": bool(c.get("agent_enabled")),
            "last_action": last_action,
            "model_loaded": model_loaded,
            "model_path": model_path,
            "candles": candles,
            "indicator_overlays": ind_over,
            "candles_by_pair": candles_by_pair,
            "indicator_overlays_by_pair": indicator_overlays_by_pair,
            "chart_window_by_pair": chart_window_by_pair,
            "observation_layer": obs_layer,
            "logs": logs,
            "wallet": wallet_block,
            "positions": positions,
            "open_stake_total": open_stake_total,
            "config_snapshot": cfg_snap,
            "rl_params": rl_params_from_control(c),
            "pair_whitelist": whitelist,
        }
        try:
            write_json_atomic(state_path(self._path_cfg), state)
        except OSError as e:
            logger.warning("写入 state.json 失败: %s", e)
