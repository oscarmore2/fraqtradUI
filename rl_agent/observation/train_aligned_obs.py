"""
与 ``FuturesPortfolioEnv._observation`` 对齐的观测构造（单品种 Freqtrade DataFrame）。

多品种组合训练时，观测依赖宽表内所有品种同一窗口；本模块仅支持 ``len(train_pairs)==1``，
且 ``trade_pair`` 须与该训练品种一致。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rl_agent.config import EnvConfig, continuous_bracket_flat_dim
from rl_agent.data.paths import pair_to_filename
from rl_agent.indicators.catalog import FEATURE_COLUMN_SUFFIXES


def env_feature_columns_ordered(cfg: EnvConfig, pair_keys: list[str]) -> list[str]:
    """与 ``FuturesPortfolioEnv`` 中 ``_feat_cols`` 拼接顺序一致（不含 clock）。"""
    prefixes = [pair_to_filename(p) for p in pair_keys]
    cols: list[str] = []
    for fk in cfg.features:
        for prefix in prefixes:
            cols.append(f"{prefix}__{fk}")
    if cfg.include_indicators:
        for prefix in prefixes:
            for sfx in FEATURE_COLUMN_SUFFIXES:
                cols.append(f"{prefix}__{sfx}")
        if cfg.mtf_timeframes and cfg.data_datadir and cfg.data_exchange:
            for prefix in prefixes:
                for tf in cfg.mtf_timeframes:
                    tag = str(tf).strip().replace("/", "_")
                    for sfx in ("rsi_14", "logret_1"):
                        cols.append(f"{prefix}__mtf_{tag}_{sfx}")
    if cfg.include_flow_volume_features:
        for prefix in prefixes:
            for sfx in ("buy_vol", "sell_vol"):
                cols.append(f"{prefix}__{sfx}")
    return cols


def env_col_to_strategy_column(env_col: str, pair: str) -> str:
    """宽表列名 ``{pair_fn}__suffix`` → RlSarStrategy 单品种 df 列名。"""
    prefix = pair_to_filename(pair)
    head = f"{prefix}__"
    if not env_col.startswith(head):
        raise ValueError(f"列 {env_col!r} 与交易对 {pair!r} 前缀不匹配")
    rest = env_col[len(head) :]
    if rest in ("open", "high", "low", "close", "volume"):
        return rest
    return f"rl__{rest}"


def mtf_suffix_columns(timeframes: tuple[str, ...]) -> list[str]:
    """与 env / 策略一致的 MTF 列后缀列表（``rl__`` 前缀列名）。"""
    out: list[str] = []
    for tf in timeframes:
        tag = str(tf).strip().replace("/", "_")
        out.append(f"rl__mtf_{tag}_rsi_14")
        out.append(f"rl__mtf_{tag}_logret_1")
    return out


def _account_dim(n_pairs: int) -> int:
    return max(n_pairs, 1) * 2 + 2


def build_account_tail_vector(
    *,
    n_pairs: int,
    pair_index: int,
    side: float,
    margin_ratio: float,
    equity: float,
    initial_equity: float,
    refill_count: int = 0,
) -> np.ndarray:
    """与 ``FuturesPortfolioEnv._observation`` 尾部账户块一致。"""
    n = max(n_pairs, 1)
    acc: list[float] = []
    for i in range(n):
        if i == pair_index:
            acc.extend([float(side), float(np.clip(margin_ratio, -5.0, 5.0))])
        else:
            acc.extend([0.0, 0.0])
    acc.append(float(np.log(equity / float(initial_equity) + 1e-8)))
    acc.append(float(refill_count / 100.0))
    return np.asarray(acc, dtype=np.float32)


def freqtrade_open_trade_side_notional(
    open_trades: list[Any],
    pair: str,
    mark_price: float,
    equity: float,
) -> tuple[float, float]:
    """
    返回 (side, margin_ratio) 与 Gym 一致：side=±1，
    margin_ratio = |名义| / (equity+eps)（与 ``FuturesPortfolioEnv._observation`` 一致）。
    """
    eq = float(equity) + 1e-8
    for t in open_trades:
        if getattr(t, "pair", None) != pair or not getattr(t, "is_open", True):
            continue
        is_short = bool(getattr(t, "is_short", False))
        side = -1.0 if is_short else 1.0
        amt = float(getattr(t, "amount", 0.0) or 0.0)
        notional = abs(amt) * float(mark_price)
        mratio = float(np.clip(notional / eq, -5.0, 5.0))
        return side, mratio
    return 0.0, 0.0


def build_train_aligned_obs_vector(
    dataframe: pd.DataFrame,
    cfg: EnvConfig,
    *,
    train_pairs: list[str],
    trade_pair: str,
    window: int,
    equity: float,
    initial_equity: float,
    open_trades: list[Any],
    refill_count: int = 0,
) -> np.ndarray | None:
    """
    构造一行 float32 观测，形状 ``(window * n_feat_per_bar + account_dim,)``。
    失败时返回 None（由调用方记录日志）。
    """
    if len(train_pairs) != 1:
        return None
    if train_pairs[0] != trade_pair:
        return None
    pair_keys = list(train_pairs)
    feat_env = env_feature_columns_ordered(cfg, pair_keys)
    if not feat_env:
        return None
    n_pairs = len(pair_keys)
    clock_n = 6 if cfg.include_clock_features else 0
    n_feat_plain = len(feat_env)
    n_feat_per_bar = n_feat_plain + clock_n
    need_rows = max(1, int(window))
    if len(dataframe) < need_rows:
        return None
    tail = dataframe.iloc[-need_rows:].copy()
    mat = np.zeros((need_rows, n_feat_plain), dtype=np.float64)
    for j, ec in enumerate(feat_env):
        sc = env_col_to_strategy_column(ec, trade_pair)
        if sc not in tail.columns:
            mat[:, j] = 0.0
        else:
            # 与 Gym 一致：保留 NaN，由窗口 zscore 传播（与宽表 ``astype(np.float64)`` 行为对齐）
            mat[:, j] = pd.to_numeric(tail[sc], errors="coerce").values
    norm_mode = str(cfg.obs_normalization or "zscore").lower()
    normed = np.zeros_like(mat, dtype=np.float32)
    for j in range(mat.shape[1]):
        col = mat[:, j]
        if norm_mode == "minmax":
            lo = float(np.nanmin(col))
            hi = float(np.nanmax(col))
            span = hi - lo + 1e-8
            normed[:, j] = ((col - lo) / span * 2.0 - 1.0).astype(np.float32)
        else:
            m = float(np.nanmean(col))
            s = float(np.nanstd(col) + 1e-8)
            normed[:, j] = ((col - m) / s).astype(np.float32)
    if clock_n and "date" in tail.columns:
        from rl_agent.observation.clock_flow import stack_clock_features_for_dates

        clk = stack_clock_features_for_dates(tail["date"])
        per_bar = np.hstack([normed, clk]).astype(np.float32)
    else:
        per_bar = normed.astype(np.float32)
    flat = per_bar.ravel()
    mark = float(tail.iloc[-1].get("close", 0.0) or 0.0)
    side, mr = freqtrade_open_trade_side_notional(
        open_trades, trade_pair, mark, float(equity)
    )
    acc = build_account_tail_vector(
        n_pairs=n_pairs,
        pair_index=0,
        side=side,
        margin_ratio=mr,
        equity=float(equity),
        initial_equity=float(initial_equity),
        refill_count=int(refill_count),
    )
    return np.concatenate([flat, acc]).astype(np.float32)


def map_discrete_action_to_signals(
    action: np.ndarray,
    *,
    cfg: EnvConfig,
    train_pairs: list[str],
    trade_pair: str,
    has_open_long: bool,
    has_open_short: bool,
) -> tuple[bool, bool, bool, bool]:
    """
    返回 (enter_long, enter_short, exit_long, exit_short) 是否在本根置位。
    与 Gym 语义对齐：开仓仅当该品种无持仓；noop 无操作。
    """
    el = es = xl = xs = False
    if len(train_pairs) != 1 or train_pairs[0] != trade_pair:
        return el, es, xl, xs
    intent = int(action.flat[0])
    pair_id = int(action.flat[1]) % max(len(train_pairs), 1)
    if pair_id != 0:
        return el, es, xl, xs
    in_pos = has_open_long or has_open_short
    if intent == 3:
        if has_open_long:
            xl = True
        if has_open_short:
            xs = True
        return el, es, xl, xs
    if intent == 1:
        if not in_pos:
            el = True
        return el, es, xl, xs
    if intent == 2:
        if not in_pos:
            es = True
        return el, es, xl, xs
    return el, es, xl, xs


def map_continuous_bracket_to_signals(
    action: np.ndarray,
    *,
    cfg: EnvConfig,
    train_pairs: list[str],
    trade_pair: str,
    has_open_long: bool,
    has_open_short: bool,
) -> tuple[bool, bool, bool, bool]:
    """仅映射仓位头：|p|<deadzone → 平仓；否则开多/开空（无仓时）。"""
    el = es = xl = xs = False
    if len(train_pairs) != 1 or train_pairs[0] != trade_pair:
        return el, es, xl, xs
    need = continuous_bracket_flat_dim(len(train_pairs))
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    if a.size < need:
        return el, es, xl, xs
    p = float(a[0])
    dz = float(cfg.continuous_position_deadzone)
    in_pos = has_open_long or has_open_short
    if abs(p) < dz:
        if has_open_long:
            xl = True
        if has_open_short:
            xs = True
        return el, es, xl, xs
    if in_pos:
        return el, es, xl, xs
    if p > 0.0:
        el = True
    else:
        es = True
    return el, es, xl, xs


def expected_obs_length(cfg: EnvConfig, n_pairs: int) -> int:
    n = max(int(n_pairs), 1)
    dummy = [f"__dummy_pair_{i}" for i in range(n)]
    feat_n = len(env_feature_columns_ordered(cfg, dummy))
    clock = 6 if cfg.include_clock_features else 0
    n_feat_per_bar = feat_n + clock
    return int(cfg.window) * n_feat_per_bar + _account_dim(n)
