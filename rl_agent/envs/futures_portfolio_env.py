"""
多品种 USDT-M 期货组合模拟。

- **Level A**：下一根 K 的 ``open`` 成交（taker）。
- **Level B**：限价挂单；参考上一根 K 的 close ± 档位×ATR；后续 K 线若 ``low <= P <= high`` 则按 **maker** 成交，否则 TTL 过期退还保证金。平仓仍为下一根 **open** 的 taker（市价近似）。

**Reward（EnvConfig）**：支持 ``standard``、``pnl_minus_drawdown``（Δ权益 − λ×峰值回撤美元）、
``sortino_step`` / ``diff_sharpe_step``（逐步风险调整近似）、``reward_basis=trade_close_realized``（主奖励
仅在本步已平仓时按「已实现净盈亏」计，含开平手续费）、牛熊不对称项、平仓止盈/止损奖惩、
``slippage_bps`` 滑点；手续费仍按 maker/taker bps。详见 ``rl_agent/config.py``。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from rl_agent.config import EnvConfig, continuous_bracket_flat_dim


def _leverage_from_bin(cfg: EnvConfig, bin_index: int) -> float:
    if cfg.leverage_bins <= 1:
        return float(cfg.leverage_min)
    t = bin_index / (cfg.leverage_bins - 1)
    return float(cfg.leverage_min + t * (cfg.leverage_max - cfg.leverage_min))


def _slippage_factor(bps: float) -> float:
    return max(float(bps), 0.0) / 10_000.0


def _limit_atr_multipliers(n_bins: int) -> np.ndarray:
    """线性映射档位到 [-2, 2] 的 ATR 倍数（n_bins>=2）。"""
    if n_bins <= 1:
        return np.array([0.0], dtype=np.float64)
    return np.linspace(-2.0, 2.0, n_bins, dtype=np.float64)


@dataclass
class PendingLimit:
    pair_id: int
    side: int
    limit_price: float
    qty: float
    margin: float
    leverage: float
    ttl_remaining: int
    eligible_from_cursor: int


class FuturesPortfolioEnv(gym.Env):
    """
    动作（``EnvConfig.action_kind``）：

    - **discrete**：``MultiDiscrete([4, n_pairs, leverage_bins, limit_bins])``；
      intent: 0=noop, 1=open_long, 2=open_short, 3=close；Level A 忽略最后一维；
      Level B 最后一维为限价位相对 ATR 的档位。
    - **continuous_bracket**：``Box(-1, 1, shape=(3 * n_pairs,))``，按品种展平
      ``[position, tp_head, sl_head]``（单品种时 ``shape=(3,)``，与多品种同一套解析逻辑）。
      仅支持 ``execution_model=level_a``；每步先用本根 H/L 检查已有 bracket，再在 open 调仓，
      最后对新持仓再跑一遍 H/L（同一根内可成交）。
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        pair_keys: list[str],
        cfg: EnvConfig,
    ):
        super().__init__()
        self.cfg = cfg
        self._pair_keys = list(pair_keys)
        self._n_pairs = len(pair_keys)
        from rl_agent.data.paths import pair_to_filename

        self._col_prefix = [pair_to_filename(p) for p in pair_keys]

        self._df = df.reset_index(drop=True)
        self._n = len(self._df)
        if self._n < cfg.window + 2:
            raise ValueError(
                f"数据过短: len={self._n}，需要至少 window+2={cfg.window + 2} 根"
            )

        self._feat_cols: list[str] = []
        for fk in cfg.features:
            for prefix in self._col_prefix:
                c = f"{prefix}__{fk}"
                if c not in self._df.columns:
                    raise ValueError(f"缺少列 {c}")
                self._feat_cols.append(c)

        if cfg.include_indicators:
            self._build_indicators()
        elif cfg.execution_model == "level_b":
            self._build_atr_only_for_level_b()

        if cfg.include_flow_volume_features:
            from rl_agent.observation.clock_flow import add_flow_volume_proxy_wide_df

            add_flow_volume_proxy_wide_df(self._df, self._col_prefix)
            for prefix in self._col_prefix:
                for sfx in ("buy_vol", "sell_vol"):
                    c = f"{prefix}__{sfx}"
                    if c in self._df.columns and c not in self._feat_cols:
                        self._feat_cols.append(c)

        n_feat_plain = len(self._feat_cols)
        self._clock_feat = 6 if cfg.include_clock_features else 0
        self._n_feat_per_bar = n_feat_plain + self._clock_feat
        obs_dim = cfg.window * self._n_feat_per_bar + self._account_dim()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._limit_bins = (
            max(int(cfg.limit_offset_bins), 1)
            if cfg.execution_model == "level_b"
            else 1
        )
        ak = str(cfg.action_kind or "discrete").strip().lower()
        if ak == "continuous_bracket":
            if cfg.execution_model != "level_a":
                raise ValueError(
                    "action_kind=continuous_bracket 当前仅支持 execution_model=level_a"
                )
            flat_d = continuous_bracket_flat_dim(self._n_pairs)
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(flat_d,), dtype=np.float32
            )
        elif ak == "discrete":
            self.action_space = spaces.MultiDiscrete(
                [
                    4,
                    max(self._n_pairs, 1),
                    max(cfg.leverage_bins, 1),
                    self._limit_bins,
                ]
            )
        else:
            raise ValueError(f"未知 action_kind: {cfg.action_kind!r}")

        self._rng = np.random.default_rng(cfg.seed)
        self._cursor: int = 0
        self._start_cursor: int = 0
        self._episode_step_count = 0
        self._refill_count = 0
        self._initial_equity = float(cfg.initial_equity)
        self._free_collateral = self._initial_equity
        self._positions: dict[int, dict[str, Any]] = {}
        self._pending_limits: dict[int, PendingLimit] = {}
        self._prev_equity = self._initial_equity
        self._last_fee_paid = 0.0
        self._peak_equity = float(self._initial_equity)
        self._close_shaping_bonus = 0.0
        self._ret_sortino: deque[float] = deque(
            maxlen=max(int(cfg.sortino_window), 2)
        )
        self._ret_ema = 0.0
        self._ret2_ema = 1e-8
        self._rew_norm_mean = 0.0
        self._rew_norm_msq = 0.0
        self._had_position_close = False
        self._closed_long_this_step = False
        self._step_trade_pnl_net = 0.0
        _rm = str(cfg.reward_risk_mode)
        if _rm not in (
            "standard",
            "pnl_minus_drawdown",
            "sortino_step",
            "diff_sharpe_step",
        ):
            raise ValueError(f"未知 reward_risk_mode: {_rm}")
        _rb = str(getattr(cfg, "reward_basis", "equity_step") or "equity_step")
        if _rb not in ("equity_step", "trade_close_realized"):
            raise ValueError(f"未知 reward_basis: {_rb}")
        if _rb == "trade_close_realized" and cfg.reward_type != "equity_delta":
            raise ValueError(
                "reward_basis=trade_close_realized 仅支持 reward_type=equity_delta"
            )

    def _slip_price(self, price: float, *, buying: bool) -> float:
        s = _slippage_factor(self.cfg.slippage_bps)
        if s <= 0.0:
            return float(price)
        p = float(price)
        if buying:
            return p * (1.0 + s)
        return p * (1.0 - s)

    def _use_exec_ohlc(self) -> bool:
        return bool(
            self._col_prefix
            and f"{self._col_prefix[0]}__open_exec" in self._df.columns
        )

    def _cx(self, prefix: str, field: str) -> str:
        """成交价 / 细周期 high-low 等。"""
        if self._use_exec_ohlc():
            return f"{prefix}__{field}_exec"
        return f"{prefix}__{field}"

    def _is_bear_regime(self) -> bool:
        cfg = self.cfg
        i = int(self._cursor)
        lb = max(int(cfg.bear_regime_lookback), 1)
        if i < lb:
            return False
        pidx = int(cfg.regime_reference_pair_index) % max(self._n_pairs, 1)
        prefix = self._col_prefix[pidx]
        c0 = float(self._df.iloc[i - lb][f"{prefix}__close"])
        c1 = float(self._df.iloc[i][f"{prefix}__close"])
        logret = float(np.log((c1 + 1e-12) / (c0 + 1e-12)))
        return logret < float(cfg.bear_regime_log_return_threshold)

    def _any_long_position(self) -> bool:
        for p in self._positions.values():
            if float(p["qty"]) > 0.0:
                return True
        return False

    def _risk_lambda_effective(self) -> float:
        lam = float(self.cfg.risk_lambda_dd)
        if self._is_bear_regime():
            lam *= float(self.cfg.risk_lambda_bear_multiplier)
        return lam

    def _raw_reward_risk_adjusted(
        self,
        pnl_base: float,
        equity_before: float,
        equity_after_mtm: float,
        peak: float,
        mode: str,
    ) -> float:
        """在 ``reward_type=equity_delta`` 下，按 ``reward_risk_mode`` 对 ``pnl_base`` 做风险调整。"""
        if mode == "standard":
            return float(pnl_base)
        if mode == "pnl_minus_drawdown":
            lam = self._risk_lambda_effective()
            return float(
                pnl_base - lam * max(0.0, peak - float(equity_after_mtm))
            )
        if mode == "sortino_step":
            den = float(equity_before) + 1e-8
            r_step = float(pnl_base) / den
            self._ret_sortino.append(r_step)
            neg = [min(0.0, float(x)) for x in self._ret_sortino]
            ddev = float(np.sqrt(np.mean(np.square(neg)) + 1e-12))
            return float(r_step / ddev)
        if mode == "diff_sharpe_step":
            den = float(equity_before) + 1e-8
            r_step = float(pnl_base) / den
            var = max(self._ret2_ema - self._ret_ema**2, 1e-12)
            sigma = float(np.sqrt(var))
            out = float((r_step - self._ret_ema) / (sigma + 1e-8))
            alpha = float(self.cfg.diff_sharpe_ema_alpha)
            self._ret_ema = (1.0 - alpha) * self._ret_ema + alpha * r_step
            self._ret2_ema = (1.0 - alpha) * self._ret2_ema + alpha * r_step**2
            return out
        return float(pnl_base)

    def _reset_risk_state(self) -> None:
        self._ret_sortino.clear()
        self._ret_ema = 0.0
        self._ret2_ema = 1e-8
        if self.cfg.reward_running_norm and self.cfg.reward_norm_reset_each_episode:
            self._rew_norm_mean = 0.0
            self._rew_norm_msq = 0.0
        self._had_position_close = False
        self._closed_long_this_step = False

    def _account_dim(self) -> int:
        return self._n_pairs * 2 + 2

    def _build_indicators(self) -> None:
        cfg = self.cfg
        if not cfg.include_indicators:
            return
        from rl_agent.data.mtf_wide import add_mtf_features_to_wide
        from rl_agent.indicators.catalog import (
            FEATURE_COLUMN_SUFFIXES,
            add_pair_prefixed_features,
        )

        for prefix in self._col_prefix:
            add_pair_prefixed_features(self._df, prefix)
        for prefix in self._col_prefix:
            for sfx in FEATURE_COLUMN_SUFFIXES:
                c = f"{prefix}__{sfx}"
                if c in self._df.columns and c not in self._feat_cols:
                    self._feat_cols.append(c)
        if cfg.mtf_timeframes and cfg.data_datadir and cfg.data_exchange:
            add_mtf_features_to_wide(
                self._df,
                datadir=Path(cfg.data_datadir),
                exchange=str(cfg.data_exchange),
                pair_keys=self._pair_keys,
                col_prefixes=self._col_prefix,
                base_timeframe=cfg.timeframe,
                mtf_timeframes=tuple(cfg.mtf_timeframes),
            )
            for prefix in self._col_prefix:
                for tf in cfg.mtf_timeframes:
                    tag = str(tf).strip().replace("/", "_")
                    for sfx in ("rsi_14", "logret_1"):
                        c = f"{prefix}__mtf_{tag}_{sfx}"
                        if c in self._df.columns and c not in self._feat_cols:
                            self._feat_cols.append(c)

    def _build_atr_only_for_level_b(self) -> None:
        from rl_agent.data.indicators import atr

        for prefix in self._col_prefix:
            if f"{prefix}__atr_14" in self._df.columns:
                continue
            sub = pd.DataFrame(
                {
                    "high": self._df[f"{prefix}__high"],
                    "low": self._df[f"{prefix}__low"],
                    "close": self._df[f"{prefix}__close"],
                }
            )
            self._df[f"{prefix}__atr_14"] = atr(sub, 14)

    def _atr_value(self, row: pd.Series, prefix: str) -> float:
        col = f"{prefix}__atr_14"
        if col in row.index and pd.notna(row[col]):
            v = float(row[col])
            if v > 0:
                return v
        c = float(row[f"{prefix}__close"])
        return max(0.001 * abs(c), 1e-8)

    def _equity(self, mark_row: pd.Series) -> float:
        u = self._unrealized_total(mark_row)
        locked = sum(p["margin"] for p in self._positions.values())
        pend_m = sum(p.margin for p in self._pending_limits.values())
        return float(self._free_collateral + locked + pend_m + u)

    def get_account_snapshot(self) -> dict[str, Any]:
        """
        供训练回调读取：当前模拟账户权益、持仓明细与相对初始权益的盈亏。
        使用当前 ``_cursor`` 行做标记价（与 step 内一致）。
        """
        if self._n <= 0:
            return {"error": "empty_dataframe"}
        row = self._df.iloc[min(self._cursor, self._n - 1)]
        eq = float(self._equity(row))
        init = float(self._initial_equity)
        pnl = eq - init
        pnl_pct = (eq / init - 1.0) * 100.0 if init > 1e-12 else 0.0
        unreal = float(self._unrealized_total(row))
        positions: dict[str, Any] = {}
        for pid, pos in self._positions.items():
            pk = self._pair_keys[pid] if 0 <= pid < len(self._pair_keys) else str(pid)
            prefix = self._col_prefix[pid]
            mark = float(row[self._cx(prefix, "close")])
            q = float(pos["qty"])
            entry = float(pos["entry"])
            positions[pk] = {
                "qty": q,
                "side": "long" if q > 0 else ("short" if q < 0 else "flat"),
                "entry": entry,
                "mark": mark,
                "margin": float(pos.get("margin", 0.0)),
                "leverage": float(pos.get("leverage", 1.0)),
                "unrealized_pnl": float(q * (mark - entry)),
            }
        return {
            "equity": eq,
            "initial_equity": init,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "unrealized_total": unreal,
            "n_open_positions": len(self._positions),
            "n_pending_limits": len(self._pending_limits),
            "refill_count": int(self._refill_count),
            "cursor": int(self._cursor),
            "episode_step_count": int(self._episode_step_count),
            "positions": positions,
        }

    def _unrealized_total(self, mark_row: pd.Series) -> float:
        total = 0.0
        for i, pos in self._positions.items():
            prefix = self._col_prefix[i]
            mark = float(mark_row[self._cx(prefix, "close")])
            q = pos["qty"]
            entry = pos["entry"]
            total += q * (mark - entry)
        return total

    def _observation(self) -> np.ndarray:
        row_lo = self._cursor - self.cfg.window + 1
        slice_df = self._df.iloc[row_lo : self._cursor + 1]
        raw = slice_df[self._feat_cols].values.astype(np.float64)
        normed = np.zeros_like(raw, dtype=np.float32)
        norm_mode = str(self.cfg.obs_normalization or "zscore")
        for j in range(raw.shape[1]):
            col = raw[:, j]
            if norm_mode == "minmax":
                lo = float(np.nanmin(col))
                hi = float(np.nanmax(col))
                span = hi - lo + 1e-8
                normed[:, j] = ((col - lo) / span * 2.0 - 1.0).astype(np.float32)
            else:
                m = np.nanmean(col)
                s = np.nanstd(col) + 1e-8
                normed[:, j] = ((col - m) / s).astype(np.float32)
        if self.cfg.include_clock_features:
            from rl_agent.observation.clock_flow import stack_clock_features_for_dates

            clk = stack_clock_features_for_dates(slice_df["date"])
            flat = np.hstack([normed, clk]).astype(np.float32).ravel()
        else:
            flat = normed.ravel()

        mark = self._df.iloc[self._cursor]
        eq = self._equity(mark)
        acc: list[float] = []
        for i in range(self._n_pairs):
            if i in self._positions:
                pos = self._positions[i]
                q = pos["qty"]
                side = 1.0 if q > 0 else (-1.0 if q < 0 else 0.0)
                prefix = self._col_prefix[i]
                mprice = float(mark[self._cx(prefix, "close")])
                notional = abs(q) * mprice
                mratio = float(notional / (eq + 1e-8))
                acc.extend([side, np.clip(mratio, -5.0, 5.0)])
            else:
                acc.extend([0.0, 0.0])
        acc.append(float(np.log(eq / self._initial_equity + 1e-8)))
        acc.append(float(self._refill_count / 100.0))
        acc_arr = np.array(acc, dtype=np.float32)
        return np.concatenate([flat, acc_arr]).astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        lo = self.cfg.window - 1
        hi = self._n - 2
        if hi < lo:
            raise RuntimeError("数据不足以 reset")
        if self.cfg.random_start and hi > lo:
            self._start_cursor = int(self._rng.integers(lo, hi + 1))
        else:
            self._start_cursor = lo
        self._cursor = self._start_cursor
        self._episode_step_count = 0
        self._refill_count = 0
        self._reset_account()
        self._prev_equity = self._equity(self._df.iloc[self._cursor])
        self._peak_equity = float(self._prev_equity)
        self._close_shaping_bonus = 0.0
        self._reset_risk_state()
        info: dict[str, Any] = {
            "refill_count": self._refill_count,
            "equity": self._prev_equity,
        }
        return self._observation(), info

    def _reset_account(self) -> None:
        self._free_collateral = float(self._initial_equity)
        self._positions.clear()
        self._pending_limits.clear()

    def _bankrupt_refill(self) -> bool:
        if self.cfg.episode_mode != "loop":
            return False
        self._refill_count += 1
        self._reset_account()
        self._prev_equity = self._equity(self._df.iloc[self._cursor])
        self._peak_equity = float(self._prev_equity)
        self._close_shaping_bonus = 0.0
        self._reset_risk_state()
        return True

    def _parse_continuous_action(
        self, action: np.ndarray
    ) -> list[tuple[float, float, float]]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        need = continuous_bracket_flat_dim(self._n_pairs)
        if a.size < need:
            raise ValueError(
                f"continuous_bracket 需要至少 {need} 维动作，收到 {a.size}"
            )
        out: list[tuple[float, float, float]] = []
        for i in range(self._n_pairs):
            b = 3 * i
            out.append((float(a[b]), float(a[b + 1]), float(a[b + 2])))
        return out

    def _try_bracket_exit_all(self, row: pd.Series, taker: float) -> None:
        """本根 K 线 high/low 触发由 agent 设定的 TP/SL（同一根内先 SL 后 TP，偏保守）。"""
        for pair_id in list(self._positions.keys()):
            pos = self._positions.get(pair_id)
            if pos is None:
                continue
            if "agent_tp_pct" not in pos or "agent_sl_pct" not in pos:
                continue
            q = float(pos["qty"])
            entry = float(pos["entry"])
            tp_pct = float(pos["agent_tp_pct"])
            sl_pct = float(pos["agent_sl_pct"])
            if tp_pct <= 0.0 and sl_pct <= 0.0:
                continue
            prefix = self._col_prefix[pair_id]
            hi = float(row[self._cx(prefix, "high")])
            lo = float(row[self._cx(prefix, "low")])
            if q > 0.0:
                sl_px = entry * (1.0 - sl_pct) if sl_pct > 0.0 else -np.inf
                tp_px = entry * (1.0 + tp_pct) if tp_pct > 0.0 else np.inf
                if sl_pct > 0.0 and lo <= sl_px:
                    self._close_pair(pair_id, float(sl_px), taker)
                    continue
                if tp_pct > 0.0 and hi >= tp_px:
                    self._close_pair(pair_id, float(tp_px), taker)
            elif q < 0.0:
                sl_px = entry * (1.0 + sl_pct) if sl_pct > 0.0 else np.inf
                tp_px = entry * (1.0 - tp_pct) if tp_pct > 0.0 else -np.inf
                if sl_pct > 0.0 and hi >= sl_px:
                    self._close_pair(pair_id, float(sl_px), taker)
                    continue
                if tp_pct > 0.0 and lo <= tp_px:
                    self._close_pair(pair_id, float(tp_px), taker)

    def _apply_continuous_targets_level_a(
        self,
        row: pd.Series,
        triples: list[tuple[float, float, float]],
        taker: float,
    ) -> None:
        cfg = self.cfg
        eq = self._equity(row)
        dz = float(cfg.continuous_position_deadzone)
        mx = float(cfg.continuous_tp_sl_max_pct)

        for pair_id, (p, tp_raw, sl_raw) in enumerate(triples):
            prefix = self._col_prefix[pair_id]
            price_open = float(row[self._cx(prefix, "open")])
            tp_pct = (float(tp_raw) + 1.0) * 0.5 * mx
            sl_pct = (float(sl_raw) + 1.0) * 0.5 * mx
            tp_pct = max(0.0, tp_pct)
            sl_pct = max(0.0, sl_pct)

            if abs(float(p)) < dz:
                self._close_pair(pair_id, price_open, taker)
                continue

            lev = float(
                cfg.leverage_min
                + abs(float(p)) * (cfg.leverage_max - cfg.leverage_min)
            )
            long_side = float(p) > 0.0
            existing = self._positions.get(pair_id)
            if existing is not None:
                q = float(existing["qty"])
                same = (q > 0.0 and long_side) or (q < 0.0 and not long_side)
                if same:
                    existing["agent_tp_pct"] = tp_pct
                    existing["agent_sl_pct"] = sl_pct
                    continue
                self._close_pair(pair_id, price_open, taker)

            notional = eq * cfg.stake_fraction * lev
            if notional < cfg.min_notional_usdt:
                continue
            margin = notional / lev
            buying = long_side
            eff = self._slip_price(price_open, buying=buying)
            qn = notional / eff
            if not long_side:
                qn = -qn
            fee_open = abs(qn) * eff * taker
            if self._free_collateral < margin + fee_open:
                continue
            self._free_collateral -= margin + fee_open
            self._last_fee_paid += fee_open
            self._positions[pair_id] = {
                "qty": float(qn),
                "entry": float(eff),
                "leverage": lev,
                "margin": float(margin),
                "open_cursor": int(self._cursor),
                "fee_open": float(fee_open),
                "agent_tp_pct": tp_pct,
                "agent_sl_pct": sl_pct,
            }

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._cursor + 1 >= self._n:
            obs = self._observation()
            return obs, 0.0, False, True, {"reason": "data_end"}

        self._cursor += 1
        self._episode_step_count += 1
        self._last_fee_paid = 0.0
        self._close_shaping_bonus = 0.0
        self._had_position_close = False
        self._closed_long_this_step = False
        self._step_trade_pnl_net = 0.0
        row = self._df.iloc[self._cursor]
        equity_before = self._prev_equity
        taker = self.cfg.taker_fee_bps / 10_000.0

        if str(self.cfg.action_kind).strip().lower() == "continuous_bracket":
            triples = self._parse_continuous_action(action)
            # 先按持仓已有 bracket 用本根 H/L 判定，再在 open 执行本步目标仓位（更新 TP/SL）
            self._try_bracket_exit_all(row, taker)
            self._apply_continuous_targets_level_a(row, triples, taker)
            self._try_bracket_exit_all(row, taker)
        else:
            intent = int(action[0])
            pair_id = int(action[1]) % max(self._n_pairs, 1)
            lev_bin = int(action[2]) % max(self.cfg.leverage_bins, 1)
            limit_bin = (
                int(action[3]) % self._limit_bins if len(action) > 3 else 0
            )
            price_open = float(row[self._cx(self._col_prefix[pair_id], "open")])

            if self.cfg.execution_model == "level_b":
                self._process_pending_limits(row)
                self._apply_intent_level_b(
                    intent, pair_id, lev_bin, limit_bin, price_open, row
                )
            else:
                if intent != 0:
                    self._apply_intent_level_a(
                        intent, pair_id, lev_bin, price_open, row
                    )

        equity_after_mtm = self._equity(row)
        d_eq = float(equity_after_mtm - equity_before)
        mode = str(self.cfg.reward_risk_mode or "standard")
        peak = float(self._peak_equity)
        basis = str(getattr(self.cfg, "reward_basis", "equity_step") or "equity_step")
        raw_reward = d_eq
        if self.cfg.reward_type == "log_equity_delta":
            raw_reward = float(
                np.log(equity_after_mtm + 1e-8) - np.log(equity_before + 1e-8)
            )
        elif self.cfg.reward_type == "equity_delta":
            if basis == "trade_close_realized":
                if not self._had_position_close:
                    raw_reward = 0.0
                else:
                    raw_reward = self._raw_reward_risk_adjusted(
                        float(self._step_trade_pnl_net),
                        equity_before,
                        equity_after_mtm,
                        peak,
                        mode,
                    )
            else:
                raw_reward = self._raw_reward_risk_adjusted(
                    d_eq,
                    equity_before,
                    equity_after_mtm,
                    peak,
                    mode,
                )

        rho = float(self.cfg.reward_decay_rho)
        decay = rho ** self._refill_count if self.cfg.episode_mode == "loop" else 1.0

        dd_pen = 0.0
        carry_pen = 0.0
        shaping_close = float(self._close_shaping_bonus)
        if self.cfg.reward_type == "equity_delta":
            c_dd = float(self.cfg.reward_drawdown_penalty_coef)
            use_sep_dd = mode == "standard" and c_dd > 0.0
            if use_sep_dd:
                dd_pen = c_dd * max(0.0, peak - equity_after_mtm) / (peak + 1e-8)
            c_carry = float(self.cfg.reward_position_carry_bps)
            if c_carry > 0.0 and len(self._positions) > 0:
                carry_pen = (c_carry / 10_000.0) * float(equity_after_mtm)
        self._peak_equity = max(peak, float(equity_after_mtm))

        dense = float(raw_reward)
        if (
            self.cfg.reward_trade_close_only
            and self.cfg.reward_type == "equity_delta"
            and not self._had_position_close
        ):
            dense = 0.0

        regime_adj = 0.0
        if self.cfg.reward_type == "equity_delta":
            bear = self._is_bear_regime()
            eqf = float(equity_after_mtm)
            bh = float(self.cfg.bull_hold_reward_bps)
            if bh > 0.0 and (not bear) and self._any_long_position():
                regime_adj += bh / 10_000.0 * eqf
            bpen = float(self.cfg.bear_hold_long_penalty_bps)
            if bpen > 0.0 and bear and self._any_long_position():
                regime_adj -= bpen / 10_000.0 * eqf
            if bear and self._closed_long_this_step:
                regime_adj += float(self.cfg.bear_close_long_bonus)

        combined = dense + shaping_close + regime_adj
        reward = float(combined * decay - dd_pen - carry_pen)
        rew_for_agent = reward
        if self.cfg.reward_running_norm:
            alpha = float(self.cfg.reward_norm_ema_alpha)
            eps = float(self.cfg.reward_norm_eps)
            self._rew_norm_mean = (1.0 - alpha) * self._rew_norm_mean + alpha * reward
            self._rew_norm_msq = (1.0 - alpha) * self._rew_norm_msq + alpha * (reward**2)
            var = max(self._rew_norm_msq - self._rew_norm_mean**2, eps * eps)
            std = float(np.sqrt(var))
            rew_for_agent = float((reward - self._rew_norm_mean) / (std + eps))
        if self.cfg.reward_clip is not None:
            rc = float(self.cfg.reward_clip)
            rew_for_agent = float(np.clip(rew_for_agent, -rc, rc))

        terminated = False
        truncated = False
        eq = equity_after_mtm

        if eq <= self.cfg.min_equity:
            if self.cfg.episode_mode == "single":
                terminated = True
                self._prev_equity = equity_after_mtm
            else:
                self._bankrupt_refill()
                self._prev_equity = self._equity(row)
        else:
            self._prev_equity = equity_after_mtm

        if self.cfg.max_episode_steps is not None:
            if self._episode_step_count >= self.cfg.max_episode_steps:
                truncated = True

        if self._cursor >= self._n - 1:
            truncated = True

        fee_snapshot = self._last_fee_paid
        info = {
            "equity": eq,
            "raw_reward": raw_reward,
            "reward_pre_norm": reward,
            "reward_scaled": rew_for_agent,
            "reward_with_decay": rew_for_agent,
            "reward_shaping_close": float(self._close_shaping_bonus),
            "reward_penalty_drawdown": dd_pen,
            "reward_penalty_carry": carry_pen,
            "reward_regime_adj": regime_adj,
            "bear_regime": self._is_bear_regime(),
            "reward_risk_mode": mode,
            "reward_basis": basis,
            "trade_close_pnl_net": float(self._step_trade_pnl_net),
            "refill_count": self._refill_count,
            "fee_paid_step": fee_snapshot,
            "pending_orders": len(self._pending_limits),
            "execution_model": self.cfg.execution_model,
        }
        self._last_fee_paid = 0.0
        return self._observation(), float(rew_for_agent), terminated, truncated, info

    def _price_touches_limit(self, lo: float, hi: float, p: float) -> bool:
        return lo <= p <= hi

    def _process_pending_limits(self, row: pd.Series) -> None:
        maker = self.cfg.maker_fee_bps / 10_000.0
        for pid in list(self._pending_limits.keys()):
            pend = self._pending_limits[pid]
            if self._cursor < pend.eligible_from_cursor:
                continue
            prefix = self._col_prefix[pid]
            hi = float(row[self._cx(prefix, "high")])
            lo = float(row[self._cx(prefix, "low")])
            p = pend.limit_price
            if self._price_touches_limit(lo, hi, p):
                self._fill_pending_at_price(pid, pend, p, maker)
                continue
            pend.ttl_remaining -= 1
            if pend.ttl_remaining <= 0:
                self._free_collateral += pend.margin
                del self._pending_limits[pid]

    def _fill_pending_at_price(
        self,
        pair_id: int,
        pend: PendingLimit,
        fill_price: float,
        maker_rate: float,
    ) -> None:
        q = pend.qty
        eff = self._slip_price(float(fill_price), buying=(float(q) > 0.0))
        notional = abs(q) * eff
        fee = notional * maker_rate
        if self._free_collateral < fee:
            self._free_collateral += pend.margin
            del self._pending_limits[pair_id]
            return
        self._free_collateral -= fee
        self._last_fee_paid += fee
        self._positions[pair_id] = {
            "qty": float(q),
            "entry": float(eff),
            "leverage": pend.leverage,
            "margin": float(pend.margin),
            "open_cursor": int(self._cursor),
            "fee_open": float(fee),
        }
        del self._pending_limits[pair_id]

    def _apply_intent_level_a(
        self,
        intent: int,
        pair_id: int,
        lev_bin: int,
        price_open: float,
        mark_row: pd.Series,
    ) -> None:
        cfg = self.cfg
        taker = cfg.taker_fee_bps / 10_000.0
        eq = self._equity(mark_row)

        if intent == 3:
            self._close_pair(pair_id, price_open, taker)
            return
        if intent not in (1, 2):
            return
        if pair_id in self._positions:
            return

        lev = _leverage_from_bin(cfg, lev_bin)
        notional = eq * cfg.stake_fraction * lev
        if notional < cfg.min_notional_usdt:
            return
        margin = notional / lev
        buying = intent == 1
        eff = self._slip_price(price_open, buying=buying)
        q = notional / eff
        if intent == 2:
            q = -q
        fee_open = abs(q) * eff * taker
        if self._free_collateral < margin + fee_open:
            return

        self._free_collateral -= margin + fee_open
        self._positions[pair_id] = {
            "qty": float(q),
            "entry": float(eff),
            "leverage": lev,
            "margin": float(margin),
            "open_cursor": int(self._cursor),
            "fee_open": float(fee_open),
        }
        self._last_fee_paid += fee_open

    def _apply_intent_level_b(
        self,
        intent: int,
        pair_id: int,
        lev_bin: int,
        limit_bin: int,
        price_open: float,
        mark_row: pd.Series,
    ) -> None:
        cfg = self.cfg
        taker = cfg.taker_fee_bps / 10_000.0

        if intent == 3:
            if pair_id in self._pending_limits:
                pend = self._pending_limits.pop(pair_id)
                self._free_collateral += pend.margin
            self._close_pair(pair_id, price_open, taker)
            return

        if intent == 0:
            return

        if pair_id in self._positions:
            return

        if pair_id in self._pending_limits:
            pend = self._pending_limits.pop(pair_id)
            self._free_collateral += pend.margin

        if intent not in (1, 2):
            return

        prev_i = self._cursor - 1
        if prev_i < 0:
            return
        prev_row = self._df.iloc[prev_i]
        prefix = self._col_prefix[pair_id]
        ref = float(prev_row[f"{prefix}__close"])
        atr = self._atr_value(prev_row, prefix)
        mults = _limit_atr_multipliers(self._limit_bins)
        m = float(mults[limit_bin % len(mults)])
        limit_px = ref + m * atr

        eq = self._equity(mark_row)
        lev = _leverage_from_bin(cfg, lev_bin)
        notional = eq * cfg.stake_fraction * lev
        if notional < cfg.min_notional_usdt:
            return
        margin = notional / lev
        if self._free_collateral < margin:
            return

        q = notional / max(limit_px, 1e-12)
        if intent == 2:
            q = -q

        self._free_collateral -= margin
        self._pending_limits[pair_id] = PendingLimit(
            pair_id=pair_id,
            side=1 if intent == 1 else -1,
            limit_price=float(limit_px),
            qty=float(q),
            margin=float(margin),
            leverage=lev,
            ttl_remaining=int(cfg.order_ttl_bars),
            eligible_from_cursor=self._cursor + 1,
        )

    def _close_pair(self, pair_id: int, price_open: float, taker: float) -> None:
        if pair_id not in self._positions:
            return
        pos = self._positions.pop(pair_id)
        q = float(pos["qty"])
        entry = float(pos["entry"])
        margin = float(pos["margin"])
        buying_cover = q < 0.0
        eff = self._slip_price(float(price_open), buying=buying_cover)
        notional = abs(q) * eff
        fee_close = notional * taker
        pnl = q * (eff - entry)
        fee_open = float(pos.get("fee_open", 0.0))
        self._step_trade_pnl_net += float(pnl - fee_close - fee_open)
        self._had_position_close = True
        if q > 0.0:
            self._closed_long_this_step = True
        open_c = int(pos.get("open_cursor", self._cursor))
        hold_bars = max(1, int(self._cursor) - open_c + 1)
        if self.cfg.reward_type == "equity_delta":
            w_win = float(self.cfg.reward_win_time_efficiency_coef)
            w_loss = float(self.cfg.reward_loss_fast_penalty_coef)
            if w_win != 0.0 and pnl > 0.0:
                self._close_shaping_bonus += w_win * float(pnl) / float(hold_bars)
            if w_loss != 0.0 and pnl < 0.0:
                self._close_shaping_bonus -= w_loss * float(abs(pnl)) / float(hold_bars)
            tp = pos.get("agent_tp_pct")
            if tp is None:
                tp = self.cfg.take_profit_pct
            sl = pos.get("agent_sl_pct")
            if sl is None:
                sl = self.cfg.stop_loss_pct
            if (tp is not None and tp > 0.0) or (sl is not None and sl > 0.0):
                if q > 0.0:
                    pnl_pct = (eff - entry) / (entry + 1e-12)
                else:
                    pnl_pct = (entry - eff) / (entry + 1e-12)
                if tp is not None and tp > 0.0 and pnl_pct >= float(tp):
                    self._close_shaping_bonus += float(self.cfg.reward_take_profit_bonus)
                if sl is not None and sl > 0.0 and pnl_pct <= -float(sl):
                    self._close_shaping_bonus -= float(self.cfg.reward_stop_loss_penalty)
        self._free_collateral += margin + pnl - fee_close
        self._last_fee_paid += fee_close
