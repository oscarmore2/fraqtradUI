"""
多品种 USDT-M 期货组合模拟。

- **Level A**：下一根 K 的 ``open`` 成交（taker）。
- **Level B**：限价挂单；参考上一根 K 的 close ± 档位×ATR；后续 K 线若 ``low <= P <= high`` 则按 **maker** 成交，否则 TTL 过期退还保证金。平仓仍为下一根 **open** 的 taker（市价近似）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from rl_agent.config import EnvConfig


def _leverage_from_bin(cfg: EnvConfig, bin_index: int) -> float:
    if cfg.leverage_bins <= 1:
        return float(cfg.leverage_min)
    t = bin_index / (cfg.leverage_bins - 1)
    return float(cfg.leverage_min + t * (cfg.leverage_max - cfg.leverage_min))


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
    动作：``MultiDiscrete([4, n_pairs, leverage_bins, limit_bins])``。

    - intent: 0=noop, 1=open_long, 2=open_short, 3=close
    - Level A 忽略最后一维（limit_bins=1）；Level B 最后一维为限价位相对 ATR 的档位。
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

        n_feat = len(self._feat_cols)
        self._n_feat_per_bar = n_feat
        obs_dim = cfg.window * n_feat + self._account_dim()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._limit_bins = (
            max(int(cfg.limit_offset_bins), 1)
            if cfg.execution_model == "level_b"
            else 1
        )
        self.action_space = spaces.MultiDiscrete(
            [
                4,
                max(self._n_pairs, 1),
                max(cfg.leverage_bins, 1),
                self._limit_bins,
            ]
        )

        self._rng = np.random.default_rng(cfg.seed)
        self._cursor: int = 0
        self._start_cursor: int = 0
        self._episode_step_count = 0
        self._refill_count = 0
        self._initial_equity = float(cfg.initial_equity)
        self._free_collateral = self._initial_equity
        self._positions: dict[int, dict[str, float]] = {}
        self._pending_limits: dict[int, PendingLimit] = {}
        self._prev_equity = self._initial_equity
        self._last_fee_paid = 0.0

    def _account_dim(self) -> int:
        return self._n_pairs * 2 + 2

    def _build_indicators(self) -> None:
        from rl_agent.data.indicators import atr, ema

        cfg = self.cfg
        for prefix in self._col_prefix:
            c = f"{prefix}__close"
            if f"{prefix}__ema_20" not in self._df.columns:
                self._df[f"{prefix}__ema_20"] = ema(self._df[c], 20)
            if f"{prefix}__atr_14" not in self._df.columns:
                sub = pd.DataFrame(
                    {
                        "high": self._df[f"{prefix}__high"],
                        "low": self._df[f"{prefix}__low"],
                        "close": self._df[f"{prefix}__close"],
                    }
                )
                self._df[f"{prefix}__atr_14"] = atr(sub, 14)

        extra = []
        if cfg.include_indicators:
            for prefix in self._col_prefix:
                extra.extend(
                    [
                        f"{prefix}__ema_20",
                        f"{prefix}__atr_14",
                    ]
                )
        for c in extra:
            if c not in self._feat_cols and c in self._df.columns:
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

    def _unrealized_total(self, mark_row: pd.Series) -> float:
        total = 0.0
        for i, pos in self._positions.items():
            prefix = self._col_prefix[i]
            mark = float(mark_row[f"{prefix}__close"])
            q = pos["qty"]
            entry = pos["entry"]
            total += q * (mark - entry)
        return total

    def _observation(self) -> np.ndarray:
        row_lo = self._cursor - self.cfg.window + 1
        chunk = self._df.iloc[row_lo : self._cursor + 1]
        raw = chunk[self._feat_cols].values.astype(np.float64)
        normed = np.zeros_like(raw, dtype=np.float32)
        for j in range(raw.shape[1]):
            col = raw[:, j]
            m = np.nanmean(col)
            s = np.nanstd(col) + 1e-8
            normed[:, j] = ((col - m) / s).astype(np.float32)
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
                mprice = float(mark[f"{prefix}__close"])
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
        return True

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        intent = int(action[0])
        pair_id = int(action[1]) % max(self._n_pairs, 1)
        lev_bin = int(action[2]) % max(self.cfg.leverage_bins, 1)
        limit_bin = (
            int(action[3]) % self._limit_bins if len(action) > 3 else 0
        )

        if self._cursor + 1 >= self._n:
            obs = self._observation()
            return obs, 0.0, False, True, {"reason": "data_end"}

        self._cursor += 1
        self._episode_step_count += 1
        self._last_fee_paid = 0.0
        row = self._df.iloc[self._cursor]
        price_open = float(row[f"{self._col_prefix[pair_id]}__open"])

        equity_before = self._prev_equity

        if self.cfg.execution_model == "level_b":
            self._process_pending_limits(row)
            self._apply_intent_level_b(
                intent, pair_id, lev_bin, limit_bin, price_open, row
            )
        else:
            if intent != 0:
                self._apply_intent_level_a(intent, pair_id, lev_bin, price_open, row)

        equity_after_mtm = self._equity(row)
        raw_reward = equity_after_mtm - equity_before
        if self.cfg.reward_type == "log_equity_delta":
            raw_reward = float(
                np.log(equity_after_mtm + 1e-8) - np.log(equity_before + 1e-8)
            )

        rho = float(self.cfg.reward_decay_rho)
        decay = rho ** self._refill_count if self.cfg.episode_mode == "loop" else 1.0
        reward = raw_reward * decay
        if self.cfg.reward_clip is not None:
            rc = float(self.cfg.reward_clip)
            reward = float(np.clip(reward, -rc, rc))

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
            "reward_with_decay": reward,
            "refill_count": self._refill_count,
            "fee_paid_step": fee_snapshot,
            "pending_orders": len(self._pending_limits),
            "execution_model": self.cfg.execution_model,
        }
        self._last_fee_paid = 0.0
        return self._observation(), float(reward), terminated, truncated, info

    def _price_touches_limit(self, lo: float, hi: float, p: float) -> bool:
        return lo <= p <= hi

    def _process_pending_limits(self, row: pd.Series) -> None:
        maker = self.cfg.maker_fee_bps / 10_000.0
        for pid in list(self._pending_limits.keys()):
            pend = self._pending_limits[pid]
            if self._cursor < pend.eligible_from_cursor:
                continue
            prefix = self._col_prefix[pid]
            hi = float(row[f"{prefix}__high"])
            lo = float(row[f"{prefix}__low"])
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
        notional = abs(q) * fill_price
        fee = notional * maker_rate
        if self._free_collateral < fee:
            self._free_collateral += pend.margin
            del self._pending_limits[pair_id]
            return
        self._free_collateral -= fee
        self._last_fee_paid += fee
        self._positions[pair_id] = {
            "qty": float(q),
            "entry": float(fill_price),
            "leverage": pend.leverage,
            "margin": float(pend.margin),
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
        fee_open = notional * taker
        if self._free_collateral < margin + fee_open:
            return

        q = notional / price_open
        if intent == 2:
            q = -q

        self._free_collateral -= margin + fee_open
        self._positions[pair_id] = {
            "qty": float(q),
            "entry": price_open,
            "leverage": lev,
            "margin": float(margin),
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
        q = pos["qty"]
        entry = pos["entry"]
        margin = pos["margin"]
        notional = abs(q) * price_open
        fee_close = notional * taker
        pnl = q * (price_open - entry)
        self._free_collateral += margin + pnl - fee_close
        self._last_fee_paid += fee_close
