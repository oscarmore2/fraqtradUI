"""每个 rollout 结束时记录模拟账户权益、持仓与盈亏到 JSON，并写入 SB3 logger（TensorBoard 可见）。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stable_baselines3.common.callbacks import BaseCallback


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _unwrap_base_env(model) -> Any:
    v = model.get_env()
    while hasattr(v, "venv"):
        v = v.venv
    if hasattr(v, "envs") and len(v.envs) > 0:
        return v.envs[0]
    raise RuntimeError("无法从 VecEnv 解包底层环境")


class AccountStatsJsonCallback(BaseCallback):
    """
    在每次 rollout 收集结束（策略更新前）读取 ``FuturesPortfolioEnv.get_account_snapshot()``，
    追加写入 JSON；并在 ``train/*`` 下记录 equity / pnl 等标量便于 TensorBoard。
    """

    def __init__(
        self,
        json_path: Path,
        *,
        epoch: int = 0,
        max_points: int = 4000,
        every_rollouts: int = 1,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.json_path = Path(json_path)
        self.epoch = int(epoch)
        self.max_points = max(100, int(max_points))
        self.every_rollouts = max(1, int(every_rollouts))
        self._rollout_idx = 0

    def _append(self, row: dict[str, Any]) -> None:
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        data: dict[str, Any] = {"schema_version": 1, "points": [], "updated_at": None}
        if self.json_path.is_file():
            try:
                loaded = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data.update(loaded)
            except (json.JSONDecodeError, OSError):
                pass
        pts = data.get("points")
        if not isinstance(pts, list):
            pts = []
        pts.append(row)
        if len(pts) > self.max_points:
            pts = pts[-self.max_points :]
        data["points"] = pts
        data["updated_at"] = _utc_iso()
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.json_path)

    def _on_rollout_end(self) -> None:
        self._rollout_idx += 1
        if self._rollout_idx % self.every_rollouts != 0:
            return
        try:
            env = _unwrap_base_env(self.model)
        except Exception:
            return
        if not hasattr(env, "get_account_snapshot"):
            return
        snap = env.get_account_snapshot()
        if not isinstance(snap, dict) or snap.get("error"):
            return
        ts = int(self.model.num_timesteps)
        row: dict[str, Any] = {
            "timestep": ts,
            "epoch": self.epoch,
            "equity": float(snap.get("equity", 0.0)),
            "initial_equity": float(snap.get("initial_equity", 0.0)),
            "pnl": float(snap.get("pnl", 0.0)),
            "pnl_pct": float(snap.get("pnl_pct", 0.0)),
            "unrealized_total": float(snap.get("unrealized_total", 0.0)),
            "n_open_positions": int(snap.get("n_open_positions", 0)),
            "n_pending_limits": int(snap.get("n_pending_limits", 0)),
            "refill_count": int(snap.get("refill_count", 0)),
            "positions_json": json.dumps(snap.get("positions") or {}, ensure_ascii=False),
        }
        self._append(row)
        # TensorBoard / SB3 logger
        self.logger.record("train/account_equity", row["equity"])
        self.logger.record("train/account_pnl", row["pnl"])
        self.logger.record("train/account_pnl_pct", row["pnl_pct"])
        self.logger.record("train/n_open_positions", float(row["n_open_positions"]))
        self.logger.record("train/unrealized_total", row["unrealized_total"])

    def _on_step(self) -> bool:
        return True
