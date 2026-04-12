"""将 SB3 PPO 的 train/* 指标写入 JSON，供仪表盘绘制损失曲线。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def _utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _as_float(v: Any) -> float | None:
    if isinstance(v, (bool, np.bool_)):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    return None


class LossHistoryJsonCallback(BaseCallback):
    """
    在每次 policy update 之后，SB3 会把指标写入 ``logger.name_to_value``。
    下一次 ``on_rollout_start``（首轮除外）或 ``on_training_end`` 时读取并追加到 JSON。

    与 SB3 的 ``learn`` 循环一致：首轮 rollout 前尚无 train 指标，故跳过第一次
    ``on_rollout_start``。
    """

    def __init__(
        self,
        json_path: Path,
        *,
        epoch: int = 0,
        max_points: int = 12_000,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.json_path = Path(json_path)
        self.epoch = int(epoch)
        self.max_points = max(100, int(max_points))
        self._skip_first_rollout_start = True

    def _snapshot(self) -> None:
        raw = dict(self.model.logger.name_to_value)
        train_kv: dict[str, float] = {}
        for k, v in raw.items():
            if not k.startswith("train/"):
                continue
            fv = _as_float(v)
            if fv is not None:
                train_kv[k] = fv
        # SB3 的 train/loss 仅为「最后一个 minibatch」的标量，常与 policy/value/entropy 的 batch 均值不同列；
        # 且 ent_coef=0 时总损失不含熵项，而 train/entropy_loss 仍会单独记录。此处用与 PPO.train 相同公式重算近似总损失，便于仪表盘解读。
        pg = train_kv.get("train/policy_gradient_loss")
        vl = train_kv.get("train/value_loss")
        el = train_kv.get("train/entropy_loss")
        model = self.model
        if (
            pg is not None
            and vl is not None
            and el is not None
            and model is not None
            and hasattr(model, "vf_coef")
            and hasattr(model, "ent_coef")
        ):
            vf_c = float(getattr(model, "vf_coef", 0.5))
            ent_c = float(getattr(model, "ent_coef", 0.0))
            train_kv["train/loss_total_approx"] = pg + ent_c * el + vf_c * vl
        if not train_kv:
            return
        row: dict[str, Any] = {
            "timestep": int(self.model.num_timesteps),
            "epoch": self.epoch,
            **train_kv,
        }
        self._append_row(row)

    def _append_row(self, row: dict[str, Any]) -> None:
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

    def _on_training_start(self) -> None:
        self._skip_first_rollout_start = True

    def _on_rollout_start(self) -> None:
        if self._skip_first_rollout_start:
            self._skip_first_rollout_start = False
            return
        self._snapshot()

    def _on_training_end(self) -> None:
        self._snapshot()

    def _on_step(self) -> bool:
        return True
