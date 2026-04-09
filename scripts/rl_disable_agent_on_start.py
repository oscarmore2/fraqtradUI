#!/usr/bin/env python3
"""
启动统一脚本时调用：将 control.json 的 agent_enabled 置为 False，
需用户在网页点击「启动 RL 代理」后才开启。

若需保留上次开关：环境变量 VN_FREQ_RL_PRESERVE_CONTROL=1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    if os.environ.get("VN_FREQ_RL_PRESERVE_CONTROL") == "1":
        print("rl_disable_agent_on_start: 跳过（VN_FREQ_RL_PRESERVE_CONTROL=1）")
        return 0

    root = Path(__file__).resolve().parents[1]
    strategies = root / "user_data" / "strategies"
    sys.path.insert(0, str(strategies))
    import rl_dashboard as rd  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--user-data",
        type=Path,
        default=root / "user_data",
        help="user_data 目录",
    )
    args = ap.parse_args()
    ud = args.user_data.expanduser().resolve()
    cfg = {"user_data_dir": ud}
    rd.ensure_default_control(cfg)
    rd.merge_control(cfg, {"agent_enabled": False})
    print(f"rl_disable_agent_on_start: 已设置 agent_enabled=false -> {rd.control_path(cfg)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
