"""启动 RL 控制台：默认 http://127.0.0.1:8765"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _resolve_user_data(arg: str | None, config_path: str | None) -> Path:
    repo = Path.cwd()
    if arg:
        p = Path(arg).expanduser()
        return p if p.is_absolute() else (repo / p).resolve()
    if config_path:
        cp = Path(config_path).expanduser()
        if not cp.is_file():
            print(f"配置文件不存在: {cp}", file=sys.stderr)
            sys.exit(1)
        raw = json.loads(cp.read_text(encoding="utf-8"))
        ud = raw.get("user_data_dir")
        if not ud:
            print("config 中缺少 user_data_dir", file=sys.stderr)
            sys.exit(1)
        p = Path(ud)
        return p if p.is_absolute() else (cp.parent / p).resolve()
    return (repo / "user_data").resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="VN-Freq RL 控制台 Web 服务")
    parser.add_argument(
        "--user-data",
        default=None,
        help="user_data 目录（默认: 当前目录下 user_data）",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Freqtrade config.json，用于读取 user_data_dir",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError:
        print(
            "请先安装: pip install -r rl_agent/requirements-dashboard.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    user_data = _resolve_user_data(args.user_data, args.config)
    if not user_data.is_dir():
        print(f"user_data 目录不存在: {user_data}", file=sys.stderr)
        sys.exit(1)

    from rl_agent.dashboard.server import build_app

    app = build_app(user_data)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
