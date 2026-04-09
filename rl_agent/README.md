# rl_agent：强化学习交易模块

依赖 [docs/RL_AGENT_MODULE_PLAN.md](../docs/RL_AGENT_MODULE_PLAN.md) 中的设计：Gymnasium 环境 + Stable-Baselines3（与主仓 `requirements.txt` 分离，避免 Starlette 版本冲突）。

## 环境

以下命令均假设你已通过 **`conda activate vn_freq`** 进入与 Freqtrade 相同的 Conda 环境；**无需**、也不建议再单独创建其他 conda 环境来跑 RL。

与主项目一致，使用 Conda 环境 **`vn_freq`**（若尚未创建，可先执行仓库根目录的 [`setup_env.sh`](../setup_env.sh)）。

```bash
conda activate vn_freq
cd /path/to/VN-Freq
pip install -r rl_agent/requirements-rl.txt
```

RL 依赖单独列在 `requirements-rl.txt` 中，避免写入根目录 `requirements.txt` 与 Starlette 钉选冲突；安装目标仍是 **`vn_freq`**。

## 数据

使用 Freqtrade 下载的期货 feather（例如 `user_data/data/binance/futures/XAU_USDT_USDT-5m-futures.feather`）。`user_data/data/` 默认被 git 忽略，需在本地执行 `freqtrade download-data`。

无数据时可打开训练配置中的 `data.use_synthetic: true` 做冒烟（不用于严肃训练）。

## 训练

在仓库根目录执行（将 `PYTHONPATH` 设为当前仓库，以便导入 `rl_agent`）：

```bash
cd /path/to/VN-Freq
export PYTHONPATH=.
python -m rl_agent.training.train_ppo --config rl_agent/training/config.example.yaml
```

复制并编辑 `rl_agent/training/config.example.yaml` 为 `config.yaml`，修改 `data.pairs`、`data.datadir` 等。

Checkpoint 默认写入 `rl_agent/training/checkpoints/`（已在 `.gitignore` 中忽略）。

## 观测空间形状

- 展平后的 K 线窗口特征：长度 `window * n_features`；`n_features` 为每根 K 线所有品种特征列数（默认每品种 OHLCV，若 `include_indicators` 则增加 `ema_20`、`atr_14`）。
- 账户尾部：`2 * n_pairs + 2`（每品种 side + 保证金占比；全局 `log(equity/initial)`、`refill_count/100`）。

## 动作空间

`MultiDiscrete([4, n_pairs, leverage_bins, limit_bins])`：`intent`（noop / 开多 / 开空 / 平）、`pair_id`、`leverage_bin`；Level B 下最后一维为限价位相对 ATR 的档位。

## RL 控制台（网页）

与 Freqtrade 并行运行：策略 `RlSarStrategy` 将 K 线、日志、钱包与持仓写入 `user_data/rl_dashboard/state.json`，并读取 `control.json` 以启停代理与覆盖模型路径。

1. 安装控制台依赖（在已 `conda activate vn_freq` 的前提下）：

```bash
pip install -r rl_agent/requirements-dashboard.txt
```

2. 在仓库根目录启动（默认 `http://127.0.0.1:8765`）：

```bash
export PYTHONPATH=.
python -m rl_agent.dashboard --user-data user_data
# 或从 Freqtrade 配置读取 user_data_dir：
# python -m rl_agent.dashboard --config user_data/config.json
```

3. 将 Freqtrade 的 `strategy` 设为 `RlSarStrategy` 并正常运行 `freqtrade trade`。打开浏览器访问上述地址即可：左侧设置模型路径、**决策间隔**（`decision_timeframe`，与观察并输出 action 的步长对应）、**交易对（最多 5，可搜索候选；保存时若不在白名单会自动写入 `user_data/config.json` 的 `pair_whitelist`，新增品种后若机器人未加载该交易对请重启 `freqtrade trade`）**、**每品种 K 线周期与指标**（RSI / EMA20 / ATR14 / SAR，写入 `rl__*` 列并进入 z-score 观测矩阵，见 `rl_agent/observation/layer.py`）、**初始权益**、**运行模式**、**循环衰减 ρ**，以及启动/中止 RL；右侧为 K 线（多品种切换、SAR/EMA 叠加与 RSI/ATR 子图）、观测层摘要、当前动作、持仓与日志。`GET /api/pairs` 返回白名单与合并后的候选 `catalog`。

## 测试

```bash
pytest tests/test_rl_env_reset_step.py -q
```

## Baseline（M3 冒烟）

在仓库根目录、已 `conda activate vn_freq` 且安装 `requirements-rl.txt` 后：

```bash
export PYTHONPATH=.
python -m rl_agent.baseline
```

将打印随机策略在合成数据上一条短轨迹的累计奖励等统计。
