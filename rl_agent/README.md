# rl_agent：强化学习交易模块

依赖 [docs/RL_AGENT_MODULE_PLAN.md](../docs/RL_AGENT_MODULE_PLAN.md) 中的设计：Gymnasium 环境 + Stable-Baselines3。

## 环境（单 Conda 环境）

Freqtrade、RL 控制台、网页训练、`RlSarStrategy` 内 **PPO.load** 均在 **同一环境**（默认 **`vn_freq`**）中完成。

初始化（新建或补齐依赖）：

```bash
cd /path/to/VN-Freq
bash scripts/setup_dual_env.sh
```

或手动：

```bash
conda activate vn_freq
pip install -r requirements.txt
pip install -r rl_agent/requirements-rl.txt
```

`requirements-rl.txt` 含控制台（FastAPI/Uvicorn，与 Freqtrade 2026.2 钉选一致）与 RL 栈；**不要**与根目录 `requirements.txt` 合并为一条 pip 命令（editable freqtrade 宜先装）。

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

### 方案 C：历史预训练 + 离线续训微调

目标：先在历史 K 线（feather）上训练出可用策略，再在**更新后的数据或同一分布上**从 checkpoint **续训**（微调），最后将新权重交给 `RlSarStrategy` 推理。**梯度更新仅在离线 `train_ppo` 中执行**；Freqtrade 策略进程内不做 `learn`（若需盘中在线学习，应单独起 learner 进程，不在本模块范围内）。

1. **预训练**：复制并编辑 `rl_agent/training/config.example.yaml`，执行：
   ```bash
   export PYTHONPATH=.
   python -m rl_agent.training.train_ppo --config rl_agent/training/config.yaml
   ```
   得到 `rl_agent/training/checkpoints/ppo_futures_final.zip`（及可选 `vec_normalize.pkl`）。
2. **（可选）更新数据**：纸面/实盘后可用 `freqtrade download-data` 延长本地 feather，或替换 `data` 时段；保持与预训练一致的 `data.pairs`、`decision_timeframe`、`candle_timeframe` 及 `env` 中与观测/动作空间相关的字段。
3. **续训微调**：复制 `rl_agent/training/config.finetune.example.yaml` 为 `config.finetune.yaml`，将 `training.resume_path` 指向上一步的 `ppo_futures_final.zip`，按需调低 `learning_rate`、减小 `total_timesteps`。执行：
   ```bash
   export PYTHONPATH=.
   python -m rl_agent.training.train_ppo --config rl_agent/training/config.finetune.yaml
   ```
   从 checkpoint 加载时会使用 `learn(reset_num_timesteps=False)`，与 SB3 续训语义一致。
4. **部署**：在 RL 控制台或 `control.json` 中将 `rl_model_path` 指向新的 `ppo_futures_final.zip`（或你保存的 epoch 文件）。

**可选审计**：在控制台填写「续训审计日志」路径（`rl_finetune_log_path`），`RlSarStrategy` 在每次有效观测节拍向该 JSONL 追加一行元数据（时间、品种、周期、`obs_shape` 等，**不含**完整观测向量），便于对照实盘与后续扩展。

## 观测空间形状

- 展平后的 K 线窗口特征：长度 `window * n_features`；`n_features` 为每根 K 线所有品种特征列数（默认每品种 OHLCV，若 `include_indicators` 则增加 `ema_20`、`atr_14`）。
- 账户尾部：`2 * n_pairs + 2`（每品种 side + 保证金占比；全局 `log(equity/initial)`、`refill_count/100`）。

## 动作空间

- **discrete（默认）**：`MultiDiscrete([4, n_pairs, leverage_bins, limit_bins])`：`intent`（noop / 开多 / 开空 / 平）、`pair_id`、`leverage_bin`；Level B 下最后一维为限价位相对 ATR 的档位。
- **continuous_bracket**（`env.action_kind`）：`Box(-1, 1, shape=(3 * n_pairs,))`，按品种展平 `[position, tp_head, sl_head]`。单品种训练时 `n_pairs=1` → 三维动作；扩品种时维数线性增长，解析顺序不变。仅 `execution_model=level_a`；详见 `rl_agent/config.py` 中 `continuous_bracket_flat_dim` 与 `EnvConfig` 字段说明。

## RL 控制台（网页）

与 Freqtrade 并行运行：策略 `RlSarStrategy` 将 K 线、日志、钱包与持仓写入 `user_data/rl_dashboard/state.json`，并读取 `control.json` 以启停代理与覆盖模型路径。

1. 依赖已包含在 `rl_agent/requirements-rl.txt`；若只曾装过旧版控制台，可：

```bash
pip install -r rl_agent/requirements-rl.txt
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
