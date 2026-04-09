# VN-Freq：強化學習交易 Agent 模組實作計畫

本文描述在現有 **Freqtrade + 幣安 USDT-M 黃金永續** 架構下，新增 **Gymnasium 環境、RL Agent、序列/CNN 特徵** 與 **限價／止損／止盈參數化決策** 的分階段計畫。範圍以可驗證、可回測、可逐步上線為原則。

---

## 1. 目標與非目標

### 1.1 目標

- 建立可重複實驗的 **RL 訓練管線**（離線為主），並能與 **Freqtrade 策略介面**對接。
- **觀測（State）**：以 K 線窗口為主，可選擇併入 SAR、EMA、ATR 等指標；支援 **1D-CNN / MLP** 等輸入格式（後續可換 Transformer 等較重模型）。
- **動作（Action）**：在合理約束下輸出與交易相關的決策，例如：方向（多/空/觀望）、**限價相對現價的偏移**（以 ATR 倍數或 tick 離散化）、**止損／止盈**（相對價格或 RR 比）、必要時 **平倉／換手** 信號。
- **持續運行**：訓練與推論分離；實盤／模擬盤仍由 `freqtrade trade` 常駐，策略每根 K 線讀取模型輸出（與現有 `systemd`/啟動腳本相容）。

### 1.2 非目標（第一版不做或僅預留接口）

- 不保證獲利；不以「未建模滑點／資金費／限價成交」的假設作為唯一驗證。
- 第一版不強求完整 **訂單簿微觀結構** 與 Level2 模擬。
- 不將大型外掛微服務列為必選（可列為未來擴展）。

---

## 2. 約束與假設

- **交易執行層**仍以 Freqtrade 為準：期貨、隔離保證金、精度、最小名義等須符合交易所與 Freqtrade 行為。
- **限價成交**在回測中與實盤差異大；計畫中需單獨列出「成交模型」里程碑（見第 6.3 節與第 11 節風險）。
- Python 版本與依賴須與根目錄 `requirements.txt` 可並存；RL 額外套件建議在既有 Conda 環境 **`vn_freq`** 中安裝：終端先執行 **`conda activate vn_freq`** 切換至該環境，再執行 `pip install -r rl_agent/requirements-rl.txt`，避免將其合入根 `requirements.txt` 與 Starlette 釘選衝突（與 Freqtrade 共用同一環境，無需另建 conda 環境）。

### 2.1 Conda 與 `vn_freq` 操作要點（與主專案一致）

| 場景 | 建議做法 |
|------|----------|
| **進入環境** | `conda activate vn_freq`；結束工作可 `conda deactivate`。 |
| **首次建立環境** | 使用倉庫根目錄 [`setup_env.sh`](../setup_env.sh)（Linux/macOS）、[`setup_env.cmd`](../setup_env.cmd)（Windows）或 [`setup_debian.sh`](../setup_debian.sh)；預設環境名 **`vn_freq`**（可透過 `VN_FREQ_CONDA_ENV` 覆寫）。 |
| **安裝 RL 依賴** | 在已激活的 `vn_freq` 中：`pip install -r rl_agent/requirements-rl.txt`。或一鍵安裝主依賴時附帶 RL：`VN_FREQ_INSTALL_RL=1 ./setup_env.sh`（[`setup_debian.sh`](../setup_debian.sh) 同樣支援；Windows 下於 **cmd** 執行 `set VN_FREQ_INSTALL_RL=1` 後再跑 [`setup_env.cmd`](../setup_env.cmd) 亦可）。未使用該變數時，於 **Anaconda Prompt** 中 `conda activate vn_freq` 後手動 `pip install -r` 即可。 |
| **不激活而單次執行** | `conda run -n vn_freq python -m rl_agent.training.train_ppo --config ...`（適合腳本／CI）。 |
| **訓練腳本** | 在倉庫根目錄設定 `PYTHONPATH=.`（或安裝為可編輯套件），詳見 [`rl_agent/README.md`](../rl_agent/README.md)。 |
| **常駐交易** | [`start_bot.sh`](../start_bot.sh) 使用 `conda run -n vn_freq`，**無需**手動 `activate`；RL 訓練與機器人共用同一環境名時，依賴版本一致。 |

更完整的安裝與「強化學習（可選）」說明見根目錄 [`readme.md`](../readme.md)。

---

## 3. 架構總覽

```mermaid
flowchart TB
  subgraph offline [離線訓練]
    Data[K線與指標資料]
    Env[Gymnasium Env]
    Agent[RL Agent]
    Model[特徵提取 CNN 或 MLP]
    Data --> Env
    Env --> Model
    Model --> Agent
    Agent --> Policy[策略權重或匯出模型]
  end
  subgraph online [線上推論]
    FT[Freqtrade Strategy]
    Policy --> FT
    FT --> Exec[下單與風控]
  end
```

- **離線**：歷史 OHLCV + 指標 → Gym `step/reset` → 獎勵設計（PnL、回撤懲罰、手續費等）→ 儲存模型。
- **線上**：策略載入模型 → 每根 K 線 `forward` → 將連續/離散動作 **映射** 為 Freqtrade 允許的入場價、止損、`custom_stoploss`、出場條件等。

---

## 4. 技術選型（建議）

| 層級 | 選項 | 說明 |
|------|------|------|
| 環境 API | **Gymnasium** | Gym 官方後繼，與 SB3 等生態相容 |
| RL 演算法（首選） | **Stable-Baselines3** | PPO/SAC 等；離散+連續動作可依版本選演算法 |
| 深度學習 | **PyTorch** | 與自訂 CNN 頭部相容 |
| 與 Freqtrade 整合 | **路線 A**：自管 PyTorch 策略類別載入模型；**路線 B**：調研 **FreqAI RL**（見下方參考） | 路線 A 掌控度高；路線 B 需對齊 FreqAI 版本與資料管線 |

本倉 Freqtrade 上游文檔可參考（僅閱讀、不修改上游）：

- `freqtrade-2026.2/docs/freqai-reinforcement-learning.md`
- `freqtrade-2026.2/docs/freqai.md`

---

## 5. 模組邊界與檔案佈局（建議）

於 **VN-Freq 根目錄**（非 `freqtrade-2026.2` 內核）新增，例如：

```
rl_agent/
  __init__.py
  config.py       # EnvConfig 等
  data/           # feather 載入、多品種對齊、datasets、synthetic、指標
  envs/           # Gymnasium 環境：狀態、動作、獎勵、reset/step
  baseline/       # 非 RL 對照（如隨機策略）
  models/         # SB3 BaseFeaturesExtractor 等（可選）
  training/       # train_ppo、config 範例、checkpoint
  inference/      # checkpoint 載入說明
  requirements-rl.txt
  README.md
user_data/strategies/
  RlSarStrategy.py  # 骨架：載入 SB3 模型（完整映射見 M5/M7）
tests/
  test_rl_env_reset_step.py  # 合成資料測試
```

此佈局便於 **Git 忽略** `rl_agent/training/checkpoints/` 等大檔。

---

## 6. 模擬交易 Environment 構建（Gymnasium）

目標是實作一個 **與 Freqtrade 邏輯相容、但可快速迭代** 的離線模擬器；第一版不必複製交易所每一項規則，但必須在文件中**明確假設**，避免與實盤落差被誤解為「策略失效」。

### 6.0 術語與時間粒度（避免與「訓練 epoch」混淆）

| 概念 | 建議稱呼 | 說明 |
|------|----------|------|
| 每隔固定時間（例如 **每分鐘**）觀察一次並呼叫 `step()` | **時間步（step）**、**一根 K 線** | 對應 `timeframe=1m` 時，每步推進 1 根 1 分鐘 K 線；亦可配置為 5m 等，需與資料一致。 |
| 從 `reset()` 到 `terminated`／`truncated` 的一段軌跡 | **Episode** | 單次模式中「資金歸零即結束」即一個 episode 結束；循環模式見 §6.8。 |
| 深度學習訓練中「掃完整份資料／多個 batch 的一輪」 | **Epoch**（訓練迴圈） | **勿**與「每分鐘一步」混用；程式與文檔中建議用 `timestep`／`bar_index` 表示環境時間步。 |

### 6.1 核心組件

| 組件 | 說明 |
|------|------|
| **時間索引** | 以固定 `timeframe`（如 **1m** 或 5m）推進；`step()` 每步前進 1 根 K 線（或若干根，需固定並可配置）。 |
| **行情序列** | 預載入歷史 OHLCV（來源：`user_data/data/...` 或由腳本匯出）；可預先計算 SAR/EMA/ATR 作為特徵欄位。 |
| **初始資金與交易對** | 環境可配置 **初始模擬權益**、**一個或多個交易對白名單**；智能體僅在白名單內選擇品種下單（見 §6.5）。 |
| **帳戶狀態** | 現金／保證金／未實現損益／持倉方向與數量／平均開倉價；期貨需記錄 **槓桿、隔離保證金規則的簡化版**；**槓桿**可作為動作的一部分或每品種上限內的離散／連續參數（見 §9.2）。 |
| **訂單與成交** | 至少支援：**市價** 或 **下一根 K 線內按規則成交的限價**；第一版可用「單一掛單隊列 + 下根 open 觸價即成交」等簡化規則。 |
| **Episode 邊界** | `reset()`：隨機起點或滑動窗口起點，保證剩餘長度 ≥ 最小訓練長度；`terminated`：依 **運行模式**（§6.8）為資金歸零、達最大步數、或資料用盡。 |

### 6.2 `reset()` / `step(action)` 語義（建議）

- **`reset()`**  
  - 回傳初始 `observation`（最後 \(N\) 根特徵向量或張量）。  
  - 重置帳戶與掛單狀態；可選 `seed` 保證可重現。

- **`step(action)`**  
  1. 將 `action` 解碼為「意圖」：**可選擇動作或不動作（noop）**；開多/開空/平倉/調整限價單/掛止損止盈／**槓桿倍數**（依動作空間定義）。若支援 **單步多筆意圖**，見 §6.6。  
  2. 依 **成交模型** 更新持倉與現金；**每一筆成交或平倉**依 maker/taker 扣除 **手續費**（見 §6.7）。  
  3. 時間前進；計算 **reward**（見第 7 節；循環模式衰減見 §6.8、§7.5）。  
  4. 回傳 `(obs', reward, terminated, truncated, info)`；`info` 建議含本步實現損益、**各筆手續費**、是否成交、持倉快照，便於除錯與記錄。

### 6.3 成交與持倉模型（由簡入繁）

**Level A（建議先做）— 市價近似**

- 進場：以 **當根或下一根** 的 `open` 或 `close` 成交（需固定一種並寫死）。  
- 手續費：按 **名義價值 × 費率**；**開倉與平倉各計一次**（見 §6.7 與交易所 maker/taker 區分）。  
- 優點：易除錯、訓練穩定；缺點：與「限價 RL」目標有 gap。

**Level B— 限價與部分成交**

- Agent 給出相對 **上一根 K 線收盤** 的限價偏移（離散檔位對應約 **[-2, +2] 倍 ATR**）；掛單自 **下一根 K 起** 才可撮合；若某根 K 線的 **high/low 區間** 涵蓋該限價則 **maker** 成交（第一版不做部分成交，全成或不成）；未成交則每根 **TTL−1**，歸零則撤單並退還凍結保證金。  
- 平倉仍可用下一根 **open** 的 **taker** 近似（與 Level A 一致）。  
- 可選：滑點（±若干 tick）。

**Level C— 期貨特化**

- 強平價格粗略檢查、資金費率按固定週期從權益扣除（或簡化為按持倉時間扣費）。  
- 與實盤一致度越高，實作成本越高；應與里程碑掛鉤（見第 10 節）。

### 6.4 與 Freqtrade 資料對齊

- 使用與實盤相同的 **交易對格式**（如 `XAU/USDT:USDT`）與 **timeframe**，避免特徵分佈不一致。  
- 指標（SAR 等）建議 **同一套參數** 在環境預計算與之後 Freqtrade 策略中保持一致，否則 sim-to-real 落差會放大。

### 6.5 初始資金、多交易對與槓桿（配置級）

- **初始模擬金額**：在 `reset()`（或循環模式每次「充值」）時寫入；作為權益與保證金計算基準。  
- **交易對白名單**：配置一個或多個合約；觀測空間需固定維度（例如共享全局特徵 + 每品種一塊特徵，或展平向量），並在文檔中寫明 **形狀與順序**。  
- **槓桿倍數**：作為動作的一部分，或在環境內對每品種設 **上下限** 後由智能體在範圍內選擇；**名義價值、所需保證金、強平價** 須與槓桿一致，否則模擬與實盤脫節。

### 6.6 每步單一動作或多個動作

- **最小方案**：每個時間步只允許 **一個** 聚合動作（含 noop），多品種透過「選品種 + 單筆意圖」完成。  
- **擴展方案**：每步輸出 **動作列表**（可設上限 `K` 筆），每筆含品種、方向、開／平、限價、止盈止損、槓桿等；環境以 **固定順序或優先級** 撮合，**每筆下單或平倉成交均單獨扣除手續費**，並在 `info` 中逐筆記錄以便對帳。  
- 多動作會放大動作空間與實作複雜度，建議在 **M2 單動作跑通後** 再引入。

### 6.7 手續費模型（幣安／OKX USDT 本位合約參考）

以下為 **一般散戶／基礎費率檔** 常見數值，**實際費率以交易所當時費率頁、VIP、活動為準**，實作時應以 **可配置參數**（如 `maker_fee_bps`、`taker_fee_bps`）寫入配置，而非寫死。

| 交易所 | Maker（掛單） | Taker（吃單） | 備註 |
|--------|----------------|----------------|------|
| **Binance USDⓈ-M 合約**（一般 VIP 檔） | **0.02%** | **0.05%** | 使用 BNB 抵扣等可再減免，模擬器可選是否模擬。 |
| **OKX USDT 永續**（如 Lv.1 等基礎檔） | **0.02%** | **0.05%** | 更高 VIP／持倉 OKB 等可降費。 |

**計算方式（與兩家公開說明一致的一般形式）**：  
手續費 ≈ **成交名義價值 × 對應費率**；依訂單實際為 **maker 或 taker** 選用費率。**開倉成交與平倉成交各計一次**；若一個時間步內有多筆成交，則 **逐筆** 計費。

**第一版可僅實作交易手續費**；下列項目若未建模，須在文檔與實驗結論中註明，避免回測過度樂觀：

- **資金費率（Funding）**：永續合約持倉按週期結算，與「交易手續費」不同。  
- **強平**：交易所通常對強平按 **taker 檔** 等規則另行收費，細則依平台更新。

### 6.8 運行模式：單次終止 vs 循環充值

| 模式 | 行為 | `terminated`／`reset` 建議 |
|------|------|---------------------------|
| **單次模式** | 初始模擬金額 **耗盡**（或低於最小可交易名義）時，**整段過程中止**，**不**自動充值。 | `terminated=True`，episode 結束。 |
| **循環模式** | 權益耗盡視為 **一個 episode 結束**；環境 **自動將權益恢復為初始模擬金額**（類似帶「充值」的 `reset`），智能體繼續訓練；可維護 **充值次數／episode 索引**。 | 每次充值後重新 `reset` 帳戶狀態，時間索引是否一併重置依實驗設計選定（需文件化）。 |

**循環模式下的獎勵衰減**：可對本 episode 內的 `reward` 乘以 **可配置衰減係數**，例如 `ρ^refill_count` 或 `ρ^episode_index`（`ρ∈(0,1]` 可配置）。**注意**：若衰減過強或與權益設計不當，可能誘發「刻意快速輸光以進入高折扣段落」等畸形策略，宜搭配 **以權益曲線為主的獎勵**、episode 長度約束或實驗對照（見 §7.5）。

### 6.9 訓練中斷點與權重保存／恢復（Checkpoint）

- **需求**：每次訓練結束（或按固定步數）保存 **策略／價值網路權重**；下次啟動可 **載入既有權重** 再繼續訓練或僅推論。  
- **Stable-Baselines3**：典型流程為 `model.save(path)`、`PPO.load(path, env=env)`（或所用演算法對應 API）。  
- **建議配置項**：`checkpoint_dir`、`run_id`、是否從 **latest** 或指定步數 **resume**；若使用 **`VecNormalize`** 等對觀測／獎勵做統計標準化，須 **與模型一併保存／載入** 該統計，否則分佈不一致會導致行為異常。  
- **目錄**：與 §5 節 `rl_agent/training/checkpoints/` 對齊；大檔維持 **Git 忽略**。

---

## 7. Reward 設計

### 7.1 設計目標

- 與優化目標一致：通常為 **風險調整後收益** 或 **長期權益成長**，而非單步猜漲跌。  
- 尺度穩定：避免獎勵數量級飄移導致梯度爆炸／無法收斂（見第 8 節）。

### 7.2 可分解獎勵項（常見組合）

可寫成加權和 \(r_t = \sum_k w_k r_{k,t}\)，係數需實驗與歸一化：

| 項 | 含義 | 備註 |
|----|------|------|
| **權益變化** | \(\Delta\) 淨值 或 本步已實現+未實現變化 | 最直觀；需扣手續費 |
| **對數收益** | \(\Delta \log(\text{equity})\) | 尺度較溫和 |
| **稀疏平倉獎勵** | 僅平倉時給與該筆 PnL 成比例的分數 | 與交易頻率脫鉤需額外正則 |
| **交易懲罰** | 每開倉一次扣小常數 | 抑制過度交易 |
| **回撤懲罰** | 超過歷史峰值一定回撤則負獎勵 | 與期貨風控一致 |
| **曝險懲罰** | 持倉過大或接近強平 | 需要簡化強平模型 |
| **無動作小懲罰／獎勵** | 依是否希望鼓勵觀望而定 | 依策略目標調整 |

### 7.3 稠密獎勵 vs 稀疏獎勵

- **稠密**：每步都有 \(r_t\)（例如權益變化），學習信號多，但易引入噪聲與「抖動交易」。  
- **稀疏**：主要在平倉給獎勵，學習較慢，常需 **輔助稠密項** 或 **curriculum**（先簡化環境再加大難度）。

### 7.4 歸一化與裁剪

- 對 \(r_t\) 做 **rolling 標準化** 或 **clip 到 \([-R_{\max}, R_{\max}]\)**，並記錄統計量以便線上推論時一致化（若線上也用同尺度）。  
- 避免單次巨額盈虧支配整段 episode 梯度（可對單步獎勵設上限）。

### 7.5 與循環模式（§6.8）的銜接

- 若在 **循環充值** 後對獎勵乘以衰減，建議在實驗中同時記錄 **未衰減的原始權益變化**（寫入 `info` 或 side log），以便評估策略真實盈虧與「為迎合衰減係數」的行為是否偏離。  
- 衰減係數與 **權益變化、回撤懲罰** 等項的權重需一併調參，避免唯一可學信號被衰減扭曲。

---

## 8. 梯度與訓練實現（Gradient）

### 8.1 在 RL 裡「梯度」優化的是什麼？

- 標準 **策略梯度 / Actor-Critic** 類方法（如 **PPO、SAC**）中，神經網路參數 \(\theta\) 的更新來自 **策略損失或價值損失** 對 \(\theta\) 的梯度；**環境轉移**通常視為 **不可微**（離散成交、持倉跳躍），因此 **不對環境做反向傳播**，而是對 **採樣到的軌跡** 用估計器（如 advantage）更新策略。  
- 換句話說：**梯度是「策略網路／價值網路」上的反向傳播**，不是對「模擬器每一步」求導得到解析梯度（除非另行建立可微近似環境，本計畫不列為首選）。

### 8.2 與 PyTorch / Stable-Baselines3 的接線

- **SB3** 內建 PPO/SAC 等，使用 **PyTorch** `autograd` 計算梯度；訓練迴圈由演算法負責，無需手寫 `loss.backward()`（除非自訂演算法）。  
- 自訂 **CNN 特徵提取器** 時，可繼承 SB3 的 `BaseFeaturesExtractor`，在 `forward` 中返回特徵向量，**與 policy head 一併被反向傳播**。

### 8.3 CNN / MLP 特徵與梯度流

- 輸入為形狀 `[batch, C, L]` 的 K 線窗口時，**卷積／全連接層參數**會收到來自 **策略損失** 的梯度；  
- 需確認 **觀測張量 dtype 為 float32**、無 NaN，並對輸入做與訓練一致的 **標準化**（重要，否則梯度不穩）。

### 8.4 若希望「端到端可微」的例外方向（可選、進階）

- 少數研究以 **可微分近似** 的成交或持倉更新（例如連續放鬆的訂單執行），使損失可經環境近似傳回；實作與驗證成本高，建議列為 **獨立研究項**，不作為 VN-Freq 第一版交付。

### 8.5 實務檢查清單

- [ ] 訓練時固定 `torch` 與 SB3 版本；記錄 `seed` 與 `n_envs`。  
- [ ] 監控 **policy loss、value loss、approx kl、clip fraction**（PPO）是否異常。  
- [ ] 定期用 **固定策略網路** 在模擬環境跑 rollouts，確認獎勵尺度合理。

---

## 9. 狀態、動作（精簡索引）

### 9.1 狀態（示例）

- 窗口長度 \(N\)（如 64～256 根）× 特徵維度：OHLCV、SAR、EMA、ATR、成交量變化等。  
- CNN：形狀可為 `[batch, channels, seq]`，channels = 多指標堆疊。

### 9.1a 觀測層與 RL 控制台（已落地摘要）

- **決策間隔** `decision_timeframe`：每次觀察並輸出 action 的時間粒度（建議與 Freqtrade 策略主 `timeframe` 一致）。  
- **每品種盤口週期** `pair_settings[pair].candle_timeframe`：該品種觀測用 K 線週期（寫入控制台與 state；**多週期實盤**需後續以 informative 時間框在策略內拉取對齊，目前仍以策略主週期 OHLCV 計算指標）。  
- **指標勾選**：`rsi_14`、`ema_20`、`atr_14`、`sar` → DataFrame 列 `rl__*`，主圖疊加 SAR／EMA，RSI 單獨子圖；特徵與 OHLCV 一併進 **z-score 窗口矩陣**（[`rl_agent/observation/layer.py`](../rl_agent/observation/layer.py) 與 [`user_data/strategies/rl_indicators.py`](../user_data/strategies/rl_indicators.py) 列名對齊）。  
- **交易對**：自 `user_data/config.json` 的 `exchange.pair_whitelist` 載入列表，控制台 **多選最多 5**；K 線主圖跟隨 **已選列表第一個** 品種（與當前 `populate_indicators` 回調品種一致時更新，其餘品種回調保留上一主圖數據）。

### 9.2 動作（建議分階段）

- **Phase 1**：離散動作 {觀望, 做多, 做空, 平倉} + 固定規則的止損（如 ATR 倍數寫死在映射層）；可選 **槓桿** 為離散檔位或固定上限內幾檔。  
- **Phase 2**：增加 **限價偏移**（離散檔位：如 \(-2,-1,0,+1,+2\) × ATR）。  
- **Phase 3**：**止損／止盈** 以離散 RR 或連續變數 + 裁剪（clip）到交易所可接受範圍；**槓桿** 與多品種選擇併入時，注意動作空間與 **PPO／分層策略** 等實作選型（見 §6.6）。

---

## 10. 分階段里程碑

| 階段 | 交付物 | 驗收標準 |
|------|--------|----------|
| M0 | 本計畫文件 + 依賴與環境說明（**共通 `vn_freq`** + `requirements-rl.txt` 分檔） | 團隊對範圍、conda 流程與風險達成共識 |
| M1 | 歷史資料管線：從已下載 `user_data/data/...` 讀取並對齊時間 | 可固定 pair/timeframe 載入矩陣 |
| M2 | Gymnasium `Env`：reset/step、簡化成交（市價或延後成交） | 隨機 seed 可重現 episode |
| M3 | 固定規則 baseline（非 RL） | 與 RL 對照獎勵尺度 |
| M4 | SB3 + 小型 MLP 或 1D-CNN policy；**checkpoint 保存／載入**（§6.9） | 訓練 loss／回報曲線可記錄；中斷後可續訓 |
| M5 | **映射層**：動作 → Freqtrade 策略信號（含期貨方向） | 回測可跑通（即使表現一般） |
| M6 | 限價與止損映射 + **簡化限價成交假設** | 文件說明假設與限制 |
| M7 | 與現有 `SarStrategy` 指標對齊實驗（SAR 作特徵或 mask） | 消融實驗記錄 |
| M8 | 實盤／dry_run 接線與監控（沿用 `api_server`、可選擴充監控頁） | 僅小資金或 dry_run |

---

## 11. 風險與緩解

| 風險 | 緩解 |
|------|------|
| 回測限價成交過於樂觀 | 保守成交規則、滑點參數、分階段引入訂單延遲 |
| 過擬合 | 走勢外樣本驗證、簡化動作空間、正則化與早停 |
| 依賴衝突 | 在 **`vn_freq`** 中以 `pip install -r rl_agent/requirements-rl.txt` 安裝 RL 依賴；與主 `requirements.txt` 分檔 |
| 運維與常駐 | 沿用 `systemd`/既有啟動腳本；模型熱更新列為後續 |

---

## 12. 與現有專案的關係

- **策略**：可在 `user_data/strategies/` 新增 RL 策略類，與現有 `SarStrategy` 並存，於 `config.json` 切換 `strategy`。
- **監控**：現有 `sar-monitor.html` 可後續擴充顯示「模型版本／最近一次推理動作」（非本計畫必交付）。
- **文檔**：本文件路徑為 `docs/RL_AGENT_MODULE_PLAN.md`；根目錄 [`readme.md`](../readme.md) 已含「強化學習（可選）」與 `vn_freq`／`conda activate` 說明，並鏈接 [`rl_agent/README.md`](../rl_agent/README.md)。

---

## 13. 下一步（執行層）

1. 主軸採 **路線 A（自管 PyTorch + SB3）** 時：在 **`vn_freq`** 中安裝 RL 依賴（§2、§2.1），下載 K 線後執行 `python -m rl_agent.training.train_ppo`。  
2. 若需調研 **路線 B（FreqAI RL）**，對齊 `freqtrade-2026.2/docs/freqai-reinforcement-learning.md` 與本倉 Freqtrade 版本。  
3. **M1–M5** 已具可運行骨架（資料管線、`FuturesPortfolioEnv`、baseline、PPO+checkpoint、`RlSarStrategy` 骨架）；後續優先 **M6–M8**（限價成交、SAR 對齊、dry_run 深化）。  
4. 環境操作不熟練時，優先查 §2.1 與根目錄 `readme.md`。

---

*文件版本：0.4 · 新增 §2.1（`vn_freq`／`conda activate`／`conda run`／`VN_FREQ_INSTALL_RL`）、§5 與倉庫實際目錄對齊、M0/M13 更新、§12 文檔鏈接 · 其餘：時間步／episode、手續費、單次／循環模式、checkpoint 等見 0.3 版說明。*
