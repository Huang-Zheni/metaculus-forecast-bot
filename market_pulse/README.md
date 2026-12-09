# Market Pulse 模組

Metaculus 每季的 Market Pulse Challenge（約 $7,500，bot 帳號可領獎）。與主賽共用**同一個 bot 帳號**（`METACULUS_TOKEN`）與 OpenRouter 金鑰，但程式、workflow、狀態檔、紀錄都獨立，**沒有改動任何核心檔案**。

## 比賽重點（2026-12-08 查證）

- 題目是**數值題組**：每組 6 個雙週期間的子題，錯開開放（約期間開始前一週開），**期間開始的週一 03:00–04:00 UTC 截止**。
- **spot scoring**：只算每個子題 `spot_scoring_time`（通常等於截止時間，偶爾提早，例如 HY OAS 的「wider range」子題提早到週五 13:00 UTC）那一刻還有效的預測。中間更新幾次都不影響分數，**最後一次更新用上最新資訊**才是重點。
- 總分是各題 peer score 加總，獎金跟總分平方成正比；總分是負的就沒有獎金。每人只能報名一次（bot 或人類二選一）。
- **注意**：bot 帳號透過 API（包括官方 SDK）看到的 Market Pulse 題組，**resolution criteria 是空的、resolution 是 null**。所以本模組用題目標題判斷題型，回測時的結算值則自己從市場資料計算（已和 26Q4 的 29 個官方結算值比對過，全部一致）。

## 題型與方法

| 題型 | 例子 | 方法（不用 LLM） |
|---|---|---|
| spread | 原油 − S&P 期貨、NVDA − AAPL | 兩資產**聯合** filtered historical simulation：EWMA 標準化殘差做 block bootstrap（保留肥尾、相關性、短期波動群聚），波動度混合 EWMA、一年實現波動和隱含波動率（VIX/VXN/OVX/GVZ，乘 0.85 扣掉變異數風險溢酬）。已實現的部分（P0 之後，包括週日晚上的期貨盤）直接鎖定；財報日有跳躍，日期不明時依機率加入 |
| level | 10Y 殖利率、HY OAS | 對 FRED 日變動做 FHS；10Y 用 ^TNX 即時價補上 FRED 的延遲 |
| vixmax | VIX 雙週盤中最高 | 1990 年以來的 VIX 類比樣本：依目前水準和 20 日趨勢做核加權，期間最高值除以起點收盤 |
| other | EPS、營收、財測 | **每個題組只做一次** LLM 研究 + 預測（同一個 JSON 回答所有子題，彼此一致），百分位數平均 |

## 更新策略（scheduler.py）

每 30 分鐘跑一次。量化模型重算不花錢，每次都重算，但只在以下情況才送出：
1. 還沒預測過
2. 距離 spot time 12 小時內，而且輸入資料有變（新收盤、即時價、波動度）
3. 預測移動超過自身 10–90% 寬度的 10%，或是預測已超過 24 小時沒更新

LLM 題組：開放時預測一次；spot 前 36 小時內、且距離上次超過 18 小時，再更新一次。每次 run 的 LLM 費用上限是 $3。
同一題組要送出的子題，**用一個 API 請求一次送出**。

## 回測（25Q2–26Q4 共 7 季、279 個已結算子題；只用 spot 前 30 分鐘以前的資料）

| 題型 | n | 相對均勻分布 | 80% 區間覆蓋率 | 和社群預測（CP）比 |
|---|---|---|---|---|
| level（殖利率、利差） | 69 | +72 | 83% | **+7.6**（勝過群眾） |
| vixmax | 40 | +53 | 70% | **+23.7**（勝過群眾） |
| spread（寬度 ×1.1） | 170 | 約 +12 | 約 79% | 約 −1（打平） |

- CP 是指計分那一刻社群預測的四分位數，從網站讀取，共 261 個子題（`tests/fixtures/market_pulse_cp.json`）。peer score 是跟所有參賽者比，CP 是很好的代理指標。
- 寬度：26Q2–26Q4 偏好 1.25–1.4，更早的 4 季偏好 0.9–1.0；7 季合併最佳約 1.0–1.1，所以取 1.1。只看最近 3 季調出來的 1.3 是過度擬合。
- 混合 CP：報酬差混合 25–50% 在前後兩期都穩定；其他題型混合反而變差。**但 bot 帳號的 API 看不到 CP**，所以這個設定目前不會生效。

## 執行

```bash
uv run python run_market_pulse.py --dry-run                     # 只算不送
uv run python run_market_pulse.py --backtest --tune --tournament market-pulse-26q4,market-pulse-26q3
uv run python run_market_pulse.py --verify-resolutions          # 結算公式 vs 官方結算值
uv run python run_market_pulse.py --dry-run --fixture tests/fixtures/market_pulse_26q4.json --now 2026-12-03T12:00:00Z
uv run pytest -q tests/test_market_pulse.py                     # 離線測試
```

GitHub Actions（`.github/workflows/market_pulse.yaml`）：
- 推送到 `feature/market-pulse`：跑測試、結算公式比對、回測、dry-run，**不會送出**。
- 合併到 main 之後：Actions → Market Pulse → Run workflow → `mode=loop`，之後每次 run 結束前會自動接續下一次。
- 停止：把 `MP_ENABLED` 改成 `false`，再取消正在跑的 run。

## 可調參數（GitHub Variables）

| 變數 | 預設 | 說明 |
|---|---|---|
| `MP_ENABLED` | （未設＝啟用） | 設成 `false` 就暫停（跟主賽的 `BOT_PAUSED` 同一種做法） |
| `MP_TOURNAMENTS` | `auto` | 自動找出所有還沒結束的 Market Pulse 賽事（27Q1 一開放就會接上），也可以手動填 slug |
| `MP_LLM_ENABLED` | `true` | 財報類題組要不要用 LLM |
| `MP_MAX_RUN_COST_USD` | `3` | 每次 run 的 LLM 費用上限 |
| `MP_EARNINGS_DATES` | （空） | 手動指定財報日，例如 `NVDA:2027-02-24,AAPL:2027-01-28`；沒填就用研究模型每天查一次 |
| `MP_WIDTH_SPREAD` / `MP_WIDTH_LEVEL` / `MP_WIDTH_VIXMAX` | 1.1 / 1.0 / 1.0 | 分布寬度倍數 |
| `MP_CP_BLEND_SPREAD` / `_LEVEL` / `_VIXMAX` | 0.3 / 0 / 0 | 與 CP 的混合權重（bot 看得到 CP 時才會生效） |
| `MP_FINAL_WINDOW_H` | `12` | spot 前幾小時內有新資料就一定更新 |
