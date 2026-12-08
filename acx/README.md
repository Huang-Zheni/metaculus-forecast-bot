# ACX × Metaculus 2027 預測大賽模組

用同一個 bot 帳號、同一套辯論流程參加 ACX 2027。所有程式都在 `acx/` 資料夾，加上 `.github/workflows/acx2027.yaml` 和 `.github/scripts/acx_restore_state.sh`；**共用核心（`debate_bot.py`、`prompts.py`、`validation.py`、`run_bot.py`、`config.py`、既有 workflow）一行都沒改**，只是被繼承或引用。

## 比賽規則重點（2026-12-08 查證）

- 2027 年是第五屆，預測者獎金池 $10,000，約 35 題，「2027 年初」開賽。
- AI 預測機器人可以參加、可以領獎；Metaculus 會在每一題發布自己的 AI 預測。
- **排名由拍照截止那一刻的預測決定**，之後的更新只影響網站排行榜（2026 年規則）。
- 2027 年的 tournament slug、開賽日、拍照截止時間**還沒公布**。往年：slug `ACX2025`／`ACX2026`；截止 1/21（2024）、1/31（2025）、1/17 23:59 太平洋時間（2026）。

## 運作方式

1. workflow 每小時檢查一次 `ACX_TOURNAMENT`；開賽前只呼叫一次 API，不花 LLM 費用。
2. 一看到題目就預測所有還沒預測過的題目，並提交（預測 + 私人推理留言）。
3. 每一輪之後重新抓題，確認**每一題都有提交**（以 Metaculus API 的 `already_forecasted` 為準）。
4. 結果寫成預測清單（`logs/acx/report.md`，存到 `bot-logs` 分支），並留言到 repo 的 issue「ACX 2027 預測清單（機器人自動更新）」：GitHub 會寄 email 通知你。
5. 截止前 72 小時內：每 20 分鐘檢查一次；有缺題就每 6 小時發一次警告，且「失敗太多次已放棄」的題目也會用簡化模式強制重試。
6. 截止前 48 小時：發一次**最終預測清單**。
7. 截止之後不再預測；`ACX_ACTIVE_UNTIL`（預設 2027-03-01）之後整個 workflow 停止接力。

## 跟主賽機器人的差別（長期題調整）

| 項目 | 主賽 | ACX |
|---|---|---|
| 每題辯論鏈 | 3 | **4**（`ACX_N_CHAINS`）：兩個模型各當 2 次預測者 |
| 每條鏈的批評/修正輪數 | 1 | 1（`ACX_DEBATE_ROUNDS`；設成 2 會多一輪「校準審查」，成本約 +60%） |
| 模型分工 | 固定 | 單數鏈和雙數鏈**互換**預測者/批評者模型，形成 2 個模型的集成 |
| prompt | 一般 | 先寫參考類別和**基本比率**、至少 2 個**歷史類比**、現狀維持 12 個月的機率，最後才用近期新聞微調；明講「預測鎖定一整年、不能更新」 |
| 搜尋 | 最新新聞為主 | 先找歷史資料和基本比率，新聞放最後；AskNews 標註「長期題請輕放」 |
| 極端值門檻 | <5% 或 >95% 需全部一致 | <7% 或 >93% 需全部一致；最終限制在 3%–97%；多選每個選項至少 2% |
| 費用上限 | 每輪 $15 | **整場比賽累計 $25**（`ACX_MAX_TOTAL_COST_USD`） |

每題大約 4 × 3 = 12 次 LLM 呼叫加搜尋，用預設模型估計每題約 $0.4–0.6，35 題總共約 $15–20。

## 要做的設定（GitHub → Settings → Secrets and variables → Actions → Variables）

| 變數 | 何時設定 | 說明 |
|---|---|---|
| `ACX_TOURNAMENT` | 官方公布後確認 | 預設 `ACX2027`（依往年規則推測）。如果官方網址不同，改成網址 `/tournament/` 後面那段 |
| `ACX_SNAPSHOT_DEADLINE` | **官方公布後一定要設** | 例：`2027-01-17T23:59:00-08:00`（一定要帶時區） |
| `ACX_N_CHAINS`、`ACX_DEBATE_ROUNDS` | 選填 | 預設 4、1 |
| `ACX_MAX_TOTAL_COST_USD` | 選填 | 預設 25 |
| `ACX_ACTIVE_UNTIL` | 選填 | 預設 `2027-03-01T00:00:00+00:00` |

Secrets：`METACULUS_TOKEN`、AskNews 跟主賽共用。**LLM 費用請用另一個 OpenRouter 帳號**：OpenRouter 的額度是整個帳號共用的（Metaculus 發的免費額度也在主帳號裡），所以要另外註冊一個 OpenRouter 帳號、儲值約 $25，把它的 key 存成 Secret `ACX_OPENROUTER_API_KEY`。沒設定的話會退回使用主賽的 `OPENROUTER_API_KEY`（仍受 $25 上限限制）。

## 啟動

1. 合併到 `main` 之後（GitHub 只能手動啟動預設分支上的 workflow）：Actions → **ACX 2027 contest** → Run workflow（`mode = run`）。之後它會自己接力，cron 每 6 小時當備援。
2. 想先測試：Run workflow → 勾 `dry_run`（跑一輪不提交）；或在本機對練習題試跑：
   ```bash
   uv run python -m acx.run_acx --mode url --url https://www.metaculus.com/questions/<練習題ID>/ --dry-run
   ```
3. 只想看清單、不花錢：Run workflow → `mode = check`。

暫停：跟主賽一樣把 `BOT_PAUSED` 設成 `true`，再取消正在跑的 ACX run。
