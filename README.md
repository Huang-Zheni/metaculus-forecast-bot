# Metaculus FutureEval 預測機器人（辯論版 v1）

以官方 [metac-bot-template](https://github.com/Metaculus/metac-bot-template) 為基礎（`main.py`、`bot_helpers.py` 保留原樣），只覆寫預測流程。官方 template 原本的說明在 `README_TEMPLATE.md`。

## 運作方式

每 20 分鐘（GitHub Actions）抓取「季賽 + MiniBench」中**還沒預測過**的開放題目，依截止時間由近到遠處理：

1. **讀題**：題目、背景、resolution criteria、fine print、選項／單位／上下界、截止與結算日期，全部原文放進 prompt。
2. **搜尋**：AskNews 新聞 + LLM 網路搜尋（兩者各自容錯，其中一個失敗也能繼續）。
3. **辯論**：3 條獨立鏈，每條是「預測者初稿 → 批評者挑錯（不同模型家族）→ 預測者逐點回應並修正」。
4. **解析**：用小模型解析答案；是非題再用正規表示式比對，兩者不一致就不提交。
5. **校準**：取 3 條鏈的中位數；低於 5% 或高於 95% 時，必須 3 條鏈一致才保留，否則拉回 5%／95%；最終限制在 2%–98%。多選題每個選項至少 1%。
6. **驗證**：機率範圍、選項名稱完全相符、CDF 格式（201 點、遞增、上下界規則）、單位是否錯了好幾個數量級、留言是否存在。**任何一項不過就不提交**，下一輪自動重試。
7. **提交**：先送預測，再送**私人**推理留言（含校準說明）；留言失敗會記下來，下一輪補送。
8. **紀錄**：每題一份 JSON（輸入、搜尋結果、每條鏈的初稿／批評／修正、解析值、校準、最終預測、費用、錯誤）。

其他防護：單題失敗不影響其他題；單題逾時 15 分鐘；每輪費用上限（預設 $15）；同一題連續失敗 2 次改用「無批評者」的簡化流程，失敗 5 次放棄並在摘要標紅；抓題會翻完所有分頁（官方套件預設只抓第一頁 100 題）；只接受確實屬於該賽事的題目。

## 你需要準備的帳號與金鑰

| 項目 | 去哪裡申請 | 放在哪裡 |
|---|---|---|
| Metaculus **bot 帳號** token | metaculus.com/futureeval/participate/ → 建 bot → 複製 access token | GitHub Secret `METACULUS_TOKEN` |
| 參賽表（必填，同時申請免費 LLM 額度） | forms.gle/aQdYMq9Pisrf1v7d8 | — |
| OpenRouter API key（官方的免費額度經由它發放） | openrouter.ai/keys | GitHub Secret `OPENROUTER_API_KEY` |
| AskNews（免費，建議；每季需續約） | AskNews Discord 找 @freqai，或寄信 contact@asknews.app（附 bot 名稱、註冊 email、姓名、LinkedIn、所屬單位） | Secrets `ASKNEWS_CLIENT_ID`、`ASKNEWS_SECRET` |

金鑰只放 GitHub Secrets（repo → Settings → Secrets and variables → Actions → *Secrets*），程式碼裡沒有任何金鑰。本機執行時放在 `.env`（已被 `.gitignore` 排除）。

## 第一次上線

1. 把這個資料夾推到你的 GitHub repo，設好上面的 Secrets。
2. Actions 頁面 → 啟用 workflows。
3. **練習區測試**：Actions → *Forecast (scheduled)* → Run workflow → `mode = test`、勾 `dry_run` → 看 run summary 三題都 ✅。
4. 再跑一次 `mode = test`、**不勾** `dry_run`，到 metaculus.com/tournament/bot-testing-area/ 確認三題都有預測和私人留言。
5. 完成。之後每 20 分鐘自動跑 `tournament` 模式（季賽 + MiniBench）。

## 怎麼看執行紀錄

- **每次執行的摘要**：Actions → 點某次 run → Summary：每題狀態、預測值、預估費用、OpenRouter 實際花費與剩餘額度。
- **完整紀錄**：`bot-logs` 分支（自動建立，與程式碼分開）：`logs/日期/時間/*.json`（每題一份，檔名結尾 `_ok`／`_fail`）與 `summary.md`；`state/state.json` 是失敗計數與待補留言。每次 run 也會附上 90 天的 artifact。
- **Metaculus 上**：每題的私人留言就是完整推理。
- **出問題時**：只有「同一題連續失敗」或「所有賽事都抓不到題」才會讓 run 變紅（GitHub 會寄信通知你），偶發錯誤會自動重試、不會吵你。

## 自動執行的方式

GitHub 的內建排程（cron）對這個 repo 一直沒有觸發，所以改用 **Forecast loop** workflow：
它每次執行約 5.5 小時，期間每 20 分鐘跑一次機器人，結束前自動啟動下一次，接力不中斷。
原本的 Forecast (scheduled) 保留給手動測試用（也保留排程，哪天 GitHub 恢復也不衝突）。

## 怎麼暫停

- **暫停**：repo → Settings → Secrets and variables → Actions → *Variables* → `BOT_PAUSED` 改成 `true`；
  再到 Actions → *Forecast loop* → 點正在跑的那次 → **Cancel workflow**（立即停止）。
- **恢復**：`BOT_PAUSED` 改回 `false`，到 *Forecast loop* 按一次 **Run workflow**。
- 或者 Actions → *Forecast (scheduled)* → `…` → Disable workflow。

## 可調參數（GitHub *Variables*，不用改程式）

| 變數 | 預設 | 說明 |
|---|---|---|
| `SEASONAL_TOURNAMENT` | `fall-futureeval-2026,spring-futureeval-2027,spring-aib-2027` | 季賽 slug，逗號分隔。**春季賽 slug 是依命名規則猜的**，官方公告後請確認並改成正確值 |
| `FORECASTER_MODEL` | `openrouter/openai/gpt-6.2-sol` | 預測者 |
| `CRITIC_MODEL` | `openrouter/anthropic/claude-sonnet-5.5` | 批評者 |
| `PARSER_MODEL` | `openrouter/anthropic/claude-haiku-5.5` | 解析答案用 |
| `RESEARCH_MODEL` | `openrouter/openai/gpt-6-luna` | 搜尋用模型（搭配 OpenAI 內建網路搜尋）；`none` 關閉 |
| `RESEARCH_NATIVE_SEARCH` | `true` | 使用 OpenAI 內建網路搜尋 |
| `N_CHAINS` | `3` | 每題幾條辯論鏈（成本大約等比例） |
| `MAX_RUN_COST_USD` | `15` | 單次執行費用上限 |

其他（校準門檻、並行數、逾時）在 `config.py`。

## 成本

每題約 10 次 LLM 呼叫（3 鏈 × 3 步 + 解析）＋ 1–2 次搜尋。以預設模型估計每題約 $0.3 上下；實際數字看每次 run 摘要裡的「OpenRouter actual spend」。如果額度吃緊，先把 `N_CHAINS` 降到 2。

## 本機開發

```bash
uv sync
cp .env.template .env      # 填入金鑰
uv run pytest -q tests     # 離線測試：假的 LLM 與假的 Metaculus，不花錢
uv run python run_bot.py --mode test --dry-run
uv run python run_bot.py --mode url --url https://www.metaculus.com/questions/12345/ --dry-run
```

每次 push 都會自動跑離線測試（*Unit tests* workflow）。

## 規則提醒

- 每人只能有一個參加獎金排名的 bot；預測必須全自動、附私人推理留言。
- 只算收盤前最後一次預測；**不要為了改分數重跑**已預測的題目（本 bot 預設只預測一次）。
- 每季要填 bot 問卷才能領獎；得獎需願意給官方檢查程式碼。
