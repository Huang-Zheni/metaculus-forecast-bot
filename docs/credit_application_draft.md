# 免費 LLM 額度申請：預擬答案（春季賽重新開放時用）

申請表：https://forms.gle/aQdYMq9Pisrf1v7d8
第一頁照之前填的（email、LighthouseExplorer-bot、Non-Student Hobbyist、repo 連結），
「Do you want to apply for free LLM credits?」選 **Yes**，到第二頁貼下面的答案。
（官方註明第二頁要由真人填寫送出。）

| 題目 | 建議答案 |
|---|---|
| What type of request is this? | Initial funding |
| How many months are these credits for? | 4（Just this 4-month season） |
| What models or providers do you think you will use? | OpenAI GPT-6.2 (forecaster) and Anthropic Claude Sonnet 5.5 (critic) via OpenRouter, plus a small model for parsing. Possibly test a stronger OpenAI model for the final forecast. |
| Development process（可複選） | Iterating on the bot throughout the tournament / Manual review of bot outputs / Iterating based on performance in MiniBench |
| Other information on your evaluation approach | Every forecast is logged as JSON (inputs, search results, each draft/critique/revision, calibration, cost) so I can review resolved questions and compare against MiniBench results before changing anything. |
| What else do you plan to do? | I plan to open source my bot (now) / Participate in MiniBench / Participate in the primary AI Forecasting Benchmark Tournament |
| How many bots do you plan to submit? | One Bot |
| How much time do you plan to spend? | About 40 hours over the season |
| Can we share the description on Metaculus? | Yes |

**Describe your bot idea（直接貼這段）：**

> LighthouseExplorer-bot is built on the official metac-bot-template. For each question it gathers recent news, then runs three independent chains: a forecaster writes a draft, a critic from a different model family looks for misread resolution criteria, ignored evidence, base-rate neglect and overconfidence, and the forecaster revises point by point. The final forecast is the median of the chains, with light guard-rails (extreme probabilities only when all chains agree, and a 2–98% clamp).
>
> The main design goal is engineering reliability rather than complexity: every forecast is validated before submission (probability ranges, exact option names, CDF shape, unit-scale sanity checks, parser cross-checks), failures are retried on the next run instead of submitting a broken forecast, and the code is open source. I will use MiniBench results to decide whether the critic step and model choices actually help.
