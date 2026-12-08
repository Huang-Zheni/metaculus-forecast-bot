"""
Market Pulse support (Metaculus quarterly market tournament).

Self-contained: nothing in the core bot (main.py, debate_bot.py, run_bot.py, ...)
imports this package, and this package only *reads* from the core (config.Settings
for model names, validation.validate_numeric_cdf). Entry point: run_market_pulse.py.

Layout
  config.py     MP-specific settings (env vars, prefix MP_)
  calendar.py   trading days, period parsing ("Dec 7 - Dec 18")
  spec.py       group question → what to model (return spread / level / VIX max / other)
  data.py       market data (Yahoo chart API, FRED CSV, Cboe VIX CSV)
  models.py     Monte Carlo models (filtered historical simulation, VIX analogs)
  cdf.py        samples / percentiles → Metaculus CDF (standardised + validated)
  llm_group.py  LLM forecast for non-market groups (earnings…), one call per group
  scheduler.py  when to (re)submit, driven by each subquestion's spot_scoring_time
  api.py        raw Metaculus API: list posts, batch-submit a group, private comment
  runner.py     orchestration for one run
  backtest.py   score the models on resolved subquestions (as of their spot time)
"""
