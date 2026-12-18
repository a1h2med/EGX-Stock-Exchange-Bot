# EGX33 Shariah Intraday Stock Scanner (Live-First Hybrid, Read-Only)

A local, read-only Python intraday stock scanner focused exclusively on the **EGX 33 Shariah Index** (T+0 eligible stocks), built on a **Live-First Hybrid** feed (Mubasher live EGX prices + once-daily / on-demand TradingView context), deterministic Stage-1 momentum & breakout guards, structured Gemini API risk/reward evaluation, active position EXIT / Trailing Stop alerts on Telegram, and automated CSV paper-trading logs.

---

## System Architecture

### End-to-End Execution Flow

```mermaid
flowchart TD
    Start["App Startup (main.py)"] --> Init["Load .env + egx33_t0.json + UTF-8 Logging (console & logs/scanner.log)"]
    Init --> CacheCheck{"Daily Baseline Cached for Today?"}
    CacheCheck -- "No (Startup / 09:55 Pre-Market)" --> TVBase["TradingView 1x Batch Fetch (10d Avg Vol + Prev Close + Market Cap)"]
    TVBase --> CacheStore["Cache in Memory (TurnoverBaselineCache)"]
    CacheCheck -- "Yes (Reuse Cache)" --> MarketGate
    CacheStore --> MarketGate{"EGX Session Open? (Sun-Thu 10:00-14:30)"}

    MarketGate -- "No" --> PreMarket{"Trading Day >= 09:55 & Stale Cache?"}
    PreMarket -- "Yes" --> TVBase
    PreMarket -- "No" --> SleepClosed["Sleep (<= 60s) & Wait"]
    SleepClosed --> MarketGate

    MarketGate -- "Yes (Every 60s)" --> LivePoll["Mubasher Live Poll (OHLC, Volume, Turnover)"]
    LivePoll --> Trackers["Update ORH (10:00-10:20) & 5-10m Rolling History"]
    Trackers --> ActiveCheck["Check Active Alerts (Target / Stop Loss / +1.5% Trailing Stop / 14:10 EOD)"]
    ActiveCheck -- "Trailing Stop / Exit Event" --> ExitOut["Send Arabic Telegram Update + Log EXIT to paper_trades.csv"]
    ActiveCheck --> Stage1["Stage-1 Live Filter: Active Spike (>=1.0x, >=2.0x win vol, Anti-Hype >3.5%) OR Slow Grind (>=1.8x, +1.5%-7%) + ORH / >Open / <=0.5% Pullback"]

    Stage1 -- "Rejected" --> DebugLog["Log Rejection + Pace at DEBUG"]
    Stage1 -- "Passed & 10:20-13:45 Window" --> TVOnDemand["On-Demand TradingView (5m/15m RSI + Session VWAP) + Mubasher EGX30/EGX33"]
    TVOnDemand --> Stage2Confirm{"Live Price > VWAP & Intraday RSI 50-72?"}
    Stage2Confirm -- "No" --> DebugLog
    Stage2Confirm -- "Yes & Quota/Cooldown OK" --> Gemini["Gemini API (Public Metrics JSON -> Strict TradeDecision JSON)"]
    Gemini --> PostVal{"Valid BUY? (R:R >= 1:2 & Target >= +1.5%)"}
    PostVal -- "IGNORE" --> InfoLog["Log IGNORE Decision"]
    PostVal -- "BUY" --> BuyOut["Send Arabic Telegram BUY + Track in active_alerts + Log BUY to paper_trades.csv"]
```

### How the Pipeline Works in Sequence

1. **Startup & Once-Daily Baseline Cache**:
   - On launch, `main.py` loads settings from `.env`, validates the EGX 33 universe from `config/egx33_t0.json`, and attaches UTF-8 logging listeners (live console output + rotating `logs/scanner.log`).
   - It checks `TurnoverBaselineCache.needs_refresh()`. If baselines are not cached for today's Cairo date (at startup or automatically at the **09:55 AM Pre-Market trigger**), it pulls `average_volume_10d_calc`, `close`, and `close[1]` once from TradingView and caches them in memory. If already cached for today, TradingView is skipped and the cached baselines are reused.
2. **Continuous Live Polling Loop (Mubasher)**:
   - During EGX market hours (`Sun–Thu 10:00–14:30` Cairo), the scanner polls Mubasher's live EGX 33 endpoint every 60 seconds for fresh price, OHLC, share volume, and cash turnover (EGP).
   - Each poll updates the rolling `5–10` minute history (`MomentumTracker`) and, during `10:00–10:20 AM`, records each stock's Opening Range High (`OpeningRangeTracker`).
3. **Active Position & Risk Triggers (Evaluated Every Live Poll)**:
   - Before looking for new trades, `ActiveAlertsManager` checks every open BUY alert in memory against the latest live prices and clock:
     - **Target Hit**: `live_price >= target` → sends EXIT alert & logs net P&L.
     - **Stop Loss / Trailing Stop Hit**: `live_price <= stop_loss` → sends EXIT alert & logs net P&L.
     - **EOD Close Trigger (`14:10` Cairo)**: sends an end-of-session T+0 close reminder EXIT alert for any still-open alert before the `14:30` close.
     - **Trailing Stop Trigger**: when `live_price` reaches `+1.5%` above `entry`, raises `stop_loss` to breakeven + fees (`entry * 1.005`) and notifies Telegram while keeping the alert active.
4. **Stage-1 Live Screening (Cash Flow, Movement & Threshold Guards)**:
   - Evaluates each stock purely on live data + cached baselines: time-adjusted cash turnover pace (`>= 1.8x` & `>= 500K EGP` floor), short-window price jump (`>= +1.0%`) & volume surge (`>= 2.0x`), and breakout/pullback guards (`live_price > open`, `live_price >= ORH`, and **rejecting any stock that has pulled back more than `0.5%` below its intraday high**).
5. **Stage-2 On-Demand Indicators & Gemini AI Decision (`10:20–13:45` Cairo)**:
   - Only when a stock looks promising (passes Stage-1 inside the `10:20–13:45` BUY window and isn't already open), the scanner fetches on-demand `5m/15m RSI` and `session VWAP` from TradingView plus live `EGX30`/`EGX33` index changes from Mubasher.
   - If `live_price > session_vwap` and intraday RSI is in `[50, 72]` (and quota/30-min cooldown allow), the scanner sends strictly public market metrics JSON to Gemini (`gemini-2.5-flash`) to propose `{decision, entry, stop_loss, target, reason_ar}`.
   - Python re-validates `R:R >= 1:2` and `target >= +1.5%` above `live_price`; valid `BUY` alerts are sent to Telegram, added to `active_alerts`, and appended to `paper_trades.csv`.
6. **Observability & Logging**:
   - Python's `logging` subsystem listens across every module and writes timestamped UTF-8 records to both the console and `logs/scanner.log` (rotating at 2 MB × 5 backups): `INFO` for lifecycle/triggers/AI decisions, `WARNING` for missing baselines or transient feed errors, `ERROR` for API/Telegram failures (with bot tokens redacted), and `DEBUG` for every rejected stock's turnover, pace ratio, and rejection reason.

### Module Map

| Module | Responsibility |
|---|---|
| `main.py` | CLI entrypoint, signal handling, logging setup, market-hours loop, and full cycle orchestration. |
| `scanner/config.py` | Loads `.env` + `config/egx33_t0.json` and defines top-level tunable constants (`MIN_RELATIVE_TURNOVER`, `MIN_TURNOVER_FLOOR_EGP`, `MAX_DISTANCE_FROM_HIGH_PCT`, `ROUND_TRIP_FEE_PCT`). |
| `scanner/market_hours.py` | Cairo timezone (`Africa/Cairo`) session gates: `09:55` pre-market cache, `10:00–10:20` ORH window, `10:20–13:45` BUY window, `14:10` EOD exit reminder, `14:30` close. |
| `scanner/live_feed.py` | Polls Mubasher live EGX 33 quotes (`LiveQuote`) and broad EGX 30 / EGX 33 index `% change` (`MarketContext`). |
| `scanner/data_fetcher.py` | Calls TradingView **only** for once-daily baseline caching (`fetch_baseline_data`) and on-demand `5m/15m RSI` + `session VWAP` (`fetch_intraday_context`). |
| `scanner/turnover.py` | Caches daily `avg_daily_turnover` & `avg_volume_10d`, clamps elapsed minutes `[20, 270]`, and calculates dynamic relative turnover pace. |
| `scanner/opening_range.py` | Tracks and freezes each stock's `10:00–10:20 AM` Opening Range High (`ORH`). |
| `scanner/momentum.py` | Maintains rolling `5–10` minute price/volume history and computes live jump % and window volume surge. |
| `scanner/filters.py` | Stage-1 live filter (turnover, momentum, ORH, gap-up, high-proximity pullback) + Stage-2 intraday VWAP/RSI confirmation + `DEBUG` rejection logging. |
| `scanner/rate_limiter.py` | In-memory 30-min per-symbol cooldown and 30 calls/day Gemini quota guard (auto-resetting per Cairo day). |
| `scanner/ai_analyzer.py` | Builds public-metrics JSON payload, invokes `google-genai` with Pydantic `TradeDecision`, and enforces R:R `>= 1:2` & target `>= +1.5%`. |
| `scanner/trade_tracker.py` | Tracks open `active_alerts`, evaluates target/stop/EOD `14:10` exits, and manages the `+1.5%` -> breakeven (`entry * 1.005`) trailing stop. |
| `scanner/paper_logger.py` | Appends every BUY and EXIT alert to `paper_trades.csv` with net P&L after `0.5%` fees. |
| `scanner/telegram_notifier.py` | Outbound-only Arabic HTML alert formatter & sender (BUY, Trailing Stop, EXIT) locked to a single `TELEGRAM_CHAT_ID`. |

---

## Trading & Scanning Strategy

The scanner is built for **conservative T+0 intraday momentum scalping** on liquid large/mid-cap Egyptian stocks (traded manually via Thndr).

### 1. Live-First Hybrid Data Architecture
- **Live Primary Poll (Every 60s, configurable 60–120s)**: Polls Mubasher's live EGX 33 Shariah constituents endpoint (`GET /api/v1/tadawuly/marketIndex/EGX/constituents/SHARIAH`) in a single lightweight request for live price, open, high, low, volume, and turnover — eliminating TradingView's 15-minute delay from Stage-1 triggers and exit monitoring.
- **TradingView Restricted to Two Non-Polling Uses**:
  1. **Once-Daily `09:55 AM` (and Startup) Baseline Cache**: Single batch request fetching `average_volume_10d_calc`, `close`, `close[1]`, and `market_cap_basic` to compute `avg_daily_turnover = average_volume_10d * prev_close`, cache 10-day average share volume, and compute live `turnover_to_mcap_pct`.
  2. **On-Demand Intraday Context (Stage-1 Winners Only)**: Fetches `RSI|5`, `RSI|15`, and session `VWAP|5`/`VWAP` (explicitly **not** daily 1D RSI) *only* for symbols that pass Stage-1.
- **Broad Market Context**: Fetches live **EGX 30** and **EGX 33 Shariah** index intraday `% change` (`GET /api/v1/tadawuly/marketIndex/EGX`) and includes them in Gemini's JSON payload.

### 2. Stage-1 Live Deterministic Filters (Zero TradingView Calls)
Every live poll evaluates all symbols in `config/egx33_t0.json` against:
1. **Shared Base Guards** (required by both Stage-1 branches):
   - `current_turnover >= 500,000 EGP` (`MIN_TURNOVER_FLOOR_EGP` absolute safety floor)
   - `live_price > open_price` (blocks gap-up fades)
   - `live_price >= ORH` (Opening Range High recorded during `10:00–10:20 AM` Cairo)
   - `live_price` within **`0.5%`** of the current intraday high (`MAX_DISTANCE_FROM_HIGH_PCT=0.5`)
   - Daily `Change % <= +7.0%`
2. **Primary Branch (`"trigger_type": "live_momentum_spike"`)**:
   - **Step A (Active Gate)**: `relative_turnover_ratio >= 1.0` (`MIN_RELATIVE_TURNOVER`), daily `Change % >= +1.0%`, 5–10m `jump_pct >= +1.0%` (`MIN_JUMP_PCT`), and `window_volume_ratio >= 2.0x` (`MIN_WINDOW_VOLUME_RATIO`).
   - **Step B (Conditional Anti-Hype Guard)**:
     - If `jump_pct > 3.5%` (`ANTI_HYPE_JUMP_PCT`) AND `relative_turnover_ratio < 1.8` (`STRONG_RELATIVE_TURNOVER`, or missing baseline): **REJECT** and log at `DEBUG` with reason `"thin_volume_hype_spike"`.
     - If `jump_pct > 3.5%` AND `relative_turnover_ratio >= 1.8`: **ALLOW** tagged `momentum_regime = "high_momentum_breakout"` (otherwise `"normal_breakout"`).
   - **Liquidity Tier**: `cumulative_tier = "strong"` if `relative_turnover_ratio >= 1.8` else `"moderate"`.
3. **Fallback Branch (`"trigger_type": "slow_grind_accumulation"`)**:
   - Evaluated when base guards pass but the short-window spike condition is not met (`jump_pct < 1.0%`, `window_volume_ratio < 2.0x`, or still warming up):
   - Requires `relative_turnover_ratio >= 1.8` (`STRONG_RELATIVE_TURNOVER`) AND daily `Change %` in `[+1.5%, +7.0%]` (`SLOW_GRIND_MIN_CHANGE_PCT=1.5`).
   - Tagged `trigger_type = "slow_grind_accumulation"` and `cumulative_tier = "strong"`.

Set `LOG_LEVEL=DEBUG` to log every rejected symbol with its turnover, pace ratio, and rejection reason (including `thin_volume_hype_spike`).

### 3. Stage-2 On-Demand Intraday Confirmation & Gemini AI Risk Sizing
Only for Stage-1 winners (not already open in `active_alerts`):
1. **On-Demand TradingView Confirmation**: Requires `live_price > session_vwap` and intraday RSI (`RSI|15`, fallback `RSI|5`) inside `[50, 72]`.
2. **Gemini Structured Evaluation**: Sends strictly public market metrics JSON including `trigger_type`, `cumulative_tier`, `momentum_regime`, `market_cap_egp`, `turnover_to_mcap_pct`, `live_price`, `opening_range_high`, `distance_from_high_pct`, `session_vwap`, `rsi_5m`, `rsi_15m`, `current_turnover_egp`, `expected_turnover_egp`, `relative_turnover_ratio`, short-window momentum, `egx30_change_pct`, `egx33_change_pct`, and Cairo time.
   - `cumulative_tier == "moderate"` (`1.0x–1.8x`): tight `stop_loss` (near recent 10m low or VWAP) and conservative target (`+1.5%` to `+2.0%`).
   - `cumulative_tier == "strong"` (`>= 1.8x`): wider `stop_loss` breathing room and higher realistic target (`+2.5%` to `+4.0%`), keeping `R:R >= 1:2`.
   - `momentum_regime == "high_momentum_breakout"`: weighs sustained strong liquidity rather than blindly rejecting `> 3.5%` spikes.
3. **Hard Python Post-Validation**: Downgrades any Gemini `BUY` to `IGNORE` unless `target > entry > stop_loss > 0`, Risk/Reward `>= 1:2` (`1.95` tolerance), and `target >= live_price * 1.015` (at least `+1.5%` to cover ~`0.5%` Thndr + EGX round-trip fees).

### 4. T+0 Session Cutoffs, Active Alerts, Trailing Stop & Paper Trading
| Cairo Window (Sun–Thu) | Scanner Behavior |
|---|---|
| `09:55–09:59` | Refreshes once-daily TradingView turnover & 10d volume baseline cache. |
| `10:00–10:19` | Polls Mubasher live quotes, records Opening Range High (`ORH`), warms up 5–10 min history. **New BUY alerts blocked.** |
| `10:20–13:45` | Full live scanning, new BUY alerts, active position monitoring, trailing stops, and exit alerts. |
| `13:46–14:09` | **New BUY signals stopped (13:45 cutoff).** Continues monitoring open `active_alerts` for targets, stops, and trailing stops. |
| `14:10–14:30` | Sends **EOD Close Reminder (`EXIT`)** alerts for any remaining open `active_alerts` before the `14:30` close. |
| Outside hours / Fri–Sat | Sleeps without polling live feeds or Gemini. |

- **Trailing Stop**: Whenever an open BUY alert's `live_price` reaches `+1.5%` above `entry`, its `stop_loss` is automatically raised to breakeven + fees (`entry * 1.005`) and an Arabic Telegram update is sent.
- **EXIT Alerts**: Triggered immediately on any live poll when `live_price >= target`, `live_price <= stop_loss`, or Cairo time reaches `14:10`.
- **Paper-Trading Journal (`paper_trades.csv`)**: Automatically logs every BUY and EXIT alert with columns `timestamp, symbol, entry, exit_price, exit_reason, net_pnl_pct` (after deducting `0.5%` round-trip fees).

---

## Architecture & Safety Guarantees

1. **Read-Only & Isolated**: Zero connection to any brokerage or Thndr account; never places orders or reads portfolio balances.
2. **Quota & Cooldown Protection**: In-memory per-symbol cooldown (`30` min) and daily Gemini cap (`30` calls/day, resetting at midnight Cairo).
3. **Send-Only Telegram Bot**: Uses outbound `sendMessage` only to a single `TELEGRAM_CHAT_ID` from `.env`; incoming messages are ignored and bot tokens are redacted from error logs.
4. **Secret Hygiene**: `.env` and `paper_trades.csv` are gitignored.

---

## Setup (Windows PowerShell)

### 1. Create virtual environment and install dependencies
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure `.env`
```powershell
Copy-Item .env.example .env
```
Fill in `GEMINI_API_KEY` (dedicated Google AI Studio project), `TELEGRAM_BOT_TOKEN` (`@BotFather`), and `TELEGRAM_CHAT_ID` (`@userinfobot`, and send `/start` once to your bot).

---

## Running & Testing Safely

### Run unit tests (offline)
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### Smoke-test Live-First Hybrid fetch + baseline cache (no Gemini / no Telegram)
```powershell
$env:LOG_LEVEL='DEBUG'
.venv\Scripts\python.exe main.py --once --ignore-market-hours --dry-run --no-ai
```

### Verify Telegram connectivity
```powershell
.venv\Scripts\python.exe main.py --test-telegram
```

### Run live during EGX session (Sun–Thu 10:00–14:30 Cairo)
```powershell
.venv\Scripts\python.exe main.py
```

---

## Index Rebalances
Update the `"symbols"` array (and `"as_of"` date) in `config/egx33_t0.json` during semi-annual EGX 33 Shariah index rebalances, and verify T+0 eligibility on Thndr.
