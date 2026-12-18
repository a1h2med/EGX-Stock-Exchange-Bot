"""Entrypoint for the Live-First Hybrid EGX33 Shariah intraday stock scanner."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from scanner.ai_analyzer import GeminiAnalyzer
from scanner.config import Settings, load_settings
from scanner.data_fetcher import DataFetchError, fetch_intraday_context
from scanner.filters import FilterConfig, filter_stage1_candidates, passes_intraday_context
from scanner.live_feed import LiveFeedError, fetch_live_quotes, fetch_market_context
from scanner.market_hours import (
    is_buy_alert_window,
    is_egx_market_open,
    is_premarket_cache_window,
    next_market_open,
    now_cairo,
    seconds_until_next_open,
)
from scanner.momentum import MomentumTracker
from scanner.opening_range import OpeningRangeTracker
from scanner.paper_logger import PaperTradeLogger
from scanner.rate_limiter import QuotaAndCooldownGuard
from scanner.telegram_notifier import TelegramNotifier, format_egp_millions
from scanner.trade_tracker import ActiveAlertsManager
from scanner.turnover import TurnoverBaselineCache

logger = logging.getLogger("egx_scanner")


def configure_logging(log_level: str) -> None:
    """Configure UTF-8 console and rotating file logging for Arabic-safe Windows output.

    Algorithm:
    1. Reconfigure `sys.stdout` and `sys.stderr` to UTF-8 (`errors="replace"`) when
       supported so Arabic logs never raise `UnicodeEncodeError` on Windows consoles.
    2. Ensure the `logs/` directory exists and resolve `log_level` (default `INFO`).
    3. Attach both a `StreamHandler(sys.stdout)` and a `RotatingFileHandler`
       (`logs/scanner.log`, 2 MB max, 5 UTF-8 backups) to the root logger after clearing
       any pre-existing handlers.
    """
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, log_level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        log_dir / "scanner.log",
        maxBytes=2_000_000,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI `ArgumentParser` exposing operational and testing flags.

    Algorithm:
    Registers boolean flags `--once`, `--ignore-market-hours`, `--dry-run`, `--no-ai`,
    and `--test-telegram` on an `argparse.ArgumentParser` and returns it.
    """
    parser = argparse.ArgumentParser(
        description="Local, read-only Live-First Hybrid EGX33 Shariah scanner with Gemini AI & Telegram alerts."
    )
    parser.add_argument("--once", action="store_true", help="Run a single scan cycle and exit.")
    parser.add_argument(
        "--ignore-market-hours",
        action="store_true",
        help="Scan even outside EGX hours (Sun-Thu 10:00-14:30 Cairo time).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print alerts to logs/console instead of sending to Telegram.",
    )
    parser.add_argument(
        "--no-ai",
        action="store_true",
        help="Run live feed + Stage-1 pre-filter only (skip on-demand TV/Gemini).",
    )
    parser.add_argument(
        "--test-telegram",
        action="store_true",
        help="Send a single test message to TELEGRAM_CHAT_ID and exit.",
    )
    return parser


def _refresh_baseline_cache(
    settings: Settings,
    turnover_cache: TurnoverBaselineCache,
) -> None:
    """Refresh the once-daily TradingView turnover & 10d volume baseline cache.

    Algorithm:
    Calls `turnover_cache.refresh(tickers=settings.universe, cairo_dt=now_cairo())` which
    hits TradingView once in a single batch. Catches `DataFetchError` and logs a `WARNING`
    so transient failures never crash the loop.
    """
    try:
        turnover_cache.refresh(tickers=settings.universe, cairo_dt=now_cairo())
    except DataFetchError as exc:
        logger.warning("Turnover baseline refresh failed (will retry): %s", exc)


def run_scan_cycle(
    settings: Settings,
    filter_cfg: FilterConfig,
    tracker: MomentumTracker,
    turnover_cache: TurnoverBaselineCache,
    orh_tracker: OpeningRangeTracker,
    alerts_manager: ActiveAlertsManager,
    paper_logger: PaperTradeLogger,
    guard: QuotaAndCooldownGuard,
    analyzer: GeminiAnalyzer | None,
    notifier: TelegramNotifier | None,
    dry_run: bool,
    ignore_market_hours: bool = False,
) -> None:
    """Execute one Live-First Hybrid cycle: live poll -> exits/trailing -> Stage-1 -> on-demand TV -> Gemini -> BUY/CSV.

    Algorithm:
    1. Poll the live Mubasher EGX33 feed in one GET request (`fetch_live_quotes`); log and
       return early on `LiveFeedError`.
    2. Stamp `cycle_time = now_cairo()`. If the once-daily TradingView baseline cache is
       stale (`turnover_cache.needs_refresh(cycle_time)`), refresh it once.
    3. Update `orh_tracker.update(quotes, cycle_time)` (records 10:00-10:20 AM ORH) and
       `tracker.update(quotes, cycle_time)` (updates 5-10 min live price/volume history).
    4. Active Alert Lifecycle Check: evaluate `alerts_manager.check_live_quotes(...)` for
       every open position (`target`, `stop_loss`, `14:10` EOD reminder, and `+1.5%`
       trailing stop -> breakeven `entry * 1.005`). Dispatch Telegram updates and record
       every `EXIT` event in `paper_trades.csv` via `paper_logger.log_exit()`.
    5. Run Stage-1 live filtering via `filter_stage1_candidates()` (dynamic turnover,
       5-10 min jump/volume surge, gap-up `price > open`, `price >= ORH`, within `0.5%`
       of intraday high) — zero TradingView calls occur when nothing passes Stage-1.
    6. Enforce the T+0 new-entry window (`10:20–13:45` Cairo via `is_buy_alert_window`):
       outside this window (unless `--ignore-market-hours`), stop before calling TradingView
       or Gemini for new entries.
    7. For Stage-1 winners (excluding symbols already open in `alerts_manager`):
       a) Fetch on-demand TradingView intraday context (`RSI|5`, `RSI|15`, session VWAP)
          exclusively for those winning symbols, plus broad EGX30/EGX33 `MarketContext`.
       b) Confirm `passes_intraday_context()` (`live_price > session_vwap` and 5m/15m RSI
          in `[50, 72]`).
       c) Check `guard.can_analyze(symbol)`, record quota call BEFORE invoking Gemini, and
          pass public stock + intraday + market context JSON to `analyzer.analyze(...)`.
       d) On a validated `BUY`: send Arabic Telegram alert, register in `alerts_manager`,
          and append the BUY row to `paper_trades.csv`.
    """
    try:
        quotes = fetch_live_quotes(tickers=settings.universe)
    except LiveFeedError as exc:
        logger.warning("%s", exc)
        return

    cycle_time = now_cairo()
    if turnover_cache.needs_refresh(cycle_time):
        _refresh_baseline_cache(settings, turnover_cache)

    orh_tracker.update(quotes, cycle_time)
    tracker.update(quotes, cycle_time)

    # ---- Step A: Manage Active Alerts (Exits, 14:10 EOD Reminder, Trailing Stop) ----
    quotes_by_symbol = {q.symbol.upper(): q for q in quotes}
    events = alerts_manager.check_live_quotes(
        quotes_by_symbol,
        cycle_time,
        check_eod=not ignore_market_hours,
    )
    for event in events:
        if event.event_type == "TRAILING_STOP":
            logger.info(
                "Trailing Stop activated [%s] | live=%.2f | new_stop=%.4f",
                event.alert.symbol,
                event.live_price,
                event.alert.stop_loss,
            )
            if notifier is not None:
                notifier.send_trailing_stop_alert(event, cycle_time, dry_run=dry_run)
        elif event.event_type == "EXIT":
            logger.info(
                "EXIT [%s] reason=%s | entry=%.2f | exit=%.2f | net_pnl=%+.2f%%",
                event.alert.symbol,
                event.reason,
                event.alert.entry,
                event.live_price,
                event.net_pnl_pct,
            )
            paper_logger.log_exit(
                timestamp=cycle_time,
                symbol=event.alert.symbol,
                entry=event.alert.entry,
                exit_price=event.live_price,
                exit_reason=event.reason,
                net_pnl_pct=event.net_pnl_pct,
            )
            if notifier is not None:
                notifier.send_exit_alert(event, cycle_time, dry_run=dry_run)

    # ---- Step B: Stage-1 Live Filtering (Zero TradingView Calls) ----
    warm = sum(
        1
        for q in quotes
        if tracker.evaluate(
            q, cycle_time, avg_volume_10d=turnover_cache.get_avg_volume_10d(q.symbol)
        )
        is not None
    )
    if warm < len(quotes):
        logger.info(
            "Momentum window ready for %d/%d stocks (needs %.0f+ min of live poll history).",
            warm,
            len(quotes),
            settings.jump_window_min_minutes,
        )

    candidates = filter_stage1_candidates(
        quotes, filter_cfg, tracker, turnover_cache, orh_tracker, cycle_time
    )
    logger.info(
        "Stage-1 live trigger matched %d candidate(s) out of %d EGX33 stocks.",
        len(candidates),
        len(quotes),
    )

    if not candidates:
        return

    if not ignore_market_hours and not is_buy_alert_window(cycle_time):
        logger.info(
            "Outside BUY alert window (10:20-13:45 Cairo); skipping %d Stage-1 candidate(s) for new entries.",
            len(candidates),
        )
        return

    eligible = [
        c for c in candidates if not alerts_manager.is_active(c.quote.symbol)
    ]
    if not eligible:
        return

    if analyzer is None:
        for cand in eligible:
            pace_str = (
                f"{cand.turnover.relative_turnover_ratio:.2f}x"
                if cand.turnover.relative_turnover_ratio is not None
                else "n/a"
            )
            jump_str = (
                f"{cand.momentum.jump_pct:+.2f}%/{cand.momentum.window_minutes:.0f}m"
                if cand.momentum is not None
                else "n/a"
            )
            logger.info(
                "Stage-1 Winner %s | trigger=%s | tier=%s | regime=%s | Price=%.2f | "
                "Jump=%s | Turnover=%s | Pace=%s | ORH=%s",
                cand.quote.symbol,
                cand.tags.trigger_type,
                cand.tags.cumulative_tier,
                cand.tags.momentum_regime,
                cand.quote.price or 0.0,
                jump_str,
                format_egp_millions(cand.turnover.current_turnover_egp),
                pace_str,
                f"{cand.orh:.2f}" if cand.orh is not None else "n/a",
            )
        return

    # ---- Step C: On-Demand TradingView 5m/15m RSI & VWAP + Broad Market Context ----
    try:
        intraday_map = fetch_intraday_context([c.quote.symbol for c in eligible])
    except DataFetchError as exc:
        logger.warning("On-demand TradingView context fetch failed: %s", exc)
        return

    market_context = fetch_market_context()

    for cand in eligible:
        quote = cand.quote
        momentum = cand.momentum
        turnover = cand.turnover
        orh = cand.orh
        tags = cand.tags

        intraday_ctx = intraday_map.get(quote.symbol.upper())
        ctx_ok, ctx_reason = passes_intraday_context(quote, intraday_ctx, filter_cfg)
        if not ctx_ok:
            logger.debug(
                "Rejected %s on Stage-2 intraday context | reason=%s",
                quote.symbol,
                ctx_reason,
            )
            continue

        pace_str = (
            f"{turnover.relative_turnover_ratio:.2f}x"
            if turnover.relative_turnover_ratio is not None
            else "n/a"
        )
        logger.info(
            "Candidate %s | trigger=%s | tier=%s | regime=%s | Price=%.2f | "
            "Turnover=%s | Pace=%s | VWAP=%.2f | RSI5=%s | RSI15=%s",
            quote.symbol,
            tags.trigger_type,
            tags.cumulative_tier,
            tags.momentum_regime,
            quote.price or 0.0,
            format_egp_millions(turnover.current_turnover_egp),
            pace_str,
            intraday_ctx.session_vwap if intraday_ctx and intraday_ctx.session_vwap else 0.0,
            f"{intraday_ctx.rsi_5m:.1f}" if intraday_ctx and intraday_ctx.rsi_5m is not None else "-",
            f"{intraday_ctx.rsi_15m:.1f}" if intraday_ctx and intraday_ctx.rsi_15m is not None else "-",
        )

        allowed, reason = guard.can_analyze(quote.symbol)
        if not allowed:
            logger.info("Skipping AI analysis for %s: %s.", quote.symbol, reason)
            if "daily Gemini cap" in reason:
                break
            continue

        guard.record_call(quote.symbol)
        cairo_now = now_cairo()
        decision = analyzer.analyze(
            quote,
            cairo_now,
            momentum=momentum,
            turnover=turnover,
            intraday_context=intraday_ctx,
            market_context=market_context,
            opening_range_high=orh,
            stage1_tags=tags,
        )
        logger.info(
            "Gemini [%s] -> %s (remaining daily calls: %d) | %s",
            quote.symbol,
            decision.decision if decision else "ERROR",
            guard.remaining_daily_calls(),
            decision.reason_ar if decision else "no response",
        )

        if decision and decision.decision == "BUY":
            alerts_manager.open_alert(quote, decision, cairo_now)
            paper_logger.log_buy(
                timestamp=cairo_now,
                symbol=quote.symbol,
                entry=decision.entry,
            )
            if notifier is not None:
                sent = notifier.send_buy_alert(
                    quote,
                    decision,
                    cairo_now,
                    dry_run=dry_run,
                    momentum=momentum,
                    turnover=turnover,
                    intraday_context=intraday_ctx,
                    market_context=market_context,
                    stage1_tags=tags,
                )
                if sent and not dry_run:
                    logger.info("Telegram BUY alert sent for %s.", quote.symbol)


def run_scanner_loop(args: argparse.Namespace, settings: Settings, dry_run: bool) -> int:
    """Run the continuous (or single-shot) Live-First Hybrid scanning loop.

    Algorithm:
    1. Bind `SIGINT`/`SIGTERM` handlers to set `stop_event` for instant clean shutdown.
    2. Instantiate `FilterConfig`, `MomentumTracker`, `TurnoverBaselineCache`,
       `OpeningRangeTracker`, `ActiveAlertsManager`, `PaperTradeLogger`,
       `QuotaAndCooldownGuard`, and (unless `--no-ai`) `GeminiAnalyzer` + `TelegramNotifier`.
    3. Log startup parameters and immediately populate the once-daily TradingView baseline
       cache via `_refresh_baseline_cache()`.
    4. Loop until `stop_event` is set:
       a) Outside EGX hours (unless `--ignore-market-hours`): at/after `09:55 AM` Cairo on
          a trading day, refresh baselines pre-market; then sleep up to
          `min(seconds_until_next_open, 60)` seconds (or exit if `--once`).
       b) During EGX hours: execute `run_scan_cycle()` on the live Mubasher feed, exit if
          `--once`, otherwise sleep `max(1.0, scan_interval_seconds - elapsed)`.
    5. Log shutdown and return exit code `0`.
    """
    stop_event = threading.Event()

    def _handle_signal(signum: int, _frame: object) -> None:
        """Signal callback that wakes any active wait and exits the main loop cleanly.

        Algorithm:
        Logs the received OS signal (`SIGINT`/`SIGTERM`) and sets `stop_event`, which
        unblocks `stop_event.wait(...)` so the loop exits immediately.
        """
        logger.info("Received signal %s; shutting down cleanly...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    filter_cfg = FilterConfig(
        min_relative_turnover=settings.min_relative_turnover,
        strong_relative_turnover=settings.strong_relative_turnover,
        min_turnover_floor_egp=settings.min_turnover_floor_egp,
        max_distance_from_high_pct=settings.max_distance_from_high_pct,
        min_jump_pct=settings.min_jump_pct,
        anti_hype_jump_pct=settings.anti_hype_jump_pct,
        min_window_volume_ratio=settings.min_window_volume_ratio,
        slow_grind_min_change_pct=settings.slow_grind_min_change_pct,
        min_volume=settings.min_volume,
        universe=settings.universe,
    )
    tracker = MomentumTracker(
        min_window_minutes=settings.jump_window_min_minutes,
        max_window_minutes=settings.jump_window_max_minutes,
    )
    turnover_cache = TurnoverBaselineCache()
    orh_tracker = OpeningRangeTracker()
    alerts_manager = ActiveAlertsManager()
    paper_logger = PaperTradeLogger(settings.paper_trades_file)
    guard = QuotaAndCooldownGuard(
        cooldown_minutes=settings.symbol_cooldown_minutes,
        max_daily_calls=settings.max_gemini_calls_per_day,
    )

    analyzer: GeminiAnalyzer | None = None
    notifier: TelegramNotifier | None = None
    if not args.no_ai:
        analyzer = GeminiAnalyzer(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            min_target_pct=settings.min_target_pct,
        )
        notifier = TelegramNotifier(
            bot_token=settings.telegram_bot_token or "dry-run",
            chat_id=settings.telegram_chat_id or "dry-run",
        )

    logger.info(
        "EGX33 Live-First Hybrid Scanner started | universe=%d (%s) | live_poll=%ds | "
        "jump>=+%.1f%% in %.0f-%.0fm | win_vol>=%.1fx | anti_hype>%.1f%% | "
        "active_turnover>=%.1fx | strong_turnover>=%.1fx | slow_grind>=+%.1f%% | floor=%s | "
        "high_dist<=%.1f%% | buy_window=10:20-13:45 | eod_exit=14:10 | min_target=+%.1f%% | "
        "cooldown=%dm | daily_cap=%d | paper_csv=%s | model=%s | dry_run=%s | no_ai=%s",
        len(settings.universe),
        settings.universe_file,
        settings.scan_interval_seconds,
        settings.min_jump_pct,
        settings.jump_window_min_minutes,
        settings.jump_window_max_minutes,
        settings.min_window_volume_ratio,
        settings.anti_hype_jump_pct,
        settings.min_relative_turnover,
        settings.strong_relative_turnover,
        settings.slow_grind_min_change_pct,
        format_egp_millions(settings.min_turnover_floor_egp),
        settings.max_distance_from_high_pct,
        settings.min_target_pct,
        settings.symbol_cooldown_minutes,
        settings.max_gemini_calls_per_day,
        settings.paper_trades_file,
        settings.gemini_model,
        dry_run,
        args.no_ai,
    )

    # Once-daily TradingView baseline fetch at startup (and again at 09:55 AM on new days)
    _refresh_baseline_cache(settings, turnover_cache)

    while not stop_event.is_set():
        cairo_now = now_cairo()
        if not args.ignore_market_hours and not is_egx_market_open(cairo_now):
            if is_premarket_cache_window(cairo_now) and turnover_cache.needs_refresh(cairo_now):
                logger.info("Pre-market TradingView baseline refresh triggered (>= 09:55 Cairo).")
                _refresh_baseline_cache(settings, turnover_cache)

            upcoming = next_market_open(cairo_now)
            wait_secs = min(seconds_until_next_open(cairo_now), 60.0)
            logger.info(
                "EGX market closed (Cairo: %s). Next open: %s. Sleeping %.0fs...",
                cairo_now.strftime("%a %H:%M"),
                upcoming.strftime("%a %Y-%m-%d %H:%M"),
                wait_secs,
            )
            if args.once:
                break
            stop_event.wait(timeout=wait_secs)
            continue

        cycle_start = time.monotonic()
        run_scan_cycle(
            settings=settings,
            filter_cfg=filter_cfg,
            tracker=tracker,
            turnover_cache=turnover_cache,
            orh_tracker=orh_tracker,
            alerts_manager=alerts_manager,
            paper_logger=paper_logger,
            guard=guard,
            analyzer=analyzer,
            notifier=notifier,
            dry_run=dry_run,
            ignore_market_hours=args.ignore_market_hours,
        )

        if args.once:
            break

        elapsed = time.monotonic() - cycle_start
        sleep_secs = max(1.0, settings.scan_interval_seconds - elapsed)
        stop_event.wait(timeout=sleep_secs)

    logger.info("EGX33 Scanner stopped.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, validate settings, and dispatch to test or scanner loop.

    Algorithm:
    1. Parse CLI arguments via `build_arg_parser().parse_args(argv)`.
    2. Load `.env` and environment variables via `load_settings()` (deferring Telegram
       credential enforcement until `dry_run` is resolved from both CLI and `.env`).
    3. Compute `dry_run = args.dry_run or settings.dry_run`; if Telegram delivery is
       required (`--test-telegram` or live mode with AI enabled) and credentials are
       missing, print an error to `stderr` and return exit code `2`.
    4. Initialize logging via `configure_logging(settings.log_level)`.
    5. If `--test-telegram`, send a single test message and return `0` on success / `1` on
       failure; otherwise enter `run_scanner_loop(args, settings, dry_run)`.
    """
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    require_ai = not args.no_ai and not args.test_telegram

    try:
        settings = load_settings(require_ai=require_ai, require_telegram=False)
    except Exception as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    dry_run = args.dry_run or settings.dry_run
    needs_telegram = args.test_telegram or (not dry_run and not args.no_ai)
    if needs_telegram and not settings.has_telegram_credentials():
        print(
            "Configuration error: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing or placeholder in .env",
            file=sys.stderr,
        )
        return 2

    configure_logging(settings.log_level)

    if args.test_telegram:
        notifier = TelegramNotifier(
            bot_token=settings.telegram_bot_token,
            chat_id=settings.telegram_chat_id,
        )
        if notifier.send_test_message():
            logger.info("Telegram test message delivered successfully.")
            return 0
        logger.error("Telegram test message failed.")
        return 1

    return run_scanner_loop(args, settings, dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
