"""Send-only Arabic Telegram alert client (BUY, Trailing Stop, and EXIT alerts)."""

from __future__ import annotations

import html
import logging
from datetime import datetime

import requests

from scanner.ai_analyzer import TradeDecision
from scanner.data_fetcher import IntradayContext
from scanner.filters import Stage1Tags
from scanner.live_feed import LiveQuote, MarketContext
from scanner.momentum import MomentumSignal
from scanner.trade_tracker import AlertEvent
from scanner.turnover import TurnoverMetrics

logger = logging.getLogger(__name__)

_EXIT_REASON_AR = {
    "TARGET_HIT": "🎯 تحقيق الهدف السعري (Target Hit)",
    "STOP_LOSS": "🛑 ضرب وقف الخسارة (Stop Loss)",
    "TRAILING_STOP_HIT": "🟡 ضرب وقف الخسارة المتحرك (Trailing Stop)",
    "EOD_CLOSE_1410": "⏰ تذكير إغلاق جلسة T+0 قبل النهاية (14:10)",
}


def format_egp_millions(amount: float) -> str:
    """Format an EGP turnover amount cleanly in millions (e.g. `'4.2M EGP'`).

    Algorithm:
    1. Divide `amount` by `1_000_000.0`.
    2. If `>= 1.0`, format with 1 decimal place (`"4.2M EGP"`).
    3. If `< 1.0`, format with 2 decimal places (`"0.50M EGP"`) to preserve precision
       near the 500K EGP floor.
    """
    millions = amount / 1_000_000.0
    if millions >= 1.0:
        return f"{millions:.1f}M EGP"
    return f"{millions:.2f}M EGP"


def format_buy_alert_ar(
    quote: LiveQuote,
    signal: TradeDecision,
    cairo_dt: datetime,
    momentum: MomentumSignal | None = None,
    turnover: TurnoverMetrics | None = None,
    intraday_context: IntradayContext | None = None,
    market_context: MarketContext | None = None,
    stage1_tags: Stage1Tags | None = None,
) -> str:
    """Format a clean Arabic Telegram HTML alert for a validated BUY signal.

    Algorithm:
    1. HTML-escape all dynamic text (`symbol`, `name`, `reason_ar`) via `html.escape()`.
    2. Recompute display metrics from `signal`: `risk`, `reward`, `rr_ratio`, `risk_pct`,
       and `reward_pct` (guarding against zero denominators).
    3. Format liquidity tier badge (`سيولة تراكمية قوية` vs `سيولة متوسطة`), optional
       `high_momentum_breakout` warning tag, trigger badge (`live_momentum_spike` vs
       `slow_grind_accumulation`), dynamic turnover + market-cap rotation, on-demand
       5m/15m RSI & session VWAP, and EGX30/EGX33 market context.
    4. Append the Entry / Stop Loss / Target / R:R trade plan, Gemini's Arabic rationale,
       Cairo timestamp, and read-only disclaimer, joining lines with `"\n"`.
    """
    safe_symbol = html.escape(quote.symbol)
    safe_name = html.escape(quote.name)
    safe_reason = html.escape(signal.reason_ar)

    risk = signal.entry - signal.stop_loss
    reward = signal.target - signal.entry
    rr_ratio = (reward / risk) if risk > 0 else 0.0
    risk_pct = (risk / signal.entry) * 100.0 if signal.entry > 0 else 0.0
    reward_pct = (reward / signal.entry) * 100.0 if signal.entry > 0 else 0.0

    price_str = f"{quote.price:.2f}" if quote.price is not None else "-"
    change_str = f"{quote.change_pct:+.2f}%" if quote.change_pct is not None else "-"
    low_str = f"{quote.low:.2f}" if quote.low is not None else "-"
    high_str = f"{quote.high:.2f}" if quote.high is not None else "-"

    vwap_val = intraday_context.session_vwap if intraday_context else None
    rsi_5m = intraday_context.rsi_5m if intraday_context else None
    rsi_15m = intraday_context.rsi_15m if intraday_context else None
    vwap_str = f"{vwap_val:.2f}" if vwap_val is not None else "-"
    rsi_parts = []
    if rsi_5m is not None:
        rsi_parts.append(f"5m: {rsi_5m:.1f}")
    if rsi_15m is not None:
        rsi_parts.append(f"15m: {rsi_15m:.1f}")
    rsi_str = " | ".join(rsi_parts) if rsi_parts else "-"

    lines = [
        f"🟢 <b>إشارة مضاربة لحظية (EGX33 شريعة): <code>{safe_symbol}</code></b>",
        f"🏢 {safe_name}",
    ]
    if stage1_tags is not None:
        tier_badge = (
            "🔥 <b>سيولة تراكمية قوية</b>"
            if stage1_tags.cumulative_tier == "strong"
            else "⚖️ <b>سيولة متوسطة</b>"
        )
        lines.append(tier_badge)
        if stage1_tags.momentum_regime == "high_momentum_breakout":
            lines.append("⚠️ <b>تحذير زخم مرتفع (High Momentum Breakout)</b>")
        if stage1_tags.trigger_type == "slow_grind_accumulation":
            lines.append("🐢 <b>تجميع تدريجي هادئ (Slow Grind Accumulation)</b>")
    lines.append("")
    if momentum is not None and (
        stage1_tags is None or stage1_tags.trigger_type == "live_momentum_spike"
    ):
        vol_ratio_str = (
            f"{momentum.volume_ratio:.1f}x" if momentum.volume_ratio is not None else "-"
        )
        lines += [
            f"⚡ <b>قفزة {momentum.jump_pct:+.2f}% خلال {momentum.window_minutes:.0f} دقيقة</b> "
            f"| حجم التداول {vol_ratio_str} المعتاد",
            "",
        ]
    lines += [
        "📊 <b>بيانات السوق:</b>",
        f"• السعر اللحظي: <b>{price_str} EGP</b> ({change_str})",
    ]
    if turnover is not None:
        turnover_str = format_egp_millions(turnover.current_turnover_egp)
        pace_part = (
            f" (<b>{turnover.relative_turnover_ratio:.1f}x pace</b>)"
            if turnover.relative_turnover_ratio is not None
            else ""
        )
        mcap_part = (
            f" | دوران القيمة السوقية: <b>{turnover.turnover_to_mcap_pct:.2f}%</b>"
            if turnover.turnover_to_mcap_pct is not None
            else ""
        )
        lines.append(f"• السيولة المتداولة: <b>{turnover_str}</b>{pace_part}{mcap_part}")
    lines += [
        f"• متوسط السعر المرجح (VWAP): <b>{vwap_str} EGP</b> | RSI: <b>{rsi_str}</b>",
        f"• مدى الجلسة: {low_str} — {high_str} EGP",
    ]
    if market_context is not None and (
        market_context.egx30_change_pct is not None
        or market_context.egx33_change_pct is not None
    ):
        egx30_s = (
            f"{market_context.egx30_change_pct:+.2f}%"
            if market_context.egx30_change_pct is not None
            else "-"
        )
        egx33_s = (
            f"{market_context.egx33_change_pct:+.2f}%"
            if market_context.egx33_change_pct is not None
            else "-"
        )
        lines.append(f"• سياق السوق: EGX30 (<b>{egx30_s}</b>) | EGX33 (<b>{egx33_s}</b>)")
    lines += [
        "",
        "🎯 <b>خطة التداول المقترحة:</b>",
        f"• الدخول: <b>{signal.entry:.2f} EGP</b>",
        f"• وقف الخسارة: <b>{signal.stop_loss:.2f} EGP</b> (-{risk_pct:.2f}%)",
        f"• الهدف: <b>{signal.target:.2f} EGP</b> (+{reward_pct:.2f}%)",
        f"• العائد للمخاطرة (R:R): <b>1 : {rr_ratio:.2f}</b>",
        "",
        f"🧠 <b>السبب:</b> {safe_reason}",
        "",
        f"🕒 {cairo_dt.strftime('%H:%M')} بتوقيت القاهرة | ⚠️ تنبيه تحليلي للقراءة فقط — راجع العمولات وقائمة T+0 قبل التنفيذ.",
    ]
    return "\n".join(lines)


def format_trailing_stop_alert_ar(event: AlertEvent, cairo_dt: datetime) -> str:
    """Format an Arabic Telegram HTML update when a position's trailing stop activates.

    Algorithm:
    1. HTML-escape `symbol` and `name` from `event.alert`.
    2. Show current live price (+1.5%+ above entry), original entry, and the raised
       breakeven stop loss (`entry * 1.005`) plus Cairo timestamp.
    """
    safe_symbol = html.escape(event.alert.symbol)
    safe_name = html.escape(event.alert.name)
    lines = [
        f"🟡 <b>تحديث وقف خسارة متحرك (Trailing Stop): <code>{safe_symbol}</code></b>",
        f"🏢 {safe_name}",
        "",
        f"• سعر الدخول: <b>{event.alert.entry:.2f} EGP</b>",
        f"• السعر اللحظي: <b>{event.live_price:.2f} EGP</b> ({event.gross_pnl_pct:+.2f}%)",
        f"• وقف الخسارة الجديد (نقطة التعادل + العمولات): <b>{event.alert.stop_loss:.2f} EGP</b>",
        f"• الهدف المتبقي: <b>{event.alert.target:.2f} EGP</b>",
        "",
        f"🕒 {cairo_dt.strftime('%H:%M')} بتوقيت القاهرة | تم تأمين الصفقة برفع وقف الخسارة فوق نقطة الدخول بـ 0.5%.",
    ]
    return "\n".join(lines)


def format_exit_alert_ar(event: AlertEvent, cairo_dt: datetime) -> str:
    """Format an Arabic Telegram HTML EXIT alert for target, stop, or 14:10 EOD close.

    Algorithm:
    1. HTML-escape `symbol` and `name`, and map `event.reason` to a clear Arabic label via
       `_EXIT_REASON_AR`.
    2. Choose a green/red header icon based on `event.net_pnl_pct >= 0`.
    3. Display entry price, exit price, gross P&L %, net P&L % (after 0.5% round-trip
       fees), and Cairo timestamp.
    """
    safe_symbol = html.escape(event.alert.symbol)
    safe_name = html.escape(event.alert.name)
    reason_label = _EXIT_REASON_AR.get(event.reason, html.escape(event.reason))
    icon = "✅" if event.net_pnl_pct >= 0 else "🔴"

    lines = [
        f"{icon} <b>إشارة خروج (EXIT): <code>{safe_symbol}</code></b>",
        f"🏢 {safe_name}",
        f"📌 السبب: <b>{reason_label}</b>",
        "",
        f"• سعر الدخول: <b>{event.alert.entry:.2f} EGP</b>",
        f"• سعر الخروج اللحظي: <b>{event.live_price:.2f} EGP</b>",
        f"• الربح/الخسارة قبل العمولات: <b>{event.gross_pnl_pct:+.2f}%</b>",
        f"• الصافي التقديري بعد عمولات 0.5%: <b>{event.net_pnl_pct:+.2f}%</b>",
        "",
        f"🕒 {cairo_dt.strftime('%H:%M')} بتوقيت القاهرة | تم إغلاق المتابعة وتسجيل الصفقة في سجل التداول الورقي.",
    ]
    return "\n".join(lines)


class TelegramNotifier:
    """Outbound-only Telegram notifier locked to a single chat ID."""

    def __init__(self, bot_token: str, chat_id: str, timeout: float = 15.0) -> None:
        """Configure the outbound `sendMessage` endpoint for a single `chat_id`.

        Algorithm:
        1. Strip whitespace from `bot_token` and `chat_id` and store `timeout`.
        2. Pre-build the Bot API `sendMessage` URL; no `getUpdates` or webhook listener
           is ever registered so incoming messages are structurally ignored.
        """
        self._bot_token = bot_token.strip()
        self._chat_id = chat_id.strip()
        self._timeout = timeout
        self._endpoint = f"https://api.telegram.org/bot{self._bot_token}/sendMessage"

    def _redact(self, text: str) -> str:
        """Scrub the bot token from any error or HTTP response string before logging.

        Algorithm:
        If `self._bot_token` is non-empty, replace every occurrence of it in `text` with
        `"<REDACTED>"`; otherwise return `text` unchanged.
        """
        if self._bot_token:
            return text.replace(self._bot_token, "<REDACTED>")
        return text

    def send_message(self, text: str, dry_run: bool = False) -> bool:
        """Send an HTML message to the single configured `chat_id`.

        Algorithm:
        1. If `dry_run` is `True`, log `text` locally and return `True` without making any
           HTTP request.
        2. Build the Telegram `sendMessage` JSON payload targeting `self._chat_id` with
           `parse_mode="HTML"` and link previews disabled.
        3. Send `requests.post(self._endpoint, json=payload, timeout=self._timeout)`.
        4. Verify both HTTP `response.ok` and JSON `data["ok"] is True`; on any HTTP,
           API, or transport error, log the sanitized message via `self._redact()` and
           return `False`.
        """
        if dry_run:
            logger.info("[DRY RUN] Telegram alert preview:\n%s", text)
            return True

        payload = {
            "chat_id": self._chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            response = requests.post(
                self._endpoint, json=payload, timeout=self._timeout
            )
            if not response.ok:
                logger.error(
                    "Telegram API returned HTTP %s: %s",
                    response.status_code,
                    self._redact(response.text[:300]),
                )
                return False
            data = response.json()
            if not data.get("ok"):
                logger.error(
                    "Telegram API rejected message: %s",
                    self._redact(str(data)),
                )
                return False
            return True
        except Exception as exc:
            logger.error("Failed to send Telegram message: %s", self._redact(str(exc)))
            return False

    def send_buy_alert(
        self,
        quote: LiveQuote,
        signal: TradeDecision,
        cairo_dt: datetime,
        dry_run: bool = False,
        momentum: MomentumSignal | None = None,
        turnover: TurnoverMetrics | None = None,
        intraday_context: IntradayContext | None = None,
        market_context: MarketContext | None = None,
        stage1_tags: Stage1Tags | None = None,
    ) -> bool:
        """Format and deliver an Arabic BUY alert for a validated trade signal.

        Algorithm:
        1. Render the HTML body via `format_buy_alert_ar(...)` including liquidity tier
           badge, trigger type, and optional `high_momentum_breakout` warning tag.
        2. Dispatch it through `self.send_message(message, dry_run=dry_run)`.
        """
        message = format_buy_alert_ar(
            quote,
            signal,
            cairo_dt,
            momentum=momentum,
            turnover=turnover,
            intraday_context=intraday_context,
            market_context=market_context,
            stage1_tags=stage1_tags,
        )
        return self.send_message(message, dry_run=dry_run)

    def send_trailing_stop_alert(
        self,
        event: AlertEvent,
        cairo_dt: datetime,
        dry_run: bool = False,
    ) -> bool:
        """Format and deliver an Arabic trailing-stop breakeven update.

        Algorithm:
        Renders `format_trailing_stop_alert_ar(event, cairo_dt)` and dispatches via
        `self.send_message(..., dry_run=dry_run)`.
        """
        return self.send_message(
            format_trailing_stop_alert_ar(event, cairo_dt), dry_run=dry_run
        )

    def send_exit_alert(
        self,
        event: AlertEvent,
        cairo_dt: datetime,
        dry_run: bool = False,
    ) -> bool:
        """Format and deliver an Arabic EXIT alert (target, stop, or 14:10 EOD close).

        Algorithm:
        Renders `format_exit_alert_ar(event, cairo_dt)` and dispatches via
        `self.send_message(..., dry_run=dry_run)`.
        """
        return self.send_message(
            format_exit_alert_ar(event, cairo_dt), dry_run=dry_run
        )

    def send_test_message(self) -> bool:
        """Send a one-off Arabic connectivity test message to `TELEGRAM_CHAT_ID`.

        Algorithm:
        Builds a fixed Arabic read-only status banner and dispatches it via
        `self.send_message(message, dry_run=False)`.
        """
        message = (
            "✅ <b>اختبار اتصال بوت متابعة البورصة المصرية (EGX)</b>\n"
            "البوت يعمل بنجاح في وضع القراءة فقط، ولا يستقبل أو يعالج أي رسائل واردة."
        )
        return self.send_message(message, dry_run=False)
