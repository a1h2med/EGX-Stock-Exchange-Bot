"""Offline unit tests for CSV paper-trading logger (`paper_trades.csv`)."""

import csv
from datetime import datetime
from pathlib import Path

from scanner.market_hours import CAIRO_TZ
from scanner.paper_logger import PAPER_TRADES_HEADER, PaperTradeLogger


def test_logs_buy_and_exit_rows_with_header_and_net_pnl(tmp_path: Path) -> None:
    csv_file = tmp_path / "paper_trades.csv"
    logger = PaperTradeLogger(csv_file)

    t_buy = datetime(2026, 12, 17, 11, 15, 30, tzinfo=CAIRO_TZ)
    t_exit = datetime(2026, 12, 17, 12, 5, 10, tzinfo=CAIRO_TZ)

    logger.log_buy(t_buy, "tmgh", 85.0)
    logger.log_exit(t_exit, "tmgh", 85.0, 86.7, "TARGET_HIT")  # +2.0% gross -> +1.50% net

    with csv_file.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))

    assert len(rows) == 3
    assert tuple(rows[0]) == PAPER_TRADES_HEADER
    assert rows[1] == ["2026-12-17 11:15:30", "TMGH", "85.0000", "", "BUY", ""]
    assert rows[2] == ["2026-12-17 12:05:10", "TMGH", "85.0000", "86.7000", "TARGET_HIT", "1.50"]
