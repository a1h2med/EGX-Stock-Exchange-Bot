"""CSV paper-trading journal logging every BUY and EXIT alert with net P&L."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from scanner.config import ROUND_TRIP_FEE_PCT

PAPER_TRADES_HEADER = (
    "timestamp",
    "symbol",
    "entry",
    "exit_price",
    "exit_reason",
    "net_pnl_pct",
)


class PaperTradeLogger:
    """Appends BUY and EXIT alert records to `paper_trades.csv`."""

    def __init__(
        self,
        csv_path: str | Path = "paper_trades.csv",
        fee_pct: float = ROUND_TRIP_FEE_PCT,
    ) -> None:
        """Configure the CSV destination path and fee deduction percentage.

        Algorithm:
        Stores `self._path = Path(csv_path)` and `self._fee_pct = fee_pct` (default 0.5%).
        File creation is deferred until the first log write so dry inspections leave no
        empty files behind.
        """
        self._path = Path(csv_path)
        self._fee_pct = fee_pct

    @property
    def path(self) -> Path:
        """Return the configured CSV `Path`.

        Algorithm:
        Returns `self._path` set in `__init__()`.
        """
        return self._path

    def _append_row(self, row: list[str]) -> None:
        """Ensure parent directory + header row exist, then append a single CSV row.

        Algorithm:
        1. Create any missing parent directories via `self._path.parent.mkdir(...)`.
        2. Check whether `self._path` does not exist or has size 0 (`write_header`).
        3. Open in UTF-8 append mode (`newline=""`), write `PAPER_TRADES_HEADER` if
           needed, and write `row` via `csv.writer`.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self._path.exists() or self._path.stat().st_size == 0
        with self._path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(PAPER_TRADES_HEADER)
            writer.writerow(row)

    def log_buy(self, timestamp: datetime, symbol: str, entry: float) -> None:
        """Record a new BUY alert row in `paper_trades.csv`.

        Algorithm:
        Formats `timestamp` as ISO-8601 (`YYYY-MM-DD HH:MM:SS`), uppercases `symbol`,
        formats `entry` to 4 decimals, sets `exit_price=""`, `exit_reason="BUY"`, and
        `net_pnl_pct=""`, and appends the row via `_append_row()`.
        """
        self._append_row(
            [
                timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                symbol.strip().upper(),
                f"{entry:.4f}",
                "",
                "BUY",
                "",
            ]
        )

    def log_exit(
        self,
        timestamp: datetime,
        symbol: str,
        entry: float,
        exit_price: float,
        exit_reason: str,
        net_pnl_pct: float | None = None,
    ) -> None:
        """Record an EXIT alert row in `paper_trades.csv` with net P&L after 0.5% fees.

        Algorithm:
        1. If `net_pnl_pct` is not explicitly supplied, compute
           `((exit_price - entry) / entry) * 100.0 - self._fee_pct` (0.5% fee deduction).
        2. Format `timestamp`, uppercase `symbol`, `entry` (4 decimals), `exit_price`
           (4 decimals), `exit_reason`, and `net_pnl_pct` (2 decimals), then append via
           `_append_row()`.
        """
        if net_pnl_pct is None:
            gross = ((exit_price - entry) / entry) * 100.0 if entry > 0 else 0.0
            computed_net = round(gross - self._fee_pct, 2)
        else:
            computed_net = round(net_pnl_pct, 2)

        self._append_row(
            [
                timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                symbol.strip().upper(),
                f"{entry:.4f}",
                f"{exit_price:.4f}",
                exit_reason,
                f"{computed_net:.2f}",
            ]
        )
