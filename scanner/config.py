"""Configuration loader and secret validation for the EGX scanner."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Configurable Stage-1 Turnover, Momentum, Anti-Hype & Breakout Guard thresholds
MIN_RELATIVE_TURNOVER = 1.0
STRONG_RELATIVE_TURNOVER = 1.8
MIN_TURNOVER_FLOOR_EGP = 500_000.0
MIN_WINDOW_VOLUME_RATIO = 2.0
ANTI_HYPE_JUMP_PCT = 3.5
SLOW_GRIND_MIN_CHANGE_PCT = 1.5
MAX_DISTANCE_FROM_HIGH_PCT = 0.5
ROUND_TRIP_FEE_PCT = 0.5

_PLACEHOLDER_PREFIXES = ("your_", "changeme", "example", "<")
_TICKER_RE = re.compile(r"^[A-Z0-9]{2,8}$")


def mask_secret(value: str) -> str:
    """Mask a secret string so only its outer characters are shown in logs.

    Algorithm:
    1. Strip leading/trailing whitespace from `value`.
    2. If the remaining length is `<= 8`, return `"***"` so short tokens are never exposed.
    3. Otherwise keep only the first 4 and last 4 characters separated by `"..."`.
    """
    cleaned = value.strip()
    if len(cleaned) <= 8:
        return "***"
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def _parse_bool(raw: str | None, default: bool, name: str) -> bool:
    """Parse an environment variable string into a strict boolean.

    Algorithm:
    1. If `raw` is `None` or blank after `.strip()`, return `default`.
    2. Lowercase the stripped value and match against truthy (`1`, `true`, `yes`, `on`)
       or falsy (`0`, `false`, `no`, `off`) literal sets.
    3. Raise `ValueError` referencing `name` for any unrecognized string.
    """
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _parse_int(raw: str | None, default: int, name: str, minimum: int = 1) -> int:
    """Parse and lower-bound validate an integer environment variable.

    Algorithm:
    1. If `raw` is `None` or blank, return `default`.
    2. Convert `raw.strip()` using `int()`; wrap any `ValueError` with the variable name.
    3. Enforce `value >= minimum`, raising `ValueError` if violated.
    """
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _parse_float(raw: str | None, default: float, name: str, minimum: float = 0.0) -> float:
    """Parse and lower-bound validate a floating-point environment variable.

    Algorithm:
    1. If `raw` is `None` or blank, return `default`.
    2. Convert `raw.strip()` using `float()`; wrap any `ValueError` with the variable name.
    3. Enforce `value >= minimum`, raising `ValueError` if violated.
    """
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def is_missing_secret(value: str) -> bool:
    """Return True if a secret is empty or still set to a template placeholder.

    Algorithm:
    1. Strip whitespace; if the string is empty, return `True`.
    2. Lowercase the string and check whether it starts with any prefix in
       `_PLACEHOLDER_PREFIXES` (`"your_"`, `"changeme"`, `"example"`, `"<"`).
    3. Return `True` if any placeholder prefix matches, otherwise `False`.
    """
    cleaned = value.strip()
    if not cleaned:
        return True
    lowered = cleaned.lower()
    return any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def load_universe(file_path: str | Path) -> frozenset[str]:
    """Load and validate the EGX33 Shariah / T+0 ticker universe from a JSON file.

    Expected JSON shape: `{"symbols": ["ADIB", "TMGH", ...], ...optional metadata}`.

    Algorithm:
    1. Verify `file_path` exists on disk; raise `FileNotFoundError` otherwise.
    2. Open the file as UTF-8 and parse JSON via `json.load`; convert `JSONDecodeError`
       into a descriptive `ValueError`.
    3. Extract `data["symbols"]` (requiring `data` to be a dict and `symbols` a non-empty list).
    4. For each entry: assert it is a `str`, strip whitespace, uppercase it, validate it
       matches `_TICKER_RE` (`^[A-Z0-9]{2,8}$` — rejecting exchange prefixes or invalid
       characters), and insert into a deduplicated set.
    5. Return the resulting `frozenset[str]`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Universe file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in universe file {path}: {exc}") from exc

    raw_symbols = data.get("symbols") if isinstance(data, dict) else None
    if not isinstance(raw_symbols, list) or not raw_symbols:
        raise ValueError(f"Universe file {path} must contain a non-empty 'symbols' list")

    symbols: set[str] = set()
    for raw in raw_symbols:
        if not isinstance(raw, str):
            raise ValueError(f"Invalid symbol in {path}: {raw!r} (must be a string)")
        ticker = raw.strip().upper()
        if not _TICKER_RE.match(ticker):
            raise ValueError(f"Invalid EGX ticker in {path}: {raw!r}")
        symbols.add(ticker)
    return frozenset(symbols)


@dataclass(frozen=True)
class Settings:
    """Validated immutable runtime settings for the EGX scanner."""

    gemini_api_key: str
    telegram_bot_token: str
    telegram_chat_id: str
    universe: frozenset[str]
    universe_file: str = "config/egx33_t0.json"
    paper_trades_file: str = "paper_trades.csv"
    gemini_model: str = "gemini-2.5-flash"
    scan_interval_seconds: int = 60
    symbol_cooldown_minutes: int = 30
    max_gemini_calls_per_day: int = 30
    min_relative_turnover: float = MIN_RELATIVE_TURNOVER
    strong_relative_turnover: float = STRONG_RELATIVE_TURNOVER
    min_turnover_floor_egp: float = MIN_TURNOVER_FLOOR_EGP
    max_distance_from_high_pct: float = MAX_DISTANCE_FROM_HIGH_PCT
    min_volume: float = 0.0
    min_jump_pct: float = 1.0
    anti_hype_jump_pct: float = ANTI_HYPE_JUMP_PCT
    slow_grind_min_change_pct: float = SLOW_GRIND_MIN_CHANGE_PCT
    jump_window_min_minutes: float = 5.0
    jump_window_max_minutes: float = 10.0
    min_window_volume_ratio: float = MIN_WINDOW_VOLUME_RATIO
    min_daily_rvol: float = 0.0
    min_target_pct: float = 1.5
    dry_run: bool = False
    log_level: str = "INFO"

    def has_telegram_credentials(self) -> bool:
        """Return True if both Telegram bot token and chat ID are configured.

        Algorithm:
        1. Pass `self.telegram_bot_token` and `self.telegram_chat_id` to `is_missing_secret()`.
        2. Return `True` only when neither credential is empty or a template placeholder.
        """
        return not (
            is_missing_secret(self.telegram_bot_token)
            or is_missing_secret(self.telegram_chat_id)
        )


def load_settings(
    env_path: str | Path | None = None,
    require_ai: bool = True,
    require_telegram: bool = True,
) -> Settings:
    """Load and validate configuration from `.env` and process environment variables.

    Algorithm:
    1. Resolve `env_path` (default `.env`). If the file exists, call
       `load_dotenv(..., override=False)` so explicit OS/shell env vars take precedence.
    2. Read secret env vars (`GEMINI_API_KEY`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`)
       and enforce non-placeholder values via `is_missing_secret()` when `require_ai` or
       `require_telegram` is enabled.
    3. Read `UNIVERSE_FILE` (default `config/egx33_t0.json`) and load its validated ticker
       set via `load_universe()`.
    4. Parse momentum window bounds (`JUMP_WINDOW_MIN_MINUTES`, `JUMP_WINDOW_MAX_MINUTES`)
       and verify `window_max >= window_min`.
    5. Parse all remaining numeric, string, and boolean thresholds (defaulting turnover
       thresholds to the top-level constants `MIN_RELATIVE_TURNOVER` and
       `MIN_TURNOVER_FLOOR_EGP`) and return a frozen `Settings` dataclass.
    """
    resolved_env = Path(env_path) if env_path is not None else Path(".env")
    if resolved_env.exists():
        load_dotenv(dotenv_path=resolved_env, override=False)

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    telegram_bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    telegram_chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    if require_ai and is_missing_secret(gemini_api_key):
        raise ValueError(
            "GEMINI_API_KEY is missing or still set to a placeholder in .env"
        )
    if require_telegram and is_missing_secret(telegram_bot_token):
        raise ValueError(
            "TELEGRAM_BOT_TOKEN is missing or still set to a placeholder in .env"
        )
    if require_telegram and is_missing_secret(telegram_chat_id):
        raise ValueError(
            "TELEGRAM_CHAT_ID is missing or still set to a placeholder in .env"
        )

    universe_file = os.getenv("UNIVERSE_FILE", "config/egx33_t0.json").strip() or "config/egx33_t0.json"
    paper_trades_file = os.getenv("PAPER_TRADES_FILE", "paper_trades.csv").strip() or "paper_trades.csv"
    universe = load_universe(universe_file)

    window_min = _parse_float(
        os.getenv("JUMP_WINDOW_MIN_MINUTES"), 5.0, "JUMP_WINDOW_MIN_MINUTES", minimum=1.0
    )
    window_max = _parse_float(
        os.getenv("JUMP_WINDOW_MAX_MINUTES"), 10.0, "JUMP_WINDOW_MAX_MINUTES", minimum=1.0
    )
    if window_max < window_min:
        raise ValueError(
            f"JUMP_WINDOW_MAX_MINUTES ({window_max}) must be >= JUMP_WINDOW_MIN_MINUTES ({window_min})"
        )

    gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"

    return Settings(
        gemini_api_key=gemini_api_key,
        telegram_bot_token=telegram_bot_token,
        telegram_chat_id=telegram_chat_id,
        universe=universe,
        universe_file=universe_file,
        paper_trades_file=paper_trades_file,
        gemini_model=gemini_model,
        scan_interval_seconds=_parse_int(
            os.getenv("SCAN_INTERVAL_SECONDS"), 60, "SCAN_INTERVAL_SECONDS", minimum=10
        ),
        symbol_cooldown_minutes=_parse_int(
            os.getenv("SYMBOL_COOLDOWN_MINUTES"), 30, "SYMBOL_COOLDOWN_MINUTES", minimum=1
        ),
        max_gemini_calls_per_day=_parse_int(
            os.getenv("MAX_GEMINI_CALLS_PER_DAY"), 30, "MAX_GEMINI_CALLS_PER_DAY", minimum=1
        ),
        min_relative_turnover=_parse_float(
            os.getenv("MIN_RELATIVE_TURNOVER"),
            MIN_RELATIVE_TURNOVER,
            "MIN_RELATIVE_TURNOVER",
            minimum=0.1,
        ),
        strong_relative_turnover=_parse_float(
            os.getenv("STRONG_RELATIVE_TURNOVER"),
            STRONG_RELATIVE_TURNOVER,
            "STRONG_RELATIVE_TURNOVER",
            minimum=0.1,
        ),
        min_turnover_floor_egp=_parse_float(
            os.getenv("MIN_TURNOVER_FLOOR_EGP"),
            MIN_TURNOVER_FLOOR_EGP,
            "MIN_TURNOVER_FLOOR_EGP",
            minimum=0.0,
        ),
        max_distance_from_high_pct=_parse_float(
            os.getenv("MAX_DISTANCE_FROM_HIGH_PCT"),
            MAX_DISTANCE_FROM_HIGH_PCT,
            "MAX_DISTANCE_FROM_HIGH_PCT",
            minimum=0.05,
        ),
        min_volume=_parse_float(os.getenv("MIN_VOLUME"), 0.0, "MIN_VOLUME"),
        min_jump_pct=_parse_float(
            os.getenv("MIN_JUMP_PCT"), 1.0, "MIN_JUMP_PCT", minimum=0.1
        ),
        anti_hype_jump_pct=_parse_float(
            os.getenv("ANTI_HYPE_JUMP_PCT"),
            ANTI_HYPE_JUMP_PCT,
            "ANTI_HYPE_JUMP_PCT",
            minimum=0.5,
        ),
        slow_grind_min_change_pct=_parse_float(
            os.getenv("SLOW_GRIND_MIN_CHANGE_PCT"),
            SLOW_GRIND_MIN_CHANGE_PCT,
            "SLOW_GRIND_MIN_CHANGE_PCT",
            minimum=0.1,
        ),
        jump_window_min_minutes=window_min,
        jump_window_max_minutes=window_max,
        min_window_volume_ratio=_parse_float(
            os.getenv("MIN_WINDOW_VOLUME_RATIO"),
            MIN_WINDOW_VOLUME_RATIO,
            "MIN_WINDOW_VOLUME_RATIO",
            minimum=0.1,
        ),
        min_daily_rvol=_parse_float(os.getenv("MIN_DAILY_RVOL"), 0.0, "MIN_DAILY_RVOL"),
        min_target_pct=_parse_float(
            os.getenv("MIN_TARGET_PCT"), 1.5, "MIN_TARGET_PCT", minimum=0.5
        ),
        dry_run=_parse_bool(os.getenv("DRY_RUN"), False, "DRY_RUN"),
        log_level=log_level,
    )
