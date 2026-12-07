"""Bar data contract: one bar, a validated-by-contract series of bars, and the conventions around them.

Conventions (the P1 "data contract"):
- ``Bar.ts`` is the bar's START time. In a ``BarSeries`` it must be UTC ISO-8601 ``YYYY-MM-DDTHH:MM:SSZ``,
  so string order equals time order and the simulator's string comparison is safe. (Raw ``Bar`` objects
  elsewhere, e.g. in unit tests, may still use any label that sorts correctly.)
- Daily bars are stamped with the session OPEN (09:30 New York, or early-close-aware open), in UTC.
- Intraday bars start on the grid ``session_open + k * timeframe`` and the last one may be shorter.
- Every series declares its ``Adjustment`` and must not be mixed with another in one replay. Webull
  says daily-and-above bars are forward-adjusted and intraday bars are NOT (docs/DECISIONS.md D4).
- Prices are ``Decimal``. Volume is shares (may be None for sources that lack it).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum

TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class Timeframe(str, Enum):
    M1 = "M1"
    M5 = "M5"
    H1 = "H1"
    D1 = "D1"

    @property
    def minutes(self) -> int | None:
        """Bar length in minutes; None for daily bars (one bar per session)."""
        return {"M1": 1, "M5": 5, "H1": 60}.get(self.value)


class Adjustment(str, Enum):
    NONE = "none"                      # raw prices (what Webull intraday bars are)
    SPLIT = "split"                    # split-adjusted by Mizan (adjust_for_splits)
    SPLIT_DIVIDEND = "split_dividend"  # history rescaled to today's price level (Webull "forward-adjusted"
                                       # daily bars; exact semantics still to be verified against real data)


def ts_from_datetime(dt: datetime) -> str:
    """Timezone-aware datetime -> canonical UTC bar timestamp."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("bar timestamps must come from timezone-aware datetimes")
    return dt.astimezone(timezone.utc).strftime(TS_FORMAT)


def datetime_from_ts(ts: str) -> datetime:
    """Canonical UTC bar timestamp -> aware UTC datetime. Raises ValueError for any other format."""
    return datetime.strptime(ts, TS_FORMAT).replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Bar:
    """``ts`` is an opaque label that must sort lexicographically in time order (see module docstring);
    the simulator rejects a bar whose ts is not strictly greater than the last one for that symbol.
    ``volume`` (shares) is optional but REQUIRED when the simulator caps participation. Prices must
    already be adjusted consistently (the simulator does not model corporate actions)."""

    ts: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal | None = None

    def __post_init__(self) -> None:
        if not (self.low <= self.open <= self.high and self.low <= self.close <= self.high):
            raise ValueError(f"inconsistent bar {self}")
        if self.low <= 0:
            raise ValueError(f"non-positive price in bar {self}")
        if self.volume is not None and self.volume < 0:
            raise ValueError(f"negative volume in bar {self}")


@dataclass(frozen=True)
class BarSeries:
    """A symbol's bars with the metadata needed to use them safely. Construction only checks shape;
    ``validate_series`` (data/validation.py) checks the content against the exchange calendar."""

    symbol: str
    timeframe: Timeframe
    adjustment: Adjustment
    bars: tuple[Bar, ...]
    source: str                     # where the bars came from, e.g. "webull-uat", "synthetic"
    is_synthetic: bool              # REQUIRED (no "real" default): synthetic or hand-built data may exercise
                                    # code but NEVER support a performance claim
    fetched_at: str | None = None   # UTC bar-style timestamp of the download, when applicable

    def __post_init__(self) -> None:
        if not self.symbol or not self.symbol.isalpha() or not self.symbol.isupper():
            raise ValueError(f"bad symbol {self.symbol!r}")
        object.__setattr__(self, "bars", tuple(self.bars))
        if not isinstance(self.timeframe, Timeframe) or not isinstance(self.adjustment, Adjustment):
            raise TypeError("timeframe and adjustment must be Timeframe / Adjustment members")
        if not self.source:
            raise ValueError("source is required (provenance matters)")
        if not isinstance(self.is_synthetic, bool):
            raise TypeError("is_synthetic must be True or False")

    def __len__(self) -> int:
        return len(self.bars)


def slice_series(series: BarSeries, start_ts: str | None, end_ts: str | None) -> BarSeries:
    """The bars with ``start_ts <= ts < end_ts`` (either bound may be None = open). Same metadata."""
    from dataclasses import replace

    bars = tuple(b for b in series.bars
                 if (start_ts is None or b.ts >= start_ts) and (end_ts is None or b.ts < end_ts))
    return replace(series, bars=bars)
