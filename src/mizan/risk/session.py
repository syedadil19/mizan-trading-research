"""US regular-session check (Core hours only: 09:30-16:00 America/New_York, Mon-Fri).

Holidays and early closes are DATA, kept in config/market_calendar.yaml (sourced from the NYSE page,
cross-checked against Nasdaq) and loaded with ``load_calendar``. ``MarketCalendar`` is the ONLY public
way to ask whether the market is open: it validates its own data, treats any year outside its declared
coverage as closed, and refuses timestamps without a real UTC offset (fail closed).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

DEFAULT_CALENDAR_PATH = Path(__file__).resolve().parents[3] / "config" / "market_calendar.yaml"

NY = ZoneInfo("America/New_York")
OPEN = time(9, 30)
CLOSE = time(16, 0)
MIN_HOLIDAYS_PER_YEAR = 9   # NYSE observes 9 or 10 full-day closures a year


def _require_offset(dt: datetime) -> None:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("clock must return a timezone-aware datetime")


def _thanksgiving(year: int) -> date:
    """4th Thursday of November: a rule, so it can cross-check the data."""
    first = date(year, 11, 1)
    return first + timedelta(days=(3 - first.weekday()) % 7 + 21)


@dataclass(frozen=True)
class MarketCalendar:
    """Exchange calendar with an explicit coverage window. Outside ``years`` the market is treated as
    CLOSED (fail closed): the guard must never trade on dates the calendar data does not cover."""

    years: frozenset[int]
    holidays: frozenset[date]
    early_closes: Mapping[date, time] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.years:
            raise ValueError("calendar must declare at least one covered year")
        for d in set(self.holidays) | set(self.early_closes):
            if d.year not in self.years:
                raise ValueError(f"{d} is outside declared years {sorted(self.years)}")
            if d.weekday() >= 5:
                raise ValueError(f"{d} falls on a weekend")
        both = set(self.holidays) & set(self.early_closes)
        if both:
            raise ValueError(f"dates both holiday and early close: {sorted(both)}")
        for d, t in self.early_closes.items():
            if not OPEN < t < CLOSE:
                raise ValueError(f"early close {t} on {d} must be after {OPEN} and before {CLOSE}")
        # Adding a year to `years` without its holidays would silently treat every weekday as open.
        for year in sorted(self.years):
            in_year = {d for d in self.holidays if d.year == year}
            if len(in_year) < MIN_HOLIDAYS_PER_YEAR:
                raise ValueError(f"{year} is covered but lists only {len(in_year)} holidays "
                                 f"(NYSE has at least {MIN_HOLIDAYS_PER_YEAR}): add them or drop the year")
            if _thanksgiving(year) not in in_year:
                raise ValueError(f"{year}: Thanksgiving ({_thanksgiving(year)}) is missing from holidays")

    def is_trading_day(self, d: date) -> bool:
        """True for a regular trading day. Raises for a year the calendar does not cover (never guesses)."""
        if d.year not in self.years:
            raise ValueError(f"market calendar does not cover {d.year} (update config/market_calendar.yaml)")
        return d.weekday() < 5 and d not in self.holidays

    def trading_days(self, start: date, end: date) -> list[date]:
        """Trading days from ``start`` to ``end`` inclusive."""
        if end < start:
            raise ValueError("end before start")
        days, d = [], start
        while d <= end:
            if self.is_trading_day(d):
                days.append(d)
            d += timedelta(days=1)
        return days

    def session_open_close(self, d: date) -> tuple[datetime, datetime]:
        """The regular session of a trading day as timezone-aware New York datetimes (early closes honoured)."""
        if not self.is_trading_day(d):
            raise ValueError(f"{d} is not a trading day")
        return (datetime.combine(d, OPEN, tzinfo=NY),
                datetime.combine(d, self.early_closes.get(d, CLOSE), tzinfo=NY))

    def day_order_may_expire(self, last_working: datetime, now: datetime) -> bool:
        """The calendar's part of expiry (``docs/RISK-GUARD.md``, rule 2) for a DAY order last seen
        working, or never seen and sent, at ``last_working``: True on a later New York date, once a regular
        session has closed AFTER that moment. The caller must still know the order is DAY and read the open list
        and its status.

        False, never an error, when either moment falls in a year the calendar does not cover: the order then
        stays counted. False too when the clock has stepped back."""
        _require_offset(last_working)
        _require_offset(now)
        first, today = last_working.astimezone(NY).date(), now.astimezone(NY).date()
        if today <= first or first.year not in self.years or today.year not in self.years:
            return False
        day = first
        while day <= today:
            if day.year in self.years and self.is_trading_day(day):
                if last_working < self.session_open_close(day)[1] <= now:
                    return True
            day += timedelta(days=1)
        return False

    def closed_reason(self, dt: datetime, close_buffer_seconds: float = 0.0) -> str | None:
        """None if regular trading is open at ``dt``; otherwise why not. ``close_buffer_seconds`` treats the
        last N seconds before the close as closed, because an order checked at 15:59:59.9 can reach the
        exchange after the bell."""
        _require_offset(dt)
        local = dt.astimezone(NY)
        if local.year not in self.years:
            return f"market calendar does not cover {local.year} (update config/market_calendar.yaml)"
        if local.weekday() >= 5 or local.date() in self.holidays:
            return "outside regular session (weekend or exchange holiday)"
        close = self.early_closes.get(local.date(), CLOSE)
        last_order = datetime.combine(local.date(), close, tzinfo=NY) - timedelta(seconds=close_buffer_seconds)
        if local.time() < OPEN or local >= last_order:
            return (f"outside regular session ({OPEN:%H:%M}-{close:%H:%M} ET on this date, "
                    f"orders refused in the last {close_buffer_seconds:g}s)")
        return None


def _as_date(v: object) -> date:
    return v if isinstance(v, date) and not isinstance(v, datetime) else date.fromisoformat(str(v))


def _as_time(d: date, v: object) -> time:
    if isinstance(v, str):
        try:
            return time.fromisoformat(v)
        except ValueError:
            pass
    # YAML 1.1 reads an unquoted 13:00 as the integer 780 (sexagesimal), so it must be quoted.
    raise ValueError(f"early close for {d} must be a quoted 'HH:MM' string, got {v!r}")


def load_calendar(path: Path = DEFAULT_CALENDAR_PATH) -> MarketCalendar:
    """Load config/market_calendar.yaml; MarketCalendar validates it so a bad edit fails loudly."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    early = {}
    for d, t in (raw.get("early_closes") or {}).items():
        day = _as_date(d)
        early[day] = _as_time(day, t)
    return MarketCalendar(frozenset(int(y) for y in raw["years"]),
                          frozenset(_as_date(d) for d in raw["holidays"]), early)
