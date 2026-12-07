"""Validate a ``BarSeries`` against the exchange calendar: the P1 "validate bars, timezone, gaps" step.

Severity: an ERROR makes the series unusable for replay (wrong timestamps, duplicates, bars outside the
session, missing volume when volume is required). A WARNING is something a human should look at but does
not invalidate the data (gaps, big moves, zero volume, a jump that looks like an unadjusted split).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal

from mizan.data.bars import BarSeries, Timeframe, datetime_from_ts
from mizan.risk.session import NY, MarketCalendar

MAX_ISSUES_PER_KIND = 20
# An overnight/bar-to-bar jump near k or 1/k looks like a split (or reverse split): 5:4, 4:3, 3:2, 2:1, ...
SPLIT_RATIOS = tuple(Decimal(n) / Decimal(d) for n, d in
                     ((5, 4), (4, 3), (3, 2), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (10, 1),
                      (15, 1), (20, 1)))
SPLIT_MIN_GAP = Decimal("0.15")      # every gap beyond this is flagged, split-shaped or not (5:4 is a 20% fall)
SPLIT_TOLERANCE = Decimal("0.02")    # relative closeness to the ratio
# A high/low far beyond the open-close body is probably a bad print. "Far" is judged against the symbol itself:
MAX_WICK = Decimal("0.25")           # always flagged beyond this
WICK_FLOOR = Decimal("0.05")         # never flagged within this
WICK_RANGES = Decimal(5)             # in between: beyond this many times the median bar range (high/low - 1)
MIN_BARS_FOR_RANGE = 10              # too few bars to know what is normal: only MAX_WICK applies


class SeriesValidationError(ValueError):
    """The series failed validation with at least one error."""


@dataclass(frozen=True)
class Issue:
    severity: str          # "error" | "warning"
    kind: str
    ts: str | None
    detail: str


@dataclass(frozen=True)
class ValidationReport:
    issues: tuple[Issue, ...]
    expected_bars: int     # calendar-implied number of bars between the first and last trading day
    present_bars: int      # bars that landed on a calendar slot

    @property
    def errors(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "error")

    @property
    def warnings(self) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.severity == "warning")

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def coverage(self) -> Decimal:
        """Share of calendar slots that have a bar (1 = no gaps)."""
        return Decimal(1) if self.expected_bars == 0 else Decimal(self.present_bars) / Decimal(self.expected_bars)

    def kinds(self) -> set[str]:
        return {i.kind for i in self.issues}

    def raise_if_errors(self) -> None:
        if self.errors:
            first = "; ".join(f"{i.kind}@{i.ts}: {i.detail}" for i in self.errors[:3])
            raise SeriesValidationError(f"{len(self.errors)} validation error(s): {first}")


def session_slots(calendar: MarketCalendar, d: date, timeframe: Timeframe) -> list[datetime]:
    """Expected bar START times (aware, New York) for one trading day. Daily: the open. Intraday: the grid
    ``open + k * timeframe`` up to the close (an early close shortens the grid; the last bar may be short)."""
    open_, close = calendar.session_open_close(d)
    if timeframe is Timeframe.D1:
        return [open_]
    step, slots, t = timedelta(minutes=timeframe.minutes), [], open_
    while t < close:
        slots.append(t)
        t += step
    return slots


def previous_slot(calendar: MarketCalendar, moment: datetime, timeframe: Timeframe) -> datetime | None:
    """The calendar slot just before ``moment`` (None if the calendar cannot say)."""
    day = moment.astimezone(NY).date()
    for _ in range(15):                              # no exchange closure lasts two weeks
        try:
            slots = session_slots(calendar, day, timeframe) if calendar.is_trading_day(day) else []
        except ValueError:
            return None
        earlier = [s for s in slots if s < moment]
        if earlier:
            return earlier[-1]
        day -= timedelta(days=1)
    return None


def wick_limit(series: BarSeries) -> Decimal:
    """How far beyond the body a high or low may reach before it is flagged, for THIS series."""
    ranges = sorted(b.high / b.low - 1 for b in series.bars if b.low > 0)
    if len(ranges) < MIN_BARS_FOR_RANGE:
        return MAX_WICK
    return min(MAX_WICK, max(WICK_FLOOR, WICK_RANGES * ranges[len(ranges) // 2]))


def coverage_warnings(series: Mapping[str, BarSeries]) -> list[str]:
    """Cross-symbol gaps a single-series check cannot see: a symbol that starts late, stops early or misses
    timestamps the others have (it would then sit in cash, or keep a held position at a stale price)."""
    stamps = {sym: {b.ts for b in s.bars} for sym, s in series.items() if s.bars}
    if len(stamps) < 2:
        return []
    union = set().union(*stamps.values())
    first, last = min(union), max(union)
    out = []
    for sym in sorted(stamps):
        have = stamps[sym]
        if min(have) > first:
            out.append(f"{sym}: data starts {min(have)}, later than other symbols ({first})")
        if max(have) < last:
            out.append(f"{sym}: data stops {max(have)}, before other symbols ({last})")
        missing = len({t for t in union if min(have) <= t <= max(have)} - have)
        if missing:
            out.append(f"{sym}: {missing} timestamp(s) missing that other symbols have")
    return out


def validate_series(series: BarSeries, calendar: MarketCalendar, *, max_jump: Decimal = Decimal("0.40"),
                    require_volume: bool = False) -> ValidationReport:
    issues: list[Issue] = []
    counts: dict[str, int] = {}

    def add(severity: str, kind: str, ts: str | None, detail: str) -> None:
        counts[kind] = counts.get(kind, 0) + 1
        if counts[kind] <= MAX_ISSUES_PER_KIND:
            issues.append(Issue(severity, kind, ts, detail))
        elif counts[kind] == MAX_ISSUES_PER_KIND + 1:
            issues.append(Issue(severity, kind + "_more", None, f"further {kind} issues suppressed"))

    if not series.bars:
        add("error", "empty", None, "series has no bars")
        return ValidationReport(tuple(issues), 0, 0)

    # 1. timestamps: canonical format, strictly increasing
    parsed: list[tuple[int, datetime]] = []
    for i, b in enumerate(series.bars):
        try:
            parsed.append((i, datetime_from_ts(b.ts)))
        except ValueError:
            add("error", "bad_timestamp", b.ts, "not canonical UTC 'YYYY-MM-DDTHH:MM:SSZ'")
    previous = None
    for i, dt in parsed:
        ts = series.bars[i].ts
        if previous is not None:
            if dt == previous:
                add("error", "duplicate", ts, "same timestamp as the previous bar")
            elif dt < previous:
                add("error", "out_of_order", ts, "earlier than the previous bar")
        previous = dt if previous is None or dt > previous else previous

    # 2. every bar sits on a calendar slot of a trading day
    slots_by_day: dict[date, set[datetime]] = {}
    present_by_day: dict[date, set[datetime]] = {}
    for i, dt in parsed:
        ts = series.bars[i].ts
        local_day = dt.astimezone(NY).date()
        try:
            if local_day not in slots_by_day:
                slots_by_day[local_day] = ({s.astimezone(dt.tzinfo) for s in
                                            session_slots(calendar, local_day, series.timeframe)}
                                           if calendar.is_trading_day(local_day) else set())
        except ValueError as e:
            add("error", "calendar_not_covered", ts, str(e))
            continue
        if not slots_by_day[local_day]:
            add("error", "not_a_trading_day", ts, f"{local_day} is a weekend or exchange holiday")
        elif dt not in slots_by_day[local_day]:
            add("error", "off_grid", ts, f"not a {series.timeframe.value} slot of the {local_day} session")
        else:
            present_by_day.setdefault(local_day, set()).add(dt)

    # 3. gaps: calendar slots with no bar, between the first and last trading day we have
    expected = present = 0
    if present_by_day:
        first_day, last_day = min(present_by_day), max(present_by_day)
        try:
            days = calendar.trading_days(first_day, last_day)
        except ValueError as e:
            add("error", "calendar_not_covered", None, str(e))
            days = []
        for d in days:
            slots = {s.astimezone(parsed[0][1].tzinfo) for s in session_slots(calendar, d, series.timeframe)}
            have = present_by_day.get(d, set())
            expected += len(slots)
            present += len(have)
            missing = len(slots - have)
            if missing == len(slots):
                add("warning", "missing_session", None, f"no bars at all on {d}")
            elif missing:
                add("warning", "missing_bars", None, f"{d}: {missing} of {len(slots)} bars missing")

    # 4. jumps, bad prints and volume
    prev = None
    limit = wick_limit(series)
    for b in series.bars:
        if prev is not None:
            gap = abs(b.open / prev.close - 1)
            move = abs(b.close / prev.close - 1)
            ratio = b.open / prev.close
            if gap > SPLIT_MIN_GAP and any(abs(ratio - k) / k < SPLIT_TOLERANCE or
                                           abs(ratio - 1 / k) * k < SPLIT_TOLERANCE for k in SPLIT_RATIOS):
                add("warning", "possible_split", b.ts, f"open/prev close = {ratio:.4f}: unadjusted split?")
            elif gap > max_jump or move > max_jump:
                add("warning", "large_move", b.ts, f"gap {gap:.1%}, move {move:.1%} vs previous close")
            elif gap > SPLIT_MIN_GAP:
                add("warning", "large_gap", b.ts, f"open is {gap:.1%} from the previous close: check for a split "
                                                  "or a bad print")
        prev = b
        up = b.high / max(b.open, b.close) - 1
        down = 1 - b.low / min(b.open, b.close)
        if up > limit or down > limit:
            add("warning", "outlier_wick", b.ts, f"high {up:.0%} above / low {down:.0%} below the open-close body "
                                                 f"(limit {limit:.0%} for this series): a bad print would fill "
                                                 "limit and stop orders")
    zero = [b.ts for b in series.bars if b.volume == 0]
    if zero:
        add("warning", "zero_volume", zero[0], f"{len(zero)} bar(s) with zero volume")
    if require_volume:
        missing_vol = [b.ts for b in series.bars if b.volume is None]
        if missing_vol:
            add("error", "missing_volume", missing_vol[0], f"{len(missing_vol)} bar(s) without volume")
    return ValidationReport(tuple(issues), expected, present)
