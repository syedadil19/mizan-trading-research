"""The calendar's part of DAY-order expiry (simplification plan, rule 2 and check 15). An order counts until
this says otherwise, so every doubt answers False."""
from datetime import date, datetime, timedelta, timezone

import pytest

from mizan.risk.session import NY, MarketCalendar, load_calendar

CAL = load_calendar()


def at(month, day, hour, minute=0, second=0, year=2026):
    return datetime(year, month, day, hour, minute, second, tzinfo=NY)


# 2026: 25 Nov is a normal Wednesday, 26 Nov Thanksgiving, 27 Nov closes at 13:00, 30 Nov is a Monday.
@pytest.mark.parametrize("last_working,now,expected", [
    # a close has passed, but it must also be a later date
    (at(11, 24, 10), at(11, 24, 16, 0), False),
    (at(11, 24, 10), at(11, 24, 23, 59, 59), False),
    (at(11, 24, 10), at(11, 25, 0, 0), True),
    (at(11, 24, 15, 59, 59), at(11, 25, 10), True),
    # seen working at or after the bell: that day's close does not count
    (at(11, 24, 16, 0), at(11, 25, 10), False),
    (at(11, 24, 16, 0), at(11, 25, 15, 59, 59), False),
    (at(11, 24, 16, 0), at(11, 25, 16, 0), True),            # the next close, the moment it happens
    (at(11, 24, 23), at(11, 25, 10), False),
    # a holiday closes nothing
    (at(11, 25, 17), at(11, 26, 23), False),
    (at(11, 25, 17), at(11, 27, 12, 59, 59), False),
    (at(11, 25, 17), at(11, 27, 13, 0), True),               # the early close counts
    (at(11, 25, 10), at(11, 26, 0, 0), True),                # Wednesday's own close had already passed
    # after an early close, the next close is Monday's
    (at(11, 27, 13, 30), at(11, 28, 12), False),
    (at(11, 27, 12, 59), at(11, 28, 12), True),
    (at(11, 27, 13, 30), at(11, 30, 15, 59, 59), False),
    (at(11, 27, 13, 30), at(11, 30, 16, 0), True),
    # a weekend closes nothing
    (at(11, 27, 17), at(11, 29, 23), False),
    (at(11, 28, 11), at(11, 30, 10), False),                 # entered on a Saturday
    (at(11, 28, 11), at(12, 1, 10), True),
    # long after, and a clock that stepped back
    (at(11, 24, 10), at(12, 24, 10), True),
    (at(11, 25, 10), at(11, 24, 17), False),
    (at(11, 25, 10), at(11, 25, 10), False),
])
def test_when_a_day_order_may_expire(last_working, now, expected):
    assert CAL.day_order_may_expire(last_working, now) is expected


@pytest.mark.parametrize("last_working,now", [
    (at(12, 29, 10, year=2025), at(1, 5, 10)),               # sent before the first covered year
    (at(12, 29, 10, year=2028), at(1, 5, 10, year=2029)),    # a covered close passed, but today is not covered
    (at(1, 5, 10, year=2029), at(1, 9, 10, year=2029)),
    (at(11, 24, 10), at(3, 5, 10, year=2099)),               # a clock far in the future
])
def test_an_uncovered_year_never_expires_an_order_and_never_raises(last_working, now):
    assert CAL.day_order_may_expire(last_working, now) is False


def test_a_covered_year_boundary_is_an_ordinary_boundary():
    assert CAL.day_order_may_expire(at(12, 31, 10), at(1, 1, 10, year=2027))        # 31 Dec trades, 1 Jan does not
    assert not CAL.day_order_may_expire(at(12, 31, 17), at(1, 3, 23, year=2027))
    assert CAL.day_order_may_expire(at(12, 31, 17), at(1, 4, 16, year=2027))


def test_a_gap_in_the_covered_years_is_skipped_not_guessed():
    holidays = frozenset(d for d in CAL.holidays if d.year in (2026, 2028))
    gapped = MarketCalendar(frozenset({2026, 2028}), holidays)
    assert gapped.day_order_may_expire(at(12, 31, 10), at(1, 4, 10, year=2028))     # 31 Dec 2026 closed
    assert not gapped.day_order_may_expire(at(12, 31, 17), at(1, 1, 10, year=2028)) # nothing known has closed
    assert not gapped.day_order_may_expire(at(12, 31, 17), at(6, 1, 10, year=2027))


def test_the_new_york_date_decides_whatever_zone_the_clock_uses():
    utc = timezone.utc
    seen = datetime(2026, 11, 24, 15, 0, tzinfo=utc)                                 # 10:00 in New York
    assert not CAL.day_order_may_expire(seen, datetime(2026, 11, 25, 4, 59, tzinfo=utc))   # still the 24th there
    assert CAL.day_order_may_expire(seen, datetime(2026, 11, 25, 5, 0, tzinfo=utc))
    malaysia = timezone(timedelta(hours=8))
    assert not CAL.day_order_may_expire(seen, datetime(2026, 11, 25, 12, 59, tzinfo=malaysia))
    assert CAL.day_order_may_expire(seen, datetime(2026, 11, 25, 13, 0, tzinfo=malaysia))


def test_daylight_saving_moves_the_close_in_utc():
    utc = timezone.utc                              # clocks go back on 1 Nov 2026: the close moves 20:00 -> 21:00 UTC
    after_bell_in_october = datetime(2026, 10, 30, 20, 0, tzinfo=utc)
    assert not CAL.day_order_may_expire(after_bell_in_october, datetime(2026, 11, 2, 20, 59, tzinfo=utc))
    assert CAL.day_order_may_expire(after_bell_in_october, datetime(2026, 11, 2, 21, 0, tzinfo=utc))


@pytest.mark.parametrize("last_working,now", [
    (datetime(2026, 11, 24, 10), at(11, 25, 17)),
    (at(11, 24, 10), datetime(2026, 11, 25, 17)),
])
def test_a_naive_timestamp_is_refused(last_working, now):
    with pytest.raises(ValueError, match="timezone-aware"):
        CAL.day_order_may_expire(last_working, now)


def test_it_agrees_with_a_list_of_all_closes_over_thanksgiving_and_new_year():
    """Every pair of moments, three hours apart, against the rule written out a second way."""
    closes = [CAL.session_open_close(d)[1] for d in CAL.trading_days(date(2026, 11, 1), date(2027, 1, 31))]
    for start in (at(11, 24, 1), at(12, 23, 1)):
        moments = [start + timedelta(hours=3 * k) for k in range(8 * 14)]
        moments += [c for c in closes if moments[0] <= c <= moments[-1]]            # the bell itself
        for seen in moments:
            for now in moments:
                expected = now.date() > seen.date() and any(seen < c <= now for c in closes)
                assert CAL.day_order_may_expire(seen, now) is expected, (seen, now)
