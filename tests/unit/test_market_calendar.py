from datetime import date, datetime, time, timedelta

import pytest

from mizan.risk.session import NY, MarketCalendar, load_calendar


def nth_weekday(year, month, weekday, n):
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def test_checked_in_calendar_loads_and_is_internally_consistent():
    cal = load_calendar()
    assert cal.years == {2026, 2027, 2028}
    assert all(d.weekday() < 5 for d in cal.holidays | set(cal.early_closes))
    assert not cal.holidays & set(cal.early_closes)
    assert all(t == time(13, 0) for t in cal.early_closes.values())


def test_known_2026_dates_from_official_page():
    cal = load_calendar()
    assert len([d for d in cal.holidays if d.year == 2026]) == 10
    assert date(2026, 7, 3) in cal.holidays          # Independence Day observed
    assert date(2026, 11, 26) in cal.holidays        # Thanksgiving
    assert date(2026, 12, 25) in cal.holidays
    assert set(d for d in cal.early_closes if d.year == 2026) == {date(2026, 11, 27), date(2026, 12, 24)}


def test_2028_has_no_new_years_day_and_2027_christmas_is_observed_on_the_24th():
    cal = load_calendar()
    assert date(2028, 1, 1) not in cal.holidays      # Saturday, none observed
    assert date(2027, 12, 24) in cal.holidays and date(2027, 12, 25) not in cal.holidays


@pytest.mark.parametrize("year", [2026, 2027, 2028])
def test_rule_based_holidays_match_the_data(year):
    cal = load_calendar()
    assert nth_weekday(year, 11, 3, 4) in cal.holidays   # Thanksgiving: 4th Thursday of November
    assert nth_weekday(year, 9, 0, 1) in cal.holidays    # Labor Day: 1st Monday of September
    assert nth_weekday(year, 1, 0, 3) in cal.holidays    # MLK Day: 3rd Monday of January
    assert nth_weekday(year, 2, 0, 3) in cal.holidays    # Presidents Day: 3rd Monday of February
    day_after_thanksgiving = nth_weekday(year, 11, 3, 4) + timedelta(days=1)
    assert day_after_thanksgiving in cal.early_closes


def test_bad_calendar_files_fail_loudly(tmp_path):
    def write(body):
        p = tmp_path / "c.yaml"
        p.write_text(body, encoding="utf-8")
        return p

    with pytest.raises(ValueError, match="weekend"):
        load_calendar(write("years: [2026]\nholidays: [2026-11-28]\n"))
    with pytest.raises(ValueError, match="outside declared years"):
        load_calendar(write("years: [2026]\nholidays: [2027-01-01]\n"))
    with pytest.raises(ValueError, match="both holiday and early close"):
        load_calendar(write('years: [2026]\nholidays: [2026-11-27]\nearly_closes: {2026-11-27: "13:00"}\n'))


@pytest.mark.parametrize("y,m,d,hh,mm,expected_open", [
    (2026, 11, 26, 11, 0, False),   # Thanksgiving
    (2026, 11, 27, 12, 0, True),    # day after: open until 13:00
    (2026, 11, 27, 13, 0, False),   # early close at the bell
    (2027, 12, 24, 11, 0, False),   # Christmas observed: fully closed, not an early close
    (2027, 12, 31, 11, 0, True),    # normal regular session
    (2028, 7, 3, 12, 30, True),
    (2028, 7, 3, 13, 0, False),
    (2029, 1, 2, 11, 0, False),     # unsupported year: fail closed
    (2026, 11, 25, 9, 29, False),   # one minute before the open
    (2026, 11, 25, 9, 30, True),    # the open itself
    (2026, 11, 25, 15, 59, True),
    (2026, 11, 25, 16, 0, False),   # the close itself
])
def test_acceptance_table_runtime_logic(y, m, d, hh, mm, expected_open):
    cal = load_calendar()
    assert (cal.closed_reason(datetime(y, m, d, hh, mm, tzinfo=NY)) is None) is expected_open


def test_daylight_saving_both_sides_of_the_switch():
    # US clocks go back on 2026-11-01: 14:30 UTC is 09:30 EST after, but 10:30 EDT before.
    from datetime import datetime, timezone

    cal = load_calendar()
    assert cal.closed_reason(datetime(2026, 10, 30, 13, 30, tzinfo=timezone.utc)) is None  # 09:30 EDT open
    assert cal.closed_reason(datetime(2026, 10, 30, 13, 29, tzinfo=timezone.utc)) is not None
    assert cal.closed_reason(datetime(2026, 11, 2, 14, 30, tzinfo=timezone.utc)) is None   # 09:30 EST open
    assert cal.closed_reason(datetime(2026, 11, 2, 14, 29, tzinfo=timezone.utc)) is not None


def test_uncovered_year_is_closed_with_a_clear_reason():
    from datetime import datetime

    from mizan.risk.session import NY

    cal = load_calendar()
    assert "does not cover 2029" in cal.closed_reason(datetime(2029, 3, 6, 10, 0, tzinfo=NY))
    assert cal.closed_reason(datetime(2026, 3, 3, 10, 0, tzinfo=NY)) is None


def test_a_covered_year_without_its_holidays_is_refused():
    real_2026 = frozenset(d for d in load_calendar().holidays if d.year == 2026)
    with pytest.raises(ValueError, match="2027 is covered but lists only 0 holidays"):
        MarketCalendar(frozenset({2026, 2027}), real_2026)
    with pytest.raises(ValueError, match="lists only"):
        MarketCalendar(frozenset({2026}), frozenset(sorted(real_2026)[:5]))


def test_thanksgiving_must_be_present_even_when_the_count_is_fine():
    real_2026 = set(load_calendar().holidays) & {d for d in load_calendar().holidays if d.year == 2026}
    real_2026.discard(date(2026, 11, 26))
    real_2026.add(date(2026, 3, 2))  # keeps the count at 10 but drops Thanksgiving
    with pytest.raises(ValueError, match="Thanksgiving"):
        MarketCalendar(frozenset({2026}), frozenset(real_2026))


@pytest.mark.parametrize("hh,mm,ss,buffer,expected_open", [
    (15, 59, 54, 5, True),
    (15, 59, 55, 5, False),     # the last 5 seconds before the bell are refused
    (15, 59, 59, 0, True),      # no buffer: open until 16:00:00
    (12, 59, 54, 5, True),      # (early-close day) see below
])
def test_close_buffer(hh, mm, ss, buffer, expected_open):
    cal = load_calendar()
    day = (2026, 11, 27) if hh == 12 else (2026, 11, 25)    # 27 Nov 2026 closes at 13:00
    reason = cal.closed_reason(datetime(*day, hh, mm, ss, tzinfo=NY), close_buffer_seconds=buffer)
    assert (reason is None) is expected_open


def test_close_buffer_applies_to_early_closes_and_never_touches_the_open():
    cal = load_calendar()
    assert cal.closed_reason(datetime(2026, 11, 27, 12, 59, 56, tzinfo=NY), close_buffer_seconds=5) is not None
    assert cal.closed_reason(datetime(2026, 11, 25, 9, 30, 0, tzinfo=NY), close_buffer_seconds=5) is None
