"""RiskConfig validation and the market calendar. These tests came out of the first guard's test files (step 4g): they
test the configuration and the calendar, not a guard."""
from datetime import date, datetime, time, timezone
from decimal import Decimal as D

import pytest

from mizan.risk import session
from mizan.risk.config import RiskConfig
from mizan.risk.session import NY, MarketCalendar, load_calendar


def cfg(**kw):
    base = dict(universe=frozenset({"NVDA", "AAPL"}), max_order_qty=D(100), max_order_notional=D(5000),
                max_position_notional=D(8000), max_total_exposure=D(12000), max_daily_loss=D(500),
                max_price_deviation=D("0.05"), calendar=load_calendar())   # the real, checked-in calendar
    base.update(kw)
    return RiskConfig(**base)


def test_config_requires_a_calendar():
    with pytest.raises(TypeError):
        RiskConfig(universe=frozenset({"NVDA"}), max_order_qty=D(1), max_order_notional=D(1),
                   max_position_notional=D(1), max_total_exposure=D(1), max_daily_loss=D(1),
                   max_price_deviation=D("0.05"))


def test_calendar_edges_holidays_early_close_and_naive_clock():
    cal = load_calendar()
    assert cal.closed_reason(datetime(2026, 11, 25, 9, 30, tzinfo=NY)) is None
    assert cal.closed_reason(datetime(2026, 11, 26, 11, 0, tzinfo=NY)) is not None
    assert cal.closed_reason(datetime(2026, 11, 27, 12, 59, tzinfo=NY)) is None
    assert cal.closed_reason(datetime(2026, 11, 27, 13, 0, tzinfo=NY)) is not None
    with pytest.raises(ValueError):
        cal.closed_reason(datetime(2026, 11, 25, 10, 0))


def test_tzinfo_without_an_offset_counts_as_naive():
    from datetime import tzinfo

    class NoOffset(tzinfo):
        def utcoffset(self, dt):
            return None

        def dst(self, dt):
            return None

    with pytest.raises(ValueError):
        load_calendar().closed_reason(datetime(2026, 11, 25, 10, 0, tzinfo=NoOffset()))


def test_utc_clock_is_converted_to_new_york():
    cal = load_calendar()
    assert cal.closed_reason(datetime(2026, 11, 25, 15, 0, tzinfo=timezone.utc)) is None  # 15:00 UTC = 10:00 ET
    assert cal.closed_reason(datetime(2026, 11, 25, 14, 0, tzinfo=timezone.utc)) is not None  # 09:00 ET


def test_config_validation():
    with pytest.raises(ValueError):
        cfg(universe=frozenset())
    with pytest.raises(ValueError):
        cfg(universe=frozenset({"nvda"}))
    with pytest.raises(ValueError):
        cfg(max_daily_loss=D(0))
    with pytest.raises(ValueError):
        cfg(max_orders_per_window=0)
    with pytest.raises(ValueError):
        cfg(max_quote_age_seconds=0)
    with pytest.raises(ValueError):
        cfg(market_buy_collar=D(-1))


def test_new_config_validation():
    for bad in (dict(max_stop_distance=D(0)), dict(account_queries_per_window=0),
                dict(account_window_seconds=0), dict(close_buffer_seconds=-1),
                dict(cancel_interval_seconds=-1)):
        with pytest.raises(ValueError):
            cfg(**bad)


def test_is_regular_session_is_no_longer_a_public_way_around_the_calendar():
    assert not hasattr(session, "is_regular_session")


@pytest.mark.parametrize("hh,mm", [(17, 0), (9, 0), (9, 30), (16, 0)])
def test_early_close_times_must_lie_strictly_between_open_and_close(hh, mm):
    holidays_2026 = frozenset(d for d in load_calendar().holidays if d.year == 2026)
    with pytest.raises(ValueError, match="early close"):
        MarketCalendar(frozenset({2026}), holidays_2026, {date(2026, 11, 27): time(hh, mm)})


def test_calendar_validates_itself_when_built_directly():
    holidays_2026 = set(d for d in load_calendar().holidays if d.year == 2026)
    with pytest.raises(ValueError, match="weekend"):
        MarketCalendar(frozenset({2026}), frozenset(holidays_2026 | {date(2026, 11, 28)}))
    with pytest.raises(ValueError, match="outside declared years"):
        MarketCalendar(frozenset({2026}), frozenset(holidays_2026 | {date(2027, 1, 1)}))
    with pytest.raises(ValueError, match="at least one"):
        MarketCalendar(frozenset(), frozenset())


def test_unquoted_yaml_time_is_rejected_with_a_helpful_message(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("years: [2026]\nholidays: []\nearly_closes:\n  2026-11-27: 13:00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="quoted 'HH:MM'"):
        load_calendar(p)
