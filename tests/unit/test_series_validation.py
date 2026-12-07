"""validate_series: every check, each driven by an injected defect in otherwise clean synthetic data."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D

import pytest

from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, datetime_from_ts, ts_from_datetime
from mizan.data.synthetic import generate_series
from mizan.data.validation import (
    MAX_ISSUES_PER_KIND,
    SeriesValidationError,
    coverage_warnings,
    validate_series,
)
from mizan.risk.session import NY, load_calendar

CAL = load_calendar()


def clean(tf=Timeframe.M5, start=date(2026, 11, 23), end=date(2026, 11, 25)):
    return generate_series("NVDA", tf, start, end, CAL, seed=1)


def with_bars(series, bars):
    return replace(series, bars=tuple(bars))


def kinds(series, **kw):
    return validate_series(series, CAL, **kw).kinds()


def flat(ts, price="100", volume="1000"):
    return Bar(ts, D(price), D(price), D(price), D(price), None if volume is None else D(volume))


def test_a_clean_series_has_no_issues_and_full_coverage():
    for tf in Timeframe:
        report = validate_series(clean(tf), CAL, require_volume=True)
        assert report.ok and report.issues == () and report.coverage == 1
        assert report.expected_bars == report.present_bars > 0


def test_empty_series_is_an_error():
    report = validate_series(with_bars(clean(), []), CAL)
    assert not report.ok and report.kinds() == {"empty"}


def test_bad_and_non_utc_timestamps_are_errors():
    s = clean()
    bad = list(s.bars)
    bad[3] = replace(bad[3], ts="2026-11-23 14:45:00")                  # not the canonical format
    bad[4] = replace(bad[4], ts="2026-11-23T09:50:00-05:00")            # an offset instead of Z
    report = validate_series(with_bars(s, bad), CAL)
    assert {i.kind for i in report.errors} == {"bad_timestamp"} and len(report.errors) == 2


def test_duplicates_and_out_of_order_bars_are_errors():
    s = clean()
    dup = list(s.bars)
    dup.insert(6, dup[5])
    assert "duplicate" in kinds(with_bars(s, dup))
    swapped = list(s.bars)
    swapped[5], swapped[6] = swapped[6], swapped[5]
    assert "out_of_order" in kinds(with_bars(s, swapped))


def test_bars_off_the_grid_or_outside_the_session_are_errors():
    s = clean()
    for shift, why in ((timedelta(minutes=1), "off the 5-minute grid"), (timedelta(hours=7), "after the close")):
        moved = list(s.bars)
        moved[10] = replace(moved[10], ts=ts_from_datetime(datetime_from_ts(moved[10].ts) + shift))
        assert "off_grid" in kinds(with_bars(s, moved)), why
    early = clean(start=date(2026, 11, 27), end=date(2026, 11, 27))     # closes 13:00: a 13:00 bar must not exist
    extra = list(early.bars) + [flat(ts_from_datetime(datetime(2026, 11, 27, 13, 0, tzinfo=NY)))]
    assert "off_grid" in kinds(with_bars(early, extra))
    assert validate_series(early, CAL).ok


def test_bars_on_weekends_holidays_and_uncovered_years_are_errors():
    s = clean(Timeframe.D1)
    for day, kind in ((date(2026, 11, 26), "not_a_trading_day"),        # Thanksgiving
                      (date(2026, 11, 28), "not_a_trading_day"),        # Saturday
                      (date(2029, 3, 5), "calendar_not_covered")):
        ts = ts_from_datetime(datetime(day.year, day.month, day.day, 9, 30, tzinfo=NY))
        assert kind in kinds(with_bars(s, list(s.bars) + [flat(ts)])), day


def test_missing_bars_and_missing_sessions_are_warnings_and_lower_coverage():
    s = clean()
    bars = list(s.bars)
    del bars[10:13]                                                       # 3 bars missing on the first day
    report = validate_series(with_bars(s, bars), CAL)
    assert report.ok and report.kinds() == {"missing_bars"}
    assert "3 of 78" in report.warnings[0].detail and report.coverage == D(len(bars)) / D(len(s.bars))
    day2 = [b for b in s.bars if datetime_from_ts(b.ts).astimezone(NY).date() != date(2026, 11, 24)]
    report = validate_series(with_bars(s, day2), CAL)
    assert report.ok and report.kinds() == {"missing_session"} and "2026-11-24" in report.warnings[0].detail


def test_a_calendar_aware_gap_is_not_a_gap_across_a_holiday_or_weekend():
    s = clean(Timeframe.D1, date(2026, 11, 20), date(2026, 11, 30))     # spans a weekend and Thanksgiving
    assert validate_series(s, CAL).issues == ()


def test_issue_floods_are_capped_with_a_marker():
    s = clean(Timeframe.D1, date(2026, 1, 5), date(2026, 5, 29))
    keep = [b for i, b in enumerate(s.bars) if i % 2 == 0 or i < 2]     # drop every other day: dozens of gaps
    report = validate_series(with_bars(s, keep), CAL)
    assert sum(i.kind == "missing_session" for i in report.issues) == MAX_ISSUES_PER_KIND
    assert "missing_session_more" in report.kinds()


def test_large_moves_zero_volume_and_missing_volume():
    s = clean(Timeframe.D1, date(2026, 11, 23), date(2026, 12, 4))
    bars = list(s.bars)
    b = bars[4]
    bars[4] = Bar(b.ts, b.open, b.open * D("1.6"), b.low, b.open * D("1.5"), b.volume)   # +50% in a day
    bars[5] = replace(bars[5], volume=D(0))
    report = validate_series(with_bars(s, bars), CAL)
    assert {"large_move", "zero_volume"} <= report.kinds() and report.ok
    novol = [replace(b, volume=None) for b in s.bars]
    assert validate_series(with_bars(s, novol), CAL).ok                  # volume optional by default...
    assert "missing_volume" in kinds(with_bars(s, novol), require_volume=True)   # ...an error when required


@pytest.mark.parametrize("ratio", [2, 3, 4, 5, 10, 20])
def test_forward_and_reverse_split_jumps_are_recognised(ratio):
    s = clean(Timeframe.D1, date(2026, 11, 23), date(2026, 12, 4))
    r = D(ratio)
    forward = [Bar(b.ts, b.open * r, b.high * r, b.low * r, b.close * r, b.volume) if i < 4 else b
               for i, b in enumerate(s.bars)]
    reverse = [Bar(b.ts, b.open / r, b.high / r, b.low / r, b.close / r, b.volume) if i < 4 else b
               for i, b in enumerate(s.bars)]
    assert "possible_split" in kinds(with_bars(s, forward))
    assert "possible_split" in kinds(with_bars(s, reverse))


def test_an_ordinary_gap_is_not_mistaken_for_a_split():
    s = clean(Timeframe.D1, date(2026, 11, 23), date(2026, 12, 4))
    k = D("1.43")                                                         # +43% and it STAYS there: one jump only
    bars = [b if i < 4 else Bar(b.ts, b.open * k, b.high * k, b.low * k, b.close * k, b.volume)
            for i, b in enumerate(s.bars)]
    found = kinds(with_bars(s, bars))
    assert "possible_split" not in found and "large_move" in found        # flagged as a big move, not a split


@pytest.mark.parametrize("ratio", ["0.8", "0.75", "0.6667", "0.1429", "0.125", "8", "7", "1.25", "1.5"])
def test_small_and_large_split_ratios_are_recognised(ratio):
    s = clean(Timeframe.D1, date(2026, 11, 23), date(2026, 12, 4))
    k = D(ratio)                                                          # prices from bar 4 on are k times before
    bars = [b if i < 4 else Bar(b.ts, b.open * k, b.high * k, b.low * k, b.close * k, b.volume)
            for i, b in enumerate(s.bars)]
    assert "possible_split" in kinds(with_bars(s, bars))


def test_a_wild_wick_is_flagged_because_it_would_fill_orders():
    s = clean(Timeframe.D1, date(2026, 11, 23), date(2026, 12, 4))
    for field, factor in (("high", D("1.6")), ("low", D("0.5"))):
        bars = list(s.bars)
        bars[4] = replace(bars[4], **{field: getattr(bars[4], field) * factor})
        report = validate_series(with_bars(s, bars), CAL)
        assert report.ok and report.kinds() == {"outlier_wick"}


def test_cross_symbol_coverage_gaps_are_reported():
    a = clean(Timeframe.D1, date(2026, 11, 2), date(2026, 12, 4))
    other = replace(a, symbol="AAPL")
    assert coverage_warnings({"NVDA": a, "AAPL": other}) == [] and coverage_warnings({"NVDA": a}) == []
    stops_early = coverage_warnings({"NVDA": a, "AAPL": replace(other, bars=a.bars[:-5])})
    assert len(stops_early) == 1 and "AAPL: data stops" in stops_early[0]
    late_and_holey = replace(other, bars=a.bars[3:8] + a.bars[9:])
    found = coverage_warnings({"NVDA": a, "AAPL": late_and_holey})
    assert any("AAPL: data starts" in w for w in found) and any("AAPL: 1 timestamp" in w for w in found)


def test_raise_if_errors_is_loud_only_for_errors():
    s = clean()
    validate_series(s, CAL).raise_if_errors()                             # clean: silent
    bars = list(s.bars)
    bars.insert(3, bars[2])
    with pytest.raises(SeriesValidationError, match="duplicate"):
        validate_series(with_bars(s, bars), CAL).raise_if_errors()
    gappy = list(s.bars)
    del gappy[10]
    validate_series(with_bars(s, gappy), CAL).raise_if_errors()           # warnings never raise


def test_validation_does_not_depend_on_the_machine_timezone():
    s = clean(Timeframe.M5, date(2026, 11, 2), date(2026, 11, 2))         # the day after the US clocks went back
    assert validate_series(s, CAL).ok
    summer = clean(Timeframe.M5, date(2026, 7, 15), date(2026, 7, 15))
    assert validate_series(summer, CAL).ok
    assert datetime_from_ts(s.bars[0].ts).tzinfo is timezone.utc


def test_unknown_adjustment_metadata_does_not_change_content_checks():
    s = clean(Timeframe.D1)
    for adj in Adjustment:
        report = validate_series(replace(s, adjustment=adj), CAL)
        assert report.ok and report.issues == ()
