"""P1 data contract: timestamps, series, calendar helpers, the store, split adjustment, the generator."""
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal as D

import pytest

from mizan.data.actions import Split, adjust_for_splits
from mizan.data.bars import (
    Adjustment,
    Bar,
    BarSeries,
    Timeframe,
    datetime_from_ts,
    ts_from_datetime,
)
from mizan.data.store import load_series, save_series, series_path
from mizan.data.synthetic import generate_series
from mizan.data.validation import session_slots, validate_series
from mizan.risk.session import NY, load_calendar

CAL = load_calendar()


# ---------------- timestamps and series ----------------
def test_timestamps_are_canonical_utc_and_round_trip():
    ny_open_winter = datetime(2026, 11, 25, 9, 30, tzinfo=NY)       # EST: UTC-5
    ny_open_summer = datetime(2026, 7, 15, 9, 30, tzinfo=NY)        # EDT: UTC-4
    assert ts_from_datetime(ny_open_winter) == "2026-11-25T14:30:00Z"
    assert ts_from_datetime(ny_open_summer) == "2026-07-15T13:30:00Z"
    assert datetime_from_ts("2026-11-25T14:30:00Z") == ny_open_winter
    assert ts_from_datetime(datetime(2026, 11, 25, 14, 30, tzinfo=timezone.utc)) == "2026-11-25T14:30:00Z"


def test_naive_datetimes_and_non_canonical_strings_are_refused():
    with pytest.raises(ValueError):
        ts_from_datetime(datetime(2026, 11, 25, 9, 30))
    for bad in ("2026-11-25 14:30:00", "2026-11-25T14:30:00+00:00", "t0", "2026-11-25T14:30Z", ""):
        with pytest.raises(ValueError):
            datetime_from_ts(bad)


def test_canonical_timestamps_sort_in_time_order_across_the_dst_switch():
    before = ts_from_datetime(datetime(2026, 10, 30, 15, 55, tzinfo=NY))   # EDT
    after = ts_from_datetime(datetime(2026, 11, 2, 9, 30, tzinfo=NY))      # EST
    assert before < after and datetime_from_ts(before) < datetime_from_ts(after)


def test_series_shape_checks():
    b = Bar("2026-11-25T14:30:00Z", D(1), D(2), D(1), D(2), D(10))
    ok = BarSeries("NVDA", Timeframe.D1, Adjustment.NONE, [b], source="x", is_synthetic=False)
    assert isinstance(ok.bars, tuple) and len(ok) == 1                      # lists are frozen into tuples
    for kw in (dict(symbol="nvda"), dict(symbol=""), dict(source=""), dict(timeframe="D1"),
               dict(adjustment="none"), dict(is_synthetic="no"), dict(is_synthetic=None)):
        args = dict(symbol="NVDA", timeframe=Timeframe.D1, adjustment=Adjustment.NONE, bars=[b], source="x",
                    is_synthetic=False)
        args.update(kw)
        with pytest.raises((ValueError, TypeError)):
            BarSeries(**args)


def test_bar_rejects_negative_volume_and_inconsistent_prices():
    with pytest.raises(ValueError):
        Bar("t", D(5), D(6), D(4), D(5), D(-1))
    with pytest.raises(ValueError):
        Bar("t", D(5), D(4), D(3), D(5))


# ---------------- calendar helpers ----------------
def test_trading_days_skip_weekends_and_holidays():
    days = CAL.trading_days(date(2026, 11, 23), date(2026, 11, 30))
    assert days == [date(2026, 11, 23), date(2026, 11, 24), date(2026, 11, 25), date(2026, 11, 27),
                    date(2026, 11, 30)]                                      # 26th is Thanksgiving, 28-29 weekend


def test_session_open_close_honours_early_closes_and_dst():
    open_, close = CAL.session_open_close(date(2026, 11, 27))
    assert (open_.hour, open_.minute, close.hour, close.minute) == (9, 30, 13, 0)
    assert CAL.session_open_close(date(2026, 7, 15))[0].astimezone(timezone.utc).hour == 13   # EDT in July


def test_calendar_helpers_refuse_to_guess():
    with pytest.raises(ValueError, match="does not cover 2029"):
        CAL.is_trading_day(date(2029, 1, 3))
    with pytest.raises(ValueError, match="not a trading day"):
        CAL.session_open_close(date(2026, 11, 26))
    with pytest.raises(ValueError):
        CAL.session_open_close(date(2026, 11, 28))
    with pytest.raises(ValueError, match="end before start"):
        CAL.trading_days(date(2026, 12, 2), date(2026, 12, 1))


@pytest.mark.parametrize("tf,day,count,last_start", [
    (Timeframe.M5, date(2026, 11, 25), 78, (15, 55)),
    (Timeframe.M5, date(2026, 11, 27), 42, (12, 55)),     # early close at 13:00
    (Timeframe.M1, date(2026, 11, 25), 390, (15, 59)),
    (Timeframe.H1, date(2026, 11, 25), 7, (15, 30)),      # the last hourly bar is the half hour 15:30-16:00
    (Timeframe.H1, date(2026, 11, 27), 4, (12, 30)),
    (Timeframe.D1, date(2026, 11, 25), 1, (9, 30)),
])
def test_session_slots(tf, day, count, last_start):
    slots = session_slots(CAL, day, tf)
    assert len(slots) == count and slots[0].astimezone(NY).time().isoformat() == "09:30:00"
    assert (slots[-1].astimezone(NY).hour, slots[-1].astimezone(NY).minute) == last_start


# ---------------- the store ----------------
def sample_series(**kw):
    return generate_series("NVDA", Timeframe.D1, date(2026, 11, 23), date(2026, 12, 4), CAL, seed=3, **kw)


def test_store_round_trip_is_exact(tmp_path):
    s = sample_series()
    path = save_series(s, tmp_path)
    assert path == series_path(tmp_path, s) and path.name == "NVDA_D1_none.csv"
    back = load_series(path)
    assert back == s and back.is_synthetic and back.source == "synthetic"
    assert all(isinstance(b.open, D) for b in back.bars)


def test_store_keeps_missing_volume_as_none_and_fine_decimals(tmp_path):
    bars = (Bar("2026-11-25T14:30:00Z", D("123.4567"), D("123.4567"), D("123.4567"), D("123.4567"), None),)
    s = BarSeries("AAPL", Timeframe.D1, Adjustment.SPLIT, bars, source="webull-test", is_synthetic=False,
                  fetched_at="2026-11-25T20:00:00Z")
    assert load_series(save_series(s, tmp_path)) == s


def test_store_refuses_tampered_truncated_or_unlabelled_files(tmp_path):
    path = save_series(sample_series(), tmp_path)
    original = path.read_bytes()
    path.write_bytes(original + b"\n")                                   # a stray edit
    with pytest.raises(ValueError, match="SHA-256"):
        load_series(path)
    path.write_bytes(original[: len(original) // 2])                     # truncated
    with pytest.raises(ValueError, match="SHA-256"):
        load_series(path)
    path.write_bytes(original)
    assert load_series(path)                                             # restored: loads again
    path.with_suffix(".meta.json").unlink()
    with pytest.raises(ValueError, match="sidecar"):
        load_series(path)


@pytest.mark.parametrize("key,value", [
    ("is_synthetic", False), ("source", "webull-prod"), ("adjustment", "split"), ("timeframe", "M5"),
    ("symbol", "AAPL"), ("rows", 999), ("fetched_at", "2026-11-25T00:00:00Z"),
])
def test_store_refuses_any_edit_of_the_metadata(tmp_path, key, value):
    path = save_series(sample_series(), tmp_path)
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta[key] != value
    meta[key] = value                                                    # e.g. relabelling synthetic data as real
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        load_series(path)


def test_store_refuses_a_malformed_sidecar_and_a_renamed_file(tmp_path):
    path = save_series(sample_series(), tmp_path)
    renamed = tmp_path / "AAPL_D1_none.csv"
    renamed.write_bytes(path.read_bytes())
    renamed.with_suffix(".meta.json").write_bytes(path.with_suffix(".meta.json").read_bytes())
    with pytest.raises(ValueError, match="file name does not match"):
        load_series(renamed)
    path.with_suffix(".meta.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        load_series(path)


def test_store_writes_atomically_and_updates_the_same_source(tmp_path):
    s = sample_series()
    save_series(s, tmp_path)
    newer = replace(s, bars=s.bars[:-1])
    save_series(newer, tmp_path)                                          # same source and flag: an update
    assert load_series(series_path(tmp_path, s)) == newer
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("change", [dict(source="webull-prod"), dict(is_synthetic=False)])
def test_store_never_overwrites_data_of_another_source_or_synthetic_status(tmp_path, change):
    s = sample_series()
    path = save_series(s, tmp_path)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="refusing to overwrite"):
        save_series(replace(s, bars=s.bars[:-1], **change), tmp_path)
    assert path.read_bytes() == before and load_series(path) == s
    path.with_suffix(".meta.json").unlink()                              # unknown provenance: also left alone
    with pytest.raises(ValueError, match="without a readable sidecar"):
        save_series(s, tmp_path)


# ---------------- split adjustment ----------------
def unadjusted_with_split(ratio=4, split_index=5):
    """A series whose bars BEFORE `split_index` are quoted at pre-split prices (x ratio), as raw data would be."""
    clean = generate_series("NVDA", Timeframe.D1, date(2026, 11, 2), date(2026, 12, 4), CAL, seed=5)
    r = D(ratio)
    bars = tuple(
        Bar(b.ts, b.open * r, b.high * r, b.low * r, b.close * r, b.volume / r) if i < split_index else b
        for i, b in enumerate(clean.bars))
    effective = datetime_from_ts(clean.bars[split_index].ts).astimezone(NY).date()
    return clean, replace(clean, bars=bars), Split(effective, r)


def test_an_unadjusted_split_is_flagged_and_adjusting_removes_it_exactly():
    clean, raw, split = unadjusted_with_split()
    assert "possible_split" in validate_series(raw, CAL).kinds()
    fixed = adjust_for_splits(raw, [split])
    assert fixed.adjustment is Adjustment.SPLIT
    assert "possible_split" not in validate_series(fixed, CAL).kinds()
    for a, b in zip(fixed.bars, clean.bars, strict=True):                # exactly the clean prices and volumes
        assert (a.open, a.high, a.low, a.close, a.volume) == (b.open, b.high, b.low, b.close, b.volume)


def test_split_adjustment_scales_prices_down_and_volume_up_only_before_the_effective_date():
    _, raw, split = unadjusted_with_split(ratio=2, split_index=3)
    fixed = adjust_for_splits(raw, [split])
    for i, (a, b) in enumerate(zip(fixed.bars, raw.bars, strict=True)):
        if i < 3:
            assert a.close == (b.close / 2).quantize(D("0.0001")) and a.volume == b.volume * 2
        else:
            assert a == b
        assert a.low <= a.open <= a.high and a.low <= a.close <= a.high     # OHLC order survives


def test_a_reverse_split_and_two_splits_compose():
    _, raw, _ = unadjusted_with_split(ratio=2, split_index=3)
    bars = list(raw.bars)
    d3 = datetime_from_ts(bars[3].ts).astimezone(NY).date()
    d6 = datetime_from_ts(bars[6].ts).astimezone(NY).date()
    out = adjust_for_splits(raw, [Split(d3, D(2)), Split(d6, D("0.5"))])    # 2:1 then a 1:2 reverse
    assert out.bars[0].close == (raw.bars[0].close / 2 / D("0.5")).quantize(D("0.0001"))
    assert out.bars[4].close == (raw.bars[4].close / D("0.5")).quantize(D("0.0001"))
    assert out.bars[7] == raw.bars[7]


def test_adjusting_twice_or_with_bad_splits_is_refused():
    _, raw, split = unadjusted_with_split()
    once = adjust_for_splits(raw, [split])
    with pytest.raises(ValueError, match="already"):
        adjust_for_splits(once, [split])
    with pytest.raises(ValueError, match="same effective date"):
        adjust_for_splits(raw, [split, Split(split.effective, D(3))])
    for ratio in (D(1), D(0), D(-2)):
        with pytest.raises(ValueError):
            Split(split.effective, ratio)


# ---------------- the synthetic generator ----------------
def test_generator_is_deterministic_and_seed_and_symbol_sensitive():
    a = generate_series("NVDA", Timeframe.M5, date(2026, 11, 23), date(2026, 11, 25), CAL, seed=1)
    b = generate_series("NVDA", Timeframe.M5, date(2026, 11, 23), date(2026, 11, 25), CAL, seed=1)
    c = generate_series("NVDA", Timeframe.M5, date(2026, 11, 23), date(2026, 11, 25), CAL, seed=2)
    d = generate_series("AAPL", Timeframe.M5, date(2026, 11, 23), date(2026, 11, 25), CAL, seed=1)
    assert a == b and a.bars != c.bars and a.bars != d.bars


def test_generated_series_are_flagged_synthetic_and_pass_validation_at_every_timeframe():
    for tf, expected_bars in ((Timeframe.D1, 9), (Timeframe.H1, 60), (Timeframe.M5, 666)):
        s = generate_series("NVDA", tf, date(2026, 11, 23), date(2026, 12, 4), CAL, seed=1)
        assert s.is_synthetic and s.source == "synthetic" and s.adjustment is Adjustment.NONE
        report = validate_series(s, CAL, require_volume=True)
        assert len(s) == expected_bars and report.ok and not report.issues and report.coverage == 1


def test_generated_prices_are_whole_cents_positive_and_volume_is_u_shaped():
    s = generate_series("NVDA", Timeframe.M5, date(2026, 11, 23), date(2026, 12, 4), CAL, seed=9)
    assert all(b.low >= 1 and b.open == b.open.quantize(D("0.01")) and b.volume >= 1 for b in s.bars)
    per_day = {}
    for b in s.bars:
        per_day.setdefault(datetime_from_ts(b.ts).astimezone(NY).date(), []).append(b.volume)
    full_days = [v for v in per_day.values() if len(v) == 78]
    edge = sum(v[0] + v[-1] for v in full_days) / (2 * len(full_days))
    middle = sum(sum(v[30:48]) for v in full_days) / (18 * len(full_days))
    assert edge > D("1.5") * middle                                       # busier at the open and close


def test_generator_refuses_an_empty_range_and_never_crosses_the_calendar():
    with pytest.raises(ValueError, match="no trading days"):
        generate_series("NVDA", Timeframe.D1, date(2026, 11, 28), date(2026, 11, 29), CAL, seed=1)
    with pytest.raises(ValueError, match="does not cover"):
        generate_series("NVDA", Timeframe.D1, date(2028, 12, 20), date(2029, 1, 5), CAL, seed=1)


def test_date_helpers_stay_consistent_over_a_long_range():
    s = generate_series("NVDA", Timeframe.D1, date(2026, 1, 1), date(2027, 12, 31), CAL, seed=4)
    days = [datetime_from_ts(b.ts).astimezone(NY).date() for b in s.bars]
    assert days == CAL.trading_days(date(2026, 1, 1), date(2027, 12, 31))
    assert all(b - a >= timedelta(days=1) for a, b in zip(days, days[1:], strict=False))
