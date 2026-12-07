"""data/permutation.py: the null-data generator behind the permutation test."""
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from mizan.data.bars import Bar, Timeframe, datetime_from_ts
from mizan.data.permutation import align_series, permute_series
from mizan.data.synthetic import generate_series
from mizan.data.validation import validate_series
from mizan.risk.session import NY, load_calendar

CAL = load_calendar()


def daily(symbol="NVDA", seed=1, start=date(2026, 11, 2), end=date(2026, 12, 18)):
    return generate_series(symbol, Timeframe.D1, start, end, CAL, seed=seed)


def m5(symbol="NVDA", seed=1):
    return generate_series(symbol, Timeframe.M5, date(2026, 11, 23), date(2026, 12, 4), CAL, seed=seed)


def test_a_permuted_series_is_valid_flagged_and_keeps_the_timestamps_and_first_bar():
    for s in (daily(), m5()):
        p = permute_series({"NVDA": s}, seed=3)["NVDA"]
        assert [b.ts for b in p.bars] == [b.ts for b in s.bars]
        assert p.bars[0] == s.bars[0] and p.is_synthetic and p.source.endswith("+permuted")
        report = validate_series(p, CAL, require_volume=True)
        assert report.ok and report.issues == ()
        assert all(b.low >= D("0.01") for b in p.bars)


def test_permuted_REAL_data_is_always_flagged_synthetic_so_it_can_never_pass_as_real():
    real = replace(daily(), is_synthetic=False, source="webull")
    assert not real.is_synthetic
    p = permute_series({"NVDA": real}, seed=1)["NVDA"]
    assert p.is_synthetic and p.source == "webull+permuted"


def test_the_permutation_actually_reorders_the_market_and_is_deterministic_per_seed():
    s = daily()
    a = permute_series({"NVDA": s}, seed=3)["NVDA"]
    b = permute_series({"NVDA": s}, seed=3)["NVDA"]
    c = permute_series({"NVDA": s}, seed=4)["NVDA"]
    d = permute_series({"NVDA": s}, seed="3")["NVDA"]                    # an int seed and a str seed are both accepted
    assert a == b and a.bars != c.bars and a.bars != s.bars
    assert sum(x.close != y.close for x, y in zip(a.bars, s.bars, strict=True)) > len(s.bars) // 2
    assert d.bars == a.bars                                              # "3" and 3 name the same shuffle


def test_bar_shapes_are_preserved_as_a_multiset_and_the_terminal_price_barely_moves():
    s = daily()
    p = permute_series({"NVDA": s}, seed=9)["NVDA"]

    def close_over_open(series):
        return sorted(b.close / b.open for b in series.bars[1:])

    for x, y in zip(close_over_open(s), close_over_open(p), strict=True):
        assert abs(x - y) < D("0.0005")                                    # only cent rounding differs
    assert abs(p.bars[-1].close / s.bars[-1].close - 1) < D("0.01")
    volumes = sorted(b.volume for b in s.bars[1:])
    assert volumes == sorted(b.volume for b in p.bars[1:])


def test_aligned_symbols_get_the_same_permutation_so_their_correlation_survives():
    a = daily("NVDA")
    b = replace(a, symbol="AAPL", bars=tuple(Bar(x.ts, x.open * 2, x.high * 2, x.low * 2, x.close * 2, x.volume)
                                             for x in a.bars))               # the same moves at twice the price
    out = permute_series({"NVDA": a, "AAPL": b}, seed=5)
    pa, pb = out["NVDA"], out["AAPL"]
    assert pa.bars != a.bars
    for x, y in zip(pa.bars[1:], pb.bars[1:], strict=True):
        assert abs(x.close / x.open - y.close / y.open) < D("0.001")        # still moving together bar by bar


def test_misaligned_symbols_are_refused_unless_independent_shuffles_are_explicitly_allowed():
    a = daily("NVDA")
    b = replace(daily("AAPL", seed=2), bars=daily("AAPL", seed=2).bars[:-3])
    with pytest.raises(ValueError, match="destroy their correlation"):
        permute_series({"NVDA": a, "AAPL": b}, seed=5)
    out = permute_series({"NVDA": a, "AAPL": b}, seed=5, allow_independent=True)
    assert len(out["NVDA"]) == len(a) and len(out["AAPL"]) == len(b)
    assert validate_series(out["AAPL"], CAL).ok and validate_series(out["NVDA"], CAL).ok


def test_one_missing_bar_no_longer_silently_decorrelates_and_aligning_restores_a_shared_shuffle():
    a = daily("NVDA")
    twin = replace(a, symbol="AAPL", bars=a.bars[:5] + a.bars[6:])              # the same moves, one bar missing
    with pytest.raises(ValueError, match="different timestamps"):
        permute_series({"NVDA": a, "AAPL": twin}, seed=5)
    aligned = align_series({"NVDA": a, "AAPL": twin})
    assert [b.ts for b in aligned["NVDA"].bars] == [b.ts for b in aligned["AAPL"].bars] and len(aligned["NVDA"]) == len(a) - 1
    out = permute_series(aligned, seed=5)
    for x, y in zip(out["NVDA"].bars[7:], out["AAPL"].bars[7:], strict=True):
        assert abs(x.close / x.open - y.close / y.open) < D("0.001")            # still moving together


def test_within_day_shuffling_destroys_intraday_paths_but_keeps_sessions_and_their_first_bar():
    s = m5()
    p = permute_series({"NVDA": s}, seed=2, block="within_day")["NVDA"]
    assert validate_series(p, CAL, require_volume=True).ok

    def days(series):
        out = {}
        for b in series.bars:
            out.setdefault(datetime_from_ts(b.ts).astimezone(NY).date(), []).append(b)
        return out

    for (day, before), after in zip(days(s).items(), days(p).values(), strict=True):
        assert sorted(b.volume for b in before) == sorted(b.volume for b in after)   # same bars, same session
        assert before[0].volume == after[0].volume                                   # the first bar stays first
        assert [b.volume for b in before] != [b.volume for b in after]               # the rest is reordered
    with pytest.raises(ValueError, match="intraday"):
        permute_series({"NVDA": daily()}, seed=1, block="within_day")


def test_a_shuffle_that_would_leave_most_blocks_in_place_is_refused():
    s = m5()
    odd = []                                       # give nearly every session a different number of bars
    seen = {}
    for b in s.bars:
        day = datetime_from_ts(b.ts).astimezone(NY).date()
        seen[day] = seen.get(day, 0) + 1
        index = list(seen).index(day)
        if seen[day] <= 78 - index:
            odd.append(b)
    with pytest.raises(ValueError, match="cannot move"):
        permute_series({"NVDA": replace(s, bars=tuple(odd))}, seed=1)


def test_intraday_data_is_shuffled_by_whole_sessions_within_groups_of_equal_length():
    s = m5()
    p = permute_series({"NVDA": s}, seed=2)["NVDA"]

    def days(series):
        out = {}
        for b in series.bars:
            out.setdefault(datetime_from_ts(b.ts).astimezone(NY).date(), []).append(b)
        return out

    original, permuted = days(s), days(p)
    original_vectors = {tuple(b.volume for b in bars) for bars in original.values()}
    for day, bars in permuted.items():
        vector = tuple(b.volume for b in bars)
        if day != min(permuted):                                           # day 0 stays fixed
            assert vector in original_vectors                              # an intact session pattern moved here
    early = date(2026, 11, 27)                                             # the only 42-bar day: it cannot move
    assert [b.volume for b in permuted[early]] == [b.volume for b in original[early]]
    assert validate_series(p, CAL, require_volume=True).ok


def test_block_modes_and_argument_checks():
    s = m5()
    by_bar = permute_series({"NVDA": s}, seed=1, block="bar")["NVDA"]
    by_day = permute_series({"NVDA": s}, seed=1, block="day")["NVDA"]
    assert validate_series(by_bar, CAL).ok and by_bar.bars != by_day.bars
    with pytest.raises(ValueError, match="block"):
        permute_series({"NVDA": s}, seed=1, block="week")
    with pytest.raises(ValueError, match="no series"):
        permute_series({}, seed=1)
    tiny = replace(s, bars=s.bars[:2])
    with pytest.raises(ValueError, match="at least 3 bars"):
        permute_series({"NVDA": tiny}, seed=1)


def test_a_missing_volume_stays_missing():
    s = daily()
    novol = replace(s, bars=tuple(replace(b, volume=None) for b in s.bars))
    assert all(b.volume is None for b in permute_series({"NVDA": novol}, seed=1)["NVDA"].bars)
