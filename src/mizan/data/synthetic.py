"""Seeded synthetic bars. For exercising code (validator, replay, strategies) and nothing else.

SYNTHETIC DATA CAN NEVER SUPPORT A PERFORMANCE CLAIM. It has no real microstructure, no fat tails beyond
what is injected, and the "market" it shows is whatever the random walk happened to do. Every series it
returns carries ``is_synthetic=True`` and ``source='synthetic'`` so downstream tooling can refuse it.
Deterministic: the same arguments always give the same bars.
"""
from __future__ import annotations

import math
import random
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, ts_from_datetime
from mizan.data.validation import session_slots
from mizan.risk.session import MarketCalendar

CENT = Decimal("0.01")
TRADING_DAYS_PER_YEAR = 252


def _cents(x: float) -> Decimal:
    return max(Decimal("1.00"), Decimal(repr(x)).quantize(CENT, rounding=ROUND_HALF_UP))


def generate_series(symbol: str, timeframe: Timeframe, start: date, end: date, calendar: MarketCalendar, *,
                    seed: int, start_price: float = 100.0, annual_drift: float = 0.08, annual_vol: float = 0.30,
                    mean_daily_volume: int = 5_000_000) -> BarSeries:
    """A random-walk series over the trading days in [start, end], one bar per calendar slot."""
    rng = random.Random(f"{seed}:{symbol}:{timeframe.value}")   # string seed: stable across Python versions
    days = calendar.trading_days(start, end)
    if not days:
        raise ValueError("no trading days in the requested range")
    daily_vol = annual_vol / math.sqrt(TRADING_DAYS_PER_YEAR)
    bars: list[Bar] = []
    price = start_price
    for d in days:
        slots = session_slots(calendar, d, timeframe)
        n = len(slots)
        per_bar_vol = daily_vol / math.sqrt(n)
        per_bar_drift = annual_drift / TRADING_DAYS_PER_YEAR / n
        price *= math.exp(rng.gauss(0.0, 0.4 * daily_vol))                 # the overnight gap
        weights = [1 + 2 * abs(2 * i / (n - 1) - 1) if n > 1 else 1.0 for i in range(n)]   # U-shaped volume
        total_w = sum(weights)
        for slot, w in zip(slots, weights, strict=True):
            o = price
            c = o * math.exp(rng.gauss(per_bar_drift, per_bar_vol))
            wick = abs(rng.gauss(0.0, per_bar_vol * 0.5))
            h = max(o, c) * (1 + abs(rng.gauss(0.0, per_bar_vol * 0.5)))
            lo = min(o, c) * (1 - wick)
            oc, cc = _cents(o), _cents(c)
            hc = max(_cents(h), oc, cc)
            lc = min(_cents(lo), oc, cc)
            volume = max(1, int(mean_daily_volume * w / total_w * math.exp(rng.gauss(0.0, 0.4))))
            bars.append(Bar(ts_from_datetime(slot), oc, hc, lc, cc, Decimal(volume)))
            price = float(cc)
    return BarSeries(symbol=symbol, timeframe=timeframe, adjustment=Adjustment.NONE, bars=tuple(bars),
                     source="synthetic", is_synthetic=True)
