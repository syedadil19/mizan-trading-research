"""Corporate-action adjustment. The P1 hazard it addresses: Webull's intraday bars are NOT adjusted while
its daily bars are, so any intraday strategy must apply its own split adjustment (docs/DECISIONS.md D4).

Only splits are implemented. Dividends are NOT adjusted here: for total-return accuracy use data that is
dividend-adjusted by the vendor, and never mix adjustments in one replay.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal

from mizan.data.bars import Adjustment, Bar, BarSeries, datetime_from_ts
from mizan.risk.session import NY

PRICE_DP = Decimal("0.0001")


@dataclass(frozen=True)
class Split:
    """``ratio`` new shares per old share (4 = a 4-for-1 split, Decimal("0.1") = a 1-for-10 reverse split).
    ``effective`` is the first New York trading day on which prices are quoted post-split."""

    effective: date
    ratio: Decimal

    def __post_init__(self) -> None:
        if self.ratio <= 0 or self.ratio == 1:
            raise ValueError("split ratio must be positive and not 1")


def adjust_for_splits(series: BarSeries, splits: list[Split]) -> BarSeries:
    """Return a new series with every bar BEFORE a split's effective date rescaled to post-split terms:
    prices / ratio, volume * ratio. Refuses a series that is already adjusted (no double adjustment)."""
    if series.adjustment is not Adjustment.NONE:
        raise ValueError(f"{series.symbol}: series is already {series.adjustment.value}-adjusted; refusing to adjust twice")
    if len({s.effective for s in splits}) != len(splits):
        raise ValueError("two splits on the same effective date")
    out: list[Bar] = []
    for b in series.bars:
        day = datetime_from_ts(b.ts).astimezone(NY).date()
        factor = Decimal(1)
        for s in splits:
            if day < s.effective:
                factor *= s.ratio
        if factor == 1:
            out.append(b)
            continue
        q = lambda p: (p / factor).quantize(PRICE_DP)  # noqa: E731
        out.append(Bar(b.ts, q(b.open), q(b.high), q(b.low), q(b.close),
                       None if b.volume is None else b.volume * factor))
    return replace(series, bars=tuple(out), adjustment=Adjustment.SPLIT)
