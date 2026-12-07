"""Null data for permutation tests: reorder the market's own moves so any real time-ordering structure
(trends, mean reversion, regimes) is destroyed while the marginal behaviour is kept.

Each bar is reduced to a SHAPE relative to the previous close (gap to the open, then high/low/close
relative to the open, plus volume). Shapes are shuffled and the price path is rebuilt from the first bar.
Consequences worth knowing:
- The set of bar shapes, hence the distribution of moves and (up to cent rounding) the terminal price, is
  unchanged over the WHOLE sample. It is NOT unchanged inside any one window: if the real test windows had
  more drift than the rest, buy-and-hold alone beats the null on raw return. A permutation test must
  therefore compare a statistic that removes market exposure (see analytics/multiple_testing.py).
- Only the ordering destroyed by the chosen method is destroyed. 'bar'/'day' shuffles remove structure
  between blocks; 'day' keeps every session's intraday path, so it cannot detect within-session timing.
  'within_day' removes intraday structure but keeps the sequence of days.
- Volatility clustering is destroyed too, so a strategy that times volatility will also look "skilful".
  That is genuine structure in the data, but it is a different claim than "predicts direction".

Whole sessions move only among sessions of the same length (full days with full days, early closes with early
closes); a shuffle that would leave most blocks in place is refused. Symbols with identical timestamps get the
SAME permutation, preserving cross-symbol correlation; misaligned symbols are refused unless explicitly
allowed.
"""
from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal

from mizan.data.bars import Bar, BarSeries, Timeframe, datetime_from_ts
from mizan.risk.session import NY

CENT = Decimal("0.01")
MAX_FIXED_SHARE = 0.2      # refuse a shuffle in which more than this share of blocks cannot move


@dataclass(frozen=True)
class _Shape:
    gap: Decimal       # open / previous close
    high: Decimal      # high / open
    low: Decimal       # low / open
    close: Decimal     # close / open
    volume: Decimal | None


def _blocks(series: BarSeries, block: str) -> list[list[int]]:
    """Index groups that move together. 'bar': one bar per block. 'day': one New York session per block."""
    if block == "bar":
        return [[i] for i in range(len(series.bars))]
    blocks: list[list[int]] = []
    last_day = None
    for i, b in enumerate(series.bars):
        day = datetime_from_ts(b.ts).astimezone(NY).date()
        if day != last_day:
            blocks.append([])
            last_day = day
        blocks[-1].append(i)
    return blocks


def _shapes(series: BarSeries) -> list[_Shape | None]:
    out: list[_Shape | None] = [None]               # the first bar has no previous close: it is kept as is
    for prev, b in zip(series.bars, series.bars[1:], strict=False):
        out.append(_Shape(b.open / prev.close, b.high / b.open, b.low / b.open, b.close / b.open, b.volume))
    return out


def _cents(x: Decimal) -> Decimal:
    return max(CENT, x.quantize(CENT, rounding=ROUND_HALF_UP))


def _block_sources(blocks: list[list[int]], rng: random.Random) -> list[int]:
    """sources[i] = which original bar's shape sits at position i, moving WHOLE blocks. Block 0 stays; others
    only swap with blocks of the same length so every timestamp grid stays valid."""
    by_len: dict[int, list[int]] = {}
    for j in range(1, len(blocks)):
        by_len.setdefault(len(blocks[j]), []).append(j)
    immovable = sum(len(p) for p in by_len.values() if len(p) == 1)
    if len(blocks) < 3 or immovable > MAX_FIXED_SHARE * (len(blocks) - 1):
        raise ValueError(f"{immovable} of {max(len(blocks) - 1, 0)} blocks cannot move (their length is unique): "
                         "the 'shuffled' data would be largely the original")
    order = list(range(len(blocks)))
    for positions in by_len.values():
        chosen = positions[:]
        rng.shuffle(chosen)
        for pos, src in zip(positions, chosen, strict=True):
            order[pos] = src
    return [i for j in range(len(blocks)) for i in blocks[order[j]]]


def _within_day_sources(days: list[list[int]], rng: random.Random) -> list[int]:
    """Shuffle the bars INSIDE each session, keeping day order. Each session's first bar stays (it carries the
    overnight gap)."""
    if all(len(d) < 3 for d in days):
        raise ValueError("within_day shuffling needs sessions of at least 3 bars (intraday data)")
    sources: list[int] = []
    for day in days:
        rest = day[1:]
        rng.shuffle(rest)
        sources += day[:1] + rest
    return sources


def _rebuild(series: BarSeries, sources: list[int]) -> BarSeries:
    shapes = _shapes(series)
    bars: list[Bar] = []
    unchanged = True
    for i, source in enumerate(sources):
        unchanged = unchanged and source == i
        if unchanged:                                   # an untouched prefix is copied exactly
            bars.append(series.bars[i])
            continue
        s, prev_close = shapes[source], bars[-1].close
        o = _cents(prev_close * s.gap)
        c = _cents(o * s.close)
        h = max(_cents(o * s.high), o, c)
        lo = min(_cents(o * s.low), o, c)
        bars.append(Bar(series.bars[i].ts, o, h, lo, c, s.volume))
    return replace(series, bars=tuple(bars), source=f"{series.source}+permuted", is_synthetic=True)


def required_methods(series: Mapping[str, BarSeries]) -> tuple[str, ...]:
    """Which shuffles a result must survive: daily data one; intraday data both kinds of structure."""
    return ("bar",) if all(s.timeframe is Timeframe.D1 for s in series.values()) else ("day", "within_day")


def align_series(series: Mapping[str, BarSeries]) -> dict[str, BarSeries]:
    """Keep only the timestamps EVERY symbol has, so one shared permutation preserves their relationship."""
    common = set.intersection(*({b.ts for b in s.bars} for s in series.values()))
    return {sym: replace(s, bars=tuple(b for b in s.bars if b.ts in common)) for sym, s in series.items()}


def permute_series(series: Mapping[str, BarSeries], seed: int | str, block: str = "auto", *,
                   allow_independent: bool = False) -> dict[str, BarSeries]:
    """Null copies of ``series`` (same symbols, same timestamps, reordered market moves), flagged synthetic.
    Deterministic for a given seed.

    ``block``: 'bar' (single bars), 'day' (whole sessions: destroys between-session structure, keeps each
    day's path), 'within_day' (bars shuffled inside each session: destroys intraday structure, keeps the day
    sequence), or 'auto' ('bar' for daily data, 'day' for intraday).
    Symbols with identical timestamps share one permutation. Misaligned symbols are REFUSED (independent
    shuffles destroy cross-symbol correlation) unless ``allow_independent=True``; see ``align_series``."""
    if not series:
        raise ValueError("no series")
    if block not in ("auto", "bar", "day", "within_day"):
        raise ValueError("block must be 'auto', 'bar', 'day' or 'within_day'")
    for s in series.values():
        if len(s.bars) < 3:
            raise ValueError(f"{s.symbol}: need at least 3 bars to permute")
    aligned = len({tuple(b.ts for b in s.bars) for s in series.values()}) == 1
    if not aligned and not allow_independent:
        raise ValueError("symbols have different timestamps: independent shuffles would destroy their "
                         "correlation. Align them first (align_series) or pass allow_independent=True")
    out = {}
    for sym, s in series.items():
        kind = ("bar" if s.timeframe is Timeframe.D1 else "day") if block == "auto" else block
        rng = random.Random(f"permute:{seed}" if aligned else f"permute:{seed}:{sym}")   # aligned: same draws
        if kind == "within_day":
            sources = _within_day_sources(_blocks(s, "day"), rng)
        else:
            sources = _block_sources(_blocks(s, kind), rng)
        out[sym] = _rebuild(s, sources)
    return out
