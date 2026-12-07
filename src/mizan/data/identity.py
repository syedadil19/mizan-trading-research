"""Identity of a dataset: what the experiment ledger and the permutation test are tied to."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping

from mizan.data.bars import BarSeries


def data_fingerprint(series: Mapping[str, BarSeries]) -> str:
    """SHA-256 over every symbol's metadata and every bar (symbol order does not matter)."""
    h = hashlib.sha256()
    for sym in sorted(series):
        s = series[sym]
        h.update(f"{sym}|{s.timeframe.value}|{s.adjustment.value}|{s.source}|{s.is_synthetic}|{len(s.bars)}\n"
                 .encode())
        for b in s.bars:
            h.update(f"{b.ts},{b.open},{b.high},{b.low},{b.close},{b.volume}\n".encode())
    return h.hexdigest()


def coverage(series: Mapping[str, BarSeries]) -> dict[str, tuple[str, str]]:
    """symbol -> (first ts, last ts): which stretch of the market a result has looked at."""
    return {sym: (s.bars[0].ts, s.bars[-1].ts) for sym, s in sorted(series.items()) if s.bars}


def overlaps(a: Mapping[str, tuple], b: Mapping[str, tuple]) -> bool:
    """True if any stretch of ``a`` overlaps any stretch of ``b`` in TIME, whatever the symbols: trying the same
    idea on another symbol over the same months is another try."""
    return any(x[0] <= y[1] and y[0] <= x[1] for x in a.values() for y in b.values())
