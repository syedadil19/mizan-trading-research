"""Strategy interface. A strategy sees ONLY completed bars and returns orders; it never touches a broker.

Look-ahead rule (enforced by the replay engine, asserted in tests): at step k the strategy receives bars
0..k-1. Orders it returns are submitted at the START of bar k and fill at bar k's open at the earliest
(one-bar decision delay). It cannot see bar k's own prices before its orders are placed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, overload

from mizan.brokers.base import AccountState, OpenOrder, OrderRequest
from mizan.data.bars import Bar


class BarHistory(Sequence[Bar]):
    """Read-only view of the first ``n`` bars of a list: no copying, and later bars are unreachable."""

    def __init__(self, bars: list[Bar], n: int) -> None:
        if not 0 <= n <= len(bars):
            raise ValueError("n outside the available bars")
        self._bars, self._n = bars, n

    def __len__(self) -> int:
        return self._n

    @overload
    def __getitem__(self, i: int) -> Bar: ...
    @overload
    def __getitem__(self, i: slice) -> tuple[Bar, ...]: ...

    def __getitem__(self, i):
        if isinstance(i, slice):
            return tuple(self._bars[: self._n][i])
        if not -self._n <= i < self._n:
            raise IndexError("history index out of range (bars after this step are not visible)")
        return self._bars[i if i >= 0 else self._n + i]


@dataclass(frozen=True)
class StepContext:
    step: int                              # 0-based index of this step in the replay timeline
    now: datetime                          # submission time = start of the bar about to be processed
    history: Mapping[str, Sequence[Bar]]   # completed bars only, per symbol
    account: AccountState                  # as reported by the broker (through the guard)
    open_orders: tuple[OpenOrder, ...]     # orders still working at the broker (remaining quantity)
    halted: str | None                     # the guard's halt reason, if any


class Strategy(Protocol):
    def on_step(self, ctx: StepContext) -> Sequence[OrderRequest]: ...
