"""Baseline strategies. They exist to exercise the pipeline and to be a benchmark to beat; they are not a
trading recommendation and nothing here is tuned. Long-only, whole shares, market orders."""
from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_FLOOR, Decimal

from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.strategy.base import StepContext


class BuyAndHold:
    """Once every symbol has a bar, spend ``allocation`` of buying power equally across them, then do nothing."""

    def __init__(self, symbols: Sequence[str], allocation: Decimal = Decimal("0.9")) -> None:
        if not symbols or not Decimal(0) < allocation <= 1:
            raise ValueError("need symbols and an allocation in (0, 1]")
        self.symbols, self.allocation, self._done = tuple(symbols), allocation, False

    def on_step(self, ctx: StepContext) -> list[OrderRequest]:
        if self._done or any(len(ctx.history.get(s, ())) == 0 for s in self.symbols):
            return []
        self._done = True
        per_symbol = ctx.account.buying_power * self.allocation / len(self.symbols)
        orders = []
        for s in self.symbols:
            qty = (per_symbol / ctx.history[s][-1].close).to_integral_value(rounding=ROUND_FLOOR)
            if qty > 0:
                orders.append(OrderRequest(s, Side.BUY, OrderType.MARKET, qty))
        return orders


class SmaCrossover:
    """Long when the fast simple moving average of closes is above the slow one, flat otherwise.
    ``qty`` whole shares per entry. Position and pending orders come from the broker, not internal state."""

    def __init__(self, symbol: str, fast: int, slow: int, qty: int) -> None:
        if not 0 < fast < slow or qty < 1:
            raise ValueError("need 0 < fast < slow and qty >= 1")
        self.symbol, self.fast, self.slow, self.qty = symbol, fast, slow, qty

    def on_step(self, ctx: StepContext) -> list[OrderRequest]:
        bars = ctx.history.get(self.symbol, ())
        if len(bars) < self.slow or ctx.halted:
            return []
        closes = [b.close for b in bars[-self.slow:]]
        fast_sma = sum(closes[-self.fast:]) / self.fast
        slow_sma = sum(closes) / self.slow
        held = next((p.quantity for p in ctx.account.positions if p.symbol == self.symbol), Decimal(0))
        working = [o for o in ctx.open_orders if o.symbol == self.symbol]
        if working:
            return []
        if fast_sma > slow_sma and held == 0:
            return [OrderRequest(self.symbol, Side.BUY, OrderType.MARKET, Decimal(self.qty))]
        if fast_sma < slow_sma and held > 0:
            return [OrderRequest(self.symbol, Side.SELL, OrderType.MARKET, held)]
        return []
