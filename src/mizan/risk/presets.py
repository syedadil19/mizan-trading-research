"""Starting-point risk limits sized as fractions of capital, for research runs. They are CONSERVATIVE
defaults, not recommendations: choose your own limits before any decision rests on a result, and note that
live limits are a P5 gate decision that the operator makes."""
from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from mizan.risk.config import RiskConfig
from mizan.risk.session import MarketCalendar


def for_capital(universe: Iterable[str], capital: Decimal, calendar: MarketCalendar, **overrides) -> RiskConfig:
    """Per-order <= 25% of capital, per-symbol <= 35%, total exposure <= 95%, daily loss limit 2%."""
    capital = Decimal(capital)
    if capital <= 0:
        raise ValueError("capital must be positive")
    params = dict(
        universe=frozenset(universe), calendar=calendar,
        max_order_qty=Decimal(10_000), max_order_notional=capital * Decimal("0.25"),
        max_position_notional=capital * Decimal("0.35"), max_total_exposure=capital * Decimal("0.95"),
        max_daily_loss=capital * Decimal("0.02"), max_price_deviation=Decimal("0.05"),
    )
    params.update(overrides)
    return RiskConfig(**params)
