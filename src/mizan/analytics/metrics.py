"""Plain, auditable performance numbers. No annualisation or risk-adjusted ratios yet: those belong to the
walk-forward evaluation (P4) and must not be quoted from synthetic data or short samples."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from mizan.data.bars import BarSeries
from mizan.execution.sim_broker import Fill

ZERO = Decimal(0)


@dataclass(frozen=True)
class Metrics:
    start_equity: Decimal
    end_equity: Decimal
    total_return: Decimal       # end / start - 1
    max_drawdown: Decimal       # worst peak-to-trough fall as a positive fraction of the peak (0 = none)
    n_fills: int
    fees_paid: Decimal
    turnover: Decimal           # traded notional / average equity
    n_filled_orders: int        # distinct orders with at least one fill (partial fills are not extra trades)


def max_drawdown(values: Sequence[Decimal]) -> Decimal:
    peak, worst = None, ZERO
    for v in values:
        peak = v if peak is None or v > peak else peak
        if peak > 0:
            worst = max(worst, (peak - v) / peak)
    return worst


def compute_metrics(start_equity: Decimal, equity_curve: Sequence[tuple[str, Decimal]],
                    fills: Sequence[Fill]) -> Metrics:
    """``equity_curve`` is the equity after each step; ``start_equity`` is the equity before the first."""
    if start_equity <= 0:
        raise ValueError("start_equity must be positive")
    values = [start_equity] + [v for _, v in equity_curve]
    end = values[-1]
    traded = sum((f.quantity * f.price for f in fills), ZERO)
    average = sum(values, ZERO) / len(values)
    return Metrics(start_equity=start_equity, end_equity=end, total_return=end / start_equity - 1,
                   max_drawdown=max_drawdown(values), n_fills=len(fills),
                   fees_paid=sum((f.commission for f in fills), ZERO), turnover=traded / average,
                   n_filled_orders=len({f.client_order_id for f in fills}))


def benchmark_return(series: Mapping[str, BarSeries]) -> Decimal:
    """Equal-weight buy-and-hold, first open to last close, gross of every cost: the bar to clear."""
    if not series:
        raise ValueError("no series")
    returns = [s.bars[-1].close / s.bars[0].open - 1 for s in series.values() if s.bars]
    if not returns:
        raise ValueError("series are empty")
    return sum(returns, ZERO) / len(returns)
