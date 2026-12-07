"""What a guard is configured with and given: ``RiskConfig``, ``Quote`` and the statuses that prove an order was
refused. Shared by the rebuilt guard (``new_guard``), the presets, the replay and the identity of an experiment.

Seven fields were for the first guard (removed in step 4g) and have NO EFFECT on the rebuilt one:
``max_orders_per_window`` and ``window_seconds`` (the limiter holds the order rates), ``state_ttl_seconds`` (no cache),
``account_queries_per_window`` and ``account_window_seconds`` (the limiter's account window, 10 per 30 s with 4
reserved), ``cancel_interval_seconds`` (the limiter spaces cancels) and ``min_unknown_age_seconds`` (an unanswered
order is never presumed lost, D-B). They are kept so that config files, presets and experiment identities do not
change; a later change may remove them together."""
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from mizan.risk.session import MarketCalendar

# HTTP statuses that prove an order never reached the book. 408 (timeout) and 409 (conflict, e.g. a duplicate
# client_order_id: the order may well be live) are deliberately absent.
DEFINITE_REFUSALS = frozenset({400, 401, 403, 404, 405, 415, 422, 429})


@dataclass(frozen=True)
class Quote:
    price: Decimal
    as_of: datetime  # timezone-aware time the price was observed


@dataclass(frozen=True)
class RiskConfig:
    universe: frozenset[str]
    max_order_qty: Decimal
    max_order_notional: Decimal
    max_position_notional: Decimal
    max_total_exposure: Decimal
    max_daily_loss: Decimal
    max_price_deviation: Decimal            # fraction of market price, e.g. Decimal("0.05")
    calendar: MarketCalendar                # required: no default, so it cannot be forgotten
    max_orders_per_window: int = 15         # no effect on the rebuilt guard (the limiter holds order rates)
    window_seconds: int = 1
    state_ttl_seconds: float = 2.0          # no effect on the rebuilt guard (it keeps no account cache)
    max_quote_age_seconds: float = 15.0     # older prices are treated as missing
    market_buy_collar: Decimal = Decimal("0.02")  # worst-case adverse move assumed for market buys
    max_stop_distance: Decimal = Decimal("0.15")  # how far BELOW market a protective sell stop may sit
    account_queries_per_window: int = 10    # no effect on the rebuilt guard (the limiter's account window)
    account_window_seconds: int = 30        # no effect on the rebuilt guard
    close_buffer_seconds: float = 5.0       # orders refused in the last N seconds before the close
    cancel_interval_seconds: float = 0.1    # no effect on the rebuilt guard (the limiter spaces cancels)
    min_unknown_age_seconds: float = 30.0   # no effect on the rebuilt guard (D-B: never presumed lost)
    halt_recheck_seconds: float = 10.0      # how often monitor() looks for orders to cancel while halted

    def __post_init__(self) -> None:
        if not self.universe or any(not s.isalpha() or not s.isupper() for s in self.universe):
            raise ValueError("universe must be a non-empty set of upper-case symbols")
        for name in ("max_order_qty", "max_order_notional", "max_position_notional",
                     "max_total_exposure", "max_daily_loss", "max_price_deviation"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.max_orders_per_window < 1 or self.window_seconds < 1 or self.state_ttl_seconds < 0:
            raise ValueError("rate-limit window and ttl must be positive")
        if self.max_quote_age_seconds <= 0 or self.market_buy_collar < 0:
            raise ValueError("max_quote_age_seconds must be > 0 and market_buy_collar >= 0")
        if self.max_stop_distance <= 0:
            raise ValueError("max_stop_distance must be > 0")
        if self.account_queries_per_window < 1 or self.account_window_seconds < 1:
            raise ValueError("account query budget must be positive")
        if self.close_buffer_seconds < 0 or self.cancel_interval_seconds < 0:
            raise ValueError("close_buffer_seconds and cancel_interval_seconds must be >= 0")
        if self.min_unknown_age_seconds < 0 or self.halt_recheck_seconds < 0:
            raise ValueError("min_unknown_age_seconds and halt_recheck_seconds must be >= 0")
