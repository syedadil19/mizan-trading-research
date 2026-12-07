from decimal import Decimal as D

import pytest

from mizan.brokers import base
from mizan.brokers.base import OrderRequest, OrderType, OrderValidationError, Side


def req(**kw):
    base = dict(symbol="NVDA", side=Side.BUY, order_type=OrderType.MARKET, quantity=D(1))
    base.update(kw)
    return OrderRequest(**base)


def test_valid_market_order():
    req().validate()


def test_client_order_ids_unique():
    assert req().client_order_id != req().client_order_id


def test_limit_requires_price():
    with pytest.raises(OrderValidationError):
        req(order_type=OrderType.LIMIT).validate()
    req(order_type=OrderType.LIMIT, limit_price=D("100")).validate()


def test_stop_limit_requires_both_prices():
    with pytest.raises(OrderValidationError):
        req(order_type=OrderType.STOP_LOSS_LIMIT, limit_price=D("100")).validate()
    req(order_type=OrderType.STOP_LOSS_LIMIT, limit_price=D("100"), stop_price=D("99")).validate()


def test_fractional_rejected_by_default():
    # Webull support: MY OpenAPI is quantity-based, whole shares only (decisions D4).
    with pytest.raises(OrderValidationError, match="not supported"):
        req(quantity=D("0.5"), est_price=D("100")).validate()


def test_fractional_rules_if_enabled(monkeypatch):
    monkeypatch.setattr(base, "ALLOW_FRACTIONAL", True)
    with pytest.raises(OrderValidationError):
        req(order_type=OrderType.LIMIT, limit_price=D("100"), quantity=D("0.5"), est_price=D("100")).validate()
    with pytest.raises(OrderValidationError):
        req(quantity=D("0.01"), est_price=D("100")).validate()  # $1
    req(quantity=D("0.1"), est_price=D("100")).validate()  # $10


def test_bad_symbol_and_quantity():
    with pytest.raises(OrderValidationError):
        req(symbol="nvda").validate()
    with pytest.raises(OrderValidationError):
        req(quantity=D(0)).validate()
