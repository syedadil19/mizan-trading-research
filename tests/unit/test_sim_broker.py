from decimal import Decimal as D

import pytest

from mizan.brokers.base import OrderRequest, OrderStatus, OrderType, OrderValidationError, Side
from mizan.data.bars import Bar
from mizan.execution.sim_broker import DuplicateOrderIdError, SimBroker, UnknownOrderError


def bar(ts, o, h, l, c):
    return Bar(ts, D(o), D(h), D(l), D(c))


def order(**kw):
    base = dict(symbol="NVDA", side=Side.BUY, order_type=OrderType.MARKET, quantity=D(10))
    base.update(kw)
    return OrderRequest(**base)


def broker(cash="10000", **kw):
    b = SimBroker(D(cash), **kw)
    b.on_bar("NVDA", bar("t0", 100, 101, 99, 100))  # establishes last close = 100
    return b


def test_accept_is_not_fill_and_fill_happens_on_next_bar_open():
    b = broker()
    ev = b.place_order(order())
    assert ev.status is OrderStatus.ACCEPTED and ev.filled_quantity == 0
    assert b.account_state().positions == ()
    out = b.on_bar("NVDA", bar("t1", 102, 105, 101, 104))
    assert out[0].status is OrderStatus.FILLED and out[0].avg_fill_price == D(102)  # open, not close
    st = b.account_state()
    assert st.cash == D("10000") - D(1020)
    assert st.positions[0].quantity == D(10) and st.positions[0].avg_cost == D(102)


def test_commission_and_slippage_are_inputs():
    b = broker(commission_per_trade=D("1"), slippage_bps=D("10"))  # 0.10%
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    fill = b.fills[0]
    assert fill.price == D("100.1") and fill.commission == D(1)
    assert b.account_state().cash == D(10000) - D("1001") - D(1)


def test_limit_buy_fills_only_when_touched_at_limit_or_better():
    b = broker()
    b.place_order(order(order_type=OrderType.LIMIT, limit_price=D("98")))
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))  # low 99 > 98: no fill
    assert b.account_state().positions == ()
    out = b.on_bar("NVDA", bar("t2", 100, 100, 97, 99))
    assert out[0].avg_fill_price == D(98)
    # gap through the limit fills at the (better) open
    b2 = broker()
    b2.place_order(order(order_type=OrderType.LIMIT, limit_price=D("98")))
    out = b2.on_bar("NVDA", bar("t1", 95, 99, 94, 97))
    assert out[0].avg_fill_price == D(95)


def test_stop_sell_gap_down_fills_at_open_not_stop():
    b = broker()
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    b.place_order(order(side=Side.SELL, order_type=OrderType.STOP_LOSS, stop_price=D("95")))
    b.on_bar("NVDA", bar("t2", 90, 92, 88, 91))  # gaps below the stop
    assert b.fills[-1].price == D(90)
    assert b.realized_pnl == D(10) * (D(90) - D(100))


def test_stop_limit_triggers_then_fills_only_from_next_bar():
    b = broker()
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    sl = order(side=Side.SELL, order_type=OrderType.STOP_LOSS_LIMIT, stop_price=D(95), limit_price=D(94))
    b.place_order(sl)
    b.on_bar("NVDA", bar("t2", 96, 97, 93, 94))  # triggers; same bar must NOT fill
    assert b.order_status(sl.client_order_id).status is OrderStatus.ACCEPTED
    b.on_bar("NVDA", bar("t3", 94, 95, 93, 94))
    assert b.order_status(sl.client_order_id).status is OrderStatus.FILLED
    assert b.fills[-1].price == D(94)


def test_no_shorting_and_no_overselling_via_reservations():
    b = broker()
    assert b.place_order(order(side=Side.SELL)).status is OrderStatus.REJECTED
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    first = b.place_order(order(side=Side.SELL, order_type=OrderType.LIMIT, limit_price=D(200), quantity=D(6)))
    second = b.place_order(order(side=Side.SELL, order_type=OrderType.LIMIT, limit_price=D(200), quantity=D(6)))
    assert first.status is OrderStatus.ACCEPTED and second.status is OrderStatus.REJECTED


def test_buying_power_reserved_by_working_orders():
    b = broker(cash="1500")
    a = b.place_order(order(order_type=OrderType.LIMIT, limit_price=D(100)))  # reserves 1000
    c = b.place_order(order(order_type=OrderType.LIMIT, limit_price=D(100)))  # needs 1000, only 500 left
    assert a.status is OrderStatus.ACCEPTED and c.status is OrderStatus.REJECTED
    assert b.account_state().buying_power == D(500) and b.account_state().cash == D(1500)
    b.cancel_order(a.client_order_id)
    assert b.account_state().buying_power == D(1500)


def test_market_buy_reserves_a_gap_buffer():
    b = broker(cash="1010")  # 10 * 100 * 1.02 = 1,020 > 1,010
    assert b.place_order(order()).status is OrderStatus.REJECTED
    assert broker(cash="1020").place_order(order()).status is OrderStatus.ACCEPTED


def test_gap_up_fills_what_cash_allows_and_cancels_the_rest_instead_of_vanishing():
    b = broker(cash="1100")
    o = order()  # reserved 1,020
    b.place_order(o)
    out = b.on_bar("NVDA", bar("t1", 120, 125, 118, 122))  # 10 would cost 1,200; only 9 are affordable
    assert out[0].status is OrderStatus.CANCELLED and out[0].filled_quantity == D(9)
    assert "gap" in out[0].message and out[0].avg_fill_price == D(120)
    assert b.account_state().cash == D(1100) - D(1080) and b.account_state().positions[0].quantity == D(9)


def test_gap_that_makes_one_share_unaffordable_rejects_with_nothing_filled():
    b = broker(cash="1030")
    b.place_order(order())
    out = b.on_bar("NVDA", bar("t1", 1100, 1100, 1100, 1100))
    assert out[0].status is OrderStatus.REJECTED and b.account_state().cash == D(1030)


def test_market_buy_rejected_without_a_price():
    b = SimBroker(D(1000))
    assert b.place_order(order()).status is OrderStatus.REJECTED


def test_idempotent_retry_and_conflicting_reuse():
    b = broker()
    o = order()
    first = b.place_order(o)
    again = b.place_order(o)  # identical retry
    assert again == first and len(b._working) == 1
    with pytest.raises(DuplicateOrderIdError):
        b.place_order(order(client_order_id=o.client_order_id, quantity=D(11)))
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    b.place_order(o)  # retry after fill must not create a second position
    b.on_bar("NVDA", bar("t2", 100, 101, 99, 100))
    assert b.account_state().positions[0].quantity == D(10)


def test_cancel_unknown_raises_and_terminal_is_unchanged():
    b = broker()
    with pytest.raises(UnknownOrderError):
        b.cancel_order("nope")
    o = order()
    b.place_order(o)
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    assert b.cancel_order(o.client_order_id).status is OrderStatus.FILLED


def test_end_of_session_cancels_working_orders():
    b = broker()
    o = order(order_type=OrderType.LIMIT, limit_price=D(50))
    b.place_order(o)
    assert [e.status for e in b.end_of_session()] == [OrderStatus.CANCELLED]
    assert b.account_state().buying_power == D(10000)


def test_invalid_orders_raise_and_fractional_unsupported():
    b = broker()
    with pytest.raises(OrderValidationError):
        b.place_order(order(quantity=D("0.5"), est_price=D(100)))
    with pytest.raises(OrderValidationError):
        b.place_order(order(order_type=OrderType.LIMIT))


def test_event_log_and_fill_ledger_are_consistent():
    b = broker()
    o = order()
    b.place_order(o)
    b.on_bar("NVDA", bar("t1", 100, 101, 99, 100))
    assert [e.status for e in b.events] == [OrderStatus.ACCEPTED, OrderStatus.FILLED]
    assert sum(f.quantity for f in b.fills) == D(10)


def test_preview_does_not_change_state():
    b = broker()
    p = b.preview_order(order())
    assert p["est_notional"] == D(1000) and b.events == [] and b.account_state().cash == D(10000)


def test_negative_inputs_rejected():
    with pytest.raises(ValueError):
        SimBroker(D(-1))
    with pytest.raises(ValueError):
        Bar("t", D(100), D(99), D(98), D(100))  # high below open
