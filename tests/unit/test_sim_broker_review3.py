"""Simulator fixes from advisor review #3."""
from decimal import Decimal as D

from mizan.brokers.base import OrderRequest, OrderStatus, OrderType, Side
from mizan.data.bars import Bar
from mizan.execution.sim_broker import SimBroker


def bar(ts, o, h=None, l=None, v=100_000):
    h = o if h is None else h
    l = o if l is None else l
    return Bar(ts, D(o), D(h), D(l), D(o), D(v))


def order(side=Side.BUY, order_type=OrderType.MARKET, quantity=25, **kw):
    return OrderRequest(symbol="NVDA", side=side, order_type=order_type, quantity=D(quantity), **kw)


def test_a_partly_filled_stop_keeps_working_after_the_price_bounces():
    b = SimBroker(D(100000), max_participation=D("0.01"), settlement_sessions=0)
    b.on_bar("NVDA", bar("t0", 100))
    b.place_order(order(quantity=25))
    b.on_bar("NVDA", bar("t1", 100))                                   # 1% of 100,000 = 1,000 shares: fully filled
    stop = order(side=Side.SELL, order_type=OrderType.STOP_LOSS, quantity=25, stop_price=D(95))
    b.place_order(stop)
    b.on_bar("NVDA", bar("t2", 96, h=96, l=94, v=1000))                 # trips the stop; cap = 10 shares
    assert [f.quantity for f in b.fills if f.side is Side.SELL] == [D(10)]
    assert b.fills[-1].price == D(95)
    b.on_bar("NVDA", bar("t3", 105, h=106, l=104, v=1000))              # price BOUNCES above the stop
    sells = [f for f in b.fills if f.side is Side.SELL]
    assert [f.quantity for f in sells] == [D(10), D(10)]               # the stop did not go back to sleep
    assert sells[1].price == D(105)                                    # remainder works at market
    b.on_bar("NVDA", bar("t4", 105, v=1000))
    assert b.order_status(stop.client_order_id).status is OrderStatus.FILLED
    assert b.account_state().positions == ()


def test_an_untriggered_stop_still_waits_when_price_never_touches_it():
    b = SimBroker(D(100000), settlement_sessions=0)
    b.on_bar("NVDA", bar("t0", 100))
    b.place_order(order(quantity=10))
    b.on_bar("NVDA", bar("t1", 100))
    stop = order(side=Side.SELL, order_type=OrderType.STOP_LOSS, quantity=10, stop_price=D(95))
    b.place_order(stop)
    b.on_bar("NVDA", bar("t2", 100, h=101, l=96))
    assert b.order_status(stop.client_order_id).status is OrderStatus.ACCEPTED


def test_marketable_limit_pays_slippage_but_never_beyond_its_limit():
    b = SimBroker(D(100000), slippage_bps=D(10))                       # 0.10%: 100 -> 100.10
    b.on_bar("NVDA", bar("t0", 100))
    loose = order(order_type=OrderType.LIMIT, quantity=1, limit_price=D(105))
    tight = order(order_type=OrderType.LIMIT, quantity=1, limit_price=D("100.05"))
    b.place_order(loose)
    b.place_order(tight)
    b.on_bar("NVDA", bar("t1", 100))
    prices = {f.client_order_id: f.price for f in b.fills}
    assert prices[loose.client_order_id] == D("100.10")                 # slipped like a market order
    assert prices[tight.client_order_id] == D("100.05")                 # capped at the limit


def test_marketable_sell_limit_slips_down_but_never_below_its_limit():
    b = SimBroker(D(100000), slippage_bps=D(10), settlement_sessions=0)
    b.on_bar("NVDA", bar("t0", 100))
    b.place_order(order(quantity=2))
    b.on_bar("NVDA", bar("t1", 100))
    loose = order(side=Side.SELL, order_type=OrderType.LIMIT, quantity=1, limit_price=D(95))
    tight = order(side=Side.SELL, order_type=OrderType.LIMIT, quantity=1, limit_price=D("99.95"))
    b.place_order(loose)
    b.place_order(tight)
    b.on_bar("NVDA", bar("t2", 100))
    prices = {f.client_order_id: f.price for f in b.fills if f.side is Side.SELL}
    assert prices[loose.client_order_id] == D("99.90")
    assert prices[tight.client_order_id] == D("99.95")
