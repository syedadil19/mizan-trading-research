"""Simulator behaviours added after the second advisor review (Tier 2 findings)."""
from decimal import Decimal as D
from pathlib import Path

import pytest
import yaml

from mizan.brokers.base import OrderRequest, OrderStatus, OrderType, Side
from mizan.data.bars import Bar
from mizan.execution.sim_broker import SimBroker


def bar(ts, o, h=None, l=None, c=None, v=None):
    h = o if h is None else h
    l = o if l is None else l
    c = o if c is None else c
    return Bar(ts, D(o), D(h), D(l), D(c), None if v is None else D(v))


def order(**kw):
    base = dict(symbol="NVDA", side=Side.BUY, order_type=OrderType.MARKET, quantity=D(10))
    base.update(kw)
    return OrderRequest(**base)


def broker(cash="10000", **kw):
    b = SimBroker(D(cash), **kw)
    b.on_bar("NVDA", bar("t0", 100))
    return b


def test_buy_commission_is_part_of_cost_basis_and_realized_pnl():
    b = broker(commission_per_trade=D(1))
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100))                                   # buy 10 @ 100 + $1
    assert b.account_state().positions[0].avg_cost == D("100.1")
    b.place_order(order(side=Side.SELL))
    b.on_bar("NVDA", bar("t2", 110))                                   # sell 10 @ 110 - $1
    assert b.realized_pnl == D(98)                                     # (1100 - 1) - (1000 + 1)
    b.end_of_session()
    assert b.account_state().cash == D(10000) + b.realized_pnl         # cash change == realized P&L


def test_non_monotonic_or_repeated_bars_are_refused_and_atomic():
    b = broker()
    b.on_bar("NVDA", bar("t5", 100))
    for ts in ("t5", "t4"):
        with pytest.raises(ValueError, match="not after"):
            b.on_bar("NVDA", bar(ts, 100))
    b.on_bar("AAPL", bar("t1", 5))
    with pytest.raises(ValueError):                                    # AAPL repeats t1: nothing may advance
        b.on_bars({"NVDA": bar("t6", 100), "AAPL": bar("t1", 5)})
    b.on_bar("NVDA", bar("t6", 100))                                   # still accepted: the failed call changed nothing


def test_order_placed_after_a_bar_never_fills_on_that_bar():
    b = broker()
    b.on_bar("NVDA", bar("t1", 100))                                   # driver processes the bar first...
    o = order()
    b.place_order(o)                                                   # ...then the strategy reacts to it
    assert b.order_status(o.client_order_id).status is OrderStatus.ACCEPTED
    b.on_bar("NVDA", bar("t2", 101))
    assert b.fills[0].price == D(101) and b.fills[0].ts == "t2"


def test_limit_must_trade_through_unless_touch_fills_enabled():
    strict, touch = broker(), broker(limit_touch_fills=True)
    for sim in (strict, touch):
        sim.place_order(order(order_type=OrderType.LIMIT, limit_price=D(98)))
        sim.on_bar("NVDA", bar("t1", 100, 101, 98, 100))               # low == limit exactly: a touch
    assert strict.fills == [] and touch.fills[0].price == D(98)


def test_limit_at_or_better_open_fills_at_the_open():
    b = broker()
    b.place_order(order(order_type=OrderType.LIMIT, limit_price=D(100)))
    b.on_bar("NVDA", bar("t1", 100, 102, 100, 101))
    assert b.fills[0].price == D(100)


def test_prices_must_be_on_the_cent_tick_and_fills_round_against_you():
    b = broker()
    off = order(order_type=OrderType.LIMIT, limit_price=D("98.005"))
    assert b.place_order(off).status is OrderStatus.REJECTED
    s = broker(slippage_bps=D(1))                                      # 100.00 * 1.0001 = 100.01, rounded up for a buy
    s.place_order(order())
    s.on_bar("NVDA", bar("t1", 100))
    assert s.fills[0].price == D("100.01")


def test_participation_cap_produces_partial_fills_that_keep_working():
    b = broker(commission_per_trade=D(1), max_participation=D("0.1"))
    o = order(quantity=D(25))
    b.place_order(o)
    out1 = b.on_bar("NVDA", bar("t1", 100, v=100))                     # 10% of 100 = 10 shares
    assert out1[0].status is OrderStatus.PARTIALLY_FILLED and out1[0].filled_quantity == D(10)
    remaining = b.open_orders()[0]
    assert remaining.quantity == D(15) and remaining.client_order_id == o.client_order_id
    b.on_bar("NVDA", bar("t2", 102, v=100))
    out3 = b.on_bar("NVDA", bar("t3", 104, v=100))
    assert out3[0].status is OrderStatus.FILLED and out3[0].filled_quantity == D(25)
    assert [f.quantity for f in b.fills] == [D(10), D(10), D(5)]
    assert [f.commission for f in b.fills] == [D(1), D(0), D(0)]       # once per order
    assert out3[0].avg_fill_price == (D(1000) + D(1020) + D(520)) / 25
    assert b.open_orders() == []


def test_partial_fill_reservation_shrinks_with_the_remainder():
    b = broker(cash="2000", max_participation=D("0.1"))
    b.place_order(order(quantity=D(10), order_type=OrderType.LIMIT, limit_price=D(100)))   # reserves 1,000
    assert b.account_state().buying_power == D(1000)
    b.on_bar("NVDA", bar("t1", 100, v=50))                                                  # fills 5
    st = b.account_state()
    assert st.cash == D(1500) and st.buying_power == D(1000)           # 1,500 settled minus 5 * 100 still reserved


def test_participation_requires_volume():
    b = broker(max_participation=D("0.1"))
    b.place_order(order())
    with pytest.raises(ValueError, match="no volume"):
        b.on_bar("NVDA", bar("t1", 100))


def test_market_buy_reserves_a_gap_buffer():
    assert broker(cash="1010").place_order(order()).status is OrderStatus.REJECTED   # 10 * 100 * 1.02 = 1,020
    assert broker(cash="1020").place_order(order()).status is OrderStatus.ACCEPTED


def test_gap_up_fills_what_cash_allows_and_cancels_the_rest_instead_of_vanishing():
    b = broker(cash="1100")
    b.place_order(order())                                             # reserved 1,020
    out = b.on_bar("NVDA", bar("t1", 120, 125, 118, 122))              # 10 would cost 1,200; 9 are affordable
    assert out[0].status is OrderStatus.CANCELLED and out[0].filled_quantity == D(9)
    assert "gap" in out[0].message and out[0].avg_fill_price == D(120)
    assert b.account_state().cash == D(1100) - D(1080)
    assert b.account_state().positions[0].quantity == D(9)


def test_gap_that_makes_one_share_unaffordable_rejects_with_nothing_filled():
    b = broker(cash="1030")
    b.place_order(order())
    out = b.on_bar("NVDA", bar("t1", 1100))
    assert out[0].status is OrderStatus.REJECTED and b.account_state().cash == D(1030)


def test_gap_fill_respects_cash_reserved_by_other_working_orders():
    b = broker(cash="2100")
    mkt_order = order()                                                 # reserves 1,020
    lim_order = order(order_type=OrderType.LIMIT, limit_price=D(100))   # reserves 1,000 more
    b.place_order(mkt_order)
    b.place_order(lim_order)
    out = b.on_bar("NVDA", bar("t1", 115, 116, 99, 100))
    by_id = {e.client_order_id: e for e in out}
    # market @115: only (2100 - 1000 reserved for the limit order) // 115 = 9 shares are affordable
    assert by_id[mkt_order.client_order_id].status is OrderStatus.CANCELLED
    assert by_id[mkt_order.client_order_id].filled_quantity == D(9)
    # the limit order's reserved 1,000 was protected, so it still fills in full at 100
    assert by_id[lim_order.client_order_id].status is OrderStatus.FILLED
    assert by_id[lim_order.client_order_id].avg_fill_price == D(100)
    assert b.account_state().cash == D(2100) - D(9 * 115) - D(1000)


def test_sale_proceeds_settle_next_session_and_cannot_fund_a_buy_before_then():
    b = broker(cash="1050")
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100))                                    # spend 1,000 -> 50 settled
    b.place_order(order(side=Side.SELL))
    b.on_bar("NVDA", bar("t2", 100))                                    # sell 10 @ 100 -> 1,000 unsettled
    st = b.account_state()
    assert st.cash == D(1050) and st.buying_power == D(50)              # cash shows it, buying power does not
    assert b.place_order(order()).status is OrderStatus.REJECTED
    b.end_of_session()                                                  # T+1
    assert b.account_state().buying_power == D(1050)
    assert b.place_order(order()).status is OrderStatus.ACCEPTED


def test_settlement_can_be_disabled():
    b = broker(cash="1050", settlement_sessions=0)
    b.place_order(order())
    b.on_bar("NVDA", bar("t1", 100))
    b.place_order(order(side=Side.SELL))
    b.on_bar("NVDA", bar("t2", 100))
    assert b.account_state().buying_power == D(1050)


@pytest.mark.parametrize("symbol_order", [["NVDA", "AAPL"], ["AAPL", "NVDA"]])
def test_on_bars_evaluates_sells_before_buys_regardless_of_dict_order(symbol_order):
    b = SimBroker(D(100000), settlement_sessions=0)
    for s in ("NVDA", "AAPL"):
        b.on_bar(s, bar("t0", 100))
    b.place_order(order(symbol="AAPL"))
    b.on_bar("AAPL", bar("t1", 100))                                    # now hold 10 AAPL
    buy_nvda = order(symbol="NVDA")
    sell_aapl = order(symbol="AAPL", side=Side.SELL)
    b.place_order(buy_nvda)                                             # accepted FIRST...
    b.place_order(sell_aapl)                                            # ...but sells are evaluated first
    b.on_bars({s: bar("t2", 100) for s in symbol_order})
    assert [(f.symbol, f.side) for f in b.fills[-2:]] == [("AAPL", Side.SELL), ("NVDA", Side.BUY)]


def test_open_orders_reports_remaining_quantity_and_drops_cancelled():
    b = broker()
    o = order(order_type=OrderType.LIMIT, limit_price=D(50))
    b.place_order(o)
    assert [x.quantity for x in b.open_orders()] == [D(10)]
    b.cancel_order(o.client_order_id)
    assert b.open_orders() == []


def test_cancelling_a_partly_filled_order_keeps_what_filled():
    b = broker(max_participation=D("0.1"))
    o = order(quantity=D(25))
    b.place_order(o)
    b.on_bar("NVDA", bar("t1", 100, v=100))
    ev = b.cancel_order(o.client_order_id)
    assert ev.status is OrderStatus.CANCELLED and ev.filled_quantity == D(10)
    assert b.account_state().positions[0].quantity == D(10)


def test_from_config_requires_every_key_and_reads_the_checked_in_block():
    path = Path(__file__).resolve().parents[2] / "config" / "paper.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["sim"]
    s = SimBroker.from_config(D(1000), cfg)
    assert s.account_state().cash == D(1000)
    assert cfg["slippage_bps"] > 0 and cfg["settlement_sessions"] == 1 and cfg["max_participation"] is not None
    del cfg["slippage_bps"]
    with pytest.raises(KeyError):
        SimBroker.from_config(D(1000), cfg)


def test_new_constructor_validation():
    with pytest.raises(ValueError):
        SimBroker(D(1), max_participation=D(0))
    with pytest.raises(ValueError):
        SimBroker(D(1), settlement_sessions=-1)
