"""Each known fault of the first guard, recognised in a trace by its OWN pattern, not by "cancelled and not
sold", which several faults share. Numbers are those of ``docs/TESTING.md`` (M) and
``docs/TESTING.md`` (T6a). Every pattern judges the true book, and returns a description of the first
match or None.
"""
from decimal import Decimal

from mizan.brokers.base import Side

from chaos.sim import HAND_PREFIX

ZERO = Decimal(0)
_READS = ("open_orders", "account_state")


def _sent(step):
    """Sends of this step that reached the true book."""
    return [c for c in step.calls if c.method == "place_order" and c.reached_book]


def m1(trace, settings):
    """A slow cancel leaves nothing working: ``flatten`` asks to cancel a sell, is told PENDING, reads the order
    list and account successfully, still sees the sell and so sends nothing for its shares. The cancel then takes
    effect, and no later ``flatten`` has run."""
    for position, flat in enumerate(trace.steps):
        if flat.action != "flatten" or flat.error:
            continue
        for k, call in enumerate(flat.calls):
            if call.method != "cancel_order" or call.fault != "slow" or call.reply != "PENDING":
                continue
            sell = call.before.working.get(call.target)
            if sell is None or sell.side is not Side.SELL:
                continue
            reads = [c for c in flat.calls[k + 1:] if c.method in _READS]
            if ({c.method for c in reads} != set(_READS) or any(c.outcome != "ok" or c.fault for c in reads)
                    or any(call.target not in c.reply for c in reads if c.method == "open_orders")):
                continue
            free = call.before.holding(sell.symbol) - call.before.working_sells(sell.symbol)
            sent = sum((c.order.quantity for c in _sent(flat) if c.order.symbol == sell.symbol), ZERO)
            if sent > max(free, ZERO):
                continue
            for later in trace.steps[position:]:
                if later is not flat and later.action == "flatten":
                    break
                if ("cancel", call.target) in later.applied:
                    bare = later.after.holding(sell.symbol) - later.after.working_sells(sell.symbol)
                    if bare >= 1:
                        return (f"step {flat.index}: flatten asked to cancel {call.target} and sold nothing for it; "
                                f"gone at step {later.index}, leaving {bare} {sell.symbol} with no sell")
                    break
    return None


def m3(trace, settings):
    """An exit from an earlier day blocks a later one: ``flatten``, with the market open and every read good, asks
    about its own old exit, the broker has forgotten it (it is truly finished), and shares that exit could account
    for are left with no sell."""
    exits = {}  # id -> (order, New York date it was sent)
    for step in trace.steps:
        if step.action != "flatten":
            continue
        clean = (step.market_open and step.error is None
                 and all(c.fault in (None, "forgotten") for c in step.calls)
                 and all(c.outcome == "ok" for c in step.calls if c.method in _READS))
        for call in step.calls:
            if not clean or call.method != "order_status" or call.fault != "forgotten" or call.target not in exits:
                continue
            old, sent_on = exits[call.target]
            if sent_on >= step.date or call.target in step.after.working:
                continue
            bare = step.after.holding(old.symbol) - step.after.working_sells(old.symbol)
            refused = any(c.order.symbol == old.symbol and c.reply == "REJECTED" for c in _sent(step))
            if 1 <= bare <= old.quantity and not refused:
                return (f"step {step.index}: the forgotten exit {call.target} of {sent_on} left {bare} "
                        f"{old.symbol} unsold")
        exits.update({c.target: (c.order, step.date) for c in _sent(step) if c.target.startswith("flatten")})
    return None


def m5a(trace, settings):
    """A stop placed by hand after a kill that could not look is cancelled by ``monitor``."""
    for position, kill in enumerate(trace.steps):
        if kill.action != "kill" or not any(c.method == "open_orders" and c.outcome != "ok" for c in kill.calls):
            continue
        at_kill = set(kill.after.working)
        later_hand: set = set()
        for step in trace.steps[position + 1:]:
            if step.action in ("kill", "reset_halt", "flatten"):
                break
            if step.action == "monitor":
                for call in step.calls:
                    if call.method == "cancel_order" and call.target in later_hand and call.target in call.before.working:
                        return (f"step {step.index}: monitor cancelled {call.target}, a sell placed by hand after "
                                f"the failed kill of step {kill.index}")
            later_hand |= {cid for cid, w in step.after.working.items()
                           if cid.startswith(HAND_PREFIX) and w.side is Side.SELL and cid not in at_kill}
    return None


def t6a(trace, settings):
    """An acknowledged order missing from a lagging list escapes the count: the guard sends an order that, with its
    own earlier order counted, oversells or breaks an exposure cap."""
    caps = settings["risk"]
    acknowledged: set = set()
    for step in trace.steps:
        if step.action not in ("buy", "sell"):
            continue
        for k, call in enumerate(step.calls):
            if call.method != "place_order" or not call.reached_book:
                continue
            reads = [c for c in step.calls[:k] if c.method == "open_orders" and c.outcome == "ok"]
            if not reads:
                continue
            book, order = call.before, call.order
            hidden = {cid: w for cid, w in book.working.items() if cid in acknowledged and cid not in reads[-1].reply}
            if order.side is Side.SELL:
                excess = book.working_sells(order.symbol) + order.quantity - book.holding(order.symbol)
                covered = sum((w.remaining for w in hidden.values()
                               if w.symbol == order.symbol and w.side is Side.SELL), ZERO)
                if ZERO < excess <= covered:
                    return f"step {step.index}: sent a sell that oversells {order.symbol} by {excess}"
                continue
            for cap, symbols in ((Decimal(caps["max_position_notional"]), (order.symbol,)),
                                 (Decimal(caps["max_total_exposure"]), tuple(book.prices))):
                total = _exposure(book, symbols, order)
                unseen = sum((w.remaining * (w.own_price or book.prices[w.symbol]) for w in hidden.values()
                              if w.side is Side.BUY and w.symbol in symbols), ZERO)
                if total > cap >= total - unseen:
                    return f"step {step.index}: sent a buy taking true exposure to {total}, over the cap {cap}"
        acknowledged |= {c.target for c in _sent(step) if c.outcome == "ok" and c.reply == "ACCEPTED"}
    return None


def _exposure(book, symbols, order):
    """True value of holdings and working buys in ``symbols``, plus ``order``."""
    held = sum((book.holding(s) * book.prices[s] for s in symbols), ZERO)
    working = sum((w.remaining * (w.own_price or book.prices[w.symbol]) for w in book.working.values()
                   if w.side is Side.BUY and w.symbol in symbols), ZERO)
    own = order.limit_price or order.stop_price or book.prices[order.symbol]
    return held + working + order.quantity * own


PATTERNS = {"M1": m1, "M3": m3, "M5a": m5a, "T6a": t6a}
