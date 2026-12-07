"""The rebuilt guard (``mizan.risk.new_guard``, piece 6f) behind the harness: ``NewGuardAdapter`` is built on
``NewGuardTarget`` and plays the scenario actions that the guard has. ``end_session`` does nothing here: the new guard
has none. ``monitor`` judges the daily loss (6h) and, while halted, cancels the buys (4b); ``kill`` cancels everything
(4c); ``flatten`` sells the shares no sell holds back (4d). Their reports go into the trace.

``new_guard_settings`` is the settings the checks are run on: the registered ones (never changed) with the faults and
action weights the new guard's calls need (``docs/IMPLEMENTATION.md``, "For 6f"). ``strict`` runs under Webull's
strictest read limits; otherwise there are none, which is what check 13 needs.
"""
from decimal import Decimal

from mizan.risk.config import RiskConfig
from mizan.risk.new_guard import NewGuard
from mizan.risk.order_list import ReleaseRefused
from mizan.risk.state import BLOCK_SUFFIX

from chaos.new_guard import NewGuardTarget
from chaos.runner import CALENDAR, _order
from chaos.trace import Listed, View
from mizan.brokers.base import Side


def new_guard_settings(base: dict, strict: bool = False, clean: bool = False, **world) -> dict:
    """``clean``: no failed or refused write and no crash, which stop check 13's comparison at the first of them (it
    judged about half of the restarts otherwise): the set it is run on, with no read limits."""
    weights = {k: v for k, v in base["generator"]["fault_weights"].items() if not k.startswith("account_state")}
    for name in ("positions.fail", "positions.rate", "balance.fail", "open_orders.no_id", "open_orders.other",
                 "open_orders.double", "open_orders.no_tif", "save.refuse"):
        weights[name] = 2
    weights["save.refuse"] = 0.3
    actions = dict(base["generator"]["action_weights"], reconcile=14, release=8, restart=7, next_day=4, reset_halt=3,
                   clear_block=4)
    risk = {**base["risk"], "max_daily_loss": "70"}   # the registered 500 is out of reach of the price moves
    shape = {"refuse_repeated_ids": True, "limits": "strictest" if strict else "none", "page_size": 2,
             "call_seconds": 0.25, **world}
    disk = base["generator"]["disk_fail_probability"]
    if clean:
        weights = {k: v for k, v in weights.items() if "crash" not in k and not k.startswith("save.")}
        disk = 0
    return {**base, "risk": risk,
            "generator": {**base["generator"], "fault_weights": weights, "action_weights": actions,
                          "new_guard_calls": True, "disk_fail_probability": disk,
                          "repeat_order_probability": 0.12,
                          "unreadable_restarts": 0 if clean else 0.15}, "world": shape}


class NewGuardAdapter(NewGuardTarget):
    def build(self) -> None:
        super().build()
        risk = {k: Decimal(v) if isinstance(v, str) else v for k, v in self.world.settings["risk"].items()}
        config = RiskConfig(universe=frozenset(self.world.settings["prices"]), calendar=CALENDAR, **risk)
        self.guard = NewGuard(self.broker, config, lambda: self.world.now, self.world.quote, self.path)

    def start(self) -> None:
        self.guard.reconcile()
        self.guard.start_day()

    GARBAGE = "{not json"

    def _damage(self, how: str) -> str | None:
        """What the operator does to the saved file before the restart. "garbage": it is damaged (the good text is
        kept by the operator); "moved": it is taken away; "repaired": the kept text is put back. Only what changes
        something counts: the step records it."""
        aside = getattr(self, "aside", None)
        text = self.path.read_text(encoding="utf-8") if self.path.exists() else None
        if how == "garbage" and text is not None and text != self.GARBAGE:
            self.aside = text
            self.path.write_text(self.GARBAGE, encoding="utf-8")
            return how
        if how == "garbage" and text is None and aside is not None:
            self.path.write_text(self.GARBAGE, encoding="utf-8")
            return how
        if how == "moved" and text is not None:
            if text != self.GARBAGE:
                self.aside = text
            self.path.unlink()
            return how
        if how == "repaired" and aside is not None:
            self.path.write_text(aside, encoding="utf-8")
            self.aside = None
            return how
        return None

    def restart(self, reconcile: bool, state: str | None = None) -> None:
        if state is not None and self.world.record is not None:
            self.world.record.state_fault = self._damage(state)
        self.build()
        if reconcile:
            self.guard.reconcile()

    def view(self) -> View:
        listed = tuple(Listed(e.client_order_id, e.symbol, e.side, e.quantity, e.time_in_force,
                              None if e.ended is None else e.ended.status.value if e.ended.status else "expired")
                       for e in self.guard.entries())
        halted = self.guard.halted
        marker = self.path.with_name(self.path.name + BLOCK_SUFFIX).exists()
        return View(listed, halted, bool(halted and halted.startswith("daily loss")), self.guard.blocked,
                    self.guard.baseline, self.guard.last_judged, self.guard._unreadable is not None, marker)

    def act(self, action: str, args: dict):
        guard, world = self.guard, self.world
        if action in ("buy", "sell"):
            symbol = args.get("symbol", "NVDA")
            quote = world.quote(symbol)
            if quote is None:
                raise ValueError(f"no price for {symbol}")
            guard.place_order(_order(symbol, Side.BUY if action == "buy" else Side.SELL, args.get("type", "market"),
                                     args.get("qty", 1), quote.price, args["cid"]))
        elif action == "cancel":
            working = sorted(world.sim.working_ids())
            if working:
                guard.cancel_order(args.get("target") or working[args.get("pick", 0) % len(working)])
        elif action == "halt":
            guard.halt("fault test")
        elif action == "reset_halt":
            guard.reset_halt()
        elif action == "start_day":
            guard.start_day(force=args.get("force", False), reason="fault test")
        elif action == "reconcile":
            return guard.reconcile()
        elif action == "monitor":
            return guard.monitor()
        elif action == "kill":
            return guard.kill("fault test")
        elif action == "flatten":
            symbol = args.get("symbol")
            return guard.flatten(symbols=None if symbol is None else {symbol}, reason="fault test")
        elif action == "clear_block":
            guard.clear_block("fault test")
        elif action == "release":
            ids = sorted(e.client_order_id for e in guard.entries() if e.client_order_id and e.ended is None)
            target = args.get("target") or (ids[args.get("pick", 0) % len(ids)] if ids else None)
            if target is None:
                return None
            try:
                guard.release(target, "fault test", args.get("override", False))
            except ReleaseRefused:
                return target, False
            return target, True
        return None                        # end_session (the new guard has none): nothing is done
