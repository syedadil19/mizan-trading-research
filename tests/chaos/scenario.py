"""A scenario is plain data: the same scenario always replays identically, so it can be shrunk.

Faults are chosen when the scenario is written, never while it runs.
"""
from dataclasses import dataclass, field

# Calls the guard makes, and how each can fail. "fill_first": the market fills before the call is served.
FAULTS = {
    "account_state": ("fail", "rate", "fill_first"),
    "positions": ("fail", "rate", "fill_first"),         # not drawn by the registered settings
    "balance": ("fail", "rate", "fill_first"),           # nor this: the first guard calls neither
    # no_id, other, double, no_tif: the page's first row has no id, is of an unknown type and shows no price, comes
    # twice, or is of unknown time-in-force
    "open_orders": ("fail", "rate", "stale", "ghost", "fill_first", "no_id", "other", "double", "no_tif"),
    "order_status": ("fail", "rate", "unknown", "stale", "fill_first"),
    "place_order": ("lost_reply", "never", "late", "refuse", "refuse_rate", "refuse_odd", "crash_before",
                    "crash_after", "fill_first"),
    "cancel_order": ("slow", "fail", "lost_reply", "unknown", "crash_after", "fill_first", "partial_first"),
    # Not a broker call: the new guard's state cannot be written out (``nth``: that save of the step).
    "save": ("refuse",),
}
PARTIAL_VOLUME = 6      # "partial_first": a thin bar, of which an order can take at most half
# Actions that call the guard, and actions that change the world around it.
GUARD_ACTIONS = ("buy", "sell", "cancel", "flatten", "kill", "halt", "reset_halt", "monitor", "start_day",
                 "reconcile", "release", "clear_block", "end_session", "restart")  # "clear_block": the new guard only
WORLD_ACTIONS = ("tick", "wait", "to_bell", "close", "next_day", "hand_sell", "hand_buy", "hand_cancel")


@dataclass(frozen=True)
class Fault:
    method: str
    kind: str
    nth: int = 0        # 0: every such call in the step; n: only the n-th
    delay: int = 0      # "slow" and "late": steps until it takes effect; "stale": steps the answer lags

    def __post_init__(self) -> None:
        if self.kind not in FAULTS.get(self.method, ()):
            raise ValueError(f"unknown fault {self.method}.{self.kind}")


@dataclass(frozen=True)
class Step:
    action: str
    args: dict = field(default_factory=dict)
    faults: tuple = ()
    disk_fail: bool = False        # the guard's state file cannot be written during this step
    no_price: str | None = None    # this symbol has no price during this step

    def __post_init__(self) -> None:
        if self.action not in GUARD_ACTIONS + WORLD_ACTIONS:
            raise ValueError(f"unknown action {self.action}")


def step(action: str, *faults: Fault, disk_fail: bool = False, no_price: str | None = None, **args) -> Step:
    """Short form for hand-written scenarios."""
    return Step(action, args, tuple(faults), disk_fail, no_price)
