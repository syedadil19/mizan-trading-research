"""What the new guard's adapter (piece 6f) stands on: the failing broker behind the limited broker, a read limiter on
the world's clock, and the state module as the disk that can fail. A "restart" step is a ``restart``; the guard's
other calls (``act``), its start, how it restarts and its view are the subclass's. A "release" step's ``override``
argument is the operator's say-so for a status read that failed: pass it on, and only it.

``settings["world"]["limits"]`` is "strictest" (the default) or "none".
"""
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import NO_LIMITS, WEBULL_STRICTEST, Limiter, LimiterError
from mizan.risk import state as state_module

from chaos.trace import Call

LIMITS = {"strictest": WEBULL_STRICTEST, "none": NO_LIMITS}


class NewGuardTarget:
    disk_module = state_module
    dies_on_crash = True         # nothing is written after an injected crash, a ``finally`` included

    def __init__(self, world, state_path) -> None:
        self.world, self.path = world, state_path
        self.build()

    def build(self) -> None:
        """A new limiter and limited broker, as at a program start: read windows are not kept."""
        limits = LIMITS[self.world.settings.get("world", {}).get("limits", "strictest")]
        self.limiter = Limiter(limits, self.world.monotonic, self.world.sleep, lambda: self.world.now)
        self.broker = LimitedBroker(self.world.broker, self.limiter)
        self._note_status_reads_the_limiter_refuses()

    def _note_status_reads_the_limiter_refuses(self) -> None:
        """Such a read never reaches the failing broker, but the guard did ask: a release may rest on its failure."""
        asked = self.broker.order_status

        def order_status(client_order_id):
            try:
                return asked(client_order_id)
            except LimiterError as e:
                if self.world.record is not None:
                    self.world.record.calls.append(Call("order_status", client_order_id, outcome=type(e).__name__,
                                                        at=self.world.now, done=self.world.now))
                raise
        self.broker.order_status = order_status

    def start(self) -> None:
        raise NotImplementedError

    def do(self, action: str, args: dict):
        """One guard step of a scenario. For "release", returns ``(order id, whether it was released)``, or None."""
        if action == "restart":
            if args.get("state"):                # the saved file is made unreadable, moved away or put back
                return self.restart(args.get("reconcile", True), state=args["state"])
            return self.restart(args.get("reconcile", True))
        return self.act(action, args)

    def act(self, action: str, args: dict):
        raise NotImplementedError

    def restart(self, reconcile: bool, state: str | None = None) -> None:
        """The program starts again: ``build``, load the state, and reconcile if asked. It must not raise because the
        disk is failing. ``state``: what is done to the saved file first ("garbage", "moved", "repaired")."""
        raise NotImplementedError

    def view(self):
        raise NotImplementedError
