"""Replay engine: drive a Strategy through bars, through the RiskGuard, into the SimBroker.

Timeline of one step k (the order matters; it is what prevents look-ahead):
  1. The clock is set to the START of bar k (the moment the previous bar had just completed).
  2. At the first step of a session: the guard's daily baseline is taken (``start_day``).
  3. The strategy sees bars 0..k-1 ONLY and returns orders; each goes through the guard to the simulator.
  4. The simulator processes bar k: orders from step 3 (and earlier) fill at bar k's OPEN or later.
  5. Prices, history and the equity curve are updated with bar k; the guard re-reads the account and
     ``monitor()`` checks the daily-loss limit against bar k's close.
  6. If the next bar is on another New York date (or the data ends): ``end_of_session`` on guard and
     simulator (DAY orders expire, T+1 settlement advances).
So a decision made after bar k-1 is submitted at the start of bar k and cannot see bar k.

The guard is the rebuilt one (``risk/new_guard.py``; ``use_guard`` names it, and it is part of an experiment's
identity). Steps 5 and 6 look like this for it:
  - it keeps no account cache and has no ``end_of_session``: its next reads find what expired;
  - its ``monitor`` reads only when nothing has been judged for a while and halts on the SECOND breaching read in a
    row, so after each bar the replay moves its clock on 2 s and calls it, twice. Whatever ``halt_recheck_seconds``
    says: the replay gives this guard 2 s, so its clock never passes the next bar;
    Both reads see the same price, so a one-bar dip halts at once: a replay does not test the two-reading rule;
  - with an order working, its ``start_day`` reads the positions twice; nothing fills between reads here, so the
    second read agrees with the first and the baseline is taken;
  - it has no read or order-rate windows here (the replay's clock stands still within a step), so
    ``account_queries_per_window`` and ``max_orders_per_window`` do nothing.
It checks its state at every save (written out and loaded back) and writes none: the folder it is given is a temporary
one, removed when the replay ends. (The first guard, ``risk/guard.py``, was removed in step 4g.)

Preconditions are checked up front: all series must share timeframe and adjustment, must pass
``validate_series`` with no errors (volume required when the simulator caps participation), and must be
real or explicitly allowed to be synthetic. The guard's rules apply exactly as in live use, including its
account-query budget: raise ``account_queries_per_window`` in the RiskConfig for many-symbol replays.
Synthetic data is refused unless ``allow_synthetic=True`` and is always flagged in the result.
"""
from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

from mizan.brokers.base import OrderStatus
from mizan.brokers.limited import LimitedBroker
from mizan.brokers.limiter import NO_LIMITS, Limiter
from mizan.data.bars import Bar, BarSeries, datetime_from_ts
from mizan.data.validation import ValidationReport, previous_slot, validate_series
from mizan.execution.sim_broker import Fill, SimBroker
from mizan.risk.config import Quote, RiskConfig
from mizan.risk.new_guard import SECONDS_BETWEEN_SETS, NewGuard
from mizan.risk.session import NY
from mizan.strategy.base import BarHistory, Strategy, StepContext

ZERO = Decimal(0)


class ReplayDataError(ValueError):
    """The input series are unfit for replay (mixed conventions, validation errors, synthetic not allowed)."""


class _Clock:
    def __init__(self) -> None:
        self.now: datetime | None = None

    def __call__(self) -> datetime:
        if self.now is None:
            raise RuntimeError("clock read before the replay started")
        return self.now


class _RebuiltGuard:
    """What the replay does for ``risk/new_guard.py``."""

    def __init__(self, sim: SimBroker, risk: RiskConfig, clock: _Clock, quote) -> None:
        self._folder = tempfile.TemporaryDirectory(prefix="mizan-replay-")
        self._clock, start = clock, clock()
        limiter = Limiter(NO_LIMITS, lambda: (clock() - start).total_seconds(), lambda seconds: None, clock)
        self._apart = timedelta(seconds=SECONDS_BETWEEN_SETS)
        risk = replace(risk, halt_recheck_seconds=SECONDS_BETWEEN_SETS)    # so monitor reads at each of these steps
        try:
            state_file = Path(self._folder.name) / "state.json"
            self.guard = NewGuard(LimitedBroker(sim, limiter), risk, clock, quote, state_file, write_state=False)
        except BaseException:
            self.close()
            raise

    def start_day(self, ts: str, warnings: list[str]) -> None:
        try:
            self.guard.start_day()
        except ValueError as e:      # a held symbol has no current price: no baseline, so no buys this session
            warnings.append(f"{ts}: {e}")

    def after_bar(self) -> tuple[str, ...]:
        blind: list[str] = []
        for _ in range(2):           # a halt needs two breaching reads in a row, some seconds apart
            self._clock.now += self._apart
            report = self.guard.monitor()
            if not report.judged and report.halted is None:
                blind += [p for p in report.problems if p not in blind]
        return tuple(blind)

    def end_of_session(self) -> None:
        pass                         # nothing to tell it: its next reads find what expired

    def close(self) -> None:
        self._folder.cleanup()


GUARDS = {"new": _RebuiltGuard}
DEFAULT_GUARD = "new"            # the guard an experiment is run through unless it is told otherwise (in its identity)


@dataclass
class ReplayResult:
    start_equity: Decimal
    equity_curve: list[tuple[str, Decimal]] = field(default_factory=list)   # (bar ts, equity after the bar)
    fills: list[Fill] = field(default_factory=list)
    rejections: list[tuple[str, str, str]] = field(default_factory=list)    # (ts, symbol, reason)
    orders_submitted: int = 0
    halts: list[tuple[str, str]] = field(default_factory=list)              # (ts, reason)
    sessions: int = 0
    reports: dict[str, ValidationReport] = field(default_factory=dict)
    synthetic: bool = False
    final_positions: dict[str, Decimal] = field(default_factory=dict)
    final_marks: dict[str, Decimal] = field(default_factory=dict)           # last close per symbol
    warmup_steps: int = 0                                                   # steps fed but not traded
    exposure_curve: list[tuple[str, Decimal]] = field(default_factory=list)  # invested / equity after each bar
    symbol_exposure_curve: list[tuple[str, dict[str, Decimal]]] = field(default_factory=list)  # the same, per symbol
    warnings: list[str] = field(default_factory=list)
    unjudged: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)  # (ts, why) the loss limit was blind
    guard: str = DEFAULT_GUARD                                                # which guard drove it (``GUARDS``)


def run_replay(series: Mapping[str, BarSeries], strategy: Strategy, sim: SimBroker, risk: RiskConfig, *,
               allow_synthetic: bool = False, auto_reset_daily_loss_halt: bool = True,
               trade_from: str | None = None, validate: bool = True, use_guard: str = DEFAULT_GUARD) -> ReplayResult:
    """Run the strategy over the series. ``auto_reset_daily_loss_halt`` models the operator reviewing a
    daily-loss halt each morning and resuming; set it False to model a manual stop that stays on.

    ``trade_from`` (a bar ts) turns every earlier bar into WARM-UP: the bars are fed to the simulator, price
    board and history, but the strategy is not called, no orders are placed, and nothing is recorded in the
    equity curve. The strategy's first call then sees all the warm-up bars as history. ``validate=False``
    skips ``validate_series`` for callers (the walk-forward harness) that already validated the full data.
    ``use_guard`` is one of ``GUARDS`` (above)."""
    if use_guard not in GUARDS:
        raise ValueError(f"use_guard must be one of {', '.join(GUARDS)}, not {use_guard!r}")
    if not series:
        raise ReplayDataError("no series")
    first = next(iter(series.values()))
    if any(s.timeframe is not first.timeframe or s.adjustment is not first.adjustment for s in series.values()):
        raise ReplayDataError("series mix timeframes or adjustments; refusing (a classic silent-error source)")
    if any(k != s.symbol for k, s in series.items()):
        raise ReplayDataError("mapping keys must equal the series symbols")
    synthetic = any(s.is_synthetic for s in series.values())
    if synthetic and not allow_synthetic:
        raise ReplayDataError("synthetic data refused (pass allow_synthetic=True to exercise code, never to claim results)")
    reports = ({sym: validate_series(s, risk.calendar, require_volume=sim.requires_volume)
                for sym, s in series.items()} if validate else {})
    for sym, rep in reports.items():
        if not rep.ok:
            raise ReplayDataError(f"{sym}: {rep.errors[0].kind} at {rep.errors[0].ts}: {rep.errors[0].detail}")

    timeline: dict[str, dict[str, Bar]] = {}
    for sym, s in series.items():
        for b in s.bars:
            timeline.setdefault(b.ts, {})[sym] = b
    stamps = sorted(timeline)
    if not stamps:
        raise ReplayDataError("the series contain no bars")
    if trade_from is not None and stamps[-1] < trade_from:
        raise ReplayDataError("trade_from is after the last bar: nothing would be traded")

    clock = _Clock()
    board: dict[str, Decimal] = {}   # last completed close per symbol (what a live feed would show)
    seen_at: dict[str, datetime] = {}
    fresh: set[str] = set()          # symbols that printed on the most recently processed step
    last_step: datetime | None = None

    def quote(symbol: str) -> Quote | None:
        """A symbol with no bar on the last step has a STALE price (as live): the guard then refuses it."""
        if symbol not in board:
            return None
        return Quote(board[symbol], clock() if symbol in fresh else seen_at[symbol])

    clock.now = datetime_from_ts(stamps[0])
    under = GUARDS[use_guard](sim, risk, clock, quote)
    guard = under.guard
    try:
        guard.reconcile()

        stored: dict[str, list[Bar]] = {sym: [] for sym in series}
        result = ReplayResult(start_equity=sim.account_state().cash, reports=reports, synthetic=synthetic,
                              guard=use_guard)
        session = None
        for k, ts in enumerate(stamps):
            now = datetime_from_ts(ts)
            clock.now = now
            if last_step is not None and last_step != previous_slot(risk.calendar, now, first.timeframe):
                fresh.clear()            # a slot is missing for EVERY symbol: all the prices on the board are old
            last_step = now
            day = now.astimezone(NY).date()
            if day != session:  # first step of a session
                if guard.halted and guard.halted.startswith("daily loss") and auto_reset_daily_loss_halt:
                    guard.reset_halt()
                under.start_day(ts, result.warnings)
                session = day
                result.sessions += 1

            trading = trade_from is None or ts >= trade_from
            halted_before = guard.halted
            if trading:
                ctx = StepContext(step=k, now=now,
                                  history={sym: BarHistory(stored[sym], len(stored[sym])) for sym in series},
                                  account=guard.account_state(), open_orders=tuple(guard.open_orders()),
                                  halted=guard.halted)
                for order in strategy.on_step(ctx):
                    result.orders_submitted += 1
                    event = guard.place_order(order)
                    if event.status is OrderStatus.REJECTED:
                        result.rejections.append((ts, order.symbol, event.message))
            else:
                result.warmup_steps += 1                      # fed to history and prices only: no strategy, no orders

            sim.on_bars(timeline[ts])                         # step 4: fills at this bar's open or later
            for sym, bar in timeline[ts].items():
                stored[sym].append(bar)
                board[sym] = bar.close
                seen_at[sym] = now
            fresh.clear()
            fresh.update(timeline[ts])
            blind = under.after_bar()
            if trading and blind:
                result.unjudged.append((ts, blind))
            if guard.halted and guard.halted != halted_before:
                result.halts.append((ts, guard.halted))

            if trading:
                state = sim.account_state()
                invested = sum((p.quantity * board[p.symbol] for p in state.positions), ZERO)
                equity = state.cash + invested
                result.equity_curve.append((ts, equity))
                result.exposure_curve.append((ts, invested / equity if equity > 0 else ZERO))
                result.symbol_exposure_curve.append((ts, {p.symbol: p.quantity * board[p.symbol] / equity
                                                          for p in state.positions} if equity > 0 else {}))

            if k + 1 == len(stamps) or datetime_from_ts(stamps[k + 1]).astimezone(NY).date() != day:
                clock.now = risk.calendar.session_open_close(day)[1]    # the guard only ends a session after the close
                under.end_of_session()
                sim.end_of_session()
    finally:
        under.close()

    result.fills = list(sim.fills)
    result.final_positions = {p.symbol: p.quantity for p in sim.account_state().positions}
    result.final_marks = dict(board)
    return result
