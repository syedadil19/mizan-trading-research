"""The read and order limiter (simplification plan, section 2, and the limiter parts of check 12): a clock that
moves only when it is slept on or told to. The broker wrapper that uses it is tested in test_limited_broker.py."""
import random
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from mizan.brokers import limiter as limiter_module
from mizan.brokers.limiter import (
    MAX_SHORT_SLEEPS,
    MIN_SLEEP_SECONDS,
    NO_LIMITS,
    WEBULL_STRICTEST,
    Call,
    Caller,
    ClockStopped,
    Limiter,
    LimiterError,
    Limits,
    RateLimited,
    Window,
)

START = datetime(2026, 11, 24, 15, 0, tzinfo=timezone.utc)
ORIGIN = 1000.0     # times used below are whole or binary fractions of a second, so sums are exact
MOST_SLEEPS = 20_000  # far more than any test needs: a limiter that goes on sleeping fails instead of hanging


class Clock:
    def __init__(self, origin=ORIGIN, wall=START):
        self.now, self.origin, self.start, self.skew, self.slept = origin, origin, wall, 0.0, []

    def monotonic(self):
        return self.now

    def wall(self):
        return self.start + timedelta(seconds=self.now - self.origin + self.skew)

    def sleep(self, seconds):
        assert len(self.slept) < MOST_SLEEPS, "the limiter goes on sleeping"
        self.slept.append(round(seconds, 3))
        self.now += seconds

    def pass_(self, seconds):
        self.now += seconds

    def step_wall(self, seconds):
        self.skew += seconds


def window(name="w", calls=(Call.BALANCE,), limit=2, seconds=2.0, reserve=0, emergency_reserve=0):
    return Window(name, frozenset(calls), limit, seconds, reserve, emergency_reserve)


def build(limits, clock):
    return Limiter(limits, clock.monotonic, clock.sleep, clock.wall)


def limiter(*windows, clock=None, **kw):
    clock = clock or Clock()
    return build(Limits(windows, **kw), clock), clock


def one(lim, call=Call.BALANCE):
    """One request that takes no time."""
    with lim.request(call):
        pass


def accepted(lim, call=Call.BALANCE, caller=Caller.GENERAL, most=100):
    """How many requests are accepted before one is refused."""
    with lim.asking(caller):
        for n in range(most):
            try:
                one(lim, call)
            except RateLimited:
                return n
    return most


def in_another_thread(work, seconds=5):
    """Run ``work`` on another thread and return what it returned; fails the test if it does not finish."""
    result = []

    def run():
        try:
            result.append(work())
        except Exception as e:  # noqa: BLE001
            result.append(e)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "blocked"
    return result[0]


# ---------------- short windows are waited out ----------------
def test_a_full_short_window_is_waited_out_once_for_exactly_what_is_left():
    lim, clock = limiter(window(limit=2, seconds=2))
    one(lim)
    clock.pass_(0.5)
    one(lim)
    assert clock.slept == []
    one(lim)
    assert clock.slept == [1.5] and clock.now == ORIGIN + 2                        # the first one just left


@pytest.mark.parametrize("caller", list(Caller))
def test_every_caller_waits_out_a_short_window_and_none_goes_past_it(caller):
    lim, clock = limiter(window(limit=1, seconds=1))
    with lim.asking(caller):
        for _ in range(4):
            one(lim)
    assert clock.slept == [1, 1, 1]


def test_a_place_is_free_the_moment_the_window_has_passed():
    lim, clock = limiter(window(limit=1, seconds=2))
    one(lim)
    clock.pass_(2)
    one(lim)
    assert clock.slept == []


def test_the_longest_wait_among_full_windows_is_taken_in_one_sleep():
    lim, clock = limiter(window("a", limit=1, seconds=3), window("b", limit=1, seconds=1))
    one(lim)
    one(lim)
    assert clock.slept == [3]


def test_a_window_counts_every_kind_of_call_it_names_together_and_no_other():
    lim, clock = limiter(window(calls=(Call.BALANCE, Call.POSITIONS), limit=2, seconds=1))
    one(lim, Call.BALANCE)
    one(lim, Call.POSITIONS)
    one(lim, Call.PLACE)                                                            # not in the window
    assert clock.slept == []
    one(lim, Call.BALANCE)
    assert clock.slept == [1]


def test_a_caller_waits_for_enough_places_to_leave_not_just_one():
    lim, clock = limiter(window(limit=3, seconds=4, reserve=1))
    one(lim)
    clock.pass_(1)
    one(lim)
    clock.pass_(1)
    with lim.asking(Caller.SELL):
        one(lim)                                                                    # the reserved place
    one(lim)                                                                        # needs TWO to leave: t = 5
    assert clock.slept == [3]


# ---------------- a place is held from the request's end ----------------
def test_a_place_is_held_for_a_whole_window_after_the_request_ends():
    lim, clock = limiter(window(limit=1, seconds=2))
    with lim.request(Call.BALANCE):
        clock.pass_(0.5)                                                            # the reply takes a while
    one(lim)
    assert clock.slept == [2] and clock.now == ORIGIN + 2.5


def test_a_failed_request_holds_its_place_too_and_the_error_passes_through():
    lim, clock = limiter(window(limit=1, seconds=2))
    with pytest.raises(KeyError), lim.request(Call.BALANCE):
        clock.pass_(0.5)
        raise KeyError("no reply")
    assert len(lim.made(Call.BALANCE)) == 1
    one(lim)
    assert clock.slept == [2]


def test_a_request_in_flight_holds_its_place_however_long_it_takes():
    lim, clock = limiter(window(limit=1, seconds=30))
    with lim.request(Call.BALANCE):
        clock.pass_(100)
        refusal = in_another_thread(lambda: one(lim))
        assert isinstance(refusal, RateLimited) and refusal.wait_seconds == 30
    assert accepted(lim) == 0                                                       # and 30 s more once it ends
    clock.pass_(30)
    assert accepted(lim) == 1


def test_a_waiter_waits_a_whole_window_for_a_request_still_in_flight():
    clock = Clock()
    holder = []

    def sleep(seconds):
        clock.sleep(seconds)
        if holder:
            holder.pop().__exit__(None, None, None)                                 # the other reply arrives

    lim = Limiter(Limits((window(limit=1, seconds=2),)), clock.monotonic, sleep, clock.wall)
    entered, release = threading.Event(), threading.Event()

    def in_flight():
        with lim.request(Call.BALANCE):
            entered.set()
            release.wait(5)

    thread = threading.Thread(target=in_flight, daemon=True)
    thread.start()
    assert entered.wait(5)

    class EndTheOtherRequest:
        def __exit__(self, *exc):
            release.set()
            thread.join(5)

    holder.append(EndTheOtherRequest())
    one(lim)
    assert clock.slept == [2, 2]                  # at first nothing says when; then a window after it ended


def test_a_server_counting_arrivals_never_sees_more_than_the_limit():
    for call, limit, seconds in ((Call.ORDER_QUERY, 2, 2), (Call.BALANCE, 10, 30)):
        rng, clock = random.Random(1), Clock()
        lim = build(WEBULL_STRICTEST, clock)
        arrivals = []
        for _ in range(1_000):                          # bounded: a wrong wait must fail here, not go round for ever
            if len(arrivals) == 300:
                break
            try:
                with lim.asking(Caller.SELL), lim.request(call):
                    clock.pass_(rng.randint(1, 20) / 64)                            # the request's way there
                    arrivals.append(clock.now)
                    clock.pass_(rng.randint(1, 20) / 64)                            # the reply's way back
            except RateLimited as e:
                clock.pass_(e.wait_seconds)
        assert len(arrivals) == 300, call
        assert all(arrivals[i + limit] - arrivals[i] >= seconds for i in range(len(arrivals) - limit)), call


def test_a_request_may_not_be_made_inside_another():
    lim, clock = limiter(window(limit=5, seconds=2))
    with lim.request(Call.BALANCE):
        with pytest.raises(LimiterError, match="inside another"), lim.request(Call.POSITIONS):
            pytest.fail("entered")
    one(lim)                                                                        # the thread is free again
    assert len(lim.made(Call.BALANCE)) == 2 and lim.made(Call.POSITIONS) == ()


# ---------------- several threads ----------------
def test_checking_and_taking_a_place_is_one_step(monkeypatch):
    lim, clock = limiter(window(limit=1, seconds=30))
    outcome, intruder = [], []
    real = limiter_module._Made

    def other():
        try:
            one(lim)
            outcome.append("went ahead")
        except RateLimited:
            outcome.append("refused")

    def made(*a):
        if not intruder:                          # between this thread's check and its taking of the place
            intruder.append(threading.Thread(target=other, daemon=True))
            intruder[0].start()
            intruder[0].join(0.2)
        return real(*a)

    monkeypatch.setattr(limiter_module, "_Made", made)
    one(lim)
    intruder[0].join(5)
    assert outcome == ["refused"]


def test_a_waiting_request_holds_nobody_else_up():
    clock, sleeping, release = Clock(), threading.Event(), threading.Event()

    def sleep(seconds):
        sleeping.set()
        release.wait(5)
        clock.pass_(seconds)

    lim = Limiter(Limits((window(limit=1, seconds=2),)), clock.monotonic, sleep, clock.wall)
    one(lim)
    waiter = threading.Thread(target=lambda: one(lim), daemon=True)
    waiter.start()
    try:
        assert sleeping.wait(5)

        def emergency():
            with lim.asking(Caller.EMERGENCY, within=1):
                one(lim, Call.CANCEL)                                              # no window of its own is full
            return len(lim.made(Call.CANCEL))

        assert in_another_thread(emergency, seconds=2) == 1
    finally:
        release.set()
        waiter.join(5)
    assert len(lim.made(Call.BALANCE)) == 1                                        # the waiter's own, just made


def test_a_waiter_that_keeps_losing_its_place_keeps_waiting():
    clock = Clock()
    steals = [MAX_SHORT_SLEEPS + 10]

    def sleep(seconds):
        clock.sleep(seconds)
        if steals[0]:
            steals[0] -= 1
            one(lim)                                                               # someone else gets there first

    lim = Limiter(Limits((window(limit=1, seconds=1),)), clock.monotonic, sleep, clock.wall)
    one(lim)
    one(lim)
    assert len(clock.slept) == MAX_SHORT_SLEEPS + 11


# ---------------- long windows ----------------
LONG = window("long", limit=3, seconds=30)


@pytest.mark.parametrize("caller", [Caller.GENERAL, Caller.SELL])
def test_a_full_long_window_refuses_at_once_without_sleeping(caller):
    lim, clock = limiter(LONG)
    assert accepted(lim, caller=caller) == 3
    clock.pass_(10)
    with lim.asking(caller), pytest.raises(RateLimited) as e:
        one(lim)
    assert (e.value.window, e.value.wait_seconds, e.value.call) == ("long", 20, Call.BALANCE)
    assert clock.slept == []


def test_an_emergency_goes_ahead_on_a_full_long_window_and_is_counted():
    lim, clock = limiter(LONG)
    assert accepted(lim, caller=Caller.EMERGENCY, most=7) == 7 and clock.slept == []
    assert len(lim.made(Call.BALANCE)) == 7
    assert accepted(lim) == 0


def test_a_refused_request_is_not_counted():
    lim, clock = limiter(LONG)
    accepted(lim)
    for _ in range(5):
        assert accepted(lim) == 0
    assert len(lim.made(Call.BALANCE)) == 3
    clock.pass_(30)
    assert accepted(lim) == 3


def test_a_long_refusal_comes_before_any_short_wait():
    lim, clock = limiter(window("short", limit=1, seconds=1), window("long", limit=1, seconds=30))
    one(lim)
    with pytest.raises(RateLimited):
        one(lim)
    assert clock.slept == []
    with lim.asking(Caller.EMERGENCY):
        one(lim)                                       # the long window does not stop it; the short one paces it
    assert clock.slept == [1]


def test_what_counts_as_short_is_configuration():
    lim, clock = limiter(window(limit=1, seconds=30), longest_wait_seconds=30)
    one(lim)
    one(lim)
    assert clock.slept == [30]


# ---------------- the reserve ----------------
def test_the_reserve_is_left_for_sells_and_emergencies():
    lim, _ = limiter(window(limit=10, seconds=30, reserve=4))
    assert accepted(lim) == 6
    assert accepted(lim, caller=Caller.SELL) == 4
    assert accepted(lim) == 0
    assert accepted(lim, caller=Caller.EMERGENCY, most=2) == 2


def test_part_of_the_reserve_is_for_emergencies_alone():
    lim, _ = limiter(window(limit=10, seconds=30, reserve=4, emergency_reserve=2))
    assert accepted(lim) == 6
    assert accepted(lim, caller=Caller.SELL) == 2
    assert accepted(lim) == 0
    assert accepted(lim, caller=Caller.EMERGENCY, most=2) == 2
    lim, _ = limiter(window(limit=10, seconds=30, reserve=4, emergency_reserve=2))
    assert accepted(lim, caller=Caller.SELL) == 8
    assert accepted(lim) == 0


def test_a_short_window_keeps_its_emergency_places_too():
    lim, clock = limiter(window(limit=2, seconds=1, reserve=1, emergency_reserve=1))
    with lim.asking(Caller.SELL):
        one(lim)
        one(lim)                                           # waits: the second place is not for a sell
    assert clock.slept == [1]
    with lim.asking(Caller.EMERGENCY):
        one(lim)
    assert clock.slept == [1]


def test_sells_made_first_leave_general_callers_less():
    lim, _ = limiter(window(limit=10, seconds=30, reserve=4))
    assert accepted(lim, caller=Caller.SELL, most=5) == 5
    assert accepted(lim) == 1


# ---------------- who is asking ----------------
def test_anyone_unnamed_is_general_and_a_block_restores_what_was_there():
    lim, _ = limiter(window(limit=2, seconds=30, reserve=1))
    assert accepted(lim) == 1
    with lim.asking(Caller.EMERGENCY):
        with lim.asking(Caller.GENERAL), pytest.raises(RateLimited):
            one(lim)
        one(lim)                                       # back to emergency
        one(lim)
    with pytest.raises(RateLimited):
        one(lim)


def test_a_block_that_fails_still_restores():
    lim, _ = limiter(window(limit=1, seconds=30))
    one(lim)
    with pytest.raises(KeyError), lim.asking(Caller.EMERGENCY):
        raise KeyError("boom")
    with pytest.raises(RateLimited):
        one(lim)


def test_who_is_asking_belongs_to_the_thread():
    lim, _ = limiter(window(limit=1, seconds=30))
    one(lim)
    with lim.asking(Caller.EMERGENCY):
        assert isinstance(in_another_thread(lambda: one(lim)), RateLimited)


# ---------------- the deadline ----------------
def test_a_wait_that_would_pass_the_deadline_is_refused_without_sleeping_or_counting():
    lim, clock = limiter(window(limit=1, seconds=2))
    one(lim)
    with lim.asking(Caller.EMERGENCY, within=1.875), pytest.raises(RateLimited):
        one(lim)
    assert clock.slept == [] and len(lim.made(Call.BALANCE)) == 1
    with lim.asking(Caller.EMERGENCY, within=2):
        one(lim)
    assert clock.slept == [2]


def test_after_the_deadline_nothing_goes_even_with_room_to_spare():
    lim, clock = limiter(window(limit=10, seconds=2))
    with lim.asking(Caller.SELL, within=0):
        one(lim)                                       # at the deadline: still inside it
        clock.pass_(0.125)
        with pytest.raises(RateLimited, match="deadline"):
            one(lim)
    one(lim)                                           # the deadline belonged to the block


# ---------------- the clocks ----------------
def test_no_limits_never_waits_even_with_a_frozen_clock():
    lim = Limiter(NO_LIMITS, lambda: ORIGIN, lambda seconds: pytest.fail("slept"), lambda: START)
    for call in Call:
        for _ in range(500):
            one(lim, call)
    assert lim.made(Call.PLACE) == ()                  # nothing is kept when no window can look back


def test_a_sleep_that_does_not_move_the_clock_raises_at_once_instead_of_hanging():
    slept = []
    lim = Limiter(Limits((window(limit=2, seconds=1),)), lambda: ORIGIN, slept.append, lambda: START)
    one(lim)
    one(lim)                                           # under the limit: a frozen clock is fine so far
    with pytest.raises(ClockStopped, match="did not move"):
        one(lim)
    assert slept == [1] and isinstance(ClockStopped("x"), LimiterError)


def test_a_sleep_that_returns_early_is_slept_again():
    clock = Clock()
    lim = Limiter(Limits((window(limit=1, seconds=2),)), clock.monotonic, lambda s: clock.sleep(min(s, 0.75)),
                  clock.wall)
    one(lim)
    one(lim)
    assert clock.slept == [0.75, 0.75, 0.5] and clock.now == ORIGIN + 2


def creeping(clock, steps):
    """A limiter whose n-th sleep moves the clock by ``steps(n, asked)``."""
    asked = []

    def sleep(seconds):
        asked.append(seconds)
        clock.pass_(steps(len(asked), seconds))

    return Limiter(Limits((window(limit=1, seconds=2),)), clock.monotonic, sleep, clock.wall), asked


def test_a_clock_that_only_creeps_gives_up_after_a_set_number_of_sleeps():
    lim, asked = creeping(Clock(), lambda n, seconds: 1 / 1024)
    one(lim)
    with pytest.raises(ClockStopped, match=f"{MAX_SHORT_SLEEPS + 1} sleeps in a row"):
        one(lim)
    assert len(asked) == MAX_SHORT_SLEEPS + 1


def test_short_sleeps_only_count_when_they_come_in_a_row():
    def steps(n, seconds):
        if n == MAX_SHORT_SLEEPS + 1:
            return seconds * 0.75                      # one that gets most of the way
        return seconds if n > 2 * MAX_SHORT_SLEEPS + 1 else 1 / 1024

    lim, asked = creeping(Clock(), steps)
    one(lim)
    one(lim)
    assert len(asked) == 2 * MAX_SHORT_SLEEPS + 2


def test_the_shortest_sleep_shows_on_a_coarse_clock():
    lim, clock = limiter(window(limit=1, seconds=2))
    one(lim)
    clock.pass_(2 - 1 / 1024)
    one(lim)
    assert clock.slept == [MIN_SLEEP_SECONDS]


def test_a_step_of_the_computers_clock_neither_empties_a_window_nor_moves_a_deadline():
    lim, clock = limiter(window(limit=2, seconds=30))
    assert accepted(lim) == 2
    clock.step_wall(3600)
    assert accepted(lim) == 0                          # no real time has passed
    clock.step_wall(-7200)
    assert accepted(lim) == 0
    clock.pass_(30)
    assert accepted(lim) == 2

    lim, clock = limiter(window(limit=1, seconds=4))
    one(lim)
    with lim.asking(Caller.SELL, within=3):
        clock.step_wall(-3600)
        with pytest.raises(RateLimited, match="deadline"):
            one(lim)
    assert clock.slept == []


# ---------------- restarts ----------------
SENDS = window(calls=(Call.PLACE,), limit=2, seconds=60)


def test_order_sends_can_be_carried_across_a_restart():
    lim, clock = limiter(SENDS)
    accepted(lim, Call.PLACE)
    saved = lim.made(Call.PLACE)
    assert saved == (START, START)
    clock.pass_(10)
    again = Clock(origin=5.0, wall=clock.wall())       # a new process: its monotonic clock starts anywhere
    restarted, _ = limiter(SENDS, clock=again)
    restarted.restore(Call.PLACE, saved)
    assert accepted(restarted, Call.PLACE) == 0
    again.pass_(50)
    assert accepted(restarted, Call.PLACE) == 2


def test_what_is_restored_is_counted_beside_what_was_already_made():
    lim, clock = limiter(window(calls=(Call.PLACE,), limit=3, seconds=60))
    one(lim, Call.PLACE)
    lim.restore(Call.PLACE, [clock.wall(), clock.wall()])
    assert len(lim.made(Call.PLACE)) == 3 and accepted(lim, Call.PLACE) == 0


def test_a_request_still_in_flight_is_saved_as_now():
    lim, clock = limiter(SENDS)
    with lim.request(Call.PLACE):
        clock.pass_(7)                                 # asked on another thread: a lock held here fails, not hangs
        assert in_another_thread(lambda: lim.made(Call.PLACE)) == (clock.wall(),)
    clock.pass_(3)
    assert lim.made(Call.PLACE) == (clock.wall() - timedelta(seconds=3),)


def test_only_what_a_window_can_still_see_is_kept():
    lim, clock = limiter(window(limit=100, seconds=30))
    lim.restore(Call.BALANCE, [clock.wall() - timedelta(seconds=s) for s in (31, 30, 29, 0)])
    assert lim.made(Call.BALANCE) == (clock.wall() - timedelta(seconds=29), clock.wall())


def test_a_saved_time_far_in_the_future_blocks_for_one_window_only():
    lim, clock = limiter(window(calls=(Call.PLACE,), limit=1, seconds=60))
    lim.restore(Call.PLACE, [clock.wall() + timedelta(days=1)])
    assert accepted(lim, Call.PLACE) == 0
    clock.pass_(60)
    assert accepted(lim, Call.PLACE) == 1


def test_a_saved_time_without_an_offset_is_refused_and_nothing_is_stored():
    lim, clock = limiter(SENDS)
    with pytest.raises(ValueError, match="offset"):
        lim.restore(Call.PLACE, [clock.wall(), datetime(2026, 11, 24, 15)])
    assert lim.made(Call.PLACE) == () and accepted(lim, Call.PLACE) == 2


# ---------------- configuration ----------------
def test_the_limits_must_be_given():
    with pytest.raises(TypeError):
        Limiter(monotonic=lambda: ORIGIN, sleep=lambda s: None, wall=lambda: START)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        Limits()  # type: ignore[call-arg]


@pytest.mark.parametrize("bad", [
    dict(calls=()), dict(limit=0), dict(limit=1.5), dict(limit=True), dict(seconds=0), dict(seconds=float("nan")),
    dict(seconds=float("inf")), dict(reserve=-1), dict(reserve=0.5), dict(limit=2, reserve=2),
    dict(emergency_reserve=1), dict(reserve=1, emergency_reserve=2), dict(reserve=1, emergency_reserve=-1),
    dict(limit=4, reserve=2, emergency_reserve=0.5), dict(limit=4, reserve=2, emergency_reserve=True),
])
def test_a_bad_window_is_refused(bad):
    with pytest.raises(ValueError):
        window(**bad)


@pytest.mark.parametrize("longest", [-1, float("nan"), float("inf")])
def test_bad_limits_are_refused(longest):
    with pytest.raises(ValueError, match="unique"):
        Limits((window("a"), window("a")))
    with pytest.raises(ValueError, match="longest_wait"):
        Limits((), longest_wait_seconds=longest)


def test_the_default_figures_are_the_strictest_published():
    table = {w.name: (sorted(c.name for c in w.calls), w.limit, w.seconds, w.reserve, w.emergency_reserve)
             for w in WEBULL_STRICTEST.windows}
    account = ["ACCOUNT_LIST", "BALANCE", "POSITIONS"]
    orders = ["CANCEL", "PLACE", "PREVIEW"]
    assert table == {
        "order queries": (["ORDER_QUERY"], 2, 2, 0, 0),
        "account reads": (account, 10, 30, 4, 2),
        "all reads": (sorted([*account, "ORDER_QUERY"]), 2, 1, 0, 0),
        "orders per second": (orders, 15, 1, 0, 0),
        "orders per minute": (orders, 600, 60, 0, 0),
        "market data": (["MARKET_DATA"], 60, 60, 0, 0),
    }
    assert set().union(*(w.calls for w in WEBULL_STRICTEST.windows)) == set(Call)   # nothing is unlimited


def test_under_the_defaults_the_account_reads_share_one_figure():
    lim, clock = limiter(*WEBULL_STRICTEST.windows)

    def spend(caller):
        got = []
        with lim.asking(caller):
            for call in [Call.BALANCE, Call.POSITIONS, Call.ACCOUNT_LIST] * 10:
                try:
                    one(lim, call)
                except RateLimited:
                    break
                got.append(call)
        return len(got)

    assert (spend(Caller.GENERAL), spend(Caller.SELL), spend(Caller.SELL)) == (6, 2, 0)
    two = [Call.POSITIONS, Call.BALANCE]
    with lim.asking(Caller.EMERGENCY):
        assert lim.fits(two)
        one(lim, two[0])
        one(lim, two[1])
        assert not lim.fits(two)                       # the 2 held back are gone; an emergency would still go ahead
    assert clock.now < ORIGIN + 30


def test_under_the_defaults_an_emergency_reading_five_statuses_is_paced_not_refused():
    lim, clock = limiter(*WEBULL_STRICTEST.windows)
    for _ in range(10):                                # the account window is already full
        with lim.asking(Caller.EMERGENCY):
            one(lim, Call.POSITIONS)
    start = clock.now
    with lim.asking(Caller.EMERGENCY):
        for call in (Call.ORDER_QUERY, *[Call.ORDER_QUERY] * 5, Call.POSITIONS, Call.PLACE):
            one(lim, call)
    assert clock.now - start == pytest.approx(5, abs=1)                             # two order queries per 2 s


# ---------------- would these fit? ----------------
def test_fits_counts_every_request_asked_about_against_each_long_window():
    lim, _ = limiter(window("account", (Call.BALANCE, Call.POSITIONS), limit=4, seconds=30),
                     window("positions", (Call.POSITIONS,), limit=1, seconds=30))
    two = [Call.BALANCE, Call.POSITIONS]
    assert lim.fits([]) and lim.fits(two) and lim.fits([Call.PLACE] * 50)   # a call in no window
    assert not lim.fits([Call.POSITIONS] * 2)                               # a kind named twice needs two places
    assert lim.fits([Call.BALANCE] * 4) and not lim.fits([Call.BALANCE] * 5)
    one(lim, Call.BALANCE)
    one(lim, Call.BALANCE)
    assert lim.fits(two)
    one(lim, Call.BALANCE)
    assert not lim.fits(two) and lim.fits([Call.BALANCE])
    one(lim, Call.POSITIONS)
    assert not lim.fits([Call.POSITIONS])


def test_fits_answers_for_whoever_is_asking():
    lim, _ = limiter(window(limit=4, seconds=30, reserve=2, emergency_reserve=1))
    for caller, places in ((Caller.GENERAL, 2), (Caller.SELL, 3), (Caller.EMERGENCY, 4)):
        with lim.asking(caller):
            assert lim.fits([Call.BALANCE] * places) and not lim.fits([Call.BALANCE] * (places + 1))
    assert not lim.fits([Call.BALANCE] * 3)                                 # unnamed is general


def test_fits_holds_nothing_and_looks_at_long_windows_only():
    lim, clock = limiter(window("short", limit=1, seconds=1), window("long", limit=2, seconds=30))
    for _ in range(5):
        assert lim.fits([Call.BALANCE] * 2)                                 # the short window is waited out
    one(lim)
    assert lim.fits([Call.BALANCE]) and clock.slept == [] and len(lim.made(Call.BALANCE)) == 1
    one(lim)
    assert not lim.fits([Call.BALANCE])
    clock.pass_(30)
    assert lim.fits([Call.BALANCE] * 2)


@pytest.mark.parametrize("seconds,longest_wait,fits", [(8, 10, True), (3, 2, False)], ids=["short", "long"])
def test_fits_takes_the_limits_own_idea_of_a_long_window(seconds, longest_wait, fits):
    lim, _ = limiter(window(limit=1, seconds=seconds), longest_wait_seconds=longest_wait)
    one(lim)                                                                # full either way
    assert lim.fits([Call.BALANCE]) is fits


def test_fits_counts_a_request_still_in_flight():
    lim, _ = limiter(window(limit=1, seconds=30))
    with lim.request(Call.BALANCE):
        assert in_another_thread(lambda: lim.fits([Call.BALANCE])) is False


@pytest.mark.parametrize("bad", [["balance"], [None], [Call.BALANCE, 1]])
def test_fits_refuses_what_is_no_kind_of_request(bad):
    lim, _ = limiter(window())
    with pytest.raises(TypeError, match="kinds of request"):
        lim.fits(bad)


# ---------------- a deadline must be one ----------------
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), True, "1", Decimal(1)])
def test_a_deadline_that_is_no_number_of_seconds_is_refused_and_changes_nothing(bad):
    lim, _ = limiter(window(limit=1, seconds=30, reserve=0))
    with lim.asking(Caller.EMERGENCY):
        with pytest.raises(ValueError, match="within"), lim.asking(Caller.GENERAL, within=bad):
            pytest.fail("entered")
        one(lim)
        one(lim)                                           # still the emergency that was there before


@pytest.mark.parametrize("good", [0, 0.0, 3, 2.5, None])
def test_a_deadline_of_nothing_or_more_is_taken(good):
    lim, _ = limiter(window(limit=5, seconds=2))
    with lim.asking(Caller.SELL, within=good):
        one(lim)


# ---------------- every touch of the counts is locked ----------------
def waits_for_the_lock(lim, work):
    """Does ``work``, on another thread, wait while the limiter's lock is held, and finish once it is not?"""
    done = threading.Event()

    def run():
        work()
        done.set()

    with lim._lock:
        threading.Thread(target=run, daemon=True).start()
        early = done.wait(0.2)
    return not early and done.wait(5)


@pytest.mark.parametrize("work", [
    lambda lim: lim.made(Call.PLACE), lambda lim: lim.restore(Call.PLACE, [START]),
    lambda lim: lim.fits([Call.PLACE]), lambda lim: one(lim, Call.PLACE),
], ids=["made", "restore", "fits", "a request"])
def test_reading_and_changing_the_counts_waits_for_the_lock(work):
    lim, _ = limiter(SENDS)
    assert waits_for_the_lock(lim, lambda: work(lim))


def test_the_end_of_a_request_is_stamped_under_the_lock():
    lim, _ = limiter(SENDS)
    inside, leave, left = threading.Event(), threading.Event(), threading.Event()

    def run():
        with lim.request(Call.PLACE):
            inside.set()
            leave.wait(5)
        left.set()

    threading.Thread(target=run, daemon=True).start()
    assert inside.wait(5)
    with lim._lock:
        leave.set()
        early = left.wait(0.2)
    assert not early and left.wait(5)


# ---------------- random sequences, judged by a second count ----------------
@pytest.mark.parametrize("seed", range(40))
def test_random_requests_never_pass_a_limit_except_an_emergency_on_a_full_long_window(seed):
    rng = random.Random(seed)
    kinds = [Call.BALANCE, Call.POSITIONS, Call.PLACE]
    windows = []
    for i in range(rng.randint(1, 4)):
        limit = rng.randint(1, 5)
        reserve = rng.randrange(limit)
        windows.append(Window(f"w{i}", frozenset(rng.sample(kinds, rng.randint(1, 3))), limit,
                              rng.choice([1, 2, 5, 6, 30]), reserve, rng.randint(0, reserve)))
    lim, clock = limiter(*windows)
    ended: list[tuple[float, Call]] = []

    def count(w, at):
        return sum(1 for t, c in ended if c in w.calls and at - t < w.seconds)

    def places(w, caller):                             # counted here, not asked of the window
        return w.limit - {Caller.GENERAL: w.reserve, Caller.SELL: w.emergency_reserve, Caller.EMERGENCY: 0}[caller]

    for _ in range(300):
        clock.pass_(rng.choice([0, 0, 0.125, 0.5, 1, 4, 20]))
        call, caller = rng.choice(kinds), rng.choice(list(Caller))
        asked_at = clock.now
        several = [call, *rng.choices(kinds, k=rng.randint(0, 2))]
        with lim.asking(caller):
            promised = lim.fits(several)
        long_room = all(count(w, asked_at) + sum(c in w.calls for c in several) <= places(w, caller)
                        for w in windows if w.seconds > 5 and any(c in w.calls for c in several))
        assert promised is long_room, (windows, several, caller)
        try:
            with lim.asking(caller), lim.request(call):
                for w in windows:
                    if call not in w.calls:
                        continue
                    if count(w, clock.now) >= places(w, caller):  # this request is one too many for this window
                        assert caller is Caller.EMERGENCY and w.seconds > 5, (w, caller)
                clock.pass_(rng.choice([0, 0, 0.25, 2]))       # how long the request takes
        except RateLimited:
            assert caller is not Caller.EMERGENCY and clock.now == asked_at
            full = [w for w in windows if call in w.calls and w.seconds > 5
                    and count(w, asked_at) >= places(w, caller)]
            assert full, "refused although no long window was full"
            assert not promised
            continue
        ended.append((clock.now, call))
    clock.pass_(30)                                    # once the pressure stops, a sell goes at once
    before = len(clock.slept)
    with lim.asking(Caller.SELL):
        for call in kinds:
            one(lim, call)
            clock.pass_(30)
    assert len(clock.slept) == before


@pytest.mark.parametrize("passed", [-1, -0.5, -3600])
def test_a_deadline_already_passed_is_the_deadline_of_now_and_refuses_what_has_to_wait(passed):
    lim, clock = limiter(window(limit=1, seconds=2))
    one(lim)
    with lim.asking(Caller.EMERGENCY, within=passed), pytest.raises(RateLimited, match="deadline"):
        one(lim)                                       # a wait of any length is past it: the same as within=0
    assert clock.slept == [] and len(lim.made(Call.BALANCE)) == 1
    lim2, _ = limiter(window(limit=5, seconds=2))
    with lim2.asking(Caller.SELL, within=passed):
        one(lim2)                                      # no wait needed: it still goes, as at within=0


def test_a_deadline_counted_down_past_zero_never_raises_and_a_whole_exit_still_goes_on_a_free_window():
    lim, clock = limiter(window(limit=10, seconds=30))
    left = 1.0
    for _ in range(4):                                 # status reads under one deadline, the clock moving on
        with lim.asking(Caller.EMERGENCY, within=left):
            one(lim)
        clock.pass_(0.5)
        left -= 0.5                                    # goes to 0, -0.5, -1.0: a figure the caller did not clamp
    assert len(lim.made(Call.BALANCE)) == 4
