"""Tests of the fault HARNESS, on the rebuilt guard. The patterns of ``patterns.py`` are the known faults of the first
guard (removed in step 4g): they are applied only to hand-written scenarios here, to show that the rebuilt guard has
none of them. The random runs of the rebuilt guard are ``scripts/chaos_new_guard.py``."""
from decimal import Decimal as D

import pytest

from chaos.broker import FaultyBroker
from chaos.generate import development_seeds, load_settings
from chaos.new_guard_adapter import NewGuardAdapter, new_guard_settings
from chaos.patterns import PATTERNS
from chaos.runner import World, _order, run
from chaos.scenario import Fault, step
from mizan.brokers.base import BrokerRequestError, Side
from mizan.data.bars import Bar
from mizan.execution.sim_broker import SimBroker

SETTINGS = new_guard_settings(load_settings())


def _m1(faulty):
    fault = [Fault("cancel_order", "slow")] if faulty else []
    return [step("sell", type="stop", qty=10, cid="g1"),
            step("flatten", *fault, symbol="NVDA")]


def _m3(faulty):
    return [step("flatten", symbol="NVDA"), step("tick"),
            step("next_day", forget=faulty), step("next_day"),      # 26 Nov is a holiday, 27 Nov trades
            step("reset_halt"), step("start_day"), step("buy", qty=5, cid="g1"), step("tick"),
            step("sell", type="stop", qty=5, cid="g2"),
            step("flatten", symbol="NVDA")]


def _m5a(faulty):
    fault = [Fault("open_orders", "fail")] if faulty else []
    return [step("kill", *fault),
            step("hand_sell", type="stop", qty=10, cid="h1"),
            step("monitor")]


def _t6a_sell(faulty):
    fault = [Fault("open_orders", "stale", delay=1)] if faulty else []
    return [step("sell", type="limit", qty=10, cid="g1"),
            step("sell", *fault, type="market", qty=10, cid="g2")]


def _t6a_buy(faulty):
    # 1,000 held + 1,485 resting + 990 would break the 2,500 position cap if the resting buy were seen
    fault = [Fault("open_orders", "stale", delay=1)] if faulty else []
    return [step("buy", type="limit", qty=15, cid="g1"),
            step("buy", *fault, type="limit", qty=10, cid="g2")]


SCENARIOS = [("M1", _m1), ("M3", _m3), ("M5a", _m5a), ("T6a", _t6a_sell), ("T6a", _t6a_buy)]


@pytest.mark.parametrize("faulty", [True, False])
@pytest.mark.parametrize(("name", "scenario"), SCENARIOS)
def test_the_rebuilt_guard_shows_none_of_the_known_faults_of_the_old_one(name, scenario, faulty):
    trace = run(scenario(faulty), SETTINGS, NewGuardAdapter)
    assert trace.harness_errors == []
    assert [n for n, pattern in PATTERNS.items() if pattern(trace, SETTINGS)] == []


def test_the_true_book_shows_an_oversell_and_never_goes_short():
    world = World(SETTINGS)
    for cid in ("a", "b"):
        world.sim.place_order(_order("NVDA", Side.SELL, "limit", 10, D(100), cid))
    assert sorted(world.sim.working_ids()) == ["a", "b"]                       # 20 for sale, 10 held
    world.sim.on_bars({"NVDA": Bar("t9", D(104), D(104), D(104), D(104), D(10_000))})
    assert {p.symbol: p.quantity for p in world.sim.positions()}.get("NVDA", D(0)) == 0
    assert not world.sim.working_ids()


def test_a_crash_inside_a_send_restarts_the_guard_and_keeps_what_reached_the_book():
    trace = run([step("sell", Fault("place_order", "crash_after"), type="stop", qty=10, cid="g1"),
                 step("reconcile")], SETTINGS, NewGuardAdapter)
    assert trace.steps[0].error == "crash" and "g1" in trace.steps[0].after.working
    assert trace.steps[1].error is None and trace.harness_errors == []


def test_a_late_send_arrives_after_its_delay():
    trace = run([step("sell", Fault("place_order", "late", delay=1), type="stop", qty=10, cid="g1"),
                 step("wait")], SETTINGS, NewGuardAdapter)
    assert "g1" not in trace.steps[0].after.working and "g1" in trace.steps[1].after.working
    assert trace.steps[1].applied == [("late_send", "g1")]


def test_a_failing_disk_stops_ordinary_orders_only_for_that_step():
    trace = run([step("sell", disk_fail=True, type="stop", qty=5, cid="g1"),
                 step("sell", type="stop", qty=5, cid="g2")], SETTINGS, NewGuardAdapter)
    assert trace.steps[0].error == "NotWritten" and not trace.steps[0].after.working
    assert "g2" in trace.steps[1].after.working


def test_a_partial_fill_can_race_a_cancel():
    trace = run([step("sell", type="market", qty=10, cid="g1"),
                 step("cancel", Fault("cancel_order", "partial_first"), target="g1")], SETTINGS, NewGuardAdapter)
    assert trace.steps[1].after.holding("NVDA") == 7 and "g1" not in trace.steps[1].after.working


@pytest.mark.parametrize("read", ["positions", "balance"])
@pytest.mark.parametrize("kind,status", [("fail", 500), ("rate", 429)])
def test_a_fault_on_a_read_alone_refuses_that_read_only_while_it_lasts(read, kind, status):
    broker = FaultyBroker(SimBroker(D(1000)), lambda: None)
    broker.begin_step(None, (Fault(read, kind),))
    with pytest.raises(BrokerRequestError) as refused:
        getattr(broker, read)()
    assert refused.value.status == status
    broker.begin_step(None, ())
    assert getattr(broker, read)() == getattr(broker.sim, read)()


def test_development_runs_are_repeatable_and_the_harness_stays_healthy():
    """Seeds are the development range, never the registered ones. The patterns must cope with random traces;
    what they answer here is deliberately neither asserted nor shown."""
    from chaos.generate import generate

    seen = set()
    for seed in development_seeds(SETTINGS)[:60]:
        scenario = generate(SETTINGS, seed)
        trace = run(scenario, SETTINGS, NewGuardAdapter)
        assert trace.harness_errors == [], seed
        for pattern in PATTERNS.values():
            pattern(trace, SETTINGS)
        seen |= {s.action for s in trace.steps}
    assert seen == set(SETTINGS["generator"]["action_weights"])
    assert run(scenario, SETTINGS, NewGuardAdapter).summary() == trace.summary(), seed
    assert generate(SETTINGS, seed) == scenario


def test_registered_and_development_seeds_do_not_overlap():
    search = SETTINGS["search"]
    registered = range(search["first_seed"], search["first_seed"] + search["sequences"])
    assert not set(development_seeds(SETTINGS)) & set(registered)


def _in_order(scenario, *actions):
    """Whether the actions come in this order, other steps between them allowed (a stand-in for a pattern)."""
    rest = iter(step.action for step in scenario)
    return all(action in rest for action in actions)


def test_shrinker_cuts_a_padded_scenario_to_the_steps_that_matter():
    from chaos.shrink import shrink

    noise = [step("monitor"), step("wait"), step("hand_buy", cid="n1"), step("reconcile")]
    kill, hand_sell, monitor = _m5a(True)
    quiet = [step("wait"), step("hand_buy", cid="n2")]
    padded = [*noise, kill, *quiet, hand_sell, step("wait"), monitor, *noise]
    found = lambda scenario: _in_order(scenario, "kill", "hand_sell", "monitor")  # noqa: E731
    assert found(padded)
    assert [s.action for s in shrink(padded, found)] == ["kill", "hand_sell", "monitor"]


def test_shrinker_removes_faults_and_flags_that_do_not_matter():
    from chaos.shrink import shrink

    scenario = [step("sell", type="stop", qty=10, cid="g1"),
                step("flatten", Fault("cancel_order", "slow"), Fault("order_status", "fail"), no_price="AAPL",
                     symbol="NVDA")]
    found = lambda s: any(  # noqa: E731
        st.action == "flatten" and any(f.method == "cancel_order" and f.kind == "slow" for f in st.faults) for st in s)
    small = shrink(scenario, found)
    assert [st.action for st in small] == ["flatten"]                      # the sell did not matter either
    assert [f.kind for f in small[0].faults] == ["slow"] and small[0].no_price is None


def test_unknown_actions_and_faults_are_refused():
    with pytest.raises(ValueError):
        step("jump")
    with pytest.raises(ValueError):
        Fault("open_orders", "slow")
