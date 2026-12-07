"""Research findings R2 to R11 from advisor review #5, each reproduced as a scenario."""
import collections
import functools
import random
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from helpers_wf import (
    CAL,
    SMALL_CFG,
    SMALL_GRID,
    UNIVERSE,
    costed_sim,
    flat_series,
    free_sim,
    risk_factory,
    sma_factory,
    trend_series,
    walk,
)

from mizan.analytics.multiple_testing import ExperimentLedger, evaluate, run_null_test
from mizan.analytics.walk_forward import NullTest, WalkForwardConfig, run_walk_forward
from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.data import universe as universe_module
from mizan.data.bars import Bar, Timeframe
from mizan.data.permutation import permute_series
from mizan.data.synthetic import generate_series
from mizan.data.universe import UniverseSnapshot, load_snapshot, verify_snapshot
from mizan.data.validation import validate_series
from mizan.execution.replay import run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.strategy.baseline import BuyAndHold, SmaCrossover

TINY = WalkForwardConfig(D(10_000), warmup=1, train_len=4, test_len=4, min_fills=0)


def small(series=None, **kw):
    args = dict(param_grid=SMALL_GRID, config=SMALL_CFG)
    args.update(kw)
    return walk([series or trend_series(n=160, leg=20)], **args)


def check(report, start):
    return next(c for c in report.checks if c.name.startswith(start))


def test_series(n=160, leg=20, **kw):
    return trend_series(n=n, leg=leg, **kw)


test_series.__test__ = False


# ======================= R2: different experiments never share an identity =======================
def test_an_experiment_needs_an_explicit_strategy_id_and_version(tmp_path):
    for missing in (dict(strategy_id=None), dict(strategy_version=None), dict(strategy_id="  ")):
        r = small(**missing)
        assert r.experiment_id is None and "strategy id and version" in r.identity_problem
        with pytest.raises(ValueError, match="strategy id and version"):
            ExperimentLedger(tmp_path / "x.jsonl").record(r, name="x")
    base = small()
    assert small(strategy_version="2").experiment_id != base.experiment_id
    assert small(strategy_id="other").experiment_id != base.experiment_id
    assert small().experiment_id == base.experiment_id and base.identity_problem is None


def closure_factory(size):
    def factory(fast, slow):
        inner = SmaCrossover("NVDA", fast, slow, 1)

        class Sized:                                  # the size lives only in the enclosing function
            def on_step(self, ctx):
                inner.qty = size
                return inner.on_step(ctx)
        return Sized()
    return factory


class Carrier(SmaCrossover):
    """An SmaCrossover that carries something extra: the identity must see it."""

    def __init__(self, fast, slow, extra):
        super().__init__("NVDA", fast, slow, 100)
        self.extra = extra


def carrying(make):
    return lambda fast, slow: Carrier(fast, slow, make())


class Slotted:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class Holder:
    def __init__(self, value):
        self.value = value

    def method(self):
        return self.value


def class_with_attribute(value):
    class Sized(SmaCrossover):
        QTY = value

        def on_step(self, ctx):
            self.qty = type(self).QTY
            return super().on_step(ctx)

    return lambda fast, slow: Sized("NVDA", fast, slow, 1)


def scale(x, by):
    return x * by


@pytest.mark.parametrize("first,second", [
    (closure_factory(100), closure_factory(500)),
    (carrying(lambda: random.Random(1)), carrying(lambda: random.Random(2))),
    (carrying(lambda: functools.partial(scale, by=2)), carrying(lambda: functools.partial(scale, by=3))),
    (carrying(lambda: {"a": [Holder(Holder(Holder(1)))]}), carrying(lambda: {"a": [Holder(Holder(Holder(2)))]})),
    (carrying(lambda: Slotted(1)), carrying(lambda: Slotted(2))),
    (carrying(lambda: Holder(1).method), carrying(lambda: Holder(2).method)),
    (carrying(lambda: collections.deque([1])), carrying(lambda: collections.deque([2]))),
    (carrying(lambda: D("1.5")), carrying(lambda: "1.5")),
    (carrying(lambda: {1: "a"}), carrying(lambda: {"1": "a"})),
    (class_with_attribute(100), class_with_attribute(500)),
], ids=["closure", "random-seed", "partial", "deep-nesting", "slots", "bound-method", "deque", "type", "key-type",
        "class-attribute"])
def test_values_the_old_identity_missed_now_change_it(first, second):
    a, b, again = small(strategy_factory=first), small(strategy_factory=second), small(strategy_factory=first)
    assert a.experiment_id and b.experiment_id, (a.identity_problem, b.identity_problem)
    assert a.experiment_id != b.experiment_id
    assert again.experiment_id == a.experiment_id                       # and it is stable from run to run


class NoSpreadSim(SimBroker):
    def _slipped(self, px, buy):
        return px


def test_a_simulator_subclass_with_its_own_fills_is_a_different_experiment():
    other = small(sim_factory=lambda c: NoSpreadSim(c, slippage_bps=D(5)))
    assert other.experiment_id and other.experiment_id != small().experiment_id


def exec_strategy(qty):
    namespace = {"SmaCrossover": SmaCrossover, "__name__": "made_at_run_time"}
    exec(f"class Dyn(SmaCrossover):\n    def on_step(self, ctx):\n        self.qty = {qty}\n"
         f"        return super().on_step(ctx)\n", namespace)
    return lambda fast, slow: namespace["Dyn"]("NVDA", fast, slow, 7)


@pytest.mark.parametrize("factory,word", [
    (exec_strategy(500), "source"),
    (carrying(lambda: object()), "object"),
    (carrying(lambda: iter([1, 2])), "list_iterator"),
], ids=["no-source", "opaque-object", "iterator"])
def test_what_cannot_be_described_leaves_the_experiment_unidentified_with_the_reason(factory, word):
    r = small(strategy_factory=factory)
    assert r.experiment_id is None and word in r.identity_problem
    assert r.identity_problem in r.to_markdown()


HIDDEN = {"qty": 100}


class ReadsAGlobal(SmaCrossover):
    def on_step(self, ctx):
        self.qty = HIDDEN["qty"]
        return super().on_step(ctx)


def global_factory(fast, slow):
    return ReadsAGlobal("NVDA", fast, slow, 1)


def test_results_that_differ_are_counted_even_when_the_identity_cannot_tell(tmp_path, monkeypatch):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    first = small(strategy_factory=global_factory)
    ledger.record(first, name="g")
    monkeypatch.setitem(HIDDEN, "qty", 500)                              # invisible to the identity...
    second = small(strategy_factory=global_factory)
    assert second.experiment_id == first.experiment_id and second.result_digest != first.result_digest
    assert ledger.trials_for(second) is None                             # ...so it does NOT pass as recorded
    ledger.record(second, name="g")
    assert ledger.trials_for(second) == 2                                # ...and it counts as another try
    ledger.record(second, name="g")
    assert ledger.trials_for(second) == 2


# ======================= R3: only a genuine permutation test passes =======================
def forged(report, *, p="0.01", n=99, methods=("bar",), observed=None, values=None, **changes):
    observed = report.mean_timing_excess if observed is None else observed
    values = values or tuple(D(observed) - 1 for _ in range(n))
    nt = NullTest("mean excess over exposure-matched buy & hold", observed, values, D(p), report.expected_seed,
                  ",".join(methods), report.data_fingerprint, report.experiment_id, report.result_digest,
                  tuple((m, D(p), values) for m in methods))
    return report.with_null_test(replace(nt, **changes))


def test_a_consistent_permutation_result_passes_and_each_defect_fails():
    r = small()
    assert check(forged(r), "beats the permutation null").passed
    for report, why in (
        (forged(r, n=19, p="0.05"), "at least 99 reshuffles"),
        (forged(r, methods=("day",)), "shuffle method"),
        (forged(r, observed=r.mean_timing_excess + 1), "statistic"),
        (forged(r, statistic="raw return"), "statistic"),
        (forged(r, p="0.04"), "does not follow"),
        (forged(r, p_value=D("0.001")), "worst"),
        (forged(r, seed="experiment:mine"), "seed"),
        (forged(r, independent=True), "independently"),
        (forged(r, components=()), "shuffle method"),
    ):
        c = check(report, "permutation test is valid")
        assert not c.passed and c.required and why in c.detail, (why, c.detail)
        assert not any(k.name.startswith("beats the permutation null") for k in report.checks)


@pytest.mark.parametrize("kw", [dict(statistic=lambda r: D(1)), dict(statistic_name="x"), dict(block="day")])
def test_the_statistic_and_shuffle_method_can_no_longer_be_chosen(tmp_path, kw):
    with pytest.raises(TypeError):
        run_null_test({"NVDA": test_series()}, sma_factory(), SMALL_GRID, sim_factory=costed_sim,
                      risk_factory=risk_factory, config=SMALL_CFG, ledger=ExperimentLedger(tmp_path / "x.jsonl"),
                      strategy_id="sma", strategy_version="1", **kw)


def test_the_p_value_must_be_the_one_in_the_ledger(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    honest = forged(small(), p="0.01")
    ledger.record(honest, name="x")
    assert check(honest.with_ledger(ledger), "p adjusted for 1 experiments").passed
    values = (honest.mean_timing_excess + 1,) * 4 + (honest.mean_timing_excess - 1,) * 95    # p = 0.05
    other = forged(small(), p="0.05", values=values)
    assert not check(other.with_ledger(ledger), "experiments on this data").passed


def test_a_permutation_result_from_a_run_with_different_results_is_refused(monkeypatch):
    first = small(strategy_factory=global_factory)
    monkeypatch.setitem(HIDDEN, "qty", 500)
    second = small(strategy_factory=global_factory)
    with pytest.raises(ValueError, match="different"):
        second.with_null_test(forged(first).null_test)


def test_every_reshuffled_run_is_scored_with_the_same_statistic_as_the_observed_one(tmp_path):
    series = {"NVDA": test_series()}
    args = dict(sim_factory=costed_sim, risk_factory=risk_factory, config=SMALL_CFG)
    nt = run_null_test(series, sma_factory(), SMALL_GRID, n_permutations=4, strategy_id="sma", strategy_version="1",
                       ledger=ExperimentLedger(tmp_path / "x.jsonl"), **args)
    reruns = [run_walk_forward(permute_series(series, seed=f"{nt.seed}:bar:{i}", block="bar"), sma_factory(),
                               SMALL_GRID, allow_synthetic=True, validate=False, **args) for i in range(4)]
    assert list(nt.components[0][2]) == [r.mean_timing_excess for r in reruns]
    assert nt.observed == small().mean_timing_excess
    assert [r.mean_timing_excess for r in reruns] != [r.oos_total_return for r in reruns]    # they really differ


def test_intraday_results_do_not_pass_until_the_test_is_calibrated_for_them():
    assert check(small(), "daily data").passed
    m5 = generate_series("NVDA", Timeframe.M5, date(2026, 11, 2), date(2026, 11, 12), CAL, seed=4)
    r = walk([m5], param_grid=SMALL_GRID, config=WalkForwardConfig(D(100_000), warmup=20, train_len=156, test_len=78),
             allow_synthetic=True)
    c = check(r, "daily data")
    assert not c.passed and c.required and "calibration" in c.detail


# ======================= R4: the universe is checked against the universe file =======================
def snapshot_file(directory, tickers=("NVDA",), name="list.csv"):
    path = directory / name
    path.write_text("ticker,company,market\n" + "".join(f"{t},x,US\n" for t in tickers), encoding="utf-8")
    return path


def test_a_loaded_snapshot_verifies_and_any_tampering_is_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(universe_module, "UNIVERSE_DIR", tmp_path)
    path = snapshot_file(tmp_path)
    snap = load_snapshot("2026-11-24", path)
    assert verify_snapshot(snap) is None
    assert "tickers" in verify_snapshot(replace(snap, tickers=snap.tickers | {"TSLA"}))
    assert "hash" in verify_snapshot(replace(snap, sha256="0" * 64))
    assert "future" in verify_snapshot(replace(snap, snapshot_date="2099-01-01"))
    assert "date" in verify_snapshot(replace(snap, snapshot_date="soon"))
    snapshot_file(tmp_path, ("NVDA", "TSLA"))                              # the file changes afterwards
    assert "hash" in verify_snapshot(snap)
    path.unlink()
    assert "cannot be read" in verify_snapshot(snap)


def test_a_list_kept_anywhere_else_is_not_the_users_snapshot(tmp_path, monkeypatch):
    inside, outside = tmp_path / "universe", tmp_path / "elsewhere"
    inside.mkdir(), outside.mkdir()
    monkeypatch.setattr(universe_module, "UNIVERSE_DIR", inside)
    snap = load_snapshot("2026-11-24", snapshot_file(outside))
    assert "not in" in verify_snapshot(snap)


def test_a_future_dated_snapshot_cannot_even_be_loaded(tmp_path):
    tomorrow = (date.today() + timedelta(days=1)).isoformat()
    with pytest.raises(ValueError, match="future"):
        load_snapshot(tomorrow, snapshot_file(tmp_path))
    load_snapshot(date.today().isoformat(), snapshot_file(tmp_path))


def test_a_hand_built_universe_neither_passes_the_check_nor_enters_evaluate(tmp_path):
    fake = UniverseSnapshot(frozenset({"NVDA", "TSLA"}), "2099-01-01", "0" * 64, "made up")
    r = small(universe=fake)
    c = check(r, "universe enforced")
    assert not c.passed and "NOT verified" in c.detail and "NOT verified" in r.to_markdown()
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    with pytest.raises(ValueError, match="universe snapshot is not verified"):
        evaluate({"NVDA": test_series()}, sma_factory(), SMALL_GRID, strategy_id="sma", strategy_version="1",
                 universe=fake, ledger=ledger, sim_factory=costed_sim, risk_factory=risk_factory, config=SMALL_CFG)
    assert ledger.entries() == []
    assert check(small(universe=UNIVERSE), "universe enforced").passed


# ======================= R5: every overlapping try counts; a p-value cannot be seen unrecorded =======================
def test_the_same_idea_on_another_symbol_counts(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    nvda = small()
    ledger.record(nvda, name="sma")
    for symbol in ("AAPL", "MSFT"):
        ledger.record(walk([test_series(symbol=symbol)], strategy_factory=sma_factory(symbol=symbol),
                           param_grid=SMALL_GRID, config=SMALL_CFG), name="sma")
    assert ledger.trials_for(nvda) == 3


def test_data_that_does_not_overlap_in_time_is_not_counted(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    base = test_series(n=320)
    early = small(replace(base, bars=base.bars[:150]))
    late = small(replace(base, bars=base.bars[150:]))
    ledger.record(early, name="x")
    ledger.record(late, name="x")
    assert ledger.trials_for(early) == 1 and ledger.trials_for(late) == 1 and ledger.total_experiments() == 2


def test_a_permutation_test_records_itself_and_needs_a_ledger(tmp_path):
    kw = dict(sim_factory=costed_sim, risk_factory=risk_factory, config=SMALL_CFG, n_permutations=3,
              strategy_id="sma", strategy_version="1")
    with pytest.raises(TypeError, match="ledger"):
        run_null_test({"NVDA": test_series()}, sma_factory(), SMALL_GRID, **kw)
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    nt = run_null_test({"NVDA": test_series()}, sma_factory(), SMALL_GRID, ledger=ledger, **kw)
    rows = ledger.entries()
    assert [row["null"] is None for row in rows] == [True, False] and rows[1]["p_value"] == str(nt.p_value)
    nvda, aapl = test_series(), test_series(symbol="AAPL")
    short = replace(aapl, bars=aapl.bars[:-1])
    with pytest.raises(ValueError, match="different timestamps"):
        run_null_test({"NVDA": nvda, "AAPL": short}, sma_factory(), SMALL_GRID, ledger=ledger, **kw)
    assert len(ledger.entries()) == 3                                    # the look counted although the test failed
    with pytest.raises(ValueError, match="strategy id and version"):
        run_null_test({"NVDA": test_series()}, sma_factory(), SMALL_GRID, ledger=ledger,
                      **{**kw, "strategy_id": None})


# ======================= R6: split-sized gaps and unusual wicks are always flagged =======================
def daily(prices, spread="0.015"):
    """Bars with an ordinary daily range of about twice ``spread``."""
    s = flat_series(prices)
    k = D(spread)
    return replace(s, bars=tuple(Bar(b.ts, b.open, (b.open * (1 + k)).quantize(D("0.01")),
                                     (b.open * (1 - k)).quantize(D("0.01")), b.close, b.volume) for b in s.bars))


def kinds(series):
    return validate_series(series, CAL).kinds()


@pytest.mark.parametrize("factor", ["0.6667", "0.75", "0.8"])             # 3:2, 4:3, 5:4
@pytest.mark.parametrize("move", ["0.97", "1.03"])
def test_a_split_on_a_day_that_also_moves_is_still_flagged(factor, move):
    after = D(100) * D(factor) * D(move)
    found = kinds(daily([100] * 10 + [after.quantize(D("0.01"))] * 10))
    assert found & {"possible_split", "large_gap"}, found


def test_any_gap_over_fifteen_percent_is_flagged_and_smaller_ones_are_not():
    assert "large_gap" in kinds(daily([100] * 10 + [83] * 10))
    assert kinds(daily([100] * 10 + [86] * 10)) == set()


def test_a_wick_far_outside_the_symbols_normal_range_is_flagged_and_a_normal_one_is_not():
    s = daily([100] * 30)
    assert kinds(s) == set()
    for field, value in (("high", D(124)), ("low", D(80))):
        bars = list(s.bars)
        bars[12] = replace(bars[12], **{field: value})
        assert kinds(replace(s, bars=tuple(bars))) == {"outlier_wick"}, field
    wild = daily([100] * 30, spread="0.06")                                # a volatile name: 9% is ordinary for it
    bars = list(wild.bars)
    bars[12] = replace(bars[12], high=D(115))
    assert kinds(replace(wild, bars=tuple(bars))) == set()
    quiet = daily([100] * 30, spread="0.002")                              # a quiet one: small wicks are not news
    bars = list(quiet.bars)
    bars[12] = replace(bars[12], high=D(104))
    assert kinds(replace(quiet, bars=tuple(bars))) == set()


# ======================= R7 / R8: replay says when it could not judge, and gaps make prices stale ================
class BuyOnce:
    def __init__(self, symbol="AAPL", qty=20, step=1):
        self.symbol, self.qty, self.step = symbol, qty, step

    def on_step(self, ctx):
        return ([OrderRequest(self.symbol, Side.BUY, OrderType.MARKET, D(self.qty))] if ctx.step == self.step
                else [])


def stops_printing(n=12, after=4):
    full = flat_series([100] * n)
    other = flat_series([50] * n, symbol="AAPL")
    return full, replace(other, bars=other.bars[:after])


def test_replay_returns_every_step_on_which_the_loss_limit_could_not_be_judged():
    full, stops = stops_printing()
    r = run_replay({"NVDA": full, "AAPL": stops}, BuyOnce(), SimBroker(D(10_000)),
                   risk_factory(["NVDA", "AAPL"], D(10_000)))
    assert [ts for ts, _ in r.unjudged] == [b.ts for b in full.bars[4:]]
    assert any("AAPL" in reason for _, reasons in r.unjudged for reason in reasons)
    clean = run_replay({"NVDA": full}, BuyOnce("NVDA"), SimBroker(D(10_000)), risk_factory(["NVDA"], D(10_000)))
    assert clean.unjudged == []


def buy_aapl_factory():
    return BuyOnce(step=1)


def test_a_walk_forward_with_unjudged_steps_fails_a_required_check():
    full, stops = stops_printing(n=17, after=7)
    r = walk([full, stops], strategy_factory=buy_aapl_factory, param_grid={}, sim_factory=free_sim, config=TINY,
             acknowledge_warnings=None)
    c = check(r, "loss limit judged")
    assert not c.passed and c.required and sum(f.unjudged for f in r.folds) > 0
    ok = walk([full], strategy_factory=lambda: BuyOnce("NVDA"), param_grid={}, sim_factory=free_sim, config=TINY)
    assert check(ok, "loss limit judged").passed and "could not be judged" in r.to_markdown()


def test_after_a_gap_in_every_symbol_the_last_close_is_stale():
    full = flat_series([100] * 12)
    gappy = replace(full, bars=full.bars[:4] + full.bars[7:])              # three sessions missing altogether
    sim = SimBroker(D(10_000))
    r = run_replay({"NVDA": gappy}, BuyOnce("NVDA", 1, step=4), sim, risk_factory(["NVDA"], D(10_000)))
    assert "stale price for NVDA" in r.rejections[0][2] and sim.fills == []
    next_step = run_replay({"NVDA": gappy}, BuyOnce("NVDA", 1, step=5), SimBroker(D(10_000)),
                           risk_factory(["NVDA"], D(10_000)))
    assert next_step.rejections == []                                      # it has printed again


@pytest.mark.parametrize("timeframe", [Timeframe.D1, Timeframe.M5])
def test_weekends_holidays_and_early_closes_are_not_gaps(timeframe):
    s = generate_series("NVDA", timeframe, date(2026, 11, 20), date(2026, 12, 1), CAL, seed=2)   # Thanksgiving week

    class BuyAlways:
        def on_step(self, ctx):
            return [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(1))] if ctx.step else []

    r = run_replay({"NVDA": s}, BuyAlways(), SimBroker(D(10**7)), risk_factory(["NVDA"], D(10**7)),
                   allow_synthetic=True)
    assert not any("stale" in reason for _, _, reason in r.rejections)


# ======================= R9: warnings are acknowledged by what they say =======================
def idle():
    class Idle:
        def on_step(self, ctx):
            return []
    return Idle()


def split_run(prices=None, **kw):
    s = flat_series(prices or [400] * 8 + [100] * 9)
    return walk([s], strategy_factory=idle, param_grid={}, sim_factory=free_sim, config=TINY, **kw)


def test_warnings_are_acknowledged_only_with_their_digest():
    first = split_run()
    digest = first.warnings_digest
    assert not first.warnings_acknowledged and digest in first.to_markdown()
    assert split_run(acknowledge_warnings=digest).warnings_acknowledged
    wrong = split_run(acknowledge_warnings="0" * len(digest))
    assert not wrong.warnings_acknowledged and "does not match" in check(wrong, "data warnings").detail
    changed = split_run([400] * 8 + [100] * 8 + [101], acknowledge_warnings=digest)
    assert not changed.warnings_acknowledged                              # the data changed: look again
    for blanket in (True, False):
        with pytest.raises(TypeError, match="digest"):
            split_run(acknowledge_warnings=blanket)


# ======================= R10 / R11 =======================
def test_a_position_too_large_to_sell_fails_a_required_check():
    thin = flat_series([100] * 17, volume=100_000)
    bars = thin.bars[:7] + tuple(replace(b, volume=D(200)) for b in thin.bars[7:])
    kw = dict(strategy_factory=lambda: BuyAndHold(["NVDA"], D("0.5")), param_grid={},
              sim_factory=lambda c: SimBroker(c, max_participation=D("0.01")),
              config=WalkForwardConfig(D(100_000), warmup=1, train_len=3, test_len=4))
    c = check(walk([replace(thin, bars=bars)], **kw), "positions could be sold")
    assert not c.passed and c.required and "fold 0" in c.detail
    assert check(walk([thin], **kw), "positions could be sold").passed


def test_independent_shuffles_are_recorded_disclosed_and_do_not_pass(tmp_path):
    nvda, aapl = test_series(), test_series(symbol="AAPL", start=90.0)
    series = {"NVDA": nvda, "AAPL": replace(aapl, bars=aapl.bars[:-1])}
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    kw = dict(sim_factory=costed_sim, risk_factory=risk_factory, config=SMALL_CFG, n_permutations=3, ledger=ledger,
              strategy_id="sma", strategy_version="1", allow_independent=True)
    nt = run_null_test(series, sma_factory(), SMALL_GRID, **kw)
    assert nt.independent
    r = walk(list(series.values()), param_grid=SMALL_GRID, config=SMALL_CFG).with_null_test(nt)
    assert "independently" in check(r, "permutation test is valid").detail
    assert "shuffled independently" in r.to_markdown()
    aligned = run_null_test({"NVDA": nvda}, sma_factory(), SMALL_GRID, **kw)
    assert not aligned.independent                                        # allowed, but nothing was independent


# ======================= the single entry point, end to end =======================
def test_a_full_evaluation_with_99_reshuffles_passes_the_validity_checks(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    r = evaluate({"NVDA": test_series()}, sma_factory(), SMALL_GRID, strategy_id="sma", strategy_version="1",
                 universe=UNIVERSE, ledger=ledger, sim_factory=costed_sim, risk_factory=risk_factory,
                 config=SMALL_CFG)
    names = {c.name: c for c in r.checks}
    assert r.null_test.n == 99 and not any(n.startswith("permutation test is valid") for n in names)
    assert check(r, "beats the permutation null").detail.endswith("from 99 reshuffles")
    assert check(r, "p adjusted for 1 experiments").detail.startswith("Bonferroni")
    for start in ("universe enforced", "daily data", "loss limit judged", "positions could be sold"):
        assert check(r, start).passed, (start, check(r, start).detail)
    assert len(ledger.entries()) == 2 and ledger.trials_for(r) == 1


def test_evaluate_refuses_an_unidentified_strategy_without_recording(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    with pytest.raises(ValueError, match="unidentified"):
        evaluate({"NVDA": test_series()}, exec_strategy(5), SMALL_GRID, strategy_id="d", strategy_version="1",
                 universe=UNIVERSE, ledger=ledger, sim_factory=costed_sim, risk_factory=risk_factory,
                 config=SMALL_CFG)
    assert ledger.entries() == []
