"""Walk-forward harness: folds, warm-up replay, leakage guarantees, stitching arithmetic, honest reporting."""
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest

from mizan.analytics.walk_forward import (
    EvidencePolicy,
    Fold,
    WalkForwardConfig,
    make_folds,
    return_minus_drawdown_objective,
    run_walk_forward,
    write_report,
)
from mizan.brokers.base import OrderRequest, OrderType, Side
from mizan.data.bars import Adjustment, Bar, BarSeries, Timeframe, slice_series, ts_from_datetime
from mizan.data.synthetic import generate_series
from mizan.execution.replay import ReplayDataError, run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.risk.presets import for_capital
from mizan.risk.session import load_calendar
from mizan.strategy.baseline import BuyAndHold, SmaCrossover

from helpers_wf import (  # noqa: F401
    CAL, CAP, CFG, GRID, LOOSE, costed_sim, flat_series, free_sim, risk_factory, sma_factory, trend_series, walk,
)


# ---------------- fold geometry ----------------
def test_rolling_folds_have_constant_train_length_and_tile_the_test_period():
    folds = make_folds(100, warmup=10, train_len=30, test_len=20)
    assert [(f.train_start, f.train_end, f.test_start, f.test_end) for f in folds] == [
        (10, 40, 40, 60), (30, 60, 60, 80), (50, 80, 80, 100)]
    assert all(f.train_end - f.train_start == 30 for f in folds)


def test_anchored_folds_grow_from_the_first_usable_bar():
    folds = make_folds(100, warmup=10, train_len=30, test_len=20, anchored=True)
    assert [f.train_start for f in folds] == [10, 10, 10]
    assert [f.train_end - f.train_start for f in folds] == [30, 50, 70]


def test_embargo_separates_train_from_test_and_shifts_everything():
    folds = make_folds(100, warmup=10, train_len=30, test_len=20, embargo=5)
    assert all(f.test_start - f.train_end == 5 for f in folds)
    assert folds[0] == Fold(0, 10, 40, 45, 65)


def test_test_windows_never_overlap_and_a_larger_step_leaves_gaps():
    for step in (20, 25, 40):
        folds = make_folds(200, warmup=10, train_len=30, test_len=20, step=step)
        for a, b in zip(folds, folds[1:], strict=False):
            assert b.test_start - a.test_end == step - 20 >= 0
    with pytest.raises(ValueError, match="overlap"):
        make_folds(200, warmup=10, train_len=30, test_len=20, step=10)


def test_fold_count_boundaries_and_bad_arguments():
    assert len(make_folds(60, warmup=10, train_len=30, test_len=20)) == 1          # exactly enough
    with pytest.raises(ValueError, match="too few"):
        make_folds(59, warmup=10, train_len=30, test_len=20)
    for bad in (dict(train_len=0), dict(test_len=0), dict(step=0), dict(warmup=-1), dict(embargo=-1)):
        args = dict(warmup=10, train_len=30, test_len=20)
        args.update(bad)
        with pytest.raises(ValueError):
            make_folds(100, **args)
    for f in make_folds(137, warmup=7, train_len=31, test_len=13, embargo=2):          # odd numbers stay in range
        assert 7 <= f.train_start < f.train_end <= f.test_start - 2 < f.test_end <= 137


def test_config_validation():
    with pytest.raises(ValueError):
        WalkForwardConfig(D(0), 1, 1, 1)
    with pytest.raises(ValueError):
        WalkForwardConfig(D(1), 1, 1, 1, min_fills=-1)


# ---------------- replay warm-up, slicing, liquidation ----------------
class Calls:
    def __init__(self, script=None):
        self.calls, self.script = [], script or {}

    def on_step(self, ctx):
        self.calls.append((ctx.step, ctx.now, len(ctx.history["NVDA"])))
        return self.script.get(ctx.step, [])


def test_warm_up_bars_feed_history_but_nothing_trades_or_is_scored():
    s = flat_series([100, 100, 100, 100, 110, 121])
    buy = [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(10))]
    strat = Calls({3: buy})
    sim = SimBroker(D(10_000))
    result = run_replay({"NVDA": s}, strat, sim, risk_factory(["NVDA"], D(10_000)), trade_from=s.bars[3].ts)
    assert [c[0] for c in strat.calls] == [3, 4, 5]                    # the strategy is not called during warm-up
    assert strat.calls[0][2] == 3                                       # ...but its first call sees all 3 warm-up bars
    assert result.warmup_steps == 3 and len(result.equity_curve) == 3
    assert [ts for ts, _ in result.equity_curve] == [b.ts for b in s.bars[3:]]
    assert [f.ts for f in result.fills] == [s.bars[3].ts]               # an order at the first traded step fills there
    assert result.start_equity == D(10_000)


def test_trade_from_edge_cases_and_validate_flag():
    s = flat_series([100, 101, 102])
    full = run_replay({"NVDA": s}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)))
    early = run_replay({"NVDA": s}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)),
                       trade_from="2000-01-01T00:00:00Z")
    assert early.equity_curve == full.equity_curve and early.warmup_steps == 0
    with pytest.raises(ReplayDataError, match="after the last bar"):
        run_replay({"NVDA": s}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)),
                   trade_from="2099-01-01T00:00:00Z")
    empty = replace(s, bars=())
    with pytest.raises(ReplayDataError, match="no bars"):
        run_replay({"NVDA": empty}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)))
    skewed = replace(s, bars=(replace(s.bars[0], ts="2026-11-30T14:31:00Z"),) + s.bars[1:])      # off the grid
    with pytest.raises(ReplayDataError, match="off_grid"):
        run_replay({"NVDA": skewed}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)))
    skipped = run_replay({"NVDA": skewed}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)),
                         validate=False)
    assert skipped.reports == {} and len(skipped.equity_curve) == 3


def test_final_marks_are_the_last_closes():
    s = flat_series([100, 105, 110])
    result = run_replay({"NVDA": s}, Calls(), SimBroker(D(1000)), risk_factory(["NVDA"], D(1000)))
    assert result.final_marks == {"NVDA": D(110)}


def test_slice_series_bounds_are_start_inclusive_end_exclusive():
    s = flat_series([1, 2, 3, 4, 5])
    cut = slice_series(s, s.bars[1].ts, s.bars[4].ts)
    assert [b.close for b in cut.bars] == [2, 3, 4]
    assert slice_series(s, None, None).bars == s.bars and slice_series(s, s.bars[2].ts, None).bars == s.bars[2:]
    assert slice_series(s, None, s.bars[0].ts).bars == () and cut.source == s.source and cut.symbol == "NVDA"


def test_liquidation_value_counts_the_cost_of_getting_out_and_matches_a_real_sale():
    bars = lambda i, p: Bar(f"t{i}", D(p), D(p), D(p), D(p))  # noqa: E731
    sim = SimBroker(D(10_000), commission_per_trade=D(1), slippage_bps=D(10), settlement_sessions=1)
    sim.on_bar("NVDA", bars(0, 100))
    sim.place_order(OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(10)))
    sim.on_bar("NVDA", bars(1, 100))                                       # bought at 100.10 + $1 commission
    assert sim.account_state().cash == D(10_000) - D("1001") - D(1)
    predicted = sim.liquidation_value({"NVDA": D(110)})
    assert predicted == D(8998) + D(10) * D(110) * D("0.999") - D(1) == D("10095.9")
    sim.place_order(OrderRequest("NVDA", Side.SELL, OrderType.MARKET, D(10)))
    sim.on_bar("NVDA", bars(2, 110))                                       # the real sale at the same price
    assert sim.account_state().positions == ()
    assert sim.liquidation_value({}) == predicted                          # unsettled proceeds count as cash


def test_has_costs_flag():
    assert not SimBroker(D(1)).has_costs
    assert SimBroker(D(1), slippage_bps=D(1)).has_costs and SimBroker(D(1), commission_per_trade=D(1)).has_costs


# ---------------- hand-checked arithmetic ----------------
def hand_checked_report(**kw):
    s = flat_series([100, 100, 100, 100, 110, 110, 121])
    return walk([s], strategy_factory=lambda: BuyAndHold(["NVDA"], D("0.5")), param_grid={},
                sim_factory=free_sim, config=WalkForwardConfig(D(10_000), warmup=1, train_len=2, test_len=2, step=2),
                **kw)


def test_two_folds_stitch_to_the_exact_hand_computed_equity():
    # fold 0 tests bars 3-4: buys 50 @ 100 (floor(5000/100)), liquidates at 110  -> 10,500 (+5%)
    # fold 1 tests bars 5-6: buys 45 @ 110 (floor(5000/110)), liquidates at 121  -> 10,495 (+4.95%)
    r = hand_checked_report()
    assert [(f.fold.test_start, f.fold.test_end) for f in r.folds] == [(3, 5), (5, 7)]
    assert [f.oos_return for f in r.folds] == [D("0.05"), D("0.0495")]
    assert r.stitched == (D(10_000), D(10_000), D(10_500), D(10_500), D("11019.75"))
    assert r.oos_total_return == D("0.101975") and r.oos_max_drawdown == 0
    assert [f.benchmark for f in r.folds] == [D("0.1"), D("0.1")]
    assert r.mean_excess_vs_benchmark == (D("-0.05") + D("-0.0505")) / 2


def test_every_fold_is_net_of_the_cost_of_getting_out():
    # Same data as above but with a $10 commission per order. Fold 0 (test): buy 50 @ 100 (+$10), then the costed
    # liquidation at 110 sells for 5,500 less another $10 -> 4,990 + 5,500 - 10 = 10,480 (+4.80%, not +4.90%).
    r = walk([flat_series([100, 100, 100, 100, 110, 110, 121])], strategy_factory=lambda: BuyAndHold(["NVDA"], D("0.5")),
             param_grid={}, sim_factory=lambda cap: SimBroker(cap, commission_per_trade=D(10)),
             config=WalkForwardConfig(D(10_000), warmup=1, train_len=2, test_len=2, step=2))
    assert [f.oos_return for f in r.folds] == [D("0.048"), D("0.0475")]          # 10,480 and 10,475
    assert [f.train_metrics.total_return for f in r.folds] == [D("-0.002"), D("0.048")]   # even a flat run pays to exit
    assert r.stitched[-1] == D(10_000) * D("1.048") * D("1.0475")
    assert next(c for c in r.checks if c.name == "costs are modelled").passed


def test_in_sample_gap_and_summary_numbers_are_exact():
    r = hand_checked_report()
    assert [f.train_metrics.total_return for f in r.folds] == [D(0), D("0.05")]
    assert r.in_sample_gap == (D("0.05") - D("0.0995")) / 2 == D("-0.02475")   # out-of-sample beat in-sample here
    assert r.mean_train_return == D("0.025") and r.mean_oos_return == D("0.04975")
    assert r.positive_fold_share == 1 and r.oos_fills == 2
    assert r.valid_candidates == 1 and r.total_trials == 2
    assert r.distinct_param_share == D("0.5")                              # one distinct choice over two folds


def test_markdown_report_discloses_trials_gap_costs_and_refuses_to_recommend(tmp_path):
    r = hand_checked_report()
    text = r.to_markdown()
    for must in ("Walk-forward report", "trials", "1 valid combinations", "gap **", "Evidence checklist",
                 "not a recommendation", "net of the simulator's costs", "| 0 | 2026-", "required checks passed",
                 "Objective: total_return_objective", "Cost and fill assumptions: commission_per_trade=0",
                 "Risk limits: universe=NVDA", "fingerprint `", "no Shariah snapshot enforced", "## Data warnings",
                 "halt left on", "same exposure"):
        assert must in text, must
    assert "SYNTHETIC" not in text                                         # real/fixture data: no banner
    path = write_report(r, tmp_path / "out" / "wf.md")
    assert path.read_text(encoding="utf-8") == text


# ---------------- leakage ----------------
def test_changing_data_after_a_fold_never_changes_that_fold():
    a = trend_series()
    tail = trend_series(leg=7, step=0.03)
    cut = 250                                                          # fold 1's test window ends here
    b = replace(a, bars=a.bars[:cut] + tail.bars[cut:])
    assert a.bars[:cut] == b.bars[:cut] and a.bars[cut:] != b.bars[cut:]
    ra, rb = walk([a]), walk([b])
    assert len(ra.folds) == len(rb.folds) == 3
    assert ra.folds[0] == rb.folds[0] and ra.folds[1] == rb.folds[1]    # untouched: bit-for-bit identical
    assert ra.folds[2].params == rb.folds[2].params                     # chosen BEFORE the changed bars were read
    assert ra.folds[2].train_metrics == rb.folds[2].train_metrics
    assert ra.folds[2].oos_return != rb.folds[2].oos_return             # ...but the test result does change


def test_parameters_are_chosen_without_looking_at_the_test_window():
    a = trend_series()
    start, end = 190, 250                                              # fold 1's test window
    hostile = trend_series(leg=3, step=0.05)
    b = replace(a, bars=a.bars[:start] + hostile.bars[start:end] + a.bars[end:])
    ra, rb = walk([a]), walk([b])
    assert ra.folds[1].params == rb.folds[1].params and ra.folds[1].train_score == rb.folds[1].train_score
    assert ra.folds[1].oos_return != rb.folds[1].oos_return


def test_first_traded_bar_is_after_the_warm_up_and_every_run_gets_enough_history():
    seen = []

    def factory(fast, slow):
        inner = SmaCrossover("NVDA", fast, slow, 100)

        class Probe:
            first = True

            def on_step(self, ctx):
                if self.first:
                    seen.append((ctx.now, len(ctx.history["NVDA"])))
                    self.first = False
                return inner.on_step(ctx)

        return Probe()

    s = trend_series()
    walk([s], strategy_factory=factory)
    stamps = [b.ts for b in s.bars]
    assert seen and all(n >= CFG.warmup for _, n in seen)               # indicators always had their warm-up
    assert min(ts for ts, _ in seen).strftime("%Y-%m-%dT%H:%M:%SZ") == stamps[CFG.warmup]   # nothing earlier trades


def test_train_windows_end_before_test_windows_begin_with_the_embargo_between():
    s = trend_series()
    r = walk([s], config=WalkForwardConfig(CAP, 40, 90, 60, embargo=7))
    stamps = [b.ts for b in s.bars]
    for f in r.folds:
        assert f.train_window[1] < f.test_window[0]
        assert stamps.index(f.test_window[0]) - stamps.index(f.train_window[1]) == 7 + 1
    assert all(a.test_window[1] < b.test_window[0] for a, b in zip(r.folds, r.folds[1:], strict=False))


# ---------------- what the harness finds ----------------
def test_a_planted_edge_is_found_out_of_sample_and_noise_is_not():
    r = walk([trend_series()])
    assert {f.params["slow"] for f in r.folds} == {5}                   # the slow-lag candidates lose
    assert r.oos_total_return > D("0.05") and r.positive_fold_share == 1
    assert r.mean_excess_vs_benchmark > D("0.03")                       # the zig-zag buy & hold nets ~0
    noise = {"NVDA": generate_series("NVDA", Timeframe.D1, date(2026, 1, 5), date(2027, 12, 31), CAL, seed=7)}
    nr = run_walk_forward(noise, sma_factory(), GRID, sim_factory=costed_sim, risk_factory=risk_factory,
                          config=CFG, allow_synthetic=True)
    assert nr.oos_total_return < r.oos_total_return / 2                  # noise does not look like the planted edge
    assert nr.mean_excess_vs_benchmark < D("0.03") < r.mean_excess_vs_benchmark


def test_the_objective_decides_the_winner():
    s = trend_series()
    best = walk([s])
    worst = walk([s], objective=lambda m: -m.total_return)
    assert [f.params for f in worst.folds] != [f.params for f in best.folds]
    pairs = list(zip(worst.folds, best.folds, strict=True))
    assert all(w.train_metrics.total_return <= b.train_metrics.total_return for w, b in pairs)
    assert any(w.train_metrics.total_return < b.train_metrics.total_return for w, b in pairs)   # strictly worse somewhere
    drawdown_aware = walk([s], objective=return_minus_drawdown_objective)
    assert drawdown_aware.total_trials == best.total_trials


def test_ties_resolve_to_the_first_candidate_in_grid_order():
    r = walk([flat_series([100] * 20)], strategy_factory=lambda qty: BuyAndHold(["NVDA"], D("0.5")),
             param_grid={"qty": [1, 2, 3]}, sim_factory=free_sim, config=WalkForwardConfig(CAP, 1, 5, 5, min_fills=0))
    assert {f.params["qty"] for f in r.folds} == {1}                    # identical scores: the first wins, always


def test_min_fills_stops_a_do_nothing_candidate_winning_and_all_ineligible_means_cash():
    s = trend_series()
    r = walk([s], config=WalkForwardConfig(CAP, 40, 90, 60, min_fills=10_000))
    assert all(f.params is None and f.oos_return == 0 and f.test_metrics is None and f.eligible == 0 for f in r.folds)
    assert set(r.stitched) == {CAP} and r.oos_total_return == 0 and r.oos_fills == 0
    assert "(cash)" in r.to_markdown()
    loose = walk([s], config=WalkForwardConfig(CAP, 40, 90, 60, min_fills=0))
    assert all(f.eligible == 4 for f in loose.folds)


def test_invalid_combinations_are_skipped_counted_and_an_empty_grid_is_refused():
    r = walk([trend_series()], param_grid={"fast": [2, 5], "slow": [5]})        # fast=5, slow=5 is invalid
    assert (r.valid_candidates, r.invalid_candidates, r.total_trials) == (1, 1, 3)
    with pytest.raises(ValueError, match="no valid"):
        walk([trend_series()], param_grid={"fast": [9], "slow": [3]})


def test_the_harness_is_deterministic():
    s = trend_series()
    a, b = walk([s]), walk([s])
    assert a.folds == b.folds and a.stitched == b.stitched and a.to_markdown() == b.to_markdown()


# ---------------- data refusals ----------------
def test_synthetic_data_is_refused_flagged_and_fails_the_evidence_check():
    synthetic = {"NVDA": generate_series("NVDA", Timeframe.D1, date(2026, 1, 5), date(2027, 12, 31), CAL, seed=3)}
    def must_not_be_called(capital):
        raise AssertionError("the harness must refuse synthetic data before building anything")

    with pytest.raises(ReplayDataError, match="synthetic"):
        run_walk_forward(synthetic, sma_factory(), GRID, sim_factory=must_not_be_called, risk_factory=risk_factory,
                         config=CFG)
    r = run_walk_forward(synthetic, sma_factory(), GRID, sim_factory=costed_sim, risk_factory=risk_factory,
                         config=CFG, allow_synthetic=True)
    assert r.synthetic and "NOT EVIDENCE" in r.to_markdown() and "Synthetic data: disregard" in r.to_markdown()
    assert not next(c for c in r.checks if c.name.startswith("data is real")).passed


def test_invalid_series_and_missing_volume_are_refused_up_front():
    s = flat_series([100] * 12)
    dup = replace(s, bars=s.bars[:3] + (s.bars[2],) + s.bars[3:])
    with pytest.raises(ReplayDataError, match="duplicate"):
        walk([dup], param_grid={}, strategy_factory=lambda: BuyAndHold(["NVDA"]), sim_factory=free_sim,
             config=WalkForwardConfig(CAP, 1, 3, 3))
    novol = replace(s, bars=tuple(replace(b, volume=None) for b in s.bars))
    with pytest.raises(ReplayDataError, match="missing_volume"):
        walk([novol], param_grid={}, strategy_factory=lambda: BuyAndHold(["NVDA"]),
             sim_factory=lambda c: SimBroker(c, max_participation=D("0.1")), config=WalkForwardConfig(CAP, 1, 3, 3))
    with pytest.raises(ReplayDataError, match="no series"):
        run_walk_forward({}, sma_factory(), GRID, sim_factory=free_sim, risk_factory=risk_factory, config=CFG)


# ---------------- evidence checks ----------------
def test_each_evidence_check_responds_to_its_own_condition():
    r = hand_checked_report()
    by = {c.name.split(" (")[0]: c for c in r.checks}
    assert by["data is real, not synthetic"].passed
    assert not by["costs are modelled"].passed                                   # free_sim: flattering, flagged
    assert not by["at least 6 out-of-sample folds"].passed and not by["at least 30 filled out-of-sample orders"].passed
    assert by["profitable in at least 60% of folds"].passed
    assert not by["universe enforced"].passed
    relaxed = hand_checked_report(policy=EvidencePolicy(min_folds=2, min_oos_orders=2, max_drawdown_limit=D("0.01")))
    rb = {c.name.split(" (")[0]: c for c in relaxed.checks}
    assert rb["at least 2 out-of-sample folds"].passed and rb["at least 2 filled out-of-sample orders"].passed
    assert rb["max drawdown within 1%"].passed                                   # the run's drawdown is 0
    r_default = {c.name.split(" (")[0]: c for c in r.checks}
    assert r_default["max drawdown within 20%"].detail == "0.00%"


def test_informational_checks_do_not_count_toward_the_required_total():
    r = walk([trend_series()])
    info = [c for c in r.checks if not c.required]
    assert {c.name.split(" (")[0].split(" small")[0] for c in info} == {"parameters stable", "in-sample gap"}
    text = r.to_markdown()
    required = [c for c in r.checks if c.required]
    assert f"{sum(c.passed for c in required)} of {len(required)} required checks passed" in text


def test_costs_modelled_check_follows_the_simulator():
    assert next(c for c in walk([trend_series()]).checks if c.name == "costs are modelled").passed
    free = walk([trend_series()], sim_factory=free_sim)
    assert not next(c for c in free.checks if c.name == "costs are modelled").passed
