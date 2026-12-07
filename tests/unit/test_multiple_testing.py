"""Permutation test, experiment identity, the ledger and the single entry point (after advisor review #4)."""
import functools
import inspect
import json
from dataclasses import replace
from datetime import date
from decimal import Decimal as D

import pytest
from helpers_wf import (
    CAL,
    CFG,
    GRID,
    SMALL_CFG,
    SMALL_GRID,
    UNIVERSE,
    UNIVERSE_DIR,
    costed_sim,
    flat_series,
    risk_factory,
    scratch_ledger,
    sma_factory,
    trend_series,
    walk,
)

from mizan.analytics.identity import describe_objective, describe_strategy
from mizan.analytics.multiple_testing import (
    TIMING_STATISTIC,
    ExperimentLedger,
    evaluate,
    permutation_p_value,
    run_null_test,
)
from mizan.analytics.walk_forward import (
    EvidencePolicy,
    NullTest,
    WalkForwardConfig,
    run_walk_forward,
    total_return_objective,
)
from mizan.data.bars import Timeframe
from mizan.data.identity import data_fingerprint
from mizan.data.permutation import permute_series, required_methods
from mizan.data.synthetic import generate_series
from mizan.data.universe import load_snapshot
from mizan.execution.replay import ReplayDataError
from mizan.execution.sim_broker import SimBroker
from mizan.risk.presets import for_capital
from mizan.strategy.baseline import BuyAndHold, SmaCrossover


def small_series(**kw):
    return trend_series(**{"n": 160, "leg": 20, **kw})


def small_report(grid=None, config=SMALL_CFG, series=None, **kw):
    return walk([series or small_series()], param_grid=grid or SMALL_GRID, config=config, **kw)


def null_for(series, n=6, factory=None, grid=None, **kw):
    args = dict(sim_factory=costed_sim, risk_factory=risk_factory, config=SMALL_CFG, n_permutations=n,
                ledger=scratch_ledger(), strategy_id="sma", strategy_version="1")
    args.update(kw)
    return run_null_test({s.symbol: s for s in series}, factory or sma_factory(), grid or SMALL_GRID, **args)


def with_p(report, p, n=99):
    """A stand-in permutation result, consistent with itself, that gives exactly ``p`` from ``n`` reshuffles."""
    observed, p = report.mean_timing_excess, D(str(p))
    at_least = int(p * (n + 1)) - 1
    values = (observed + 1,) * at_least + (observed - 1,) * (n - at_least)
    assert permutation_p_value(observed, values) == p
    nt = NullTest(TIMING_STATISTIC, observed, values, p, report.expected_seed, "bar", report.data_fingerprint,
                  report.experiment_id, report.result_digest, (("bar", p, values),))
    return report.with_null_test(nt)


def check(report, start):
    return next(c for c in report.checks if c.name.startswith(start))


@pytest.fixture(scope="module")
def planted():
    s = trend_series()
    policy = EvidencePolicy(min_permutations=24)                    # fewer reshuffles than evidence needs: speed
    observed = walk([s], policy=policy)
    null = run_null_test({"NVDA": s}, sma_factory(), GRID, sim_factory=costed_sim, risk_factory=risk_factory,
                         config=CFG, n_permutations=24, observed=observed, ledger=scratch_ledger(), policy=policy)
    return s, observed, null


# ---------------- the p-value ----------------
def test_p_value_counts_the_observed_run_and_treats_ties_as_not_better():
    assert permutation_p_value(D(5), [D(1), D(2), D(3)]) == D(1) / 4                 # nothing matches: 1/(n+1)
    assert permutation_p_value(D(0), [D(1), D(2), D(3)]) == D(1)                     # everything matches
    assert permutation_p_value(D(5), [D(1), D(5), D(9)]) == D(3) / 4                 # the tie and the 9 count against it
    assert permutation_p_value(D(5), [D(1)] * 99) == D("0.01")
    with pytest.raises(ValueError):
        permutation_p_value(D(1), [])


@pytest.mark.parametrize("n,expected", [(20, 19), (100, 95), (1, 1), (21, 20)])
def test_the_95th_percentile_is_nearest_rank_not_the_maximum(n, expected):
    nt = NullTest("x", D(0), tuple(D(i) for i in range(1, n + 1)), D(1), "s", "bar", "f", "e")
    assert nt.null_p95 == D(expected) and nt.n == n


# ---------------- the test measures timing, not exposure ----------------
def test_a_planted_edge_beats_every_reshuffle_on_the_exposure_matched_statistic(planted):
    series, observed, null = planted
    assert null.statistic == TIMING_STATISTIC and null.observed == observed.mean_timing_excess
    assert null.n == 24 and null.block == "bar" and all(v < null.observed for v in null.null_values)
    assert null.p_value == D(1) / 25 and null.seed == observed.expected_seed
    attached = observed.with_null_test(null)
    assert check(attached, "beats the permutation null").passed
    text = attached.to_markdown()
    for must in ("Permutation test", "24 reshuffles", "p = 0.040", "Volatility-timing counts"):
        assert must in text, must


def drifting_series():
    """Falls through the first training span, then rises through every test window: no timing to exploit."""
    prices, p = [], D(200)
    for i in range(160):
        step = D("-0.004") if i < 52 else D("0.004")
        wobble = D("0.006") if i % 3 == 0 else D("-0.003")
        p = (p * (1 + step + wobble)).quantize(D("0.01"))
        prices.append(p)
    return flat_series(prices, start=date(2026, 3, 2))


def test_buy_and_hold_in_a_better_test_period_is_not_mistaken_for_timing_skill():
    s = drifting_series()
    factory = lambda: BuyAndHold(["NVDA"], D("0.9"))  # noqa: E731
    args = dict(sim_factory=costed_sim, risk_factory=risk_factory, config=SMALL_CFG)
    timing = run_null_test({"NVDA": s}, factory, {}, n_permutations=19, ledger=scratch_ledger(),
                           strategy_id="hold", strategy_version="1", **args)

    def raw(data, **kw):
        return run_walk_forward(data, factory, {}, **args, **kw).oos_total_return

    reshuffled = [raw(permute_series({"NVDA": s}, seed=i, block="bar"), allow_synthetic=True, validate=False)
                  for i in range(19)]
    # the OLD statistic (raw return) calls plain buy and hold "significant"; the exposure-matched one does not
    assert permutation_p_value(raw({"NVDA": s}), reshuffled) <= D("0.1")
    assert timing.p_value > D("0.25")


def test_false_alarms_on_structureless_data_stay_near_the_nominal_rate():
    p_values = []
    for seed in range(24):
        s = generate_series("NVDA", Timeframe.D1, date(2026, 3, 2), date(2026, 11, 20), CAL, seed=300 + seed)
        p_values.append(null_for([s], n=9, allow_synthetic=True).p_value)
    assert sum(p <= D("0.1") for p in p_values) <= 4            # nominal: 2.4 of 24
    assert D("0.35") < sum(p_values) / len(p_values) < D("0.75")   # centred, not piled up at either end


def test_intraday_data_is_tested_against_both_shuffles_and_reports_the_worse():
    assert required_methods({"NVDA": small_series()}) == ("bar",)
    m5 = generate_series("NVDA", Timeframe.M5, date(2026, 11, 2), date(2026, 11, 12), CAL, seed=4)
    assert required_methods({"NVDA": m5}) == ("day", "within_day")
    cfg = WalkForwardConfig(D(100_000), warmup=20, train_len=156, test_len=78)
    nt = null_for([m5], n=4, config=cfg, allow_synthetic=True)
    assert [m for m, _, _ in nt.components] == ["day", "within_day"] and nt.block == "day,within_day"
    assert nt.p_value == max(p for _, p, _ in nt.components)
    assert all(p == permutation_p_value(nt.observed, values) for _, p, values in nt.components)


# ---------------- seeds, reuse and mismatches ----------------
def test_the_default_seed_is_derived_from_the_experiment_and_is_the_only_one_that_counts():
    s = small_series()
    report = small_report(series=s)
    a, b = null_for([s]), null_for([s], observed=report)
    assert a == b and a.seed == report.expected_seed
    shopped = null_for([s], observed=report, seed=7)
    assert shopped.null_values != a.null_values
    refused = check(report.with_null_test(shopped), "permutation test is valid")
    assert not refused.passed and "chosen by hand" in refused.detail
    assert "the seed was chosen by hand" in report.with_null_test(shopped).to_markdown()


def test_a_null_test_cannot_be_borrowed_from_other_data_or_another_experiment():
    s, other = small_series(), small_series(start=90.0)
    report = small_report(series=s)
    with pytest.raises(ValueError, match="different data"):
        null_for([other], observed=report)
    with pytest.raises(ValueError, match="different experiment"):
        null_for([s], observed=report, factory=sma_factory(qty=500))
    foreign = null_for([other])
    with pytest.raises(ValueError, match="different dataset, experiment"):
        report.with_null_test(foreign)


def test_argument_checks_and_the_synthetic_flag():
    s = small_series()
    with pytest.raises(ValueError, match="n_permutations"):
        null_for([s], n=0)
    synthetic = generate_series("NVDA", Timeframe.D1, date(2026, 3, 2), date(2026, 11, 30), CAL, seed=3)
    with pytest.raises(ReplayDataError, match="synthetic"):
        null_for([synthetic])
    assert null_for([synthetic], allow_synthetic=True, n=3).n == 3


# ---------------- experiment identity ----------------
def risk_with(**kw):
    def factory(symbols, capital):
        return for_capital(symbols, capital, CAL, max_daily_loss=capital, account_queries_per_window=100_000,
                           **{**dict(max_order_notional=D(10**7), max_position_notional=D(10**7),
                                     max_total_exposure=D(10**7)), **kw})
    return factory


class SlowerExit(SmaCrossover):
    def on_step(self, ctx):
        return super().on_step(ctx)


def worst_first(m):
    return -m.total_return


@pytest.mark.parametrize("change", [
    dict(sim_factory=lambda c: SimBroker(c, slippage_bps=D(50))),                # costs
    dict(sim_factory=lambda c: SimBroker(c, slippage_bps=D(5), max_participation=D("0.5"))),
    dict(strategy_factory=sma_factory(qty=500)),                                 # position size inside the factory
    dict(strategy_factory=lambda fast, slow: SlowerExit("NVDA", fast, slow, 100)),  # different code
    dict(risk_factory=risk_with(max_order_qty=D(5000))),                         # a risk limit
    dict(config=replace(SMALL_CFG, train_len=41)),
    dict(config=replace(SMALL_CFG, embargo=1)),
    dict(grid={"fast": [2], "slow": [5, 12]}),
    dict(objective=worst_first),
    dict(series=trend_series(n=161, leg=20)),                                    # one more bar of data
])
def test_any_real_change_makes_a_different_experiment(change):
    assert small_report(**change).experiment_id != small_report().experiment_id


def test_identical_reruns_and_notes_do_not_change_the_identity_and_generators_are_materialised():
    base = small_report()
    assert small_report().experiment_id == base.experiment_id
    assert small_report(notes=["a note"]).experiment_id == base.experiment_id
    one = small_report(grid={"fast": (f for f in [2]), "slow": (s for s in [5, 10])})
    two = small_report(grid={"fast": (f for f in [2]), "slow": (s for s in [5, 12])})
    assert one.experiment_id == base.experiment_id and two.experiment_id != one.experiment_id
    assert two.grid == {"fast": [2], "slow": [5, 12]}


def test_the_identity_covers_the_strategy_module_source():
    import hashlib

    from mizan.strategy import baseline

    described = describe_strategy(SmaCrossover("NVDA", 2, 5, 100))
    own = described["object"]["mro"][0]
    assert own["class"] == "SmaCrossover" and "on_step" in own["attributes"]
    assert own["source"] == hashlib.sha256(inspect.getsource(baseline).encode()).hexdigest()
    assert described["state"] == {"fast": 2, "qty": 100, "slow": 5, "symbol": "NVDA"}


def test_two_different_lambdas_are_unidentified_rather_than_equal_and_the_ledger_refuses_them(tmp_path):
    a = small_report(objective=lambda m: m.total_return)
    b = small_report(objective=lambda m: -m.max_drawdown)
    assert a.experiment_id is None and b.experiment_id is None
    assert describe_objective(functools.partial(total_return_objective)) is None
    assert describe_objective(total_return_objective) is not None
    with pytest.raises(ValueError, match="named module-level objective"):
        ExperimentLedger(tmp_path / "x.jsonl").record(a, name="x")
    assert "**unidentified**" in a.to_markdown()


# ---------------- the ledger ----------------
def test_the_ledger_counts_every_distinct_experiment_on_overlapping_data(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    base = small_report()
    assert ledger.record(base, name="sma", when="2026-11-25T01:00:00Z").n_experiments == 1
    assert ledger.record(small_report(), name="sma").n_experiments == 1                 # identical rerun
    assert ledger.record(small_report(grid={"fast": [2], "slow": [5, 12]}), name="sma").n_experiments == 2
    extended = small_report(series=trend_series(n=161, leg=20))                          # one new bar
    assert ledger.record(extended, name="sma").n_experiments == 3
    sliced = replace(small_series(), bars=small_series().bars[20:])                      # a subset of the dates
    assert ledger.record(small_report(series=sliced), name="renamed").n_experiments == 4
    relabelled = replace(small_series(), source="another-vendor")
    assert ledger.record(small_report(series=relabelled), name="other").n_experiments == 5
    elsewhere = trend_series(n=160, leg=20, symbol="AAPL")                                # another symbol
    entry = ledger.record(walk([elsewhere], strategy_factory=sma_factory(symbol="AAPL"), param_grid=SMALL_GRID,
                               config=SMALL_CFG), name="sma")
    assert entry.n_experiments == 6 and ledger.total_experiments() == 6     # the same months: it counts
    assert ledger.trials_for(base) == 6


def test_the_adjusted_p_value_follows_the_ledger_as_it_grows(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    report = with_p(small_report(), "0.02")
    ledger.record(report, name="first")
    attached = report.with_ledger(ledger)
    first = check(attached, "p adjusted for 1 experiments")
    assert first.passed and "0.020" in first.detail
    for slow in (6, 7, 8, 9):                                                            # four more tries
        ledger.record(small_report(grid={"fast": [2], "slow": [slow]}), name="more")
    later = check(attached, "p adjusted for 5 experiments")                              # the SAME report object
    assert not later.passed and "0.100" in later.detail
    assert "5 distinct experiments" in attached.to_markdown()


def test_changing_the_permutation_settings_is_another_trial_but_the_pre_record_is_not(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    plain = small_report()
    ledger.record(plain, name="x")                          # recorded before the test ran
    ledger.record(with_p(plain, "0.2", n=99), name="x")     # then with its p-value: still one trial
    assert ledger.trials_for(plain) == 1
    ledger.record(with_p(plain, "0.01", n=199), name="x")   # a second permutation setting: a second try
    assert ledger.trials_for(plain) == 2 and ledger.trials_for(with_p(plain, "0.5", n=299)) is None


def test_a_missing_or_unrecorded_ledger_fails_a_required_check(tmp_path):
    report = with_p(small_report(), "0.01")
    missing = check(report, "experiments on this data are counted")
    assert not missing.passed and missing.required and "no ledger" in missing.detail
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    unrecorded = check(report.with_ledger(ledger), "experiments on this data are counted")
    assert not unrecorded.passed and "not recorded" in unrecorded.detail
    ledger.record(small_report(), name="x")                   # recorded WITHOUT the p-value setting
    assert not check(report.with_ledger(ledger), "experiments on this data").passed
    ledger.record(small_report(), name="x")
    no_p = check(small_report().with_ledger(ledger), "experiment-adjusted p-value")
    assert not no_p.passed and "permutation p-value first" in no_p.detail


def test_the_ledger_is_append_only_persists_and_fails_loudly_when_corrupt(tmp_path):
    path = tmp_path / "sub" / "x.jsonl"
    ExperimentLedger(path).record(small_report(), name="sma")
    before = path.read_bytes()
    ExperimentLedger(path).record(small_report(grid={"fast": [2], "slow": [5, 12]}), name="sma")
    after = path.read_bytes()
    assert after.startswith(before) and len(after) > len(before) and len(ExperimentLedger(path).entries()) == 2
    row = json.loads(after.splitlines()[0])
    assert row["name"] == "sma" and row["synthetic"] is False and len(row["when"]) == 20 and row["null"] is None
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n{not json\n")
    with pytest.raises(ValueError, match=r"x\.jsonl:4"):
        ExperimentLedger(path).entries()
    path.write_text(json.dumps({"name": "no identity"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        ExperimentLedger(path).entries()
    assert ExperimentLedger(tmp_path / "missing.jsonl").entries() == []


# ---------------- the single entry point ----------------
def evaluate_small(ledger, series=None, **kw):
    args = dict(strategy_id="sma", strategy_version="1", universe=UNIVERSE, ledger=ledger, sim_factory=costed_sim,
                risk_factory=risk_factory, config=SMALL_CFG, n_permutations=6)
    args.update(kw)
    series = series or {"NVDA": small_series()}
    return evaluate(series, args.pop("strategy_factory", sma_factory()), args.pop("grid", SMALL_GRID), **args)


def test_evaluate_records_tests_with_the_derived_seed_and_attaches_both(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    report = evaluate_small(ledger)
    assert report.null_test.seed == report.expected_seed and report.ledger is ledger
    assert report.universe is UNIVERSE and len(ledger.entries()) == 2 and ledger.trials_for(report) == 1
    assert [row["null"] is None for row in ledger.entries()] == [True, False]
    assert check(report, "p adjusted for 1 experiments").detail.startswith("Bonferroni")
    assert check(report, "universe enforced").passed


def test_evaluate_counts_the_experiment_even_if_the_permutation_test_fails(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    nvda = small_series()
    aapl = replace(trend_series(n=160, leg=20, symbol="AAPL"), bars=trend_series(n=160, leg=20, symbol="AAPL").bars[:-1])
    with pytest.raises(ValueError, match="different timestamps"):
        evaluate_small(ledger, series={"NVDA": nvda, "AAPL": aapl})
    assert len(ledger.entries()) == 1 and ledger.total_experiments() == 1            # you looked: it counts


def test_evaluate_refuses_to_start_without_a_universe_or_an_identifiable_objective(tmp_path):
    ledger = ExperimentLedger(tmp_path / "x.jsonl")
    with pytest.raises(ValueError, match="universe"):
        evaluate_small(ledger, universe=None)
    with pytest.raises(ValueError, match="named module-level"):
        evaluate_small(ledger, objective=lambda m: m.total_return)
    listed = UNIVERSE_DIR / "aapl_only.csv"
    listed.write_text("ticker,company,market\nAAPL,a,US\n", encoding="utf-8")
    narrow = load_snapshot("2026-11-24", listed)
    with pytest.raises(ReplayDataError, match="not on the universe snapshot"):
        evaluate_small(ledger, universe=narrow)
    assert ledger.entries() == []                                                    # nothing ran, nothing counted
