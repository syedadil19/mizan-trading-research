"""Walk-forward evaluation: choose parameters on past data, judge them on data they never saw.

For each fold the harness (1) replays every candidate parameter set over the TRAIN window and picks the
best by an objective, (2) replays only that choice over the following TEST window with fresh capital, and
(3) records the out-of-sample result NET of costs: every run ends with a costed liquidation, so an open
position cannot flatter a fold. Each test window is run twice: once with the daily-loss halt reset each
morning (an operator who resumes) and once with it left on (a manual stop).

What keeps it honest (each is covered by a test):
- LEAKAGE: a replay is given bars only up to the end of its window; changing data after fold k's test window
  changes nothing about fold k.
- WARM-UP: indicators get ``warmup`` bars of history before each window; nothing trades or is scored there.
- BENCHMARK: the strategy is compared with buy and hold at the SAME average exposure to EACH symbol (that
  symbol's own return, net of the cost of getting in and out), so being half in cash, being in a falling
  market or merely holding the symbol that did best cannot count as skill. A run with no filled orders passes
  no performance check.
- DATA: validator warnings and cross-symbol gaps are listed and must be acknowledged by their digest; the
  report says whether the data was validated and whether a universe snapshot matching its file was enforced.
- BLIND SPOTS FAIL: steps on which the loss limit could not be judged, positions too large to sell, intraday
  data (test not calibrated) and permutation results with hand-picked settings each fail a required check.
- DISCLOSURE: objective, risk limits, cost assumptions, data source and fingerprint, trials, in-sample gap
  (per bar), parameter stability, halts.
- NO VERDICT: the checklist reports pass/fail per condition and is NOT a recommendation; synthetic data makes
  the whole report "not evidence". Whether the evidence suffices (P5 gate 1) is the operator's call.

Stitching assumption: each fold starts from fresh cash; the stitched curve compounds the folds' net returns.
Use ``analytics.multiple_testing.evaluate`` for a result you intend to rely on: it records the experiment in
the ledger and runs the permutation test.
"""
from __future__ import annotations

import hashlib
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from mizan.analytics.identity import (
    Unidentifiable,
    describe_objective,
    describe_risk,
    describe_simulator,
    describe_strategy,
    describe_value,
    experiment_id,
)
from mizan.analytics.metrics import Metrics, benchmark_return, compute_metrics, max_drawdown
from mizan.data.bars import BarSeries, Timeframe, slice_series
from mizan.data.identity import coverage, data_fingerprint
from mizan.data.permutation import required_methods
from mizan.data.universe import UniverseSnapshot, verify_snapshot
from mizan.data.validation import coverage_warnings, validate_series
from mizan.execution.replay import DEFAULT_GUARD, ReplayDataError, ReplayResult, run_replay
from mizan.execution.sim_broker import SimBroker
from mizan.risk.config import RiskConfig
from mizan.strategy.base import Strategy

ZERO = Decimal(0)
TIMING_STATISTIC = "mean excess over exposure-matched buy & hold"

Objective = Callable[[Metrics], Decimal]


def permutation_p_value(observed: Decimal, null_values: Sequence[Decimal]) -> Decimal:
    """(1 + #{null >= observed}) / (1 + n). The +1 counts the observed run itself, so the p-value is never 0
    (a finite test cannot prove impossibility); ties count against the observed result."""
    if not null_values:
        raise ValueError("need at least one null value")
    at_least = sum(1 for v in null_values if v >= observed)
    return Decimal(1 + at_least) / Decimal(1 + len(null_values))


def total_return_objective(m: Metrics) -> Decimal:
    return m.total_return


def return_minus_drawdown_objective(m: Metrics) -> Decimal:
    """Penalise the worst fall as much as the gain is rewarded."""
    return m.total_return - m.max_drawdown


@dataclass(frozen=True)
class Fold:
    """Indices into the sorted list of bar timestamps; ``*_end`` is exclusive."""

    index: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_folds(n_stamps: int, *, warmup: int, train_len: int, test_len: int, step: int | None = None,
               embargo: int = 0, anchored: bool = False) -> list[Fold]:
    """Fold boundaries. The first ``warmup`` bars are reserved as indicator history. A rolling train window
    slides by ``step``; an anchored one grows from the first usable bar. Test windows never overlap."""
    step = test_len if step is None else step
    if min(train_len, test_len, step) < 1 or warmup < 0 or embargo < 0:
        raise ValueError("train_len, test_len and step must be >= 1; warmup and embargo >= 0")
    if step < test_len:
        raise ValueError("step < test_len would make test windows overlap")
    folds, k = [], 0
    while True:
        test_start = warmup + train_len + embargo + k * step
        test_end = test_start + test_len
        if test_end > n_stamps:
            break
        train_end = test_start - embargo
        train_start = warmup if anchored else train_end - train_len
        folds.append(Fold(k, train_start, train_end, test_start, test_end))
        k += 1
    if not folds:
        raise ValueError(f"{n_stamps} bars is too few for warmup {warmup} + train {train_len} + test {test_len}")
    return folds


@dataclass(frozen=True)
class WalkForwardConfig:
    capital: Decimal
    warmup: int
    train_len: int
    test_len: int
    step: int | None = None
    embargo: int = 0
    anchored: bool = False
    min_fills: int = 1      # a train run with fewer filled orders is not eligible (stops "do nothing" winning)

    def __post_init__(self) -> None:
        if self.capital <= 0 or self.min_fills < 0:
            raise ValueError("capital must be > 0 and min_fills >= 0")


@dataclass(frozen=True)
class EvidencePolicy:
    """Conditions the report checks. These are PLACEHOLDERS for the operator's own standards (P5 gate 1)."""

    min_folds: int = 6
    min_oos_orders: int = 30                            # filled orders, not partial fills
    min_positive_fold_share: Decimal = Decimal("0.6")
    max_drawdown_limit: Decimal = Decimal("0.20")      # set YOUR stated limit
    max_distinct_param_share: Decimal = Decimal("0.5")  # informational: unstable parameters are a warning sign
    max_p_value: Decimal = Decimal("0.05")              # permutation-test and experiment-adjusted p-values
    min_permutations: int = 99                          # reshuffles per method for a permutation test to count


@dataclass(frozen=True)
class FoldResult:
    fold: Fold
    train_window: tuple[str, str]       # first and last bar ts that were scored
    test_window: tuple[str, str]
    params: dict | None                 # None: no eligible candidate, the fold stayed in cash
    train_score: Decimal | None
    train_metrics: Metrics | None
    eligible: int                       # candidates that met min_fills
    test_metrics: Metrics | None
    oos_return: Decimal                 # net of costs, after a costed liquidation; 0 when in cash
    benchmark: Decimal                  # equal-weight buy & hold over the test window, gross, fully invested
    rejections: int
    halts: int
    exposure: Decimal                   # average invested share of equity over the test window
    matched_benchmark: Decimal          # sum over symbols: average exposure to it x its own return net of a round trip
    oos_return_manual_stop: Decimal     # same test run with the daily-loss halt never reset
    flags: tuple[str, ...] = ()         # replay warnings and liquidation caveats
    unjudged: int = 0                   # test steps on which the daily-loss limit could not be evaluated
    unsellable: tuple[str, ...] = ()    # positions at the end too large to sell within the volume cap

    @property
    def timing_excess(self) -> Decimal:
        return self.oos_return - self.matched_benchmark


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str
    required: bool = True


@dataclass(frozen=True)
class NullTest:
    """Result of re-running the WHOLE procedure on reshuffled data (analytics/multiple_testing.py).
    ``p_value`` = (1 + runs at least as good as observed) / (1 + runs), the WORST over the shuffle methods."""

    statistic: str
    observed: Decimal
    null_values: tuple[Decimal, ...]    # from the method that gave ``p_value``
    p_value: Decimal
    seed: int | str
    block: str                          # method(s) used, comma separated
    data_fingerprint: str
    experiment_id: str | None
    result_digest: str = ""             # of the observed run's results
    components: tuple[tuple[str, Decimal, tuple[Decimal, ...]], ...] = ()   # (method, p, null values) per method
    independent: bool = False           # symbols were shuffled separately (allow_independent)

    @property
    def n(self) -> int:
        return len(self.null_values)

    @property
    def null_mean(self) -> Decimal:
        return sum(self.null_values, ZERO) / len(self.null_values)

    @property
    def null_p95(self) -> Decimal:
        """Nearest-rank 95th percentile (the 19th of 20 values, not the maximum)."""
        ordered = sorted(self.null_values)
        rank = -(-95 * len(ordered) // 100)        # ceil
        return ordered[rank - 1]


@dataclass(frozen=True)
class LedgerEntry:
    """One line of the experiment ledger."""

    when: str
    name: str
    experiment_id: str
    n_experiments: int                  # distinct trials on overlapping data at the time of writing
    oos_return: Decimal
    p_value: Decimal | None
    synthetic: bool
    note: str = ""


@dataclass(frozen=True)
class WalkForwardReport:
    config: WalkForwardConfig
    policy: EvidencePolicy
    grid: dict
    folds: tuple[FoldResult, ...]
    valid_candidates: int
    invalid_candidates: int
    stitched: tuple[Decimal, ...]       # equity path, starting at the capital
    stitched_manual_stop: tuple[Decimal, ...]
    synthetic: bool
    notes: tuple[str, ...]
    objective_name: str
    costs_modelled: bool
    validated: bool
    data_fingerprint: str
    sources: tuple[str, ...]
    coverage: dict
    sim_description: dict
    risk_description: dict
    experiment_id: str | None           # None: the objective cannot be identified
    data_warnings: tuple[str, ...]
    warnings_acknowledged: bool
    universe: UniverseSnapshot | None
    universe_problem: str | None        # why the snapshot could not be verified against its file
    strategy_id: str | None
    strategy_version: str | None
    identity_problem: str | None        # why the experiment is unidentified
    result_digest: str                  # of the results, so runs that differ are never counted as one
    warnings_digest: str                # what acknowledge_warnings must equal
    acknowledgement: str | None         # what was passed
    null_methods: tuple[str, ...]       # shuffle methods this data requires
    daily_data: bool
    null_test: NullTest | None = None
    ledger: Any = None                  # an ExperimentLedger; consulted whenever checks are computed

    def with_null_test(self, null_test: NullTest) -> WalkForwardReport:
        if (null_test.data_fingerprint != self.data_fingerprint or null_test.experiment_id != self.experiment_id
                or null_test.result_digest != self.result_digest):
            raise ValueError("this permutation test belongs to a different dataset, experiment or result")
        return replace(self, null_test=null_test)

    def with_ledger(self, ledger) -> WalkForwardReport:
        return replace(self, ledger=ledger)

    @property
    def expected_seed(self) -> str:
        """The only seed the evidence checklist accepts: derived from the experiment, so a seed is not picked by
        hand."""
        return f"experiment:{self.experiment_id}"

    @property
    def checks(self) -> tuple[Check, ...]:
        """Computed on every access, so a ledger that has grown since is taken into account."""
        return compute_checks(self)

    @property
    def total_trials(self) -> int:
        """Parameter sets evaluated across all folds: the multiple-testing burden behind any 'best' result."""
        return self.valid_candidates * len(self.folds)

    @property
    def oos_total_return(self) -> Decimal:
        return self.stitched[-1] / self.config.capital - 1

    @property
    def oos_total_return_manual_stop(self) -> Decimal:
        return self.stitched_manual_stop[-1] / self.config.capital - 1

    @property
    def oos_max_drawdown(self) -> Decimal:
        return max_drawdown(self.stitched)

    @property
    def oos_fills(self) -> int:
        return sum(f.test_metrics.n_fills for f in self.folds if f.test_metrics)

    @property
    def filled_orders(self) -> int:
        return sum(f.test_metrics.n_filled_orders for f in self.folds if f.test_metrics)

    @property
    def mean_oos_return(self) -> Decimal:
        return sum((f.oos_return for f in self.folds), ZERO) / len(self.folds)

    @property
    def mean_exposure(self) -> Decimal:
        return sum((f.exposure for f in self.folds), ZERO) / len(self.folds)

    @property
    def mean_timing_excess(self) -> Decimal:
        return sum((f.timing_excess for f in self.folds), ZERO) / len(self.folds)

    @property
    def mean_train_return(self) -> Decimal | None:
        trained = [f for f in self.folds if f.train_metrics]
        return sum((f.train_metrics.total_return for f in trained), ZERO) / len(trained) if trained else None

    @property
    def in_sample_gap(self) -> Decimal | None:
        """Chosen parameters' in-sample return minus their out-of-sample return, compared PER BAR (train and
        test windows differ in length) and expressed over one test window. Large positive: overfitting."""
        chosen = [f for f in self.folds if f.train_metrics]
        if not chosen:
            return None
        gaps = [f.train_metrics.total_return / (f.fold.train_end - f.fold.train_start)
                - f.oos_return / (f.fold.test_end - f.fold.test_start) for f in chosen]
        return sum(gaps, ZERO) / len(gaps) * self.config.test_len

    @property
    def positive_fold_share(self) -> Decimal:
        return Decimal(sum(f.oos_return > 0 for f in self.folds)) / len(self.folds)

    @property
    def mean_excess_vs_benchmark(self) -> Decimal:
        """Against FULLY invested gross buy and hold: shown for context, not used as a check."""
        return sum((f.oos_return - f.benchmark for f in self.folds), ZERO) / len(self.folds)

    @property
    def distinct_param_share(self) -> Decimal | None:
        chosen = [tuple(sorted(f.params.items())) for f in self.folds if f.params is not None]
        return Decimal(len(set(chosen))) / len(chosen) if chosen else None

    def to_markdown(self) -> str:
        return render_markdown(self)


def null_test_problem(r: WalkForwardReport) -> str | None:
    """Why the attached permutation result does not count, or None. This catches accidents and hand-picked
    settings; it is no defence against someone deliberately fabricating the reshuffled values."""
    nt, floor = r.null_test, r.policy.min_permutations
    if nt.seed != r.expected_seed:
        return "the seed was chosen by hand, not derived from the experiment"
    if nt.statistic != TIMING_STATISTIC or nt.observed != r.mean_timing_excess:
        return "not this report's exposure-matched statistic"
    methods = tuple(m for m, _, _ in nt.components)
    if methods != r.null_methods:
        return (f"wrong shuffle method(s): {', '.join(methods) or 'none'} "
                f"(this data requires {', '.join(r.null_methods)})")
    if nt.independent:
        return "symbols were shuffled independently (allow_independent), destroying their correlation"
    if any(len(values) < floor for _, _, values in nt.components):
        return f"needs at least {floor} reshuffles per method"
    if any(p != permutation_p_value(nt.observed, values) for _, p, values in nt.components):
        return "a p-value does not follow from its reshuffles"
    if nt.p_value != max(p for _, p, _ in nt.components):
        return "the reported p-value is not the worst method's"
    return None


def compute_checks(r: WalkForwardReport) -> tuple[Check, ...]:
    policy = r.policy
    traded = r.filled_orders > 0
    no_trades = "no filled orders: not applicable"
    unjudged = sum(f.unjudged for f in r.folds)
    unsellable = [f"fold {f.fold.index} {p}" for f in r.folds for p in f.unsellable]
    checks = [
        Check("data is real, not synthetic", not r.synthetic, "synthetic" if r.synthetic else "declared real"),
        Check("data was validated", r.validated, "validated" if r.validated else "validation was skipped"),
        Check("data warnings resolved or acknowledged", not r.data_warnings or r.warnings_acknowledged,
              "no warnings" if not r.data_warnings else
              f"{len(r.data_warnings)} warning(s), " + (
                  "acknowledged" if r.warnings_acknowledged else
                  "NOT acknowledged" + (" (the digest given does not match them)" if r.acknowledgement else ""))),
        Check("daily data (the permutation test is not calibrated for intraday)", r.daily_data,
              "daily bars" if r.daily_data else "intraday: calibration of the test has not been measured"),
        Check("universe enforced (Shariah snapshot)", r.universe is not None and r.universe_problem is None,
              "no snapshot was enforced" if r.universe is None else
              f"NOT verified: {r.universe_problem}" if r.universe_problem else
              f"snapshot of {r.universe.snapshot_date}, {len(r.universe.tickers)} symbols"),
        Check("loss limit judged on every out-of-sample step", unjudged == 0,
              "every step" if unjudged == 0 else
              f"{unjudged} step(s) could not be judged (no current price or baseline)"),
        Check("positions could be sold within the volume cap", not unsellable,
              "yes" if not unsellable else "; ".join(unsellable)),
        Check("costs are modelled", r.costs_modelled,
              "the simulator charges slippage and/or commission" if r.costs_modelled
              else "zero commission AND zero slippage: results are flattered"),
        Check(f"at least {policy.min_folds} out-of-sample folds", len(r.folds) >= policy.min_folds,
              f"{len(r.folds)} folds"),
        Check(f"at least {policy.min_oos_orders} filled out-of-sample orders",
              r.filled_orders >= policy.min_oos_orders, f"{r.filled_orders} orders ({r.oos_fills} fills)"),
        Check(f"profitable in at least {policy.min_positive_fold_share:.0%} of folds",
              traded and r.positive_fold_share >= policy.min_positive_fold_share,
              f"{r.positive_fold_share:.0%}" if traded else no_trades),
        Check("beats buy & hold at the same exposure, net of costs", traded and r.mean_timing_excess > 0,
              f"mean excess {r.mean_timing_excess:.2%} at {r.mean_exposure:.0%} exposure" if traded else no_trades),
        Check(f"max drawdown within {policy.max_drawdown_limit:.0%} (placeholder: set your own limit)",
              traded and r.oos_max_drawdown <= policy.max_drawdown_limit,
              f"{r.oos_max_drawdown:.2%}" if traded else no_trades),
    ]
    nt = r.null_test
    if nt is None:
        checks.append(Check("permutation test run: result beats luck", False,
                            "not run: selection luck is unmeasured (use evaluate)"))
    elif (problem := null_test_problem(r)) is not None:
        checks.append(Check("permutation test is valid", False, problem))
    else:
        checks.append(Check(f"beats the permutation null (p <= {policy.max_p_value})",
                            nt.p_value <= policy.max_p_value, f"p = {nt.p_value:.3f} from {nt.n} reshuffles"))
    trials = None if r.ledger is None else r.ledger.trials_for(r)
    if trials is None:
        checks.append(Check("experiments on this data are counted", False,
                            "no ledger attached" if r.ledger is None else "this experiment is not recorded in it"))
    elif nt is None:
        checks.append(Check("experiment-adjusted p-value", False, "needs a permutation p-value first"))
    else:
        adjusted = min(Decimal(1), nt.p_value * trials)
        checks.append(Check(f"p adjusted for {trials} experiments <= {policy.max_p_value}",
                            adjusted <= policy.max_p_value, f"Bonferroni {adjusted:.3f}"))
    if r.distinct_param_share is not None:
        checks.append(Check(f"parameters stable (at most {policy.max_distinct_param_share:.0%} distinct)",
                            r.distinct_param_share <= policy.max_distinct_param_share,
                            f"{r.distinct_param_share:.0%} distinct", required=False))
    if r.in_sample_gap is not None:
        checks.append(Check("in-sample gap small (at most 5 points)", r.in_sample_gap <= Decimal("0.05"),
                            f"{r.in_sample_gap:.2%}", required=False))
    return tuple(checks)


def _params_text(params: dict | None) -> str:
    return "(cash)" if params is None else ", ".join(f"{k}={v}" for k, v in params.items())


def _pairs(values: Mapping) -> str:
    return ", ".join(f"{k}={v}" for k, v in values.items())


def render_markdown(r: WalkForwardReport) -> str:
    c, out = r.config, []
    if r.synthetic:
        out += ["> **SYNTHETIC DATA. NOT EVIDENCE.** This run exercises the harness only; no number below says",
                "> anything about a strategy.", ""]
    halts = sum(f.halts for f in r.folds)
    out += ["# Walk-forward report", "", "## What was run", "",
            f"- Capital per fold: {c.capital}; warm-up {c.warmup} bars; train {c.train_len}, test {c.test_len}, "
            f"step {c.step or c.test_len}, embargo {c.embargo}, {'anchored' if c.anchored else 'rolling'} window",
            f"- Parameter grid: {r.grid} -> **{r.valid_candidates} valid combinations** "
            f"({r.invalid_candidates} invalid skipped) x {len(r.folds)} folds = **{r.total_trials} trials**",
            f"- Objective: {r.objective_name}",
            f"- Data: sources {', '.join(r.sources)}; fingerprint `{r.data_fingerprint[:12]}`; "
            + "; ".join(f"{s} {a[:10]} to {b[:10]}" for s, (a, b) in r.coverage.items()),
            f"- Cost and fill assumptions: {_pairs(r.sim_description)}",
            "- Risk limits: " + _pairs({k: v for k, v in r.risk_description.items() if k != 'calendar'}),
            "- Universe: " + ("**no Shariah snapshot enforced**" if r.universe is None else
                              f"**snapshot NOT verified** ({r.universe_problem})" if r.universe_problem else
                              f"snapshot of {r.universe.snapshot_date} (sha256 `{r.universe.sha256[:12]}`, "
                              f"{len(r.universe.tickers)} symbols); using today's list on past data is a bias"),
            f"- Strategy: {r.strategy_id or '(no id)'}, version {r.strategy_version or '(none)'}",
            "- Experiment id: " + (f"**unidentified** ({r.identity_problem})" if r.experiment_id is None
                                   else f"`{r.experiment_id[:12]}`"),
            "- Every result is net of the simulator's costs, including a costed liquidation at each fold end."]
    out += [f"- {n}" for n in r.notes]
    out += ["", "## Data warnings", ""]
    if not r.validated:
        out.append("- **The data was NOT validated.**")
    if r.data_warnings:
        out.append("- Acknowledged by the caller:" if r.warnings_acknowledged else
                   "- **NOT acknowledged** (after reading them, pass "
                   f"`acknowledge_warnings=\"{r.warnings_digest}\"`):")
        out += [f"  - {w}" for w in r.data_warnings]
    elif r.validated:
        out.append("- none")
    out += ["", "## Out-of-sample summary", "",
            f"- Stitched out-of-sample return: **{r.oos_total_return:.2%}**, max drawdown **{r.oos_max_drawdown:.2%}**",
            f"- With the daily-loss halt left on instead of reset each morning: {r.oos_total_return_manual_stop:.2%} "
            f"({halts} halt(s) in the reset run)",
            f"- Mean fold return {r.mean_oos_return:.2%}; profitable in {r.positive_fold_share:.0%} of folds; "
            f"{r.filled_orders} filled orders ({r.oos_fills} fills); mean exposure {r.mean_exposure:.0%}",
            f"- **Against each symbol's own buy & hold at the same exposure to it, net of costs: mean excess "
            f"{r.mean_timing_excess:.2%}**",
            f"- For context only, fully invested gross buy & hold per fold: "
            f"{sum((f.benchmark for f in r.folds), ZERO) / len(r.folds):.2%} "
            f"(strategy minus that: {r.mean_excess_vs_benchmark:.2%})"]
    if unjudged := sum(f.unjudged for f in r.folds):
        out.append(f"- **The loss limit could not be judged on {unjudged} out-of-sample step(s)** "
                   "(a held symbol had no current price)")
    if r.in_sample_gap is not None:
        out.append(f"- In-sample vs out-of-sample, per bar over one test window: gap **{r.in_sample_gap:.2%}** "
                   f"(large positive = overfitting)")
    if r.distinct_param_share is not None:
        out.append(f"- Parameter stability: {r.distinct_param_share:.0%} of folds chose a different set "
                   f"(lower is more stable)")
    out += ["", "## Folds", "",
            "| # | test window | chosen params | train score | OOS ret | exposure | matched B&H | excess | "
            "halt-on ret | orders | rejected | halts |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in r.folds:
        score = f"{f.train_score:.4f}" if f.train_score is not None else "-"
        orders = f.test_metrics.n_filled_orders if f.test_metrics else 0
        out.append(f"| {f.fold.index} | {f.test_window[0][:10]} to {f.test_window[1][:10]} | "
                   f"{_params_text(f.params)} | {score} | {f.oos_return:.2%} | {f.exposure:.0%} | "
                   f"{f.matched_benchmark:.2%} | {f.timing_excess:.2%} | {f.oos_return_manual_stop:.2%} | "
                   f"{orders} | {f.rejections} | {f.halts} |")
    flagged = [(f.fold.index, flag) for f in r.folds for flag in f.flags]
    if flagged:
        out += ["", "### Caveats by fold", ""] + [f"- fold {i}: {flag}" for i, flag in flagged]
    out += ["", "## Is it more than luck? (multiple testing)", ""]
    nt = r.null_test
    if nt is None:
        out.append("- **Permutation test: NOT RUN.** Nothing here says how often luck alone would produce this.")
    else:
        parts = "; ".join(f"{m}: p = {p:.3f}" for m, p, _ in nt.components)
        out += [f"- **Permutation test** ({nt.n} reshuffles per method, method(s) {nt.block}): statistic "
                f"*{nt.statistic}*, observed **{nt.observed:.2%}**; null mean {nt.null_mean:.2%}, null 95th "
                f"percentile {nt.null_p95:.2%}; **p = {nt.p_value:.3f}** (the worst method"
                f"{': ' + parts if len(nt.components) > 1 else ''}).",
                "- What it can detect depends on the method: 'bar' and 'day' shuffles destroy structure between "
                "blocks ('day' keeps each session's path); 'within_day' destroys structure inside sessions. "
                "Volatility-timing counts as structure. A small p says nothing about future results."]
        if nt.independent:
            out.append("- **Symbols were shuffled independently** (`allow_independent`).")
        if (problem := null_test_problem(r)) is not None:
            out.append(f"- **This permutation result does not count:** {problem}.")
    trials = None if r.ledger is None else r.ledger.trials_for(r)
    if trials is None:
        out.append("- **Experiment ledger: " + ("none attached" if r.ledger is None else "not recorded")
                   + ".** The number of experiments tried on this data is unknown.")
    else:
        adjusted = "n/a (no permutation p-value)" if nt is None else f"**{min(Decimal(1), nt.p_value * trials):.3f}**"
        out.append(f"- **Experiment ledger:** {trials} distinct experiment{'' if trials == 1 else 's'} recorded on "
                   f"overlapping data ({r.ledger.total_experiments()} in the ledger altogether). Bonferroni-adjusted "
                   f"p: {adjusted}. The count is only as complete as the ledger.")
    out += ["", "## Evidence checklist", "",
            "Pass/fail per condition against the policy below. This is **not a recommendation**; whether the "
            "evidence suffices is the operator's decision (P5 gate 1).", "", "| condition | result | detail |",
            "|---|---|---|"]
    checks = r.checks
    for k in checks:
        out.append(f"| {k.name}{'' if k.required else ' (info)'} | {'PASS' if k.passed else 'FAIL'} | {k.detail} |")
    required = [k for k in checks if k.required]
    out += ["", f"**{sum(k.passed for k in required)} of {len(required)} required checks passed.**"
            + (" Synthetic data: disregard." if r.synthetic else "")]
    return "\n".join(out) + "\n"


def write_report(report: WalkForwardReport, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.to_markdown(), encoding="utf-8")
    return path


def valid_candidates(strategy_factory: Callable[..., Strategy], param_grid: Mapping[str, Sequence]
                     ) -> tuple[dict, list[tuple[dict, Strategy]], int]:
    """Materialise the grid (generators are consumed only once) and build one instance per valid combination.
    Returns (grid, [(params, instance)], number of invalid combinations)."""
    grid = {k: list(v) for k, v in param_grid.items()}
    out, invalid = [], 0
    for combo in itertools.product(*grid.values()):
        params = dict(zip(grid, combo, strict=True))
        try:
            first = strategy_factory(**params)
        except ValueError:
            invalid += 1
            continue
        if strategy_factory(**params) is first:
            raise ValueError("strategy_factory returned the same object twice: it must build a fresh strategy "
                             "for every run, or state leaks between folds")
        out.append((params, strategy_factory(**params)))
    if not out:
        raise ValueError("the parameter grid has no valid combination")
    return grid, out, invalid


def identify_experiment(series: Mapping[str, BarSeries], candidates: Sequence[tuple[dict, Strategy]], grid: Mapping,
                        config: WalkForwardConfig, objective: Objective, sim: SimBroker, risk: RiskConfig,
                        strategy_id: str | None, strategy_version: str | None,
                        guard: str = DEFAULT_GUARD) -> tuple[str | None, str | None]:
    """(experiment id, None), or (None, why it cannot be identified). ``guard`` is the guard the replays run through: a
    result is the guard's too, so its name is part of the identity."""
    if not all(isinstance(v, str) and v.strip() for v in (strategy_id, strategy_version)):
        return None, "no strategy id and version given"
    described = describe_objective(objective)
    if described is None:
        return None, "the objective cannot be identified: use a named module-level objective function"
    try:
        return experiment_id({
            "strategy": [strategy_id, strategy_version],
            "candidates": [[describe_value(params), describe_strategy(instance)] for params, instance in candidates],
            "grid": describe_value(grid), "config": describe_value(repr(config)), "objective": described,
            "sim": describe_simulator(sim), "risk": describe_risk(risk), "data": data_fingerprint(series),
            "guard": guard,
        }), None
    except Unidentifiable as e:
        return None, str(e)


def _result_digest(folds: Sequence[FoldResult], stitched: Sequence[Decimal], stopped: Sequence[Decimal]) -> str:
    rows = [(f.fold.index, repr(f.params), str(f.train_score), repr(f.train_metrics), repr(f.test_metrics),
             str(f.exposure), str(f.matched_benchmark), f.rejections, f.halts, f.unjudged) for f in folds]
    text = repr((rows, [str(v) for v in stitched], [str(v) for v in stopped]))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_walk_forward(series: Mapping[str, BarSeries], strategy_factory: Callable[..., Strategy],
                     param_grid: Mapping[str, Sequence], *,
                     sim_factory: Callable[[Decimal], SimBroker],
                     risk_factory: Callable[[Sequence[str], Decimal], RiskConfig],
                     config: WalkForwardConfig, policy: EvidencePolicy = EvidencePolicy(),
                     objective: Objective = total_return_objective, allow_synthetic: bool = False,
                     universe: UniverseSnapshot | None = None, acknowledge_warnings: str | None = None,
                     notes: Sequence[str] = (), validate: bool = True, strategy_id: str | None = None,
                     strategy_version: str | None = None) -> WalkForwardReport:
    """Run the walk-forward evaluation. ``strategy_factory(**params)`` must return a FRESH strategy each
    call; combinations for which it raises ValueError are skipped and counted as invalid. With ``universe``,
    symbols outside the snapshot are refused. ``validate=False`` is recorded and fails the checklist.
    ``acknowledge_warnings`` takes the digest an earlier report showed next to the data warnings. Without
    ``strategy_id`` and ``strategy_version`` the experiment is unidentified and cannot be recorded."""
    if isinstance(acknowledge_warnings, bool):
        raise TypeError("acknowledge_warnings takes the digest shown in the report, not True or False")
    if not series:
        raise ReplayDataError("no series")
    synthetic = any(s.is_synthetic for s in series.values())
    if synthetic and not allow_synthetic:
        raise ReplayDataError("synthetic data refused (pass allow_synthetic=True to exercise the harness, "
                              "never to claim results)")
    symbols = list(series)
    probe = sim_factory(config.capital)
    risk = risk_factory(symbols, config.capital)
    if universe is not None:
        outside = sorted((set(series) | set(risk.universe)) - universe.tickers)
        if outside:
            raise ReplayDataError(f"not on the universe snapshot of {universe.snapshot_date}: {', '.join(outside)}")
    warnings: list[str] = []
    for sym, s in series.items() if validate else ():  # validate the FULL data once; slices skip re-validation
        report = validate_series(s, risk.calendar, require_volume=probe.requires_volume)
        if not report.ok:
            raise ReplayDataError(f"{sym}: {report.errors[0].kind} at {report.errors[0].ts}: "
                                  f"{report.errors[0].detail}")
        warnings += [f"{sym} {i.kind}{'' if i.ts is None else ' at ' + i.ts}: {i.detail}" for i in report.warnings]
    warnings += coverage_warnings(series)

    stamps = sorted({b.ts for s in series.values() for b in s.bars})
    folds = make_folds(len(stamps), warmup=config.warmup, train_len=config.train_len, test_len=config.test_len,
                       step=config.step, embargo=config.embargo, anchored=config.anchored)
    grid, candidates, invalid = valid_candidates(strategy_factory, param_grid)
    identity, identity_problem = identify_experiment(series, candidates, grid, config, objective, probe, risk,
                                                     strategy_id, strategy_version)
    fingerprint = data_fingerprint(series)
    digest = hashlib.sha256("\n".join([fingerprint, *warnings]).encode("utf-8")).hexdigest()[:16]

    def window(first: int, end: int) -> dict[str, BarSeries]:
        end_ts = stamps[end] if end < len(stamps) else None
        return {s: slice_series(ser, stamps[first], end_ts) for s, ser in series.items()}

    def replay(first: int, trade_start: int, end: int, params: dict, auto_reset: bool = True
               ) -> tuple[Metrics, list, ReplayResult, SimBroker]:
        sim = sim_factory(config.capital)
        result = run_replay(window(first, end), strategy_factory(**params), sim,
                            risk_factory(symbols, config.capital), allow_synthetic=allow_synthetic,
                            auto_reset_daily_loss_halt=auto_reset, trade_from=stamps[trade_start], validate=False,
                            use_guard=DEFAULT_GUARD)
        curve = list(result.equity_curve)
        curve[-1] = (curve[-1][0], sim.liquidation_value(result.final_marks))   # cost of getting out
        return compute_metrics(result.start_equity, curve, result.fills), curve, result, sim

    slip = probe.slippage_fraction
    results: list[FoldResult] = []
    stitched: list[Decimal] = [config.capital]
    stopped: list[Decimal] = [config.capital]
    running = running_stopped = config.capital
    for fold in folds:
        scored = []
        for params, _ in candidates:
            m = replay(fold.train_start - config.warmup, fold.train_start, fold.train_end, params)[0]
            scored.append((params, objective(m), m, m.n_filled_orders >= config.min_fills))
        eligible = [x for x in scored if x[3]]
        test_slice = window(fold.test_start, fold.test_end)
        traded_bars = {s: b for s, b in test_slice.items() if b.bars}
        bench = benchmark_return(traded_bars) if traded_bars else ZERO
        train_w = (stamps[fold.train_start], stamps[fold.train_end - 1])
        test_w = (stamps[fold.test_start], stamps[fold.test_end - 1])
        if not eligible:
            results.append(FoldResult(fold, train_w, test_w, None, None, None, 0, None, ZERO, bench, 0, 0,
                                      ZERO, ZERO, ZERO))
            stitched.append(running)                              # stayed in cash: flat
            stopped.append(running_stopped)
            continue
        params, score, train_m, _ = max(eligible, key=lambda x: x[1])   # first of any ties: deterministic
        first = fold.test_start - config.warmup
        test_m, curve, test_result, sim = replay(first, fold.test_start, fold.test_end, params)
        stop_m = replay(first, fold.test_start, fold.test_end, params, auto_reset=False)[0]
        exposure = (sum((e for _, e in test_result.exposure_curve), ZERO) / len(test_result.exposure_curve))
        held = test_result.symbol_exposure_curve
        matched = ZERO                      # each symbol's OWN buy & hold, weighted by the exposure to that symbol
        for sym, bars in traded_bars.items():
            weight = sum((e.get(sym, ZERO) for _, e in held), ZERO) / len(held)
            matched += weight * ((1 + benchmark_return({sym: bars})) * (1 - slip) / (1 + slip) - 1)  # no commission
        unsellable = tuple(sim.positions_over_volume_cap())
        flags = tuple(test_result.warnings) + tuple(f"liquidation exceeds the volume cap: {p}" for p in unsellable)
        stitched += [running * value / config.capital for _, value in curve]
        running = stitched[-1]
        running_stopped *= 1 + stop_m.total_return
        stopped.append(running_stopped)
        results.append(FoldResult(fold, train_w, test_w, params, score, train_m, len(eligible), test_m,
                                  test_m.total_return, bench, len(test_result.rejections), len(test_result.halts),
                                  exposure, matched, stop_m.total_return, flags, len(test_result.unjudged),
                                  unsellable))

    return WalkForwardReport(
        config=config, policy=policy, grid=grid, folds=tuple(results), valid_candidates=len(candidates),
        invalid_candidates=invalid, stitched=tuple(stitched), stitched_manual_stop=tuple(stopped),
        synthetic=synthetic, notes=tuple(notes), objective_name=getattr(objective, "__name__", "unnamed"),
        costs_modelled=probe.has_costs, validated=validate, data_fingerprint=fingerprint,
        sources=tuple(sorted({s.source for s in series.values()})), coverage=coverage(series),
        sim_description=probe.describe(), risk_description=describe_risk(risk), experiment_id=identity,
        data_warnings=tuple(warnings), warnings_acknowledged=acknowledge_warnings == digest, universe=universe,
        universe_problem=None if universe is None else verify_snapshot(universe), strategy_id=strategy_id,
        strategy_version=strategy_version, identity_problem=identity_problem,
        result_digest=_result_digest(results, stitched, stopped), warnings_digest=digest,
        acknowledgement=acknowledge_warnings, null_methods=required_methods(series),
        daily_data=all(s.timeframe is Timeframe.D1 for s in series.values()))
