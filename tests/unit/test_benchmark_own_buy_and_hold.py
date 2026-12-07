"""R1 of advisor review #5: each symbol is compared with its OWN buy and hold (moved out of the first guard's test files,
step 4g)."""
from datetime import date
from decimal import Decimal as D

from helpers_wf import SMALL_CFG, costed_sim, flat_series, risk_factory, scratch_ledger, walk

from mizan.analytics.multiple_testing import run_null_test
from mizan.brokers.base import OrderRequest, OrderType, Side


class SliceBuyer:
    """No timing at all: buys NVDA in five equal slices and holds."""

    def __init__(self, qty):
        self.qty, self.left = qty, 5

    def on_step(self, ctx):
        if not self.left or not len(ctx.history["NVDA"]):
            return []
        self.left -= 1
        return [OrderRequest("NVDA", Side.BUY, OrderType.MARKET, D(self.qty))]


def slice_factory(qty):
    return SliceBuyer(qty)


def two_symbols():
    """NVDA falls through the first training span, then rises in every test window; AAPL goes nowhere."""
    n = SMALL_CFG.warmup + SMALL_CFG.train_len + 3 * SMALL_CFG.test_len
    turn = SMALL_CFG.warmup + SMALL_CFG.train_len
    nvda = [150 - i if i < turn else round((150 - turn) * 1.005 ** (i - turn + 1), 2) for i in range(n)]
    start = date(2026, 3, 2)
    return [flat_series(nvda, "NVDA", start=start), flat_series([100] * n, "AAPL", start=start)]


def test_holding_the_winning_symbol_is_not_counted_as_beating_buy_and_hold():
    data = two_symbols()
    r = walk(data, strategy_factory=slice_factory, param_grid={"qty": [100]}, config=SMALL_CFG)
    assert r.filled_orders >= 5 and all(f.oos_return > 0 for f in r.folds)
    # against an equal-weight mix at the same exposure it looked like skill...
    slip = D("0.0005")
    mixed = [f.oos_return - f.exposure * ((1 + f.benchmark) * (1 - slip) / (1 + slip) - 1) for f in r.folds]
    assert sum(mixed) / len(mixed) > D("0.02")
    # ...against NVDA's own buy and hold at the same exposure it is nothing
    assert r.mean_timing_excess < D("0.001")
    nvda = data[0]
    for f in r.folds:
        window = [b for b in nvda.bars if f.test_window[0] <= b.ts <= f.test_window[1]]
        net = window[-1].close / window[0].open * (1 - slip) / (1 + slip) - 1
        assert abs(f.matched_benchmark - f.exposure * net) < D("1e-20")


def test_that_strategy_no_longer_beats_the_reshuffles():
    data = two_symbols()
    series = {s.symbol: s for s in data}
    r = walk(data, strategy_factory=slice_factory, param_grid={"qty": [100]}, config=SMALL_CFG)
    nt = run_null_test(series, slice_factory, {"qty": [100]}, sim_factory=costed_sim, risk_factory=risk_factory,
                       config=SMALL_CFG, n_permutations=19, observed=r, ledger=scratch_ledger())
    assert nt.p_value > D("0.2")
