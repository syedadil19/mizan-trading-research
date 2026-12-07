import pytest

from mizan.data import universe
from mizan.data.universe import load_universe, tickers, tradable


def write(tmp_path, text):
    p = tmp_path / "u.csv"
    p.write_text(text, encoding="utf-8-sig")  # BOM, as in the real export
    return p


def test_loads_bom_csv_and_uppercases(tmp_path):
    p = write(tmp_path, "ticker,company,market\nnvda,NVIDIA,US\nAAPL,Apple,US\n")
    assert [e.ticker for e in load_universe(p)] == ["NVDA", "AAPL"]


@pytest.mark.parametrize("body", [
    "ticker,company,market\n,Blank,US\n",
    "ticker,company,market\nBRK.B,Berkshire,US\n",
    "ticker,company,market\nNVDA,A,US\nNVDA,B,US\n",
    "ticker,company\nNVDA,A\n",
])
def test_bad_snapshot_fails_loudly(tmp_path, body):
    with pytest.raises(ValueError):
        load_universe(write(tmp_path, body))


def test_tradable_only_if_on_list(tmp_path):
    u = tickers(write(tmp_path, "ticker,company,market\nNVDA,N,US\n"))
    assert tradable("NVDA", u) and not tradable("TSLA", u)


def test_checked_in_fixture_loads_so_the_loader_is_always_covered():
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "universe_sample.csv"
    assert sorted(tickers(fixture)) == ["AAPL", "MSFT", "NVDA"]   # works even though the real CSV is git-ignored


def test_real_snapshot_if_present():
    if not universe.DEFAULT_PATH.exists():
        pytest.skip("snapshot not present")
    u = tickers()
    assert len(u) > 100 and {"NVDA", "AAPL", "MSFT"} <= u
