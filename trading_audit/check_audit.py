"""10,000-trial simulations of the audit's decision rule and ranges, on made-up markets where the truth is known.

    python -m pytest -q -s check_audit.py            (about three minutes)
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_strategies as au  # noqa: E402

TRIALS = 10_000
SD = .035                                                        # a crypto-like daily swing


class Market:
    """Daily returns with a known true Sharpe. calm: normal. jumpy: big surprises. stormy: also quiet and wild spells."""

    def __init__(self, kind, true_sharpe, trials, seed):
        self.kind, self.mu, self.n, self.rng = kind, true_sharpe / math.sqrt(365) * SD, trials, np.random.default_rng(seed)
        self.var = np.ones(trials)
        self.last = self.rng.standard_normal(trials) if kind == "stormy" else None

    def _z(self, shape):
        if self.kind == "calm":
            return self.rng.standard_normal(shape)
        return self.rng.standard_t(5, shape) * math.sqrt(3 / 5)

    def next(self, days):
        if self.kind != "stormy":
            return self.mu + SD * self._z((self.n, days))
        z, out = self._z((days, self.n)), np.empty((days, self.n))
        for d in range(days):                                    # GARCH(1,1), with an average variance of 1
            self.var = .05 + .08 * self.last ** 2 + .87 * self.var
            self.last = out[d] = np.sqrt(self.var) * z[d]
        return np.maximum(self.mu + SD * out.T, -.9)              # a coin cannot fall by more than 100%


def run_sprt(kind, true_sharpe, test, seed, known_sd=True):
    """Runs every trial to its decision. Returns the GO rate and the average number of days."""
    m = Market(kind, true_sharpe, TRIALS, seed)
    sd = np.full((TRIALS, 1), SD) if known_sd else Market(kind, true_sharpe, TRIALS, seed + 999).next(1796).std(1, ddof=1, keepdims=True)
    score, verdict, days, t = np.zeros((TRIALS, 1)), np.zeros(TRIALS, int), np.zeros(TRIALS), 0
    while (verdict == 0).any():
        path = score + test.path(m.next(250), sd)
        out = (path >= test.go) | (path <= test.stop)
        first = np.where(out.any(1), out.argmax(1), -1)
        now = (verdict == 0) & (first >= 0)
        verdict[now] = np.where(path[now, first[now]] >= test.go, 1, -1)
        days[now] = t + first[now] + 1
        score, t = path[:, -1:], t + 250
        assert t < 60_000
    return float((verdict == 1).mean()), float(days.mean())


def rate_noise(p):
    return 3 * math.sqrt(p * (1 - p) / TRIALS)                   # three standard errors


def test_the_rule_the_audit_uses():
    """Four strategies, a stormy market, and a daily swing that is only estimated from the five years before."""
    test = au.SPRT(1.0, au.SWING_MARGIN * .05 / 4, .20)
    go = [run_sprt("stormy", 0, test, s, known_sd=False)[0] for s in (1, 11, 21)]
    found = run_sprt("stormy", 1.0, test, 2, known_sd=False)[0]
    print(f"  the audit's own rule: false GO {np.mean(go):.2%} for each strategy (limit 1.25%), missed {1 - found:.2%} (limit 20%)")
    assert np.mean(go) <= .0125 + rate_noise(.0125) / math.sqrt(3) and 1 - found <= .20 + rate_noise(.20)


@pytest.mark.parametrize("test", [au.SPRT(1.0, .05, .20), au.SPRT(1.0, .0125, .20), au.SPRT(2.0, .05, .10)], ids=str)
def test_sprt_boundaries(test):
    for kind, known in (("calm", True), ("jumpy", True), ("stormy", True)):
        false_go, d0 = run_sprt(kind, 0, test, 1, known)
        found, d1 = run_sprt(kind, test.target, test, 2, known)
        print(f"  target {test.target}, {kind}: false GO {false_go:.2%} (limit {test.alpha:.2%}), "
              f"missed {1 - found:.2%} (limit {test.beta:.0%}), days {d0:.0f}/{d1:.0f} (formula {test.average_days(0):.0f}/{test.average_days(test.target):.0f})")
        assert false_go <= test.alpha + rate_noise(test.alpha)
        assert 1 - found <= test.beta + rate_noise(test.beta)
        if kind == "calm":                                       # not needlessly cautious, and the promised length is honest
            assert false_go > test.alpha * .75 and 1 - found > test.beta * .75
            assert 0 <= d0 / test.average_days(0) - 1 < .12 and 0 <= d1 / test.average_days(test.target) - 1 < .12


def test_looking_daily_at_an_ordinary_test_is_not_safe():
    """Why the SPRT is needed: checking a normal 5% test every day finds 'edges' that are not there."""
    r = Market("calm", 0, 2000, 3).next(730)
    n = np.arange(1, 731)
    z = np.cumsum(r / SD, 1) / np.sqrt(n)
    fooled = float((z[:, 29:] > NormalDist().inv_cdf(.95)).any(1).mean())
    print(f"  ordinary 5% test, looked at daily for two years: false GO {fooled:.0%}")
    assert fooled > .20


def _coverage(args):
    kind, n, trials, seed = args
    true = 1.0
    r = Market(kind, true, trials, seed).next(n)
    fresh = au.max_drawdown(Market(kind, true, trials, seed + 5000).next(n))
    # The true Sortino and yearly growth, from a very long run of the same market.
    big = Market(kind, true, 400, 77).next(5000)
    truth = {"sharpe": true, "sortino": float(big.mean() / math.sqrt((np.minimum(big, 0) ** 2).mean()) * math.sqrt(365)),
             "yearly_growth": float(np.expm1(np.log1p(big).mean() * 365))}
    f = {"sharpe": au.sharpe, "sortino": au.sortino, "yearly_growth": au.yearly_growth, "max_drawdown": au.max_drawdown}
    hits = dict.fromkeys(f, 0)
    for i in range(trials):
        b = au.bootstrap({"x": r[i]}, f, times=400, seed=seed + i)["x"]
        for m in f:
            low, high = au.middle95(b[m])
            hits[m] += low <= (fresh[i] if m == "max_drawdown" else truth[m]) <= high
    return hits


@pytest.mark.parametrize("kind,n,trials", [("calm", 365, TRIALS), ("stormy", 1796, 1000)])
def test_ranges_contain_the_truth(kind, n, trials):
    jobs = [(kind, n, trials // 20, 10_000 * (i + 1)) for i in range(20)]
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(_coverage, jobs))
    cover = {m: sum(p[m] for p in parts) / trials for m in parts[0]}
    print(f"  95% ranges, {kind}, {n} days, {trials:,} trials:", {k: f"{v:.1%}" for k, v in cover.items()})
    slack = 3 * math.sqrt(.05 * .95 / trials)
    for m in ("sharpe", "sortino", "yearly_growth"):
        assert .92 - slack <= cover[m] <= .97 + slack, m
    assert cover["max_drawdown"] > .85


def test_measures_against_hand_calculation():
    r = np.array([.10, -.05, .02, -.10, .04])
    mean = .002
    sd = math.sqrt(sum((x - mean) ** 2 for x in r) / 4)
    assert au.sharpe(r) == pytest.approx(mean / sd * math.sqrt(365))
    assert au.sortino(r) == pytest.approx(mean / math.sqrt((.05 ** 2 + .10 ** 2) / 5) * math.sqrt(365))
    assert au.max_drawdown(r) == pytest.approx(.95 * 1.02 * .90 - 1)
    assert au.max_drawdown(np.array([-.2, .1])) == pytest.approx(-.2)
    assert au.yearly_growth(np.full(365, .001)) == pytest.approx(1.001 ** 365 - 1)
    assert au.sharpe(np.zeros(9)) == 0 and au.sortino(np.zeros(9)) == 0
    assert au.sharpe(r, cash=.002) == pytest.approx(0)


def test_matches_the_lab_dashboard():
    """The dashboard worked these out itself, from unrounded hourly values."""
    _, h = au.load(HERE / "data" / "backtest_2022_2026.json")
    for name, sh, dd in (("Trend Rider", .73, -.3728), ("Calm Trend", .75, -.3095), ("Strongest Coin", .52, -.6636),
                         ("Breakout Hunter", .70, -.3924), ("Hold Bitcoin", .34, -.6738)):
        r = au.returns(h[name])
        assert au.sharpe(r) == pytest.approx(sh, abs=.02) and au.max_drawdown(r) == pytest.approx(dd, abs=.02), name


def test_files_and_command(tmp_path, capsys):
    csv = tmp_path / "h.csv"
    rng = np.random.default_rng(1)
    a, b = 50 * np.cumprod(1 + rng.normal(.001, .02, 400)), 50 * np.cumprod(1 + rng.normal(0, .04, 400))
    dates = np.datetime64("2026-01-01") + np.arange(400)
    csv.write_text("date,trend,hold_btc\n" + "\n".join(f"{d},{x:.4f},{y:.4f}" for d, x, y in zip(dates, a, b)))
    live = tmp_path / "l.json"
    live.write_text(json.dumps({"rows": [{"t": f"2026-12-0{1 + h // 24}T{h % 24:02d}:00Z", "day": h, "trend": 20 + h / 100, "hold_btc": 20} for h in range(7, 72)]}))
    assert au.main(["--history", str(csv), "--live", str(live), "--resamples", "200", "--out", str(tmp_path)]) == 0
    res = json.loads((tmp_path / "audit.json").read_text())["strategies"]
    assert res["Trend Rider"]["live"]["days"] == 3 and res["Trend Rider"]["live"]["return"] == pytest.approx(.64 / 20.07, abs=1e-6)
    assert "Calm Trend" in capsys.readouterr().out                # strategies that are missing are named
    for bad, why in (("date,trend\n2026-01-01,5\n2026-01-03,5\n", "missing days"), ("date,trend\n2026-01-01,5\n2026-01-02,\n", "blank"),
                     ("date,trend\n2026-01-01,5\n2026-01-02,0\n", "zero or less"), ("x,y\n1,2\n", "date column")):
        csv.write_text(bad)
        assert au.main(["--history", str(csv)]) == 1 and why in capsys.readouterr().err
