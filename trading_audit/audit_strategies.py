"""Statistical audit of the Crypto Paper Lab. It reads paper results only and never trades.

    python audit_strategies.py                                              the saved five-year backtest
    python audit_strategies.py --live equity_live.json                      plus the go/no-go test on paper results
    python audit_strategies.py --history equity_backtest.json --out audit   writes audit.md and audit.json

Files: the lab's own equity JSON ({"rows": [{"t": "2026-12-02T07:00Z", "trend": 20.0, ...}]}) or a CSV with a date
column and one column of account values per strategy. Hourly values become one value per UTC day.

What it works out
  Sharpe, Sortino   yearly, 365 days, over cash at --cash-rate (0 by default, like the lab's dashboard)
  Maximum drawdown  the largest fall from a peak, on daily values
  95% ranges        10,000 stationary-bootstrap resamples, which keep runs of good and bad days together.
                    In simulations they held the truth about 93% of the time (worst drop: about 85%)
  SPRT              Wald's sequential test. It looks at the paper results every day and stops as soon as they are
                    clear either way: GO, NO-GO, or KEEP TESTING. Looking daily is built into its error rates.

A GO means "this is unlikely to be luck", not "this will make money". Not financial advice. Needs numpy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

YEAR = 365
BENCHMARK = "Hold Bitcoin"
# The daily swing is estimated from past data, which raises false GOs by up to a third when calm and wild spells
# alternate (measured in check_audit.py). Aiming a quarter lower keeps the promised rate.
SWING_MARGIN = .75
FIVE = {"trend": "Trend Rider", "trend_vt": "Calm Trend", "breakout": "Breakout Hunter", "rotation": "Strongest Coin", "hold_btc": BENCHMARK}
OTHERS = {"copy": "Top Trader Copy", "donch": "Hourly Breakout", "ema": "Hourly Trend", "dip": "Dip Scalper", "hold_all": "Hold BTC+ETH+SOL"}
NAMES = FIVE | OTHERS


# ---------------------------------------------------------------- data
def load(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Days, and each strategy's last account value on each day."""
    text = path.read_text(encoding="utf-8-sig")
    rows = json.loads(text)["rows"] if path.suffix.lower() == ".json" else list(csv.DictReader(text.splitlines()))
    if not rows:
        raise ValueError(f"{path.name} has no rows")
    when = next((k for k in rows[0] if k.lower() in ("t", "date", "day", "time", "timestamp")), None)
    if when is None:
        raise ValueError(f"{path.name} needs a date column named t or date")

    def moment(s):
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)
    stamped = sorted(((moment(r[when]), r) for r in rows), key=lambda x: x[0])
    last = {t.date(): r for t, r in stamped}
    if stamped[0][0].hour or len(last) < len(stamped):            # intraday data: keep the opening value as the starting point
        last = {None: stamped[0][1]} | last
    days = [d for d in last if d]
    if (days[-1] - days[0]).days != len(days) - 1:
        raise ValueError(f"{path.name} is missing days between {days[0]} and {days[-1]}")
    out = {}
    for key in rows[0]:
        if key == when or key.lower() in ("day", "date"):
            continue
        try:
            v = np.array([float(r[key]) for r in last.values()])
        except (TypeError, ValueError, KeyError):
            raise ValueError(f"{path.name}: column {key} has a blank or a value that is not a number") from None
        if (v <= 0).any() or not np.isfinite(v).all():
            raise ValueError(f"{path.name}: column {key} has a value of zero or less")
        out[NAMES.get(key, key)] = v
    return [str(d) for d in days], out


def returns(values: np.ndarray) -> np.ndarray:
    return values[1:] / values[:-1] - 1


# ---------------------------------------------------------------- measures; each works on the last axis
def sharpe(r, cash=0.0):
    x = r - cash
    sd = x.std(-1, ddof=1)
    return np.divide(x.mean(-1), sd, out=np.zeros_like(sd), where=sd > 1e-12) * math.sqrt(YEAR)


def sortino(r, cash=0.0):
    x = r - cash
    down = np.sqrt((np.minimum(x, 0) ** 2).mean(-1))              # over all days, not only the losing ones
    return np.divide(x.mean(-1), down, out=np.zeros_like(down), where=down > 1e-12) * math.sqrt(YEAR)


def max_drawdown(r):
    curve = np.cumsum(np.log1p(r), -1)
    peak = np.maximum(np.maximum.accumulate(curve, -1), 0)        # the starting value counts as a peak
    return np.expm1((curve - peak).min(-1))


def yearly_growth(r):
    return np.expm1(np.log1p(r).mean(-1) * YEAR)


def bootstrap_index(n: int, times: int, block: float, rng) -> np.ndarray:
    """Stationary bootstrap (Politis and Romano, 1994): blocks of random length, `block` days on average."""
    new = rng.random((times, n), dtype=np.float32) < 1 / block
    new[:, 0] = True
    day = np.arange(n)
    began = np.maximum.accumulate(np.where(new, day, 0), axis=1)
    start = np.take_along_axis(rng.integers(0, n, (times, n)), began, axis=1)
    return (start + day - began) % n


def block_length(n: int) -> float:
    return max(2.0, min(20.0, n ** (1 / 3) * 1.5))


def bootstrap(series: dict[str, np.ndarray], measures: dict, times=10_000, block=None, seed=0) -> dict[str, dict[str, np.ndarray]]:
    """Every strategy is resampled on the same days, so differences between them can be compared."""
    n = len(next(iter(series.values())))
    rng, out = np.random.default_rng(seed), {k: {m: [] for m in measures} for k in series}
    left = times
    while left:
        b = min(left, max(1, 1_000_000 // n))
        idx = bootstrap_index(n, b, block or block_length(n), rng)
        for k, r in series.items():
            for m, f in measures.items():
                out[k][m].append(f(r[idx]))
        left -= b
    return {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in out.items()}


def middle95(x) -> tuple[float, float]:
    return tuple(float(v) for v in np.percentile(x, [2.5, 97.5]))


# ---------------------------------------------------------------- sequential test
@dataclass(frozen=True)
class SPRT:
    """Is the true yearly Sharpe ratio 0 (no edge) or at least `target`?

    alpha: chance of GO when there is no edge.  beta: chance of NO-GO when the edge is `target`.
    """
    target: float = 1.0
    alpha: float = .05
    beta: float = .20

    @property
    def step(self) -> float:
        return self.target / math.sqrt(YEAR)

    @property
    def go(self) -> float:
        return math.log((1 - self.beta) / self.alpha)

    @property
    def stop(self) -> float:
        return math.log(self.beta / (1 - self.alpha))

    def path(self, r: np.ndarray, daily_sd: float) -> np.ndarray:
        """Running log-likelihood ratio. daily_sd must come from earlier data, not from the results being tested."""
        return np.cumsum(self.step * np.asarray(r) / daily_sd - self.step ** 2 / 2, axis=-1)

    def decide(self, r: np.ndarray, daily_sd: float) -> dict:
        p = self.path(r, daily_sd)
        hit = np.flatnonzero((p >= self.go) | (p <= self.stop))
        end = int(hit[0]) if len(hit) else None
        verdict = "KEEP TESTING" if end is None else "GO" if p[end] >= self.go else "NO-GO"
        return {"verdict": verdict, "day_decided": None if end is None else end + 1, "days": len(p),
                "score": float(p[-1] if end is None else p[end]) if len(p) else 0.0, "go_at": self.go, "stop_at": self.stop}

    def average_days(self, true_sharpe: float) -> float:
        """Wald's estimate of the average test length. Real tests run slightly longer."""
        drift = self.step * true_sharpe / math.sqrt(YEAR) - self.step ** 2 / 2
        if abs(drift) < 1e-12:
            return -self.go * self.stop / self.step ** 2
        h = 1 - 2 * true_sharpe / self.target
        reach = (1 - math.exp(self.stop * h)) / (math.exp(self.go * h) - math.exp(self.stop * h))
        return (reach * self.go + (1 - reach) * self.stop) / drift

    def fixed_days(self) -> float:
        """Days needed by an ordinary test that looks once, at the end."""
        return ((_z(1 - self.alpha) + _z(1 - self.beta)) / self.step) ** 2


def _z(p: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(p)


# ---------------------------------------------------------------- audit
def audit(history: dict[str, np.ndarray], live: dict[str, np.ndarray] | None, chosen: list[str], cash_rate=0.0, target=1.0,
          alpha=.05, beta=.20, times=10_000, seed=0) -> dict:
    cash = (1 + cash_rate) ** (1 / YEAR) - 1
    rs = {k: returns(history[k]) for k in chosen}
    measures = {"sharpe": lambda r: sharpe(r, cash), "sortino": lambda r: sortino(r, cash), "max_drawdown": max_drawdown, "yearly_growth": yearly_growth}
    boot = bootstrap(rs, measures, times, seed=seed)
    contenders = [k for k in chosen if k != BENCHMARK]
    # Several strategies are tested at once, so the allowed false-GO rate is shared between them (Bonferroni).
    test = SPRT(target, SWING_MARGIN * alpha / max(len(contenders), 1), beta)
    out = {"days": len(next(iter(rs.values()))), "test": {"target_sharpe": target, "alpha_each": test.alpha, "alpha_all": alpha, "beta": beta,
                                                          "go_at": test.go, "stop_at": test.stop}, "strategies": {}}
    for k in chosen:
        row = {m: {"value": float(f(rs[k])), "low": middle95(boot[k][m])[0], "high": middle95(boot[k][m])[1]} for m, f in measures.items()}
        if k != BENCHMARK and BENCHMARK in rs:
            gap = boot[k]["sharpe"] - boot[BENCHMARK]["sharpe"]
            low, high = middle95(gap)
            row["sharpe_minus_bitcoin"] = {"value": row["sharpe"]["value"] - float(sharpe(rs[BENCHMARK], cash)), "low": low, "high": high}
        if live is not None:
            if k in live and len(live[k]) > 1:
                x = returns(live[k])
                row["live"] = {"return": float(live[k][-1] / live[k][0] - 1), "days": len(x), "max_drawdown": float(max_drawdown(x)),
                               "days_in_market": int((np.abs(x) > 1e-9).sum())}
                if k != BENCHMARK:
                    row["live"]["beats_cash"] = test.decide(x - cash, float(rs[k].std(ddof=1)))
            else:
                row["live"] = None
        out["strategies"][k] = row
    return out


def years(days: float) -> str:
    return f"{days / YEAR:.1f} years" if days >= YEAR else f"{days / 30.4:.0f} months" if days >= 60 else f"{days:.0f} days"


def report(a: dict, days: list[str], live_days: list[str] | None, missing_five: list[str]) -> str:
    t = a["test"]
    o = ["# Crypto Paper Lab audit", "", f"History: {days[0]} to {days[-1]}, {a['days']:,} daily returns. Ranges are 95% bootstrap ranges.", "",
         "| Strategy | Sharpe | Sortino | Worst drop | Growth a year | Sharpe above Bitcoin |", "|---|---|---|---|---|---|"]
    num = lambda x: f"{x['value']:.2f} ({x['low']:.2f} to {x['high']:.2f})"                                    # noqa: E731
    pct = lambda x: f"{x['value']:.0%} ({x['low']:.0%} to {x['high']:.0%})"                                    # noqa: E731
    for k, r in a["strategies"].items():
        o.append(f"| {k} | {num(r['sharpe'])} | {num(r['sortino'])} | {pct(r['max_drawdown'])} | {pct(r['yearly_growth'])} | "
                 f"{num(r['sharpe_minus_bitcoin']) if 'sharpe_minus_bitcoin' in r else 'the benchmark'} |")
    sure = [k for k, r in a["strategies"].items() if r["sharpe"]["low"] > 0]
    ahead = [k for k, r in a["strategies"].items() if r.get("sharpe_minus_bitcoin", {"low": -1})["low"] > 0]
    o += ["", f"- Clearly better than cash (whole Sharpe range above 0): {', '.join(sure) or 'none'}.",
          f"- Clearly better than holding Bitcoin: {', '.join(ahead) or 'none'}.",
          "- The worst-drop range is a rough guide to another stretch of the same length. In simulations it held about 85% of the time, not 95%."]
    test = SPRT(t["target_sharpe"], t["alpha_each"], t["beta"])
    o += ["", "## How long the paper test needs", "",
          f"GO when the score reaches {t['go_at']:.2f}, NO-GO when it falls to {t['stop_at']:.2f}. The test asks whether a strategy's true Sharpe is 0 or "
          f"{t['target_sharpe']:g}. At most {t['alpha_all']:.0%} chance of any false GO across the strategies, and {t['beta']:.0%} of missing an edge that size.", "",
          "| If the true Sharpe is | Average time to a decision |", "|---|---|"]
    o += [f"| {s:g} | {years(test.average_days(s))} |" for s in (0, .5, 1, 2, 3)]
    half = test.fixed_days() ** .5 * t["target_sharpe"] / (YEAR / 2) ** .5
    o += ["", f"A test that looks only once, at the end, would need {years(test.fixed_days())}. "
          f"Six months of results could reliably confirm only a true Sharpe of about {half:.1f} or more."]
    if live_days:
        o += ["", "## Paper results", "", f"{live_days[0]} to {live_days[-1]}.", "", "| Strategy | Return | Days holding coins | Score | Verdict |", "|---|---|---|---|---|"]
        for k, r in a["strategies"].items():
            v = r["live"]
            if v is None:
                o.append(f"| {k} | not in the paper test | | | NO DATA |")
            elif "beats_cash" in v:
                o.append(f"| {k} | {v['return']:+.1%} | {v['days_in_market']} of {v['days']} | {v['beats_cash']['score']:.2f} | {v['beats_cash']['verdict']} |")
            else:
                o.append(f"| {k} | {v['return']:+.1%} | {v['days_in_market']} of {v['days']} | | the benchmark |")
    if missing_five:
        o += ["", f"Not in the history file: {', '.join(missing_five)}."]
    o += ["", "If this history helped choose the strategies, its numbers flatter them. A GO means the result is unlikely to be luck. "
          "It does not promise a profit, and this is not financial advice."]
    return "\n".join(o) + "\n"


def main(argv=None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", type=Path, default=here / "data" / "backtest_2022_2026.json")
    ap.add_argument("--live", type=Path)
    ap.add_argument("--strategies", help="comma-separated names or column keys (default: the five in the plan)")
    ap.add_argument("--target-sharpe", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=.05)
    ap.add_argument("--beta", type=float, default=.20)
    ap.add_argument("--cash-rate", type=float, default=0.0, help="yearly interest on cash, such as 0.04")
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--out", type=Path, help="folder for audit.md and audit.json")
    a = ap.parse_args(argv)
    if not (0 < a.alpha < .5 and 0 < a.beta < .5 and a.target_sharpe > 0):
        ap.error("alpha and beta must be between 0 and 0.5, and the target Sharpe above 0")
    try:
        days, history = load(a.history)
        live_days, live = load(a.live) if a.live else (None, None)
        want = [NAMES.get(s.strip(), s.strip()) for s in a.strategies.split(",")] if a.strategies else list(FIVE.values())
        missing = [s for s in want if s not in history]
        if len(missing) == len(want) or a.strategies and missing:
            raise ValueError(f"{a.history.name} has no: {', '.join(missing)}. It has: {', '.join(history)}")
        result = audit(history, live, [s for s in want if s in history], a.cash_rate, a.target_sharpe, a.alpha, a.beta, a.resamples)
    except (OSError, ValueError, KeyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    text = report(result, days, live_days, missing)
    print(text)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "audit.md").write_text(text, encoding="utf-8")
        (a.out / "audit.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
