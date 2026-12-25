# Crypto Paper Lab audit

History: 2022-01-01 to 2026-12-02, 1,796 daily returns. Ranges are 95% bootstrap ranges.

| Strategy | Sharpe | Sortino | Worst drop | Growth a year | Sharpe above Bitcoin |
|---|---|---|---|---|---|
| Trend Rider | 0.72 (-0.21 to 1.65) | 1.12 (-0.30 to 2.75) | -37% (-76% to -30%) | 23% (-13% to 79%) | 0.37 (-0.41 to 1.18) |
| Calm Trend | 0.75 (-0.21 to 1.68) | 1.17 (-0.30 to 2.85) | -30% (-65% to -24%) | 20% (-10% to 62%) | 0.40 (-0.37 to 1.17) |
| Breakout Hunter | 0.69 (-0.30 to 1.66) | 1.12 (-0.45 to 2.94) | -38% (-72% to -26%) | 19% (-13% to 67%) | 0.34 (-0.51 to 1.21) |
| Strongest Coin | 0.52 (-0.47 to 1.49) | 0.86 (-0.69 to 2.68) | -65% (-94% to -48%) | 15% (-34% to 115%) | 0.17 (-0.73 to 1.05) |
| Hold Bitcoin | 0.35 (-0.58 to 1.32) | 0.51 (-0.80 to 2.06) | -67% (-93% to -42%) | 5% (-35% to 70%) | the benchmark |

- Clearly better than cash (whole Sharpe range above 0): none.
- Clearly better than holding Bitcoin: none.
- The worst-drop range is a rough guide to another stretch of the same length. In simulations it held about 85% of the time, not 95%.

## How long the paper test needs

GO when the score reaches 4.45, NO-GO when it falls to -1.60. The test asks whether a strategy's true Sharpe is 0 or 1. At most 5% chance of any false GO across the strategies, and 20% of missing an edge that size.

| If the true Sharpe is | Average time to a decision |
|---|---|
| 0 | 3.1 years |
| 0.5 | 7.1 years |
| 1 | 6.5 years |
| 2 | 2.9 years |
| 3 | 1.8 years |

A test that looks only once, at the end, would need 10.2 years. Six months of results could reliably confirm only a true Sharpe of about 4.5 or more.

## Paper results

2026-12-02 to 2026-12-21.

| Strategy | Return | Days holding coins | Score | Verdict |
|---|---|---|---|---|
| Trend Rider | +0.0% | 0 of 20 | -0.03 | KEEP TESTING |
| Calm Trend | not in the paper test | | | NO DATA |
| Breakout Hunter | not in the paper test | | | NO DATA |
| Strongest Coin | not in the paper test | | | NO DATA |
| Hold Bitcoin | -24.3% | 20 of 20 | | the benchmark |

If this history helped choose the strategies, its numbers flatter them. A GO means the result is unlikely to be luck. It does not promise a profit, and this is not financial advice.
