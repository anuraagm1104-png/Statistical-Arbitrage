# Cointegration Pairs Trading

Screens related US stocks and ETFs for cointegration, then tests mean-reversion trading with static and Kalman-filter hedge ratios, regime gating and wavelet filtering. Uses 1-minute bars for 2018–2024, resampled to daily and 30-minute.

## Findings

- 28 candidate pairs; only MA/V passed every filter.
- MA/V remained cointegrated in just 5% (daily) and 16% (30-minute) of rolling windows.
- Some variants had positive Sharpe ratios in 2024, but annual returns were under 1% and costs are not verified.
- The wavelet variant lost money in every test, and the HMM gate added little.

**These results do not establish a tradeable strategy.**

## Method

1. Clean minute data: duplicates, splits, trading calendar, missing minutes.
2. Select pairs on 2018–2023: correlation, Engle-Granger with BHY correction, Johansen, half-life of 5–60 days.
3. Compare OLS and Kalman hedge ratios, with optional HMM and wavelet stages.
4. Backtest walk-forward, then on the 2024 holdout.

## Layout

| Module | Purpose |
| --- | --- |
| `data_preprocessing` | Cleaning and screening |
| `pairs_testing` | Cointegration and half-life tests |
| `kalman_filter` | Dynamic hedge ratio and diagnostics |
| `stability` | Rolling-window cointegration checks |
| `hmm` | Regime gating |
| `wavelet_denoise` | Spread filtering |
| `spread` | Spread plots |
| `backtest` | Walk-forward and holdout backtests |

## Run it

Place `data.parquet` (not included) beside the notebook, with columns `timestamp, open, high, low, close, volume, ticker`. Install the dependencies used by the modules, then run all cells of `main.ipynb`.

## Limitations

- One surviving pair and one holdout year.
