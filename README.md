# ETF Portfolio Construction: A Walk-Forward Study

Do optimized portfolios beat simple allocation rules out of sample, net of costs? This project compares nine construction methods on ten ETFs, 2011–2025.

**Universe:** SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, GLD, DBC

## Results

Walk-forward, February 2012 to December 2025, net of 5 bps costs. Sharpe uses no risk-free rate.

| Strategy | CAGR | Sharpe | Max drawdown |
| --- | --- | --- | --- |
| 60/40 SPY/IEF | 9.37% | 0.97 | -21.3% |
| Max Sharpe (sample) | 9.17% | 0.92 | -22.0% |
| Max Sharpe (shrunk) | 7.54% | 0.87 | -24.8% |
| Equal weight | 6.95% | 0.73 | -22.1% |
| Min variance | 3.61% | 0.62 | -20.3% |
| HRP | 3.74% | 0.58 | -22.2% |
| Min CVaR | 3.30% | 0.55 | -18.7% |

No optimizer beat the fixed 60/40 portfolio on Sharpe ratio. Risk parity and resampled max Sharpe are excluded (see Known issues).

![Walk-forward growth](cumulative_growth.png)

## What it does

1. Loads and cleans daily OHLCV data (duplicates, splits, NYSE calendar alignment, gaps, liquidity screen).
2. Analyzes correlations on stress and calm days, and return distributions.
3. Runs a static Markowitz study (train 2011–2020, test 2021–2025).
4. Runs a walk-forward backtest: monthly rebalancing, 252-day lookback, 5 bps costs.

## Strategies

Equal weight, 60/40 SPY/IEF, minimum variance, maximum Sharpe (sample and shrunk), resampled maximum Sharpe, risk parity, hierarchical risk parity, minimum CVaR.

## Project layout

| File | Purpose |
| --- | --- |
| `main.py` | Parameters and pipeline entry point |
| `data_collection.py` | Loads price CSVs |
| `data_preprocessing.py` | Cleaning and return panel |
| `analysis.py` | Correlation and distribution diagnostics |
| `optimizer.py` | Portfolio optimizers and strategy definitions |
| `markowitz.py` | Static in-sample and out-of-sample study |
| `backtest.py` | Walk-forward engine, metrics, stress tests |

## Setup

Requires Python 3.12+.

```bash
pip install numpy pandas matplotlib scipy statsmodels scikit-learn cvxpy yfinance pandas_market_calendars tqdm pyarrow ipython
```

## Data

Price files are not included. Provide one CSV per ticker, named `spy_us_d.csv` and so on, with columns `Date, Open, High, Low, Close, Volume`. Set `path` in `data_collection.py` to your data folder.

Split information is downloaded from Yahoo Finance, so an internet connection is needed.

## Run

```bash
ipython main.py
```

The code uses IPython's `display`, so run it with IPython or Jupyter rather than plain `python`. Output is printed tables and charts, plus `data.parquet` and `returns.parquet`.
