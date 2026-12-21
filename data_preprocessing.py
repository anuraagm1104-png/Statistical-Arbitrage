#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
import yfinance as yf
import pandas_market_calendars as mcal


# In[3]:


def data_describe(data):
    # provides a description of the dataset
    #returns a datafram with ticker, number of datapoints, first & last date
    print("Data Report")
    print("="*40)
    print('Data Shape: ',data.shape)
    for cols in data.columns:
        print (f'Column Name: {cols}; Data Type: {data[cols].dtypes} ')
    print(f'Index Type: {type(data.index)}')
    print("-"*40)
    print(f'Unique Tickers: {len(data['ticker'].unique())}')
    tickdetails = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        tickdetails.append({'ticker':ticker, 'data_points': len(tickerdf), 'first_date':tickerdf['timestamp'].min().date(), 'last_date':tickerdf['timestamp'].max().date()})
    tickdesc = pd.DataFrame(tickdetails)
    print('='*40)
    return tickdesc

def data_integrity(data):
    # checks the integrity of the dataset and provides a sanity check
    # checks 6 criterias: high > low, high >= open, close >= close, volume > 0, open,high,low,close >= 0, subminute timestamps, duplicates
    # returns a dataframe with number of violations
    check = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        count_cr1 = ((tickerdf['high'] < tickerdf['low']).sum())/len(tickerdf)
        count_cr2 = ((tickerdf['open'] > tickerdf['high']).sum() or (tickerdf['open'] < tickerdf['low']).sum() or (tickerdf['close'] > tickerdf['high']).sum() and (tickerdf['close'] < tickerdf['low']).sum())/(4*len(tickerdf))
        count_cr3 = ((tickerdf['volume'] <= 0).sum())/len(tickerdf)
        count_cr4 = ((tickerdf['open'] <= 0).sum() + (tickerdf['high'] <= 0).sum() + (tickerdf['low'] <= 0).sum() + (tickerdf['close'] <= 0).sum())/(4*len(tickerdf))
        count_cr5 = ((tickerdf['timestamp'].dt.second > 0).sum() + (tickerdf['timestamp'].dt.microsecond > 0).sum())/(2*len(tickerdf))
        count_cr6 = (len(tickerdf['timestamp']) - len(tickerdf['timestamp'].unique()))/(len(tickerdf['timestamp']))
        check.append({'ticker':ticker, 'high < low':count_cr1, 'oc_range':count_cr2, 'vol < 0':count_cr3, 'price < 0':count_cr4, 'sub_mins':count_cr5, 'duplicates':count_cr6})
    checkdf = pd.DataFrame(check)
    return checkdf

def duplicate_handling(data):
    # handles 2 types of duplicates: exact copies, same timestamp but small differences
    # drops exact duplicates
    # aggregates same timestamps but not exact duplicates (could inflate volumes)
    # returns data with no duplicate timestamps 
    print("\n Handling Duplicates")
    data = data.drop_duplicates()
    data_list = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        tickerdf = tickerdf.groupby('timestamp', sort=True, as_index=False).agg(timestamp=('timestamp','first'), open=('open','first'), high=('high','max'), 
                                                                low = ('low','min'), close=('close','last'), volume=('volume','sum'))
        tickerdf['ticker'] = ticker
        data_list.append(tickerdf)

    data = pd.concat(data_list, axis=0)
    data = data.reset_index(drop=True)
    return data

def stock_splits(data):
    # adjust prices for stock splits
    # gets split events from yf
    # returns event adjust data
    print("\n Adjusting Stock Splits")
    start_date = data['timestamp'].min().date()
    end_date = data['timestamp'].max().date()
    stock_actions = yf.download(list(data['ticker'].unique()), start = start_date, end = end_date, actions=True)
    if 'Stock Splits' in stock_actions.columns:
        splits_df = stock_actions['Stock Splits']
        actual_splits = splits_df.loc[(splits_df > 0).any(axis=1), (splits_df > 0).any(axis=0)]
        split_dict = {tick: {idx: val for idx, val in series.items() if val != 0}
                      for tick, series in actual_splits.items()}
    split_adj_list = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        splits = split_dict.get(ticker, {})
        if not splits:
            split_adj_list.append(tickerdf)
        else:
            split_adjdf = tickerdf.copy()
            for ex_date_str, ratio in splits.items():
                cum_factor = pd.Series(1.0, index = split_adjdf.index)
                ex_date = pd.Timestamp(ex_date_str, tz="UTC")
                before = split_adjdf['timestamp'] < ex_date
                cum_factor.loc[before] /= ratio
                for col in ['open','high','low','close']:
                    split_adjdf[col] = split_adjdf[col]*cum_factor
                split_adjdf['volume'] = split_adjdf['volume']/cum_factor
            split_adj_list.append(split_adjdf)
    split_adj_df = pd.concat(split_adj_list, axis=0)
    split_adj_df = split_adj_df.reset_index(drop=True)
    return split_adj_df

def trading_calender(data):
    # fits the OHLCV data to the NYSE trading calender
    print("\n Fitting Data to Trading Calender")
    start_date = data['timestamp'].min().date()
    end_date = data['timestamp'].max().date()
    data['timestamp'] = data['timestamp'].dt.tz_convert("America/New_York")
    t = data['timestamp'].dt.time
    mask = ((t >= pd.Timestamp('09:30').time()) 
            & (t <= pd.Timestamp('16:00').time()) 
            & (data['timestamp'].dt.dayofweek < 5))
    grid_df = data.loc[mask].copy()
    cal = mcal.get_calendar('NYSE')
    schedule = cal.schedule(start_date, end_date)
    day_grids = [pd.date_range(start=o, end=c, freq='1min') for o, c in zip(schedule['market_open'], schedule['market_close'])]
    flat_day_grids = pd.Index(pd.concat([pd.Series(grid) for grid in day_grids], ignore_index = True))
    clean_grid = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        g = pd.DataFrame({'timestamp':flat_day_grids})
        tickerdf = pd.merge(g, tickerdf, on='timestamp', how='left')
        tickerdf['ticker'] = ticker
        clean_grid.append(tickerdf)
    clean_market_grid = pd.concat(clean_grid, axis=0)
    return clean_market_grid

def missing_data(data):
    # diagnose the amount of missing data (in both number of datapoints and percentage)
    missing_list = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        expected = len(tickerdf)
        actual = tickerdf['close'].notna().sum()
        missing_list.append({'ticker': ticker, 'expected':expected, 'actual':actual, 'pct_missing':100*((expected - actual)/expected)})
    missingdf = pd.DataFrame(missing_list)
    return missingdf

def missing_min_handling(data, max_consecutive_ffill=5):
    # handles missing data, forward fills {max_consecutive_ffill} minutes (short gaps only)
    # does not deal with long gaps, but reports long gaps not filled and short gaps filled
    print("\n Filling Short Gaps of Missing Data")
    filled_list = []
    report = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        tickerdf = tickerdf.sort_values('timestamp').copy()

        is_na = tickerdf['close'].isna()
        run_id = (~is_na).cumsum()
        run_len = is_na.groupby(run_id).transform('sum')
        short_gap = is_na & (run_len <= max_consecutive_ffill)
        long_gap = is_na & (run_len > max_consecutive_ffill)

        ffilled = tickerdf[['open', 'high', 'low', 'close']].ffill()
        tickerdf.loc[short_gap, ['open', 'high', 'low', 'close']] = ffilled.loc[short_gap]
        tickerdf.loc[short_gap, 'volume'] = 0.0
        tickerdf['is_synthetic'] = short_gap

        n_before = len(tickerdf)
        tickerdf = tickerdf.loc[~long_gap].reset_index(drop=True)

        report.append({'ticker': ticker, 'n_bars': n_before, 'n_short_gap_ffilled': int(short_gap.sum()),
                       'n_long_gap_dropped': int(long_gap.sum()), 'n_remaining': len(tickerdf)})
        filled_list.append(tickerdf)

    filled_data = pd.concat(filled_list, axis=0).reset_index(drop=True)
    report_df = pd.DataFrame(report)
    return filled_data, report_df

def liquidity_screen(data, min_price=5.0, min_dollar_vol=1_000_000.0):
    # screens if the ticker is traded under a certain threshold and drops if true
    kept_list = []
    report = []
    for ticker, tickerdf in tqdm(data.groupby('ticker')):
        real = tickerdf.loc[~tickerdf['is_synthetic']].dropna(subset=['close', 'volume'])
        if real.empty:
            median_price, avg_daily_dollar_vol, passed = np.nan, np.nan, False
        else:
            median_price = real['close'].median()
            daily_dollar_vol = (real['close'] * real['volume']).groupby(real['timestamp'].dt.date).sum()
            avg_daily_dollar_vol = daily_dollar_vol.mean()
            passed = (median_price >= min_price) and (avg_daily_dollar_vol >= min_dollar_vol)

        report.append({'ticker': ticker, 'median_price': median_price, 'avg_daily_dollar_vol': avg_daily_dollar_vol, 'liq_passed': passed})
        if passed:
            kept_list.append(tickerdf)

    passing_data = pd.concat(kept_list, axis=0).reset_index(drop=True) if kept_list else data.iloc[0:0].copy()
    report_df = pd.DataFrame(report)
    return passing_data, report_df


# In[ ]:




