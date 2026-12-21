#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from itertools import combinations
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.vector_ar.vecm import coint_johansen


# In[3]:


def resampling(data, freq):
    data = data.copy()
    data['timestamp'] = pd.to_datetime(data['timestamp'])

    # Exclude synthetic minute bars
    data = data.loc[~data['is_synthetic']]
    data = data.sort_values(['ticker', 'timestamp'])
    sampled_data = (data.set_index('timestamp').groupby('ticker').resample(freq).agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 
                                                                                      'volume': 'sum'}).dropna(subset=['open', 'high', 'low', 'close']).reset_index())
    sampled_data = sampled_data.pivot(index='timestamp', columns='ticker', values='close')
    sampled_data.columns.name = None
    return sampled_data.sort_index()

 def ticker_pairings(tickers, buckets):
    pairs = set()
    for names in buckets.values():
        for a, b in combinations(sorted(set(names) & set(tickers)), 2):
            pairs.add((a,b))
    return sorted(pairs)

def pearson_correlation(log_prices, stat_df, min_corr = 0.6):
    keep = []
    discard = []
    correlation = []
    for tick1, tick2 in stat_df['pairs']:
        subdf = log_prices[[tick1, tick2]].dropna()
        if len(subdf) < 60:
            continue
        rho = subdf[tick1].corr(subdf[tick2])
        correlation.append(rho)
        if abs(rho) >= min_corr:
            keep.append((tick1, tick2, rho))
        else:
            discard.append((tick1, tick2, rho))
    stat_df['correlation'] = correlation
    return keep, discard, stat_df

def engel_granger_test(price_tick1, price_tick2):
    subdf = pd.concat([price_tick1, price_tick2], axis=1).dropna()
    tick1values, tick2values = subdf.iloc[:,0].values, subdf.iloc[:,1].values
    eg_stat, eg_pvalue, _ = coint(tick1values, tick2values)
    beta = np.polyfit(tick2values, tick1values, 1)[0]
    return float(eg_stat), float(eg_pvalue), float(beta)

def bhy_multiple_testing(stats_df, bhy_alpha = 0.05):
    reject, p_adj, _, _ = multipletests(stats_df['eg_pvalue'], alpha=bhy_alpha, method='fdr_by')
    stats_df['adj_eg_pvalue'] = p_adj
    stats_df['reject'] = ~reject
    return stats_df

def johansen_test(y, x, confidence = 0.95):
    conf_col = {0.90: 0, 0.95: 1, 0.99: 2}[confidence]
    subdf = pd.concat([y, x], axis=1).dropna()
    result = coint_johansen(subdf.values, det_order=0, k_ar_diff=1)
    trace_stat = result.lr1[0]
    crit = result.cvt[0, conf_col]
    return float(trace_stat), float(crit), bool(trace_stat > crit)

def adf_half_life(y, x, beta):
    subdf = pd.concat([y, x], axis=1).dropna()
    spread = subdf.iloc[:, 0] - beta * subdf.iloc[:, 1]
    adf_stat, adf_pvalue = adfuller(spread.values)[:2]
    x_lag = spread.shift(1).dropna()
    x_t = spread.loc[x_lag.index]
    phi, c = np.polyfit(x_lag.values, x_t.values, 1)
    if phi <= 0 or phi >= 1:
        return adf_pvalue, np.inf, spread
    half_life = np.log(2) / -np.log(phi)
    return float(adf_pvalue), float(half_life), spread
    
def adf_halflife_spread(spread):
    adf_stat, adf_pvalue = adfuller(spread.values)[:2]
    x_lag = spread.shift(1).dropna()
    x_t = spread.loc[x_lag.index]
    phi, c = np.polyfit(x_lag.values, x_t.values, 1)
    if phi <= 0 or phi >= 1:
        return adf_pvalue, np.inf, spread
    half_life = np.log(2) / -np.log(phi)
    return float(adf_pvalue), float(half_life)
