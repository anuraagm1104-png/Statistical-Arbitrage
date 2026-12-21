#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
from statsmodels.tsa.stattools import coint
import os
os.environ['OMP_NUM_THREADS'] = '1'


# In[ ]:


def regime_features(spread, window=20):
    vol = spread.rolling(window).std()
    mu = spread.rolling(window).mean()
    z = (spread - mu) / vol
    diff = spread.diff()
    return pd.DataFrame({'vol': vol, 'abs_z': z.abs(), 'diff': diff}).dropna()

def train_hmm(train_spread, window = 20, n_states=2, random_state=42):
    feats = regime_features(train_spread, window)
    if len(feats) < max(window, n_states*5):
        raise ValueError("No enough training observations")
    model = GaussianHMM(n_components=n_states, covariance_type='diag',
                         n_iter=200, random_state=random_state)
    model.fit(feats.values)
    return model, feats

def identify_trending_state(model, feats):
    diff_col = feats.columns.get_loc('diff')
    means = model.means_[:, diff_col]
    return int(np.argmax(np.abs(means)))

def causal_regime_labels(model, train_feats, test_feats, trending_state):
    labels = []
    full_feats = pd.concat([train_feats, test_feats])
    n_train = len(train_feats)
    for i in range(len(test_feats)):
        seq = full_feats.iloc[: n_train + i + 1].values
        state_seq = model.predict(seq)
        labels.append(state_seq[-1])
    is_trending = pd.Series(np.array(labels) == trending_state, index=test_feats.index)
    return is_trending

def _gaussian_log_emission(obs, model):
    n_states = model.n_components
    return np.array([norm.logpdf(obs, loc=model.means_[s], scale=np.sqrt(np.diag(model.covars_[s]))).sum()for s in range(n_states)])

def calibrate_vol_multiplier(train_spread, window, multipliers=(1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5)):
    rolling_vol = train_spread.rolling(window).std()
    mean_vol = rolling_vol.mean()
    rows = []
    for m in multipliers:
        flagged_frac = (rolling_vol > m * mean_vol).mean()
        rows.append({'multiplier': m, 'pct_in_sample_flagged_trending': flagged_frac})
    flagged_data = pd.DataFrame(rows)
    flagged_data['bound'] = abs(15 - flagged_data['pct_in_sample_flagged_trending'])
    mult = flagged_data.loc[flagged_data['bound'].idxmin(), 'multiplier']
    return mult


def classify_oos_regime(test_spread, train_spread, window, multiplier):
    """Uses Vol Rule: current rolling vol > multiplier * mean training-period vol"""
    train_vol_mean = train_spread.rolling(window).std().mean()
    test_vol = test_spread.rolling(window).std()
    is_trending = test_vol > (multiplier * train_vol_mean)
    return is_trending.fillna(False)

def tradeable_mask(test_spread, train_spread, regime_vol_window, regime_vol_multiplier, use_regime_filter = True):
    if not use_regime_filter:
        return pd.Series(True, index=test_spread.index)
    trending = classify_oos_regime(test_spread, train_spread, regime_vol_window, regime_vol_multiplier)
    return ~trending


# In[ ]:




