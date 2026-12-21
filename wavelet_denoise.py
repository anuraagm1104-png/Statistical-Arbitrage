#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import pywt
from hmmlearn.hmm import GaussianHMM
from scipy.stats import norm
from statsmodels.tsa.stattools import coint


# In[2]:


def dominant_scale_diagnostic(spread, wavelet='db4', max_level=None):
    if max_level is None:
        max_level = pywt.dwt_max_level(len(spread), wavelet)
    coeffs = pywt.wavedec(spread.values, wavelet, level=max_level)
    # coeffs = [cA_n, cD_n, cD_n-1, ..., cD_1]
    energies = [np.sum(c ** 2) for c in coeffs]
    total = sum(energies)
    labels = [f'approx (level {max_level})'] + [f'detail level {max_level-i}' for i in range(max_level)]
    implied_period_bars = [2 ** max_level] + [2 ** (max_level - i) for i in range(max_level)]
    return pd.DataFrame({'component': labels, 'implied_period_bars': implied_period_bars,
                          'energy_frac': [e / total for e in energies]})


def _soft_threshold_denoise(values, wavelet='db4', level=None):
    if level is None:
        level = min(4, pywt.dwt_max_level(len(values), wavelet))
    coeffs = pywt.wavedec(values, wavelet, level=level)
    detail_finest = coeffs[-1]
    sigma = np.median(np.abs(detail_finest)) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(values)))
    denoised_coeffs = [coeffs[0]] + [pywt.threshold(c, uthresh, mode='soft') for c in coeffs[1:]]
    recon = pywt.waverec(denoised_coeffs, wavelet)
    return recon[:len(values)]  # waverec can pad by 1 sample depending on length parity


def _bandpass_reconstruct(values, level, keep_levels, wavelet='db4'):
    coeffs = pywt.wavedec(values, wavelet, level=level)
    # coeffs[0] = approximation (coarsest); coeffs[1..level] = detail level (level..1)
    new_coeffs = []
    for i, c in enumerate(coeffs):
        level_id = 'approx' if i == 0 else (level - i + 1)
        if level_id in keep_levels:
            new_coeffs.append(c)
        else:
            new_coeffs.append(np.zeros_like(c))
    recon = pywt.waverec(new_coeffs, wavelet)
    return recon[:len(values)]


def causal_rolling_transform(spread, window=120, wavelet='db4', level=4, mode='bandpass', keep_levels=(3, 4, 5), bars_per_day = 1):
    window = window*bars_per_day
    values = spread.values
    n = len(values)
    out = np.full(n, np.nan)
    for t in range(window, n):
        trailing = values[t - window: t + 1]
        if mode == 'bandpass':
            transformed = _bandpass_reconstruct(trailing, level=level, keep_levels=list(keep_levels), wavelet=wavelet)
        else:
            transformed = _soft_threshold_denoise(trailing, wavelet=wavelet, level=level)
        out[t] = transformed[-1]
    return pd.Series(out, index=spread.index, name='spread_wavelet')


# In[ ]:




