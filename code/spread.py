#!/usr/bin/env python
# coding: utf-8

# In[1]:


import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, '.')
import kalman_filter
import wavelet_denoise


# In[2]:


def spread_plot(pricedf, wavelet_window = 120, out_path = 'spread_comparison.png'):
    y, x = pricedf.iloc[:,0], pricedf.iloc[:,1]
    y_name, x_name = pricedf.columns[0], pricedf.columns[1]

    #OLS Static beta
    beta_ols = kalman_filter.ols_beta(pricedf)
    spread_ols = y - beta_ols*x

    #Kalman beta
    beta_kalman, _, _ = kalman_filter.kalman_hedge(pricedf)
    spread_kalman = y - beta_kalman*x

    spread_wavelet = wavelet_denoise.causal_rolling_transform(spread_kalman, window=wavelet_window, mode='bandpass', keep_levels=(3, 4, 5))

    fig, axes = plt.subplots(3, 1, figsize=(11,9), sharex=True)
    axes[0].plot(spread_ols.index, spread_ols.values, color='steelblue')
    axes[0].set_title(f'{y_name}/{x_name}: Static OLS spread (beta={beta_ols:.3f}')
    axes[0].axhline(spread_ols.mean(), color='gray', linestyle='--', linewidth=0.8)

    axes[1].plot(spread_kalman.index, spread_kalman.values, color='darkorange')
    axes[1].set_title('Kalman-adjusted spread (time-varying beta)')
    axes[1].axhline(spread_kalman.mean(), color='gray', linestyle='--', linewidth=0.8)

    axes[2].plot(spread_wavelet.index, spread_wavelet.values, color='seagreen')
    axes[2].set_title('Wavelet band-pass reconstructed spread (levels 3-5)')
    axes[2].axhline(0, color='gray', linestyle='--', linewidth=0.8)

    for ax in axes:
        ax.set_ylabel('spread')
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f'Saved to {out_path}')
    print(f'Std dev -- OLS: {spread_ols.std():.5f}  Kalman: {spread_kalman.std():.5f}  Wavelet: {spread_wavelet.std():.5f}')