#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
import sys
sys.path.insert(0, '.')
import kalman_filter 
import hmm
import wavelet_denoise


# In[4]:


def stability_gate(y_train, x_train, eg_maxlag = 5, pvalue_threshold=0.05):
    eg_p = coint(y_train.values, x_train.values, maxlag=eg_maxlag, autolag=None)[1]
    return eg_p, eg_p < pvalue_threshold


def compute_zscore(spread, window):
    mu = spread.rolling(window).mean()
    sigma = spread.rolling(window).std()
    return (spread - mu) / sigma


def generate_signals(z, entry_z, exit_z, stop_z, tradeable):
    pos = np.zeros(len(z))
    state = 0
    zv = z.values
    trad = tradeable.reindex(z.index).fillna(False).values
    for i in range(len(zv)):
        zi = zv[i]
        if np.isnan(zi):
            pos[i] = state; continue
        if state == 0:
            if trad[i] and zi >= entry_z: state = -1
            elif trad[i] and zi <= -entry_z: state = 1
        elif state == 1:
            if zi >= -exit_z or zi <= -stop_z: state = 0
        elif state == -1:
            if zi <= exit_z or zi >= stop_z: state = 0
        pos[i] = state
    return pd.Series(pos, index=z.index)


def position_size(spread_returns, vol_target = 0.1, periods_per_year = 252, kelly_frac = 0.15, max_pos_pct = 0.1, bars_per_day = 1):
    periods_per_year = periods_per_year*bars_per_day
    ann_vol = spread_returns.std() * np.sqrt(periods_per_year)
    if ann_vol == 0 or np.isnan(ann_vol):
        return 0.0
    return float(np.clip((vol_target/ann_vol) * kelly_frac, 0.0, max_pos_pct))


def apply_transaction_costs(gross_pnl, position, tc_bps):
    turnover = position.diff().abs().fillna(position.abs())
    return gross_pnl - turnover * (tc_bps / 1e4)

def walk_forward_backtest(y, x, use_kalman=False, use_hmm=False, use_wavelet=False, train_bars = 420, test_bars = 63, hmm_window = 20, wavelet_window = 224, zscore_window = 60, entry_z = 2.0, exit_z = 0.5, stop_z = 4.0, tc_bps = 5, bars_per_day = 1):
    y = y.dropna()
    x = x.dropna()
    train_bars = train_bars * bars_per_day
    test_bars = test_bars * bars_per_day
    hmm_window = hmm_window * bars_per_day
    zscore_window = zscore_window * bars_per_day
    #wavelet_window = wavelet_window * bars_per_day
    
    idx = y.index.intersection(x.index)
    n = len(idx)
    window = train_bars + test_bars
    all_results, gate_log = [], []
    start = 0
 
    while start + window <= n:
        train_idx = idx[start: start + train_bars]
        test_idx = idx[start + train_bars: start + window]
        y_train, x_train = y.reindex(train_idx), x.reindex(train_idx)
 
        eg_p, passes_gate = stability_gate(y_train, x_train)
        gate_log.append({'test_start': test_idx[0], 'test_end': test_idx[-1], 'train_eg_pvalue': eg_p, 'traded': passes_gate})
        if not passes_gate:
            start += test_bars; continue
 
        full_idx = train_idx.union(test_idx)
        y_full, x_full = y.reindex(full_idx), x.reindex(full_idx)
 
        if use_kalman:
            beta_ols_train = np.polyfit(x_train.values, y_train.values, 1)[0]
            resid = y_train - beta_ols_train * x_train
            R_calibrated = max(resid.var(), 1e-10)
            beta_series, _, _ = kalman_filter.kalman_hedge(pd.concat([y_full, x_full], axis=1), delta=1e-4, R=R_calibrated)
            spread_full = y_full - beta_series.reindex(full_idx) * x_full
        else:
            beta_static = kalman_filter.ols_beta(pd.concat([y_train, x_train], axis=1))
            spread_full = y_full - beta_static * x_full
        if use_wavelet:
            if bars_per_day == 1:
                lev = 5
            else:
                lev = 9
            k_lev = (lev-2, lev-1, lev)
            spread_full = wavelet_denoise.causal_rolling_transform(spread_full, window=wavelet_window, level = lev, mode='bandpass', keep_levels=k_lev, bars_per_day = bars_per_day)
        z_full = compute_zscore(spread_full, zscore_window)
 
        train_spread = spread_full.reindex(train_idx).dropna()
        test_spread = spread_full.reindex(test_idx).dropna()
        if len(train_spread) < hmm_window * 3 or len(test_spread) < 5:
            start += test_bars; continue
 
        if use_hmm:
            try:
                model, train_feats = hmm.train_hmm(train_spread, hmm_window)
                trending_state = hmm.identify_trending_state(model, train_feats)
                test_feats = hmm.regime_features(pd.concat([train_spread, test_spread]), hmm_window)
                test_feats = test_feats.loc[test_feats.index.isin(test_spread.index)]
                is_trending = hmm.causal_regime_labels(model, train_feats, test_feats, trending_state)
                tradeable = ~is_trending
            except Exception:
                tradeable = pd.Series(True, index=test_spread.index)
        else:
            tradeable = pd.Series(True, index=test_spread.index)

        z_test = z_full.reindex(test_spread.index)
        signals = generate_signals(z_test, entry_z, exit_z, stop_z, tradeable)
        spread_ret = spread_full.reindex(test_spread.index).diff()
        sizing = position_size(spread_ret.dropna())
        scaled_pos = signals * sizing
        gross_pnl = scaled_pos.shift(1).fillna(0) * spread_ret.fillna(0)
        net_pnl = apply_transaction_costs(gross_pnl, scaled_pos, tc_bps)

        all_results.append(pd.DataFrame({'spread': test_spread, 'zscore': z_test, 'position': signals,
                                         'scaled_position': scaled_pos, 'tradeable': tradeable.reindex(test_spread.index),
                                         'gross_pnl': gross_pnl, 'net_pnl': net_pnl}))
        start += test_bars

    results_df = pd.concat(all_results).sort_index() if all_results else pd.DataFrame()
    return results_df, pd.DataFrame(gate_log)

def performance_summary(daily_pnl, periods_per_year, bars_per_day):
    periods_per_year = periods_per_year*bars_per_day
    r = daily_pnl.dropna()
    if len(r) < 2 or r.std() == 0:
        return {k: np.nan for k in ['sharpe','sortino','calmar','max_dd','total_return','hit_rate','pct_active','n_trades']}
    ann_ret = r.mean()*periods_per_year
    ann_vol = r.std()*np.sqrt(periods_per_year)
    sharpe = ann_ret/ann_vol
    downside = r[r<0]
    sortino = ann_ret/(downside.std()*np.sqrt(periods_per_year)) if len(downside)>=5 else np.nan
    cum = (1+r).cumprod()
    dd = (cum-cum.cummax())/cum.cummax()
    active = r[r!=0]
    return {'sharpe':float(sharpe),'sortino':float(sortino),'calmar':float(ann_ret/abs(dd.min())) if dd.min()!=0 else np.nan,
            'max_dd':float(dd.min()),'total_return':float(cum.iloc[-1]-1),
            'hit_rate': float((active>0).mean()) if len(active)>0 else np.nan,
            'pct_active': float(len(active)/len(r)), 'n_trades': int(len(active))}

def oos_backtest(y_in, x_in, y_oos, x_oos, use_kalman = False, use_hmm = False, use_wavelet = False, use_vol = False, wavelet_level = 5, wavelet_keep_levels = (3, 4, 5), kalman_delta=1e-4, wavelet_window = 224, zscore_window = 60, hmm_window = 20, entry_z = 2.0, exit_z = 0.5, stop_z = 4.0, tc_bps = 5, bars_per_day = 1):

    y_in = y_in.dropna()
    x_in = x_in.dropna()
    y_oos = y_oos.dropna()
    x_oos = x_oos.dropna()
    
    #train_bars = train_bars * bars_per_day
    #test_bars = test_bars * bars_per_day
    y = pd.concat([y_in, y_oos], axis=0)
    x = pd.concat([x_in, x_oos], axis=0)
    
    hmm_window = hmm_window * bars_per_day
    zscore_window = zscore_window * bars_per_day
    
    in_sample_idx = y_in.index.intersection(x_in.index)
    oos_idx = y_oos.index.intersection(x_oos.index)
    y_in, x_in = y_in.reindex(in_sample_idx), x_in.reindex(in_sample_idx)

    if len(y_oos) > len(y_in):
        raise ValueError(f"oos_bars ({len(y_oos)}) must be smaller than total available bars ({len(y_in)})")
        
    eg_p, passes_gate = stability_gate(y_in, x_in)
    meta = {'eg_pvalue_in_sample': eg_p, 'traded': passes_gate, 'in_sample_bars': len(in_sample_idx), 'oos_bars': len(oos_idx)}
    if not passes_gate:
        return None, meta
 
    full_idx = in_sample_idx.union(oos_idx)
    y_full, x_full = y.reindex(full_idx), x.reindex(full_idx)
 
    if use_kalman:
        beta_ols_in = np.polyfit(x_in.values, y_in.values, 1)[0]
        resid = y_in - beta_ols_in * x_in
        R_calibrated = max(resid.var(), 1e-10)
        beta_series, _, _ = kalman_filter.kalman_hedge(pd.concat([y_full, x_full], axis = 1), delta=kalman_delta, R=R_calibrated)
        spread_full = y_full - beta_series.reindex(full_idx) * x_full
    else:
        beta_static = kalman_filter.ols_beta(pd.concat([y_in, x_in], axis = 1))
        spread_full = y_full - beta_static * x_full
 
    if use_wavelet:
        if bars_per_day == 1:
                lev = 5
        else:
            lev = 9
        k_lev = (lev-2, lev-1, lev)
        spread_full = wavelet_denoise.causal_rolling_transform(spread_full, window=wavelet_window, level = lev, mode='bandpass', keep_levels=k_lev, bars_per_day = bars_per_day)
        
    z_full = compute_zscore(spread_full, zscore_window)
 
    in_sample_spread = spread_full.reindex(in_sample_idx).dropna()
    oos_spread = spread_full.reindex(oos_idx).dropna()
    if len(oos_spread) < 5:
        meta['traded'] = False
        meta['reason'] = 'insufficient OOS data after warm-up (wavelet/zscore window ate too much)'
        return None, meta
 
    if use_hmm and len(in_sample_spread) >= hmm_window * 3:
        try:
            #train_feats = hmm.regime_features(in_sample_spread, hmm_window)
            model, train_feats = hmm.train_hmm(in_sample_spread, hmm_window, random_state=42)
            trending_state = hmm.identify_trending_state(model, train_feats)
            test_feats = hmm.regime_features(pd.concat([in_sample_spread, oos_spread]), hmm_window)
            test_feats = test_feats.loc[test_feats.index.isin(oos_spread.index)]
            if use_vol:
                try:
                    calibrated_multiplier = hmm.calibrate_vol_multiplier(in_sample_spread, hmm_window)
                    is_trending = hmm.classify_oos_regime(oos_spread, in_sample_spread, hmm_window, multiplier = calibrated_multiplier)
                except:
                    is_trending = hmm.causal_regime_labels(model, train_feats, test_feats, trending_state)
            tradeable = ~is_trending
        except Exception as e:
            meta['hmm_error'] = str(e)
            tradeable = pd.Series(True, index=oos_spread.index)
    else:
        tradeable = pd.Series(True, index=oos_spread.index)
 
    # 5. Signals + P&L, computed ONLY over the OOS period.
    z_oos = z_full.reindex(oos_spread.index)
    signals = generate_signals(z_oos, entry_z, exit_z, stop_z, tradeable)
    spread_ret = spread_full.reindex(oos_spread.index).diff()
    sizing = position_size(spread_ret.dropna())
    scaled_pos = signals * sizing
    gross_pnl = scaled_pos.shift(1).fillna(0) * spread_ret.fillna(0)
    net_pnl = apply_transaction_costs(gross_pnl, scaled_pos, tc_bps)
 
    results = pd.DataFrame({'spread': oos_spread, 'zscore': z_oos, 'position': signals, 'scaled_position': scaled_pos, 
                            'tradeable': tradeable.reindex(oos_spread.index), 'gross_pnl': gross_pnl, 'net_pnl': net_pnl})
    return results, meta    




