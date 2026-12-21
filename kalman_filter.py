#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from tqdm import tqdm
from statsmodels.tsa.stattools import adfuller
from scipy.optimize import minimize
from statsmodels.stats.diagnostic import acorr_ljungbox


# In[1]:


def ols_beta(pricedf):
    beta = float(np.polyfit(pricedf.iloc[:,1].values, pricedf.iloc[:, 0].values, 1)[0])
    return beta

def kalman_hedge(pricedf, delta=1e-4, R=1.0):
    tick1_vals, tick2_vals = pricedf.iloc[:,0].values, pricedf.iloc[:, 1].values
    n = len(tick1_vals)
    q = delta/(1 - delta)

    beta = np.zeros(n)
    innovations = np.zeros(n)
    std_innovations = np.zeros(n)
    beta_prev, P_prev = tick1_vals[0]/tick2_vals[0], 1.0

    for t in range(n):
        beta_pred, P_pred = beta_prev, P_prev + q
        nu = tick1_vals[t] - tick2_vals[t]*beta_pred
        S = tick2_vals[t]**2 * P_pred + R
        try:
            K = P_pred*tick2_vals[t] / S 
        except:
            K = 0.0 
        beta_t = beta_pred + K*nu
        P_t = (1 - K*tick2_vals[t])*P_pred
        beta[t] = beta_t
        innovations[t] = nu
        std_innovations[t] = nu/np.sqrt(S)
        beta_prev, P_prev = beta_t, P_t

    return pd.Series(beta, index=pricedf.index, name='beta_kalman'), pd.Series(innovations, pricedf.index), pd.Series(std_innovations, pricedf.index)

def innovation_whiteness_test(std_innovations, lags=10):
    result = acorr_ljungbox(std_innovations.dropna(), lags=[lags], return_df=True)
    return result

def innovation_variance_check(std_innovations):
    return float(std_innovations.var())

def comparison(pricedf, delta=1e-4):
    beta_k, innovations, std_innovations = kalman_hedge(pricedf, delta=delta)
    beta_o = ols_beta(pricedf)
    spread_k = pricedf.iloc[:, 0] - beta_k*pricedf.iloc[:, 1]
    spread_o = pricedf.iloc[:, 0] - beta_o*pricedf.iloc[:, 1]
    inn_white = innovation_whiteness_test(std_innovations)
    display(inn_white)
    inn_var = innovation_variance_check(std_innovations)
    plt.plot(pricedf.index, beta_k, color = 'darkorange', label='kalman beta')
    plt.plot(pricedf.index, [beta_o]*len(beta_k), color = 'darkred', label = 'ols beta')
    plt.xlabel('Date (Years)')
    plt.ylabel('Hedge Ratio')
    plt.title('Static OLS vs Dynamic Kalman Hedge Ratio')
    plt.legend()
    plt.grid()
    plt.savefig('hedge_ratio.png')
    return {'beta_ols_static': beta_o, 'beta_kalman_start': float(beta_k.iloc[0]),
            'beta_kalman_end': float(beta_k.iloc[-1]), 'var_ols': float(spread_o.var()),
            'var_kalman': float(spread_k.var()),
            'pct_variance_reduction': float(1 - spread_k.var() / spread_o.var()), 
            'innovation_whiteness': inn_white, 'innovation_variance': inn_var}

def delta_sensitivity_sweep(pricedf, deltas):
    rows = []
    for delta in deltas:
        beta, nu, std_nu = kalman_hedge(pricedf, delta=delta)
        spread = pricedf.iloc[:, 0] - beta * pricedf.iloc[:, 1]
        adf_p = adfuller(spread.values)[1]
        x_lag = spread.shift(1).dropna()
        x_t = spread.loc[x_lag.index]
        phi, c = np.polyfit(x_lag.values, x_t.values, 1)
        hl = np.log(2) / -np.log(phi) if 0 < phi < 1 else np.inf
        rows.append({'delta': delta, 'spread_var': spread.var(), 'adf_pvalue': adf_p,
                      'half_life_days': hl, 'innovation_var': innovation_variance_check(std_nu)})
    return pd.DataFrame(rows)

def kalman_loglik(params, pricedf):
    log_delta, log_R = params
    delta, R = np.exp(log_delta), np.exp(log_R)
    if not (0 < delta < 1):
        return 1e10
    beta, nu, std_nu = kalman_hedge(pricedf, delta=delta, R=R)
    tick2_vals = pricedf.iloc[:, 1].values
    Q = delta / (1 - delta)
    P = 1.0
    S_series = np.zeros(len(tick2_vals))
    for t in range(len(tick2_vals)):
        P_pred = P + Q
        S = tick2_vals[t] ** 2 * P_pred + R
        S_series[t] = S
        K = P_pred * tick2_vals[t] / S if S != 0 else 0.0
        P = (1 - K * tick2_vals[t]) * P_pred
    nll = 0.5 * np.sum(np.log(S_series) + nu.values**2 / S_series)
    return nll


def fit_kalman_mle(pricedf, delta0=1e-4, R0=1.0):
    res = minimize(kalman_loglik, x0=[np.log(delta0), np.log(R0)], args=(pricedf), method='Nelder-Mead')
    delta_hat, R_hat = np.exp(res.x)
    return delta_hat, R_hat, res


# In[ ]:




