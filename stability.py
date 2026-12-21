#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd

import pairs_testing


# In[2]:


def rolling_stability(y, x, window_days, step_days):
    idx = y.index.intersection(x.index)
    rows = []
    start = 0
    n = len(idx)
    while start + window_days <= n:
        w_idx = idx[start: start+window_days]
        yw, xw = y.reindex(w_idx), x.reindex(w_idx)
        try:
            _, eg_p, beta = pairs_testing.engel_granger_test(yw, xw)
            spread = yw - beta*xw
            _, hl, _ = pairs_testing.adf_half_life(yw, xw, beta)
        except Exception:
            eg_p, beta, hl = np.nan, np.nan, np.nan
        rows.append({"window_start": w_idx[0], "window_end": w_idx[-1], 
                     "eg_pvalue": eg_p, "ols_beta": beta, "half_life": hl})
        start += step_days
    return pd.DataFrame(rows)

def stability_summary(rolling_df, pvalue_threshold = 0.05):
    if rolling_df.empty:
        return {"survival_rate": np.nan, 'hl_cv': np.nan, "beta_drift": np.nan}

    survival_rate = (rolling_df["eg_pvalue"] < pvalue_threshold).mean()

    hl = rolling_df["half_life"].replace([np.inf, -np.inf], np.nan).dropna()
    hl_cv = (hl.std()/hl.mean()) if len(hl) > 1 and hl.mean() != 0 else np.nan

    beta_drift = rolling_df["ols_beta"].std()

    return {"survival_rate": float(survival_rate), "hl_cv": float(hl_cv) if not np.isnan(hl_cv) else np.nan, 
            "beta_drift": float(beta_drift) if not np.isnan(beta_drift) else np.nan}

def pair_stability_report(pairs_data, train_days = 252, stability_step_days = 63, survival_rate_floor = 0.6):
    rows = []
    for (y_name, x_name), df in pairs_data.items():
        y = df.iloc[:, 0]
        x = df.iloc[:, 1]
        roll = rolling_stability(y, x, train_days, stability_step_days)
        summ = stability_summary(roll)
        summ["pair"] = f"{y_name}_{x_name}"
        summ["below_survival_floor"] = (summ["survival_rate"] < survival_rate_floor if not np.isnan(summ["survival_rate"]) else True)
        rows.append(summ)
    return pd.DataFrame(rows).set_index("pair")
 
# In[ ]:




