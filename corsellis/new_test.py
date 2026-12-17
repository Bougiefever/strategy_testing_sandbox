from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from datetime import datetime
from pathlib import Path

from collections import Counter

import numpy as np
import pandas as pd

import orb_backtest_2 as ob

data_folder = Path(r'D:\stock_data\corsellis\dates_data')
files = [x for x in data_folder.iterdir() if x.is_file()]
date_strings = list(set([x.stem[:10] for x in files]))
dates = [datetime.strptime(d, '%Y_%m_%d') for d in date_strings]
dates.sort()

dfs = []
sig_dfs = []
for d in date_strings:
    signals_fn = f'{d}_corsellis_tickers.csv'
    sigs = pd.read_csv(data_folder / signals_fn, parse_dates=['date'])
    data_fn = f'{d}_data.csv'
    df = pd.read_csv(data_folder / data_fn, parse_dates=['time'])
    dfs.append(df)
    sig_dfs.append(sigs)
    
bars = pd.concat(dfs, ignore_index=True)


signals = pd.concat(sig_dfs, ignore_index=True)
signals['posted_at'] = signals.apply(lambda x:  pd.Timestamp(f'{str(x['date'].date())} {x['first_seen']}'), axis=1)
signals['removed_at'] = signals.apply(lambda x:  pd.Timestamp(f'{str(x['date'].date())} {x['removed']}'), axis=1)
signals = signals[signals['section'] == 'ORB']

grid = ob.sweep(bars, signals, ob.Params(min_risk_pct=0.5),
                exit_mode=['ema6', 'ema21', 'eod'],
                early_minutes=[None, 1],
                slippage=[0.01, 0.05])
cols = ['exit_mode','early_minutes','slippage','n','win_rate','avg_R','median_R','profit_factor','stop_rate','max_dd_R']
print(grid[cols].round(3).to_string())


grid = ob.sweep(bars, signals, ob.Params(min_risk_pct=0.5),
                exit_mode=['ema6', 'ema21', 'eod'],
                early_minutes=[None, 1],
                slippage=[0.01, 0.05])
cols = ['exit_mode','early_minutes','slippage','n','win_rate','avg_R','median_R','profit_factor','stop_rate','max_dd_R']
print(grid[cols].round(3).to_string())

# Paired comparison on identical ticker-days (removes the "different trades" problem)
kw = dict(exit_mode='ema21', min_risk_pct=0.5, slippage=0.03)
late  = ob.run_backtest(bars, signals, ob.Params(**kw))
early = ob.run_backtest(bars, signals, ob.Params(early_minutes=1, **kw))
m = early.merge(late, on=['ticker','date'], suffixes=('_e','_l'), how='outer', indicator=True)
print(m['_merge'].value_counts())
both = m[m['_merge'] == 'both']
d = both.R_e - both.R_l
print("same tickers: early", both.R_e.mean().round(3), "late", both.R_l.mean().round(3),
      "diff", d.mean().round(3), "+/-", (d.std()/np.sqrt(len(d))).round(3))
print("early-only trades:", (m['_merge']=='left_only').sum(), m.loc[m['_merge']=='left_only','R_e'].mean().round(3))

# Distinguishable from zero? Concentrated?
r = late.R.to_numpy()
boot = np.random.default_rng(0).choice(r, (5000, len(r))).mean(axis=1)
print("late CI:", np.percentile(boot, [2.5, 97.5]).round(3), " top5 share:", round(late.R.nlargest(5).sum()/late.R.sum(), 2))