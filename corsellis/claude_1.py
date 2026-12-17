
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

kw = dict(exit_mode='ema21', min_risk_pct=0.5, slippage=0.03)
late  = ob.run_backtest(bars, signals, ob.Params(**kw))
early = ob.run_backtest(bars, signals, ob.Params(early_minutes=1, **kw))

# 1. Day-clustered bootstrap: resample whole days, not individual trades
by_day = late.groupby('date').R.agg(['sum', 'count'])
idx = np.random.default_rng(0).integers(0, len(by_day), (5000, len(by_day)))
boot = by_day['sum'].to_numpy()[idx].sum(1) / by_day['count'].to_numpy()[idx].sum(1)
print("clustered CI:", np.percentile(boot, [2.5, 97.5]).round(3))
print("days:", len(by_day), "| share of days with positive total R:", (by_day['sum'] > 0).mean().round(2))

# 2. Same result without the best five trades
print("avg R ex-top-5:", late.R.drop(late.R.nlargest(5).index).mean().round(3))

# 3. Why do early-only trades fail? Use only features known at entry
e = early.merge(late[['ticker', 'date']].assign(late_took=True), on=['ticker', 'date'], how='left')
e['late_took'] = e['late_took'].fillna(False)
e['entry_min'] = (e.entry_time - e.date).dt.total_seconds() / 60 - 570
print(e.groupby('late_took')[['R', 'risk_pct', 'rvol', 'adr', 'entry_min', 'hold_min']].mean().round(2))
print(e.groupby('late_took').exit_reason.value_counts(normalize=True).round(2))