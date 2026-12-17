
import matplotlib.pyplot as plt

import pandas as pd
from pathlib import Path
from utility import print_report

folder = Path(r'D:\test_data\spx\bos')
fn = 'train_daily_SPY2min_4.csv'
daily_fn = folder / fn
fn = 'train_trades_SPY2min_4.csv'
trades_fn = folder / fn

df_daily = pd.read_csv(daily_fn, parse_dates=['date'])
df_daily.set_index('date', inplace=True)
daily = df_daily['portfolio_value']
daily.name = 'daily'

df_trades = pd.read_csv(trades_fn, parse_dates=['expiration', 'entry_dt', 'exit_dt'])

df_daily_trades = pd.read_csv(trades_fn, engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', df_daily_trades, df_daily, strategy='Combined SPX Strategies', frequency='intraday', print_log=False)

x = pd.DatetimeIndex(df_daily.index)
plt.figure(figsize=(8,5))
plt.plot(x, df_daily['portfolio_value'].to_numpy(float), label='Flat Fly', color='blue')
plt.show()