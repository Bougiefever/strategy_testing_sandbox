# import matplotlib
# matplotlib.use('TkAgg') 
import matplotlib.pyplot as plt
# from pandas.plotting import register_matplotlib_converters
# register_matplotlib_converters() 

import pandas as pd
from pathlib import Path
from utility import print_report

folder = Path(r'D:\test_data\spx\combo')
prefix = 'train_'

df_daily = pd.read_csv(folder.joinpath(f'{prefix}combo_daily.csv'), parse_dates=['date'])
df_daily.set_index('date', inplace=True)
daily = df_daily['portfolio_value']
daily.name = 'daily'
df_daily_trades = pd.read_csv(folder.joinpath(f'{prefix}combo_trades.csv'), engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', df_daily_trades, df_daily, strategy='Combined SPX Strategies', frequency='intraday', print_log=False)

x = pd.DatetimeIndex(df_daily.index)
plt.figure(figsize=(8,5))

plt.plot(x, daily.to_numpy(float), label='Combined', color='red')
# #plt.plot(x, flat_fly.to_numpy(float), label='Flat Fly', color='blue')
# #plt.plot(x, spx_weekly.to_numpy(float), label='SPX Weekly PCS', color='green')
# #plt.plot(x, pm_condor.to_numpy(float), label='PM Iron Condor', color='orange')
# plt.plot(x, long_put.to_numpy(float), label='SPX Long Put', color='purple')

plt.legend()
plt.show(block=True)

# print(port_stats)
# print(trade_stats)

df_flat_fly = pd.read_csv(folder.joinpath(f'{prefix}flat_fly_daily.csv'), parse_dates=['date'])
df_flat_fly.set_index('date', inplace=True)
flat_fly = df_flat_fly['portfolio_value']
flat_fly.name = 'flat_fly'
flat_fly_trades = pd.read_csv(folder.joinpath(f'{prefix}flat_fly_trades.csv'), engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', flat_fly_trades, df_flat_fly, strategy='Flat Fly', frequency='intraday', print_log=False)
# print(port_stats)
# print(trade_stats)

plt.figure(figsize=(8,5))

plt.plot(x, df_flat_fly['portfolio_value'].to_numpy(float), label='Flat Fly', color='blue')
# #plt.plot(x, flat_fly.to_numpy(float), label='Flat Fly', color='blue')
# #plt.plot(x, spx_weekly.to_numpy(float), label='SPX Weekly PCS', color='green')
# #plt.plot(x, pm_condor.to_numpy(float), label='PM Iron Condor', color='orange')
# plt.plot(x, long_put.to_numpy(float), label='SPX Long Put', color='purple')

plt.legend()
plt.show(block=True)

df_long_put = pd.read_csv(folder.joinpath(f'{prefix}long_put_hedge_daily.csv'), parse_dates=['date'])
df_long_put.set_index('date', inplace=True)
long_put = df_long_put['portfolio_value']
long_put.name = 'long_put'
long_put_trades = pd.read_csv(folder.joinpath(f'{prefix}long_put_hedge_trades.csv'), engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', long_put_trades, df_long_put, strategy='Long Put Hedge', frequency='intraday', print_log=False)
# print(port_stats)
# print(trade_stats)

plt.figure(figsize=(8,5))

plt.plot(x, long_put.to_numpy(float), label='SPX Long Put', color='purple')

plt.legend()
plt.show(block=True)

df_spx_weekly = pd.read_csv(folder.joinpath(f'{prefix}spx_weekly_daily.csv'), parse_dates=['date'])
df_spx_weekly.set_index('date', inplace=True)
spx_weekly = df_spx_weekly['portfolio_value']
spx_weekly.name = 'spx_weekly'
spx_weekly_trades = pd.read_csv(folder.joinpath(f'{prefix}spx_weekly_trades.csv'), engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', spx_weekly_trades, df_spx_weekly, strategy='SPX Weekly', frequency='intraday', print_log=False)
# print(port_stats)
# print(trade_stats)

plt.figure(figsize=(8,5))

plt.plot(x, long_put.to_numpy(float), label='SPX Weekly', color='orange')

plt.legend()
plt.show(block=True)

df_pm_condor = pd.read_csv(folder.joinpath(f'{prefix}pm_condor_daily.csv'), parse_dates=['date'])
df_pm_condor.set_index('date', inplace=True)
pm_condor = df_pm_condor['portfolio_value']
pm_condor.name = 'pm_condor'
pm_condor_trades = pd.read_csv(folder.joinpath(f'{prefix}pm_condor_trades.csv'), engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', pm_condor_trades, df_pm_condor, strategy='1:00 PM Daily Iron Condor', frequency='intraday', print_log=False)

weekly_butterfly = pd.read_csv(folder.joinpath(f'{prefix}monday_bwb.csv'), parse_dates=['date'])
weekly_butterfly.set_index('date', inplace=True)
#weekly_butterfly = weekly_butterfly['portfolio_value']
#weekly_butterfly.name = 'weekly_butterfly'
weekly_butterfly_trades = pd.read_csv(folder.joinpath(f'{prefix}monday_bwb_trades.csv'), engine="pyarrow", parse_dates=['expiration', 'entry_dt', 'exit_dt'])

port_stats, trade_stats = print_report('SPX', weekly_butterfly_trades, weekly_butterfly, strategy='Monday Butterfly', frequency='intraday', print_log=False)

# print(port_stats)
# print(trade_stats)

# labels = ['Combined', 'Flat Fly', 'SPX Weekly', 'PM Iron Condor', 'SPX Long Put']
# daily_dfs = [df_daily, df_flat_fly, df_long_put, df_spx_weekly, df_pm_condor]

# line_series = [daily, flat_fly, spx_weekly, pm_condor]
#x = [x.to_pydatetime() for x in df_daily.index]



