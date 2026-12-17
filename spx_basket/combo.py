import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
from options_framework import OptionPortfolio, Vertical, get_market_dates, OptionPositionType, OptionStatus
from utility import weekdays, on_expired, on_closed, snap, first_true_ts, print_report
from pathlib import Path

from long_put import LongPut
from flat_fly import FlatFly
from spx_1_week_pcs import SPXWeeklyPutCreditSpread
from one_forty_five_pm_sandwich import AfternoonIronCondor
from monday_bwb import MondayButterfly

daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')
df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
df_daily = df_daily.drop_duplicates(subset='quote_datetime', keep='last')
df_daily.set_index('quote_datetime', inplace=True)

spx_fn1 = Path(r'D:\stock_data\intraday\market\indices\SPX.parquet')
df1 = pd.read_parquet(spx_fn1, engine='pyarrow',columns=['quote_datetime', 'symbol', 'close'])
spx_fn2 = Path(r'E:\_data\thetadata\index_data\data\SPX.parquet')
df2 = pd.read_parquet(spx_fn2, engine='pyarrow',columns=['quote_datetime', 'symbol', 'close'])
df_spx = pd.concat([df1, df2]).sort_values('quote_datetime').drop_duplicates(subset='quote_datetime', keep='last').reset_index(drop=True)
df_spx.set_index('quote_datetime', inplace=True)
df_spx.sort_index(inplace=True)

vix_fn = Path(r'D:\stock_data\daily\VIX.parquet')
df_vix_daily = pd.read_parquet(vix_fn, engine="pyarrow", columns=['quote_datetime', 'symbol', 'close'])
df_vix_daily.set_index('quote_datetime', inplace=True)

vix_prices1 = Path(r'D:\stock_data\intraday\market\indices\VIX.parquet')
df1 = pd.read_parquet(vix_prices1, engine='pyarrow',columns=['quote_datetime', 'symbol', 'close'])
vix_prices2 = Path(r'E:\_data\thetadata\index_data\data\VIX.parquet')
df2 = pd.read_parquet(vix_prices2, engine='pyarrow',columns=['quote_datetime', 'symbol', 'close'])
df_vix = pd.concat([df1, df2]).sort_values('quote_datetime').drop_duplicates(subset='quote_datetime', keep='last').reset_index(drop=True)
df_vix.set_index('quote_datetime', inplace=True)
df_vix.sort_index(inplace=True)

start_date = datetime(2018, 1, 1)
end_date = datetime(2024, 12, 31)
prefix = 'train_'
starting_cash = 50_000

portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=starting_cash)
portfolio.bind(position_expired=on_expired)
portfolio.bind(position_closed=on_closed)

dts = get_market_dates(start_date=start_date, end_date=end_date)

#dts, portfolio, df, df_daily, df_vix, df_vix_daily
long_put_strategy = LongPut(dts, portfolio, df_spx, df_daily, df_vix, df_vix_daily)
flat_fly_strategy = FlatFly(dts, portfolio, df_daily, starting_cash * 0.03)
spx_weekly_strategy = SPXWeeklyPutCreditSpread(dts, portfolio, df_daily)
pm_iron_condor_strategy = AfternoonIronCondor(dts, portfolio, df_spx, df_daily, df_vix) 
monday_butterfly = MondayButterfly(dts, portfolio, df_daily, df_spx)

# assign account allocation
long_put_strategy.params['account_allocation'] = 0.03
spx_weekly_strategy.params['account_allocation'] = 0.04
pm_iron_condor_strategy.params['account_allocation'] = 0.04
monday_butterfly.params['account_allocation'] = 0.25

daily_record = []
for dt in dts:
    pdt = pd.Timestamp(str(dt.date()))
    if pdt not in df_daily.index:
        continue
    
    today_close = df_daily.loc[pd.Timestamp(str(dt.date())), 'close']
    flat_fly_strategy.next(dt)
    long_put_strategy.next(dt)
    spx_weekly_strategy.next(dt)
    pm_iron_condor_strategy.next(dt)
    monday_butterfly.next(dt)
    daily_record.append( {"date": dt, "close": today_close, "portfolio_value": portfolio.current_value, "in_trade": True})
    print(dt, f'{portfolio.current_value:,.2f}')

closed_positions = portfolio.closed_positions.copy()

trades = []
for x in closed_positions:
    history = x.get_history()
    max_profit = max(x['pnl'] for x in history)
    max_pct = max(x['pnl_pct'] for x in history)
    trade = {
        'id': x.instance_id,
        'symbol': x.symbol,
        'expiration': x.expiration,
        'entry_dt': x.get_open_datetime(),
        'exit_dt': x.get_close_datetime(),
        'open_premium': x.get_trade_premium(),
        'open_spot_price': x.options[0].trade_open_info.spot_price,
        'close_spot_price': x.spot_price,
        'entry_px': x.get_trade_price(),
        'exit_px': x.get_closed_price(),
        'pnl': x.get_profit_loss(),
        'pnl_pct': x.get_profit_loss_percent(),
        'qty': x.options[0].trade_open_info.quantity,
        'fees': x.get_fees(),
        'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
        'exit_reason': x.user_defined['exit_reason'],
        'required_margin': x.user_defined['required_margin'],
        'strategy': x.user_defined['strategy'],
    }
    trades.append(trade)

df_trades = pd.DataFrame(trades)
df_daily = pd.DataFrame(daily_record)
df_daily.set_index('date', inplace=True)

df_trades.to_csv(rf'D:\test_data\spx\combo\{prefix}combo_trades.csv', index=False)
df_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}combo_daily.csv', index=True)

portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Combo', 'intraday', print_log=False)
print(portfolio_stats)
print(trade_stats)

print(f'portfolio ending value:', portfolio.current_value)
print(f'long put strategy value:', long_put_strategy.current_value - starting_cash)
print(f'flat fly strategy value', flat_fly_strategy.current_value - starting_cash)
print(f'spx weekly strategy value', spx_weekly_strategy.current_value - starting_cash)
print(f'pm_condor_strategy value', pm_iron_condor_strategy.current_value - starting_cash)
print(f'monday butterfly strategy value', monday_butterfly.current_value - starting_cash)
    
df_long_put_trades = pd.DataFrame(long_put_strategy.trades)
df_long_put_daily = pd.DataFrame(long_put_strategy.daily_record)
df_long_put_trades.to_csv(rf'D:\test_data\spx\combo\{prefix}long_put_hedge_trades.csv', index=False)
df_long_put_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}long_put_hedge_daily.csv', index=False)

df_flat_fly_trades = pd.DataFrame(flat_fly_strategy.trades)
df_flat_fly_daily = pd.DataFrame(flat_fly_strategy.daily_record)
df_flat_fly_trades.to_csv(rf'D:\test_data\spx\combo\{prefix}flat_fly_trades.csv', index=False)
df_flat_fly_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}flat_fly_daily.csv', index=False)

df_spx_weekly_pcs_trades = pd.DataFrame(spx_weekly_strategy.trades)
df_spx_weekly_pcs_daily = pd.DataFrame(spx_weekly_strategy.daily_record)
df_spx_weekly_pcs_trades.to_csv(rf'D:\test_data\spx\combo\{prefix}spx_weekly_trades.csv', index=False)
df_spx_weekly_pcs_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}spx_weekly_daily.csv', index=False)

df_condor = pd.DataFrame(pm_iron_condor_strategy.trades)
df_condor_daily = pd.DataFrame(pm_iron_condor_strategy.daily_record)
df_condor.to_csv(rf'D:\test_data\spx\combo\{prefix}pm_condor_trades.csv', index=False)
df_condor_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}pm_condor_daily.csv', index=False)

df_monday = pd.DataFrame(monday_butterfly.trades)
df_monday_daily = pd.DataFrame(monday_butterfly.daily_record)
df_monday.to_csv(rf'D:\test_data\spx\combo\{prefix}monday_bwb_trades.csv', index=False)
df_monday_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}monday_bwb.csv', index=False)