import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time
from bos import detect_minor_bos
from utility import first_true_ts, print_report, show_time_bucket_pnl
#import utility

import talib
import pandas_ta as ta

def get_exit(profit_dt, stop_dt, eod_dt, profit_px, stop_px, eod_px):
    if pd.notna(profit_dt):
        if pd.isna(stop_dt) or profit_dt < stop_dt:
            exit_px = profit_px
            exit_dt = profit_dt
            exit_reason = 'profit'
            return exit_px, exit_dt, exit_reason
    if pd.notna(stop_dt):
        exit_px = stop_px
        exit_dt = stop_dt
        exit_reason = 'stopped'
        return exit_px, exit_dt, exit_reason

    return eod_px, eod_dt, 'eod close'

start_date = datetime(2020, 1, 1)

#data_fn = Path(r'D:\stock_data\futures\NQ_1min.csv')
#df = pd.read_csv(data_fn, usecols=['time', 'open', 'high', 'low', 'close', 'Volume'])
# df['time'] = pd.to_datetime(df['time'], utc=True)
# df.set_index('time', inplace=True)
# df.index = df.index.tz_convert("America/New_York").tz_localize(None)

data_fn  = Path(r'D:\stock_data\intraday\market\futures\NQ.parquet')
df = pd.read_parquet(data_fn, engine="pyarrow")
df.set_index('quote_datetime', inplace=True)
#df = df[df.index > start_date]

# VWAP calcs
typical_price = (df['high'] + df['low'] + df['close']) / 3

# Calculate price * volume
price_x_volume = typical_price * df['volume']

# flag a reset whenever the time matches the futures open time '18:00:00'
df['is_anchor'] = (df.index.time == pd.to_datetime('18:00:00').time())
# Create a cumulative group ID that increments every time an anchor condition is met
df['anchor_group '] = df['is_anchor'].cumsum()

# Compute cumulative sums per anchor group

df['cum_tp_vol'] = df.groupby('anchor_group')['tp_vol'].cumsum()
df['cum_vol'] = df.groupby('anchor_group')['volume'].cumsum()

# Calculate Anchored VWAP
df['vwap'] = df['cum_tp_vol'] / df['cum_vol']

print('retrieved data, getting bos events ...')

bos_events = detect_minor_bos(df)
df_bos = pd.DataFrame(bos_events)
#df_bos['trigger_time'] = pd.to_datetime(df_bos['trigger_time'], utc=True)
#df_bos['trigger_time'] = df_bos['trigger_time'].dt.tz_convert("America/New_York").dt.tz_localize(None)
#df_bos['pivot_time'] = pd.to_datetime(df_bos['pivot_time'], utc=True)
#df_bos['pivot_time'] = df_bos['pivot_time'].dt.tz_convert("America/New_York").dt.tz_localize(None)
df_bos.set_index('trigger_index', inplace=True)
print('bos events retrieved')

trades = []
trade_id = 1
margin = 1_000
target_points = 50
sl_points = 33
multiplier = 20
eod = time(16,59)
short_eod = time(11,59)
starting_equity = 10_000
risk = 0.10
equity = starting_equity

daily_record = []
prev_dt = None
price = df.iloc[0]['open']
dt = df.iloc[0].name.date()
daily_record.append({"date": df.iloc[0].name, "close": price, "portfolio_value": equity, "in_trade": False})
for row in df_bos.itertuples():
    trigger_idx = row.Index
    trigger_time = row.trigger_time

    direction = row.type
    slippage = 1 if direction == 'bullish' else -1
    entry_tm = trigger_time   
    entry_px = row.level + slippage

    dt = entry_tm.date()
    save_daily = False
    if dt != prev_dt:
        prev_dt = dt
        save_daily = True
    df_dt = df.loc[entry_tm]
    
    
    
    eod_tm = pd.Timestamp(f'{dt} {str(eod)}')
    
    if eod_tm < entry_tm:
        eod_tm = eod_tm + pd.Timedelta(days=1)
    if eod_tm not in df.index:
        eod_tm = pd.Timestamp(f'{dt} {str(short_eod)}')
        if eod_tm not in df.index:
            #daily_record.append({"date": dt, "close": eod_px, "portfolio_value": equity, "in_trade": False})
            continue

    eod_px = df.loc[eod_tm]['close']
    
    price = df_dt['open']
    vwap = df_dt['vwap']
    
    if direction == 'bullish':
        if vwap < price and daily_record:
            daily_record.append({"date": dt, "close": eod_px, "portfolio_value": equity, "in_trade": False})
            continue
    else:
        if vwap > price and daily_record:
            daily_record.append({"date": dt, "close": eod_px, "portfolio_value": equity, "in_trade": False})
            continue
    trade_window = df.loc[entry_tm:]
    
    window = df.loc[entry_tm:]
    if direction == 'bullish':
        target_px = entry_px + target_points
        stoploss_px = entry_px - sl_points
        
        profit_scan = window['high'] >= target_px
        stoploss_scan = window['low'] <= stoploss_px
        
        profit_tm = first_true_ts(profit_scan)
        stoploss_tm = first_true_ts(stoploss_scan)
    else:
        target_px = entry_px - target_points
        stoploss_px = entry_px + sl_points
        
        profit_scan = window['low'] <= target_px
        stoploss_scan = window['high'] >= stoploss_px
        
        profit_tm = first_true_ts(profit_scan)
        stoploss_tm = first_true_ts(stoploss_scan)
        
    exit_px, exit_tm, exit_reason = get_exit(profit_tm, stoploss_tm, eod_tm, target_px, stoploss_px, eod_px)
    
    exit_px = exit_px - slippage
    size = max(1, int((equity * risk)/1_000))
    points = exit_px - entry_px if direction == 'bullish' else entry_px - exit_px
    pnl = points * multiplier #* size
    pnl_pct = pnl / margin

    trade = {
        "id": trade_id,
        "entry_dt": entry_tm,
        "exit_dt": exit_tm,
        "entry_px": entry_px, 
        "exit_px": exit_px,
        "holding_period": int(((exit_tm - entry_tm).seconds) / 60),
        'exit_reason': exit_reason,
        'pnl': pnl,
        'pnl_pct': pnl_pct,
        'ambiguous': profit_tm == stoploss_tm
    }
    trades.append(trade)
    trade_id += 1
    equity += pnl
    if save_daily:
        daily_record.append({"date": dt, "close": eod_px, "portfolio_value": equity, "in_trade": False})
        print(f'{dt} {equity:.2f}')
df_trades = pd.DataFrame(trades)
df_daily = pd.DataFrame(daily_record)
portfolio_stats, trade_stats = print_report('NQ', df_trades, df_daily, f"NQ BOS Strategy", frequency='intraday')
print(portfolio_stats)
print(trade_stats)

df_trades.to_csv(r'D:\test_data\futures\bos\trades_all_data_vwap.csv', index=False)
df_daily.to_csv(r'D:\test_data\futures\bos\daily_all_data_vwap.csv', index=False)


show_time_bucket_pnl(df_trades)
