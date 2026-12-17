
import pandas as pd
import pandas_ta as ta
import numpy as np
from datetime import datetime, time, timedelta
from pathlib import Path
import talib
from utility import first_true_ts, pivot_high, pivot_low, print_report, show_time_bucket_pnl
import pickle

range_minutes = 15
tp_points = 10
sl_points = 25
start_date = datetime(2008, 1, 1)
slow_ema = 50
fast_ema = 20
slippage = 1

left_len_hi = 10
left_len_lo = 10
right_len_hi = 10
right_len_lo = 10

expiration_hours = 24

start_time = time(9,30)
end_time = time(16,0)
session_end = time(17, 0)
session_start = time(18, 0)
weekdays = {0: 'Monday',
            1: 'Tuesday',
            2: 'Wednesday',
            3: 'Thursday',
            4: 'Friday',
            5: 'Thursday',
            6: 'Saturday',
            7: 'Sunday'}

def round_to_quarter(number):
    return round(number * 4) / 4

def get_open_price(pivot_price, direction):
    if direction == 'bullish':
        open_price = pivot_price - (tp_points / 2)
    elif direction == 'bearish':
        open_price = pivot_price + (tp_points / 2)
        
    return round_to_quarter(open_price)

output_folder = Path(r'D:\test_data\futures\pivots')
#data_folder = Path(r'D:\stock_data\intraday\market\futures')
# data_fn = data_folder / 'NQ.parquet'
data_folder = Path(r'D:\stock_data\futures')
data_fn = data_folder / 'nq_2025_2026.csv'
dt_field = 'time' # 'quote_datetime'


#df = pd.read_parquet(data_fn, engine="pyarrow")
df = pd.read_csv(data_fn, parse_dates=[dt_field], engine='pyarrow', usecols=['time', 'open', 'high', 'low', 'close', 'Volume'])
df['time'] = pd.to_datetime(df['time'], utc=True)
df.set_index(dt_field, inplace=True)
df.index = df.index.tz_convert("America/New_York").tz_localize(None)
df.sort_index(inplace=True)

# create emas
df[f'ema{fast_ema}'] = talib.EMA(df['close'].to_numpy(float), timeperiod=fast_ema)
df[f'ema{slow_ema}'] = talib.EMA(df['close'].to_numpy(float), timeperiod=slow_ema)

df['bullish_cross'] = (df[f'ema{fast_ema}'].shift(1) <= df[f'ema{slow_ema}'].shift(1)) & (df[f'ema{fast_ema}'] > df[f'ema{slow_ema}'])
df['bearish_cross'] = (df[f'ema{fast_ema}'].shift(1) >= df[f'ema{slow_ema}'].shift(1)) & (df[f'ema{fast_ema}'] < df[f'ema{slow_ema}'])
all_crosses = df['bullish_cross'] | df['bearish_cross']

# VWAP calcs
df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3

# Calculate price * volume
df['tp_vol'] = df['typical_price'] * df['Volume']

# flag a reset whenever the time matches the futures open time '18:00:00'
df['is_anchor'] = (df.index.time == pd.to_datetime('18:00:00').time())
# Create a cumulative group ID that increments every time an anchor condition is met
df['anchor_group'] = df['is_anchor'].cumsum()

# Compute cumulative sums per anchor group

df['cum_tp_vol'] = df.groupby('anchor_group')['tp_vol'].cumsum()
df['cum_vol'] = df.groupby('anchor_group')['Volume'].cumsum()

# Calculate Anchored VWAP
df['vwap'] = df['cum_tp_vol'] / df['cum_vol']
df['vwap'] = df['vwap'].shift(1)

df = df[df.index.date >= start_date.date()]
#df = df[df.index.date <= (start_date + timedelta(weeks=12)).date()]

pivot_hi_fn = output_folder.joinpath('pivot_highs.pkl')
if pivot_hi_fn.exists():
    with open(pivot_hi_fn, "rb") as file:
        pivot_highs = pickle.load(file)
else:
    pivot_highs = pivot_high(df['high'], left_len_hi, right_len_hi)
    with open(output_folder.joinpath('pivot_highs.pkl'), "wb") as file:
        pickle.dump(pivot_highs, file)
        
pivot_lo_fn = output_folder.joinpath('pivot_lows.pkl')
if pivot_lo_fn.exists():
    with open(pivot_lo_fn, "rb") as file:
        pivot_lows = pickle.load(file)
else:
    pivot_lows  = pivot_low(df['low'], left_len_lo, right_len_lo)
    with open(output_folder.joinpath('pivot_lows.pkl'), "wb") as file:
        pickle.dump(pivot_lows, file)    

pivot_highs = pivot_highs.to_frame()
pivot_highs['pivot_high'] = pivot_highs['pivot_high'].shift(periods=10)
pivot_highs = pivot_highs.dropna()
pivot_highs['invalid'] = False
pivot_highs['open_px'] = pivot_highs['pivot_high'].apply(lambda x: get_open_price(x, 'bullish'))
pivot_highs['target_px'] = pivot_highs['open_px'] + tp_points
pivot_highs['sl_px'] = pivot_highs['open_px'] - sl_points

pivot_lows = pivot_lows.to_frame()
pivot_lows['pivot_low'] = pivot_lows['pivot_low'].shift(periods=10)
pivot_lows = pivot_lows.dropna()
pivot_lows['invalid'] = False
pivot_lows['open_px'] = pivot_lows['pivot_low'].apply(lambda x: get_open_price(x, 'bearish'))
pivot_lows['target_px'] = pivot_lows['open_px'] - tp_points
pivot_lows['sl_px'] = pivot_lows['open_px'] + sl_points

n = len(df)

in_trade = False
open_trades = []
closed_trades = []
daily_record = []
trade_id = 1
direction = None
bias = None
prev_dt = None
equity = 10_000
for i in range(n):
    row = df.iloc[i]
    open_ = row['open']
    high = row['high']
    low = row['low']
    close = row['close']
    vwap = row['vwap']
    # bullish_cross = row['bullish_cross']
    # bearish_cross = row['bearish_cross']
    
    tm = row.name
    dt = tm.date()
    
    if close < vwap:
        bias = "bullish"
        #print(tm, 'bias change', bias)
    if close > vwap:
        bias = "bearish"
        #print(tm, 'bias change', bias)
    #print(tm) # pd.Timestamp(f'{str(datetime(2026,8,31).date())} {time(3,46)}')
    
    for t in open_trades.copy():
        target_px = t['target_px']
        sl_px = t['sl_px']
        if t['direction'] == 'bullish':
            if high >= target_px:
                t['exit_dt'] = tm
                t['exit_px'] = target_px
                t['exit_reason'] = 'profit'
            elif low <= sl_px:
                t['exit_dt'] = tm
                t['exit_px'] = sl_px
                t['exit_reason'] = 'loss'
            # elif bias == 'bearish':
            #     t['exit_dt'] = tm
            #     t['exit_px'] = close
            #     t['exit_reason'] = 'bias change'
        elif t['direction'] == 'bearish':
            if low <= target_px:
                t['exit_dt'] = tm
                t['exit_px'] = target_px
                t['exit_reason'] = 'profit'
            elif high >= sl_px:
                t['exit_dt'] = tm
                t['exit_px'] = sl_px
                t['exit_reason'] = 'loss'
            # elif bias == 'bullish':
            #     t['exit_dt'] = tm
            #     t['exit_px'] = close
            #     t['exit_reason'] = 'bias change'
                
        exit_reason = t.get('exit_reason', None)
        if exit_reason:
            if exit_reason == 'profit':
                t['pnl'] = tp_points * 20
                t['pnl_pct'] = (tp_points * 20) / 1_000
            elif exit_reason == 'loss':
                t['pnl'] = -(sl_points * 20)
                t['pnl_pct'] = -(sl_points * 20) / 1_000
            elif exit_reason == 'bias change':
                if t['direction'] == 'bullish':
                    points = close - t['entry_px']
                elif t['direction'] == 'bearish':
                    points = t['entry_px'] - close
                t['pnl'] = points * 20
                t['pnl_pct'] = (points * 20)/1_000
            t['holding_period'] = (tm - t['entry_dt']).seconds / 60
            open_trades.remove(t)
            closed_trades.append(t)
            equity += t['pnl']
                
            
    pivot_highs.loc[pivot_highs.index < (tm - pd.Timedelta(hours=expiration_hours)), 'invalid'] = True
    recent_highs = pivot_highs.loc[(pivot_highs.index <= tm) & (pivot_highs['invalid'] == False)]
    recent_highs.sort_index(inplace=True, ascending=False)
    
    pivot_lows.loc[pivot_lows.index < (tm - pd.Timedelta(hours=expiration_hours)), 'invalid'] = True
    recent_lows = pivot_lows.loc[(pivot_lows.index <= tm) & (pivot_lows['invalid'] == False)]
    recent_lows.sort_index(inplace=True, ascending=False)
    
    if any(x for x in open_trades if x['direction'] == 'bullish'):
        direction = 'bullish'
    elif any(x for x in open_trades if x['direction'] == 'bearish'):
        direction = 'bearish'
    else:
        direction = None
    

    if len(recent_highs) > 0:
        highs = list(recent_highs.itertuples())
        for h in highs:
            p_hi = h.pivot_high
            p_open = h.open_px
            if low < p_open < high and bias == 'bullish' and direction != 'bearish':
                # open trade
                trade = {
                    "id": trade_id,
                    "direction": 'bullish',
                    "entry_dt": tm,
                    "entry_px": p_open,
                    "target_px": h.target_px,
                    "sl_px": h.sl_px
                    }
                open_trades.append(trade)
                pivot_highs.loc[h.Index, 'invalid'] = True
                trade_id += 1
                
                # check to see if this closed for a profit in the same candle
                if low < h.target_px < high:
                    trade['exit_reason'] = 'profit'
                    trade['exit_dt'] = tm
                    trade['exit_px'] = h.target_px
                    trade['pnl'] = tp_points * 20
                    trade['pnl_pct'] = (tp_points * 20) / 1_000
                    trade['holding_period'] = 1.0
                    equity += trade['pnl']
                
           
            if high > p_hi: # Once price moves past the pivot, mark as invalid
                pivot_highs.loc[h.Index, 'invalid'] = True


        
    if len(recent_lows) > 0:
        lows = list(recent_lows.itertuples())
        for l in lows:
            p_lo = l.pivot_low
            p_open = l.open_px
            if low < p_open < high and bias == 'bearish' and direction != 'bullish':
                # open trade
                trade = {
                    "id": trade_id,
                    "direction": 'bearish',
                    "entry_dt": tm,
                    "entry_px": p_open,
                    "target_px": l.target_px,
                    "sl_px": l.sl_px
                    }
                open_trades.append(trade)
                pivot_lows.loc[l.Index, 'invalid'] = True
                trade_id += 1
                
                # check to see if this closed for a profit in the same candle
                if low < l.target_px < high:
                    trade['exit_reason'] = 'profit'
                    trade['exit_dt'] = tm
                    trade['exit_px'] = h.target_px
                    trade['pnl'] = tp_points * 20
                    trade['pnl_pct'] = (tp_points * 20) / 1_000
                    trade['holding_period'] = 1.0
                    equity += trade['pnl']
                    
            if high > p_lo and low < p_lo:
                pivot_lows.loc[l.Index, 'invalid'] = True
                
    if dt != prev_dt:
        print(dt)
        prev_dt = dt
        daily_record.append({"date": dt, "close": close, "portfolio_value": equity, "in_trade": len(open_trades) > 0})


df_trades = pd.DataFrame(closed_trades)
df_daily = pd.DataFrame(daily_record)
df_daily.set_index('date', inplace=True)

df_trades.to_csv(output_folder.joinpath('2025_26_all_trades_vwap.csv'), index=False)
df_daily.to_csv(output_folder.joinpath('2025_26_all_daily_vwap.csv'), index=True)

portfolio_stats, trade_stats = print_report('NQ', df_trades, df_daily, f"NQ Pivot hi/lo Strategy", frequency='intraday')
print(portfolio_stats)
print(trade_stats)
    
show_time_bucket_pnl(df_trades)
