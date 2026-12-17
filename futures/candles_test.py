import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time, timedelta
from displacement import displacement
from utility import *
from tools import last_bar

data_folder = Path(r'D:\stock_data\futures')
output_folder = Path(r'D:\test_data\futures\candles')
start_date = datetime(2026, 3, 22, 18, 0)
fn = 'NQ_1000T.csv'
agg_rows = 2
run = 19
require_fvg = False
requre_break = False
blackout_start = time(11, 0)
blackout_end = time(14, 0)
session_start_time = time(18,0)
last_bar_time = "16:45"


df = pd.read_csv(data_folder / fn)
if agg_rows > 1:
    df = df.groupby(np.arange(len(df)) // agg_rows).agg({'time': 'first', 'open': 'first', 'high': 'max', 'low':'min', 'close': 'last', 'Volume': 'sum'})
df['time'] = pd.to_datetime(df['time'])
df.set_index("time", inplace=True)
df.index = df.index.tz_convert("America/New_York").tz_localize(None)
df = df.loc[df.index >= start_date]
df['last_bar'] = last_bar(df, end_time_str = last_bar_time)

# simple trend 
df["lookup_time"] = df.index

ref = df[["lookup_time", "close"]]
ref["lookup_time"] = ref["lookup_time"] - pd.Timedelta(hours=8)
ref = ref.rename(columns={"lookup_time": "ref_time", "close": "trend_ref"})

df = pd.merge_asof(df, ref, left_on="lookup_time", right_on="ref_time", direction="backward", tolerance=pd.Timedelta(hours=2))
df["trend_up"] = df["close"] > df["trend_ref"].where(df["trend_ref"].notna())
df.set_index("lookup_time", inplace=True)
df = df[['open', 'high', 'low', 'close', 'Volume', 'last_bar', 'trend_up']]

disp_bars = displacement(df, require_fvg=require_fvg, require_break=require_fvg)


df = pd.merge(left=df, right=disp_bars, left_index=True, right_index=True, how="inner")

equity = 20_000
profit_target = 37.5
stop_loss = 25
margin = 1_000

daily_record = []
trades = []
trade_no = 0
prev_dt = None
can_trade = True
session_flat = False
blackout_hours = False
eod_flagged = False
units = 0


for tm, row in df.iterrows():
    dt = tm.date()
    
    # gather the data values
    eod_bar = row['last_bar']
    signal = row['displ_signal']
    close = row['close']
    open_ = row['open']
    high = row['high']
    low = row['low']
    trend_up = row['trend_up']
    atr = row['atr']
    body_pct = row['body_pct']
    range_atr = row['range_atr']
    fvg_up_size = row['fvg_up_size']
    fvg_dn_size = row['fvg_dn_size']
    
    if eod_bar:
        eod_flagged = True
    if session_flat and tm >= pd.Timestamp(f'{dt} {session_start_time}'):
        eod_flagged = False
    blackout = (tm.time() >= blackout_start and tm.time() <= blackout_end)

    session_flat = eod_flagged and tm < pd.Timestamp(f'{dt} {session_start_time}')
    
    # can trade if 
    #   - there is a signal
    #   - we are not inside of blackout hours
    #   - this is not the last bar before the last 15 minutes of market hours
    #   - this is not after the eod bar but before the new session starts
    #   - we do not already have two trades on
    can_trade = signal != 0 and not blackout and not eod_flagged and not session_flat and units * signal >= 0 and abs(units) < 2   

    open_trades = [x for x in trades if x['trade_closed'] == False]
    for t in open_trades.copy():
        id = t['id']
        direction = t['direction']
        profit_px = t['profit_px']
        stop_px = t['stop_px']
        entry_px = t['entry_px']
        to_close = False
        exit_reason = ""
        ambiguous = False
        armed = t['armed']

        if direction == "bullish":
            if low <= stop_px:
                exit_px = stop_px
                exit_reason = "loss"
                to_close = True
            
            if trend_up and not to_close: # only close for profit if trend is up 
                if not armed:
                    t['armed'] = armed = True

                if profit_px >= low and profit_px <= high: # was the profit price hit any time in this bar
                    exit_px = profit_px
                    exit_reason = "profit target"
                    to_close = True
                elif armed and close > profit_px:
                    exit_px = close
                    exit_reason = "trend target"
                    to_close = True

            if to_close:
                ambiguous = True if high >= profit_px and low <= stop_px else False
                points = exit_px - entry_px
                units -= 1

        elif direction == "bearish":
            if high >= stop_px:
                exit_px = stop_px
                exit_reason = "loss"
                to_close = True
            
            if not trend_up and not to_close:
                if not armed:
                    t['armed'] = armed = True
                    
                if profit_px <= high and profit_px >= low:
                    exit_px = profit_px
                    exit_reason = "profit target"
                    to_close = True
                elif armed and close < profit_px:
                    exit_px = close
                    exit_reason = "trend target"
                    to_close = True
            
            if to_close:
                ambiguous = True if low <= profit_px and high >= stop_px else False
                points = entry_px - exit_px
                units += 1
                
        if session_flat or eod_bar and not to_close:
            exit_dt = tm
            exit_px = close
            if direction == "bullish":
                points = exit_px - entry_px
                units -= 1
            else:
                points = entry_px - exit_px
                units += 1
                
            exit_reason = "eod"
            to_close = True

        if to_close:
            pnl = points * 20
            pnl_pct = pnl / margin
            open_tm = t['entry_dt']
            hold_time = int(np.floor((tm - open_tm).total_seconds() / 60))
            t['trade_closed'] = True
            t['points'] = points
            t['pnl'] = pnl
            t['pnl_pct'] = pnl_pct
            t['exit_dt'] = tm
            t['exit_px'] = exit_px
            t['exit_reason'] = exit_reason
            t['holding_period'] = hold_time
            t['ambiguous'] = ambiguous
            t['atr'] = atr
            t['body_pct'] = body_pct
            t['range_atr'] = range_atr
            t['fvg_up_size'] = fvg_up_size
            t['fvg_dn_size'] = fvg_dn_size
            t['exit_bar_high'] = high
            t['exit_bar_low'] = low
            t['exit_bar_close'] = close
            
            equity += pnl
            print(f'{tm}  close {trade_no} pnl: {pnl}  {equity}')
            open_trades.remove(t)
            
    if dt != prev_dt and eod_bar:
        prev_dt = dt
        daily_record.append({"date": dt, "portfolio_value": equity, "in_trade": len(open_trades) > 0, "close": close})
    
    if not can_trade:
        continue # no new trades during blackout time or after eod ending time or when two positions are already active

    trade_no = trade_no + 1
    
    if signal == 1:
        entry_px = close
        profit_px = close + profit_target
        stop_px = close - stop_loss
        trade = {"id": trade_no,
                 "direction": "bullish",
                 "entry_dt": tm,
                 "entry_px": entry_px,
                 "profit_px": profit_px,
                 "stop_px": stop_px,
                 "exit_dt": None,
                 "exit_px": None,
                 "trade_closed": False,
                 "points": None,
                 "pnl": None,
                 "holding_period": None,
                 "exit_reason": None,
                 "ambiguous": None,
                 "armed": False}
        trades.append(trade)
        units += 1
        print(f'{tm}  open {trade_no} bullish ')
    elif signal == -1:
        entry_px = close
        profit_px = close - profit_target
        stop_px = close + stop_loss
        trade = {"id": trade_no,
                "direction": "bearish",
                "entry_dt": tm,
                "entry_px": entry_px,
                "profit_px": profit_px,
                "stop_px": stop_px,
                "exit_dt": None,
                "exit_px": None,
                "trade_closed": False,
                "points": None,
                "pnl": None,
                "holding_period": None,
                "exit_reason": None,
                "ambiguous": None,
                "armed": False}
        trades.append(trade)
        units -= 1
        print(f'{tm}  open {trade_no} bearish ')
df_trades = pd.DataFrame(trades)
df_daily_record = pd.DataFrame(daily_record)

df_trades.to_csv(output_folder.joinpath(f'trades_{run}.csv'), index=False)
df_daily_record.to_csv(output_folder.joinpath(f'daily_record_{run}.csv'), index=False)

portfolio_stats, trade_stats = print_report('NQ', df_trades, df_daily_record, f"NQ Candle Strategy", frequency='intraday')
trade_stats.to_csv(output_folder.joinpath(f'trade_stats_{run}.csv'), index=True)
portfolio_stats.to_csv(output_folder.joinpath(f'portfolio_stats_{run}.csv'), index=True)

with open(output_folder.joinpath(f'run_{run}.txt'), 'w') as f:
    f.write(f'{agg_rows}000T chart\n')
    f.write(f'require_fvg, {require_fvg}\nrequire_break={requre_break}\n')
    f.write(f'timeframe, {agg_rows}000T\n')
    f.write(f'profit_target, {profit_target}\n')
    f.write(f'stop_loss, {stop_loss}\n')
    f.write(f'eod logic added\n')
    f.write('blackout time 10:00-13:00 changed\n')
    f.write('only close for profit if trend is up - close compared to px 8 hours ago\n')
    f.write('fix bug where trade opens on last bar\n')
    f.write('fix issue with holding both long and short trades simultaneously\n')
    f.write('flag profit exit type\n')
    f.write('fix early exit when trend agrees with trade direction\n')