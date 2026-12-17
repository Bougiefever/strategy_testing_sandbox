import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time
import talib
import itertools
from utility import *
from numba import njit
import csv

def summarize(trades, risk_pct=0.01):
    """
    Summary stats for one backtest run.
    trades: output of run_backtest (needs columns 'R' and 'exit_time'; R is after costs).
    risk_pct: fraction of the account risked per trade (0.01 = 1%).
    """
    if len(trades) == 0:
        return {"n_trades": 0, "win_rate": np.nan, "profit_factor": np.nan,
                "ev_R": np.nan, "ev_pct": np.nan, "max_dd_R": np.nan, "max_dd_pct": np.nan}

    r = trades.sort_values("exit_time")["R"].to_numpy()

    gross_win = r[r > 0].sum()
    gross_loss = -r[r < 0].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else np.inf

    # drawdown in R: fixed risk per trade, P&L added up
    cum_r = np.cumsum(r)
    peak_r = np.maximum.accumulate(np.r_[0.0, cum_r])[1:]       # start at 0
    max_dd_r = (cum_r - peak_r).min()

    # drawdown in % of account: risk_pct of current equity per trade, compounded
    equity = np.cumprod(1.0 + r * risk_pct)
    peak_eq = np.maximum.accumulate(np.r_[1.0, equity])[1:]     # start at 1.0
    max_dd_pct = (equity / peak_eq - 1.0).min()

    return {
        "n_trades": len(r),
        "win_rate": (r > 0).mean(),
        "profit_factor": pf,
        "ev_R": r.mean(),                  # expected value per trade, in R
        "ev_pct": r.mean() * risk_pct,     # expected value per trade, % of account
        "max_dd_R": max_dd_r,              # negative number, e.g. -21.4
        "max_dd_pct": max_dd_pct,          # negative fraction, e.g. -0.19 = -19%
    }

def resample_bars(df1, minutes):
    if (minutes == 1):
        return df1
    out = df1.resample(f"{minutes}min", label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    return out.dropna(subset=["open"])

def add_efficiency_ratio(df, n=20, col="close", by_session=False):
    """
    Kaufman efficiency ratio:
        ER = |close(t) - close(t-n)| / sum(|close(i) - close(i-1)|, i = t-n+1 .. t)
    1 = straight-line move, 0 = all chop. NaN until n bars of history.
    by_session=True: only use bars from the same day (no overnight gap in the window).
    """
    c = df[col]
    abs_diff = c.diff().abs()
    if by_session:
        first_bar = ~df.index.normalize().duplicated()
        abs_diff = abs_diff.mask(first_bar)
    path = abs_diff.rolling(n, min_periods=n).sum()
    net = (c - c.shift(n)).abs()
    er = (net / path).where(path > 0, 0.0)
    df[f"er{n}"] = er.where(path.notna())
    return df

def add_noise_band(df, lookback=14, vm=1.0, bar_label="start",
                   rth_start="09:30", rth_end="16:00", short_session_minutes=60):
    """
    Noise band on a DataFrame that may include overnight bars.
    df: DatetimeIndex in ET, columns open/high/low/close.
    bar_label: "start" if the 09:30 bar is stamped 09:30, "end" if it is stamped 09:35.

    m[slot]  = mean of |close[slot] / O - 1| over the previous `lookback` full cash sessions
    O        = today's cash open (open of the first RTH bar)
    P        = previous cash session close (close of its last RTH bar)
    upper    = max(O, P) * (1 + vm * m)
    lower    = min(O, P) * (1 - vm * m)
    Only RTH bars get values; overnight bars are NaN (noise_signal 0).
    """
    df = df.sort_index().copy()
    t = df.index.time
    s, e = pd.Timestamp(rth_start).time(), pd.Timestamp(rth_end).time()
    rth_mask = (t >= s) & (t < e) if bar_label == "start" else (t > s) & (t <= e)
    rth = df.loc[rth_mask]

    session = rth.index.normalize()
    slot = rth.index.hour * 60 + rth.index.minute

    g = rth.groupby(session)
    O = g["open"].first()
    P = g["close"].last().shift(1)

    # full vs. half-day cash sessions
    last_slot = pd.Series(slot, index=rth.index).groupby(session).max()
    full = last_slot > last_slot.mode().iloc[0] - short_session_minutes

    # |close at slot / O - 1|, one row per session, one column per candle time
    closes = (pd.DataFrame({"s": session, "t": slot, "c": rth["close"].to_numpy()})
              .pivot_table(index="s", columns="t", values="c", aggfunc="last")
              .ffill(axis=1))
    move = closes.div(O, axis=0).sub(1).abs()

    # m = mean over the previous `lookback` full sessions (today excluded)
    m = (move[full.to_numpy()]
         .rolling(lookback, min_periods=lookback).mean().shift(1)
         .reindex(move.index))

    m_bar = m.to_numpy()[m.index.get_indexer(session), m.columns.get_indexer(slot)]
    up_ref = np.fmax(O, P).reindex(session).to_numpy()
    dn_ref = np.fmin(O, P).reindex(session).to_numpy()

    df["m"] = np.nan
    df["noise_upper_band"] = np.nan
    df["noise_lower_band"] = np.nan
    df.loc[rth_mask, "m"] = m_bar
    df.loc[rth_mask, "noise_upper_band"] = up_ref * (1 + vm * m_bar)
    df.loc[rth_mask, "noise_lower_band"] = dn_ref * (1 - vm * m_bar)
    df["noise_signal"] = np.select([df["close"] > df["noise_upper_band"], df["close"] < df["noise_lower_band"]], [1, -1], 0)
    return df

market_holidays = pd.read_csv(r'D:\stock_data\market_holidays.csv', parse_dates=['date'])
half_days = market_holidays[market_holidays['end_time'].notna()]['date']

symbol = 'NQ'
futures_mult = 20
starting_equity = 50_000
start_date = datetime(2025, 1, 1)
end_date = datetime(2026, 12, 1)

trades_fn = Path(rf'D:\test_data\futures\eff_noise_band\test_mr_{symbol}_trades_grid.csv')
daily_fn = Path(rf'D:\test_data\futures\eff_noise_band\test_mr_{symbol}_daily_grid.csv')
# fn_config = rf'D:\test_data\futures\test_eff_noise_band\test_mr_{symbol}_configs.csv'
# with open(fn_config, mode='w', newline='', encoding='utf-8') as f:
#     writer = csv.writer(f)
#     writer.writerow(['Symbol','Run','Channel Len','Bar Count','Noise Band Mult','Minutes','PNL','# Trades','Win Rate','Profit Factor','EV','EV R','EV Pct','Max Drawdown R','Max Drawdown Pct'])


data_path = Path(rf'D:\stock_data\futures\{symbol}.parquet')
df_orig = pd.read_parquet(data_path, engine="pyarrow")


param_grid = {
    'session_open': [time(9, 30)],
    'session_close':  [time(16, 0)],
    'trade_start': [time(9, 35)],
    'trade_end': [time(11, 0)],
    'flatten_time': [time(15, 55)],
    'ema_len' : [12],
    'atr_len' : [14],
    'minutes': [5],
    'channel_len' : [10],
    'efficiency_ratio_len' : [20],
    'noise_band_len' : [14],
    'noise_band_mult': [1],
    'er_th' : [0.10,],
    'sl_atr_mult' : [1.5],
    'trail_atr_mult' : [2.0],
    'bar_length': [10],
}

keys = param_grid.keys()
configs = [dict(zip(keys, values)) for values in itertools.product(*param_grid.values())]
run = 0
all_trades = []
all_daily = []

for config in configs:
    run = run + 1
    print(f'Symbol: {symbol}')
    print(f'Run: {run}')
    print(f'channel_len: {config['channel_len']}')
    print(f'bar_length: {config['bar_length']}')
    print(f'noise_band_mult: {config['noise_band_mult']}')
    print(f'minutes: {config['minutes']}')

    df = df_orig.copy()
    if config['minutes'] > 1:
        df = resample_bars(df, minutes=config['minutes'])

    #df = df[~df.index.normalize().isin(pd.DatetimeIndex(half_days).normalize())]
    # df[f'ema_{config['ema_len']}'] = talib.EMA(df['close'], timeperiod=config['ema_len'])
    # df[f'ema_{config['ema_len']}'] = df[f'ema_{config['ema_len']}'].shift()
    df[f'atr'] = talib.ATR(df['high'].to_numpy(float), df['low'].to_numpy(float), df['close'].to_numpy(float), timeperiod=config['atr_len'])
    df[f'atr'] = df[f'atr'].shift()
        
    df[f'bar_high'] = df['high'].rolling(config['channel_len']).max()
    df[f'bar_high'] = df[f'bar_high'].shift()
    df[f'bar_low'] = df['low'].rolling(config['channel_len']).min()
    df[f'bar_low'] = df[f'bar_low'].shift()
    # df = add_efficiency_ratio(df, n=config['efficiency_ratio_len'], col="close", by_session=True)
    df = add_noise_band(df, lookback=config['noise_band_len'], vm=config['noise_band_mult'], bar_label="start", rth_start="09:30", rth_end="16:00")
    df['above_band'] = df['close'] > df['noise_upper_band']
    df['below_band'] = df['close'] < df['noise_lower_band']
    df['inside_bands'] = (df['close'] <= df['noise_upper_band']) & (df['close'] >= df['noise_lower_band'])
    
    df['cross_up'] = (df['above_band'].shift(1) == False) & (df['above_band'] == True)
    df['cross_from_above'] = (df['above_band'].shift(1, fill_value=False) & df['inside_bands'])
    df['cross_down'] = (df['below_band'].shift(1) == False) & (df['below_band'] == True)
    df['cross_from_below'] = (df['below_band'].shift(1, fill_value=False) & df['inside_bands'])

    if start_date is not None:
        df = df[(df.index >= start_date)]
    if end_date is not None:
        df = df[(df.index <= end_date)]

    #df = df.dropna()
    dts = df.index.normalize().unique()
        

    trade_id = 1
    trades = []
    daily = []
    rt = starting_equity
    prev_dt = None
    pnl_today = 0.0
    total_pnl = 0.0
    close = 0
    trade_today = False

    for dt in dts:
        #print(dt)
        if dt != prev_dt:
            if prev_dt is not None:
                daily_record = {"date": dt, "dt_pnl": pnl_today, "close": close, "portfolio_value": rt, "in_trade": trade_today, 'run': run}
                daily.append(daily_record)
                total_pnl += pnl_today
                trade_today = False
                pnl_today = 0.0
            prev_dt = dt

        df_dt = df[df.index.normalize() == dt]
        df_dt = df_dt.between_time(config['session_open'], config['session_close'])
        if df_dt.empty:
            continue
        day_close = df_dt.iloc[-1]['close']
        day_open = df_dt.iloc[0]['open']
        
        short = False
        long = False
        trade = None
        bar_count = 0
        pending = False

        for tm, row in df_dt.iterrows():
            row_loc = df_dt.index.get_loc(tm)

            low = row['low']
            high = row['high']
            open_ = row['open']
            close = row['close']
            atr = row['atr']
            channel_high = row[f'bar_high']
            channel_low = row[f'bar_low']
            band_upper = row['noise_upper_band']
            band_lower = row['noise_lower_band']
            above = row['above_band']
            below = row['below_band']
            inside = row['inside_bands']
            cross_up = row['cross_up']
            cross_from_above = row['cross_from_above']
            cross_down = row['cross_down']
            cross_from_below = row['cross_from_below']
            
            if short or long:
                bar_count += 1
                           
            
            if pending and long:   
                pending = False
                entry_price = open_
                stop_loss = channel_low - (atr*0.25)
                if day_open - entry_price <= 10.0 or entry_price - stop_loss > 2*atr:
                    long = False
                else:
                    lowest_low = df_dt[:tm]['low'].min()
                    trade = {
                        'run': run,
                        'id': trade_id,
                        'direction': 'long',
                        'entry_time': tm,
                        'exit_time': None,
                        'entry_price': entry_price,
                        'qty': 1,
                        'exit_price': None,
                        'exit_reason': None,
                        'holding_period': None,
                        'pnl': 0.0,
                        'pnl_points': 0.0,
                        'pnl_pct': 0.0,
                        'R': None,
                        'fees': 5.14,
                        'atr': atr,
                        'channel_extreme': channel_low,
                        'stop_loss': stop_loss,
                        'risk_points': entry_price - stop_loss,
                        'max_distance_since_open': lowest_low
                    }
                    trade_id += 1       
                    trade_today = True
                    bar_count = 0

            
            if (long or short) and (tm.time() >= config['flatten_time'] or bar_count >= config['bar_length']):
                trade['exit_time'] = tm
                trade['exit_price'] = open_
                trade['exit_reason'] = 'eod' if tm.time() >= config['flatten_time'] else 'bar count'
                trade['holding_period'] = int(np.floor((trade['exit_time'] - trade['entry_time']).total_seconds() / 60))
                if long:
                    trade['pnl_points'] = trade['exit_price'] - trade['entry_price'] 
                else:
                    trade['pnl_points'] = trade['entry_price'] - trade['exit_price']
                    
                trade['pnl'] = (trade['pnl_points'] * futures_mult) - trade['fees']
                trade['R'] = (trade['pnl_points'] - 0.75) / trade['risk_points']
                trade['pnl_pct'] = trade['R'] * 0.01
                rt += trade['pnl']
                pnl_today += trade['pnl']
                trades.append(trade)
                short = False
                long = False
                continue

            if long:
                if low < stop_loss:
                    trade['exit_time'] = tm
                    trade['exit_price'] = min(open_, stop_loss)
                    trade['exit_reason'] = 'stop loss'
                    trade['holding_period'] = int(np.floor((trade['exit_time'] - trade['entry_time']).total_seconds() / 60))
                    trade['pnl_points'] = trade['exit_price'] - trade['entry_price'] 
                    trade['pnl'] = (trade['pnl_points'] * futures_mult) - trade['fees']
                    trade['R'] = (trade['pnl_points'] - 0.75) / trade['risk_points']
                    trade['pnl_pct'] = trade['R'] * 0.01                     
                    rt += trade['pnl']
                    pnl_today += trade['pnl']
                    long = False
                    trades.append(trade)
                    continue
                
                elif high > day_open:
                    trade['exit_time'] = tm
                    trade['exit_price'] = day_open
                    trade['exit_reason'] = 'profit'
                    trade['holding_period'] = int(np.floor((trade['exit_time'] - trade['entry_time']).total_seconds() / 60))
                    trade['pnl_points'] = trade['exit_price'] - trade['entry_price'] 
                    trade['pnl'] = (trade['pnl_points'] * futures_mult) - trade['fees']
                    trade['R'] = (trade['pnl_points'] - 0.75) / trade['risk_points']
                    trade['pnl_pct'] = trade['R'] * 0.01                                       
                    rt += trade['pnl']
                    pnl_today += trade['pnl']
                    long = False
                    trades.append(trade)
                    continue
                
                elif close < band_lower:
                    trade['exit_time'] = tm
                    trade['exit_price'] = close
                    trade['exit_reason'] = 'closed outside'
                    trade['holding_period'] = int(np.floor((trade['exit_time'] - trade['entry_time']).total_seconds() / 60))
                    trade['pnl_points'] = trade['exit_price'] - trade['entry_price'] 
                    trade['pnl'] = (trade['pnl_points'] * futures_mult) - trade['fees']
                    trade['R'] = (trade['pnl_points'] - 0.75) / trade['risk_points']
                    trade['pnl_pct'] = trade['R'] * 0.01                     
                    rt += trade['pnl']
                    pnl_today += trade['pnl']
                    long = False
                    trades.append(trade)
                    continue    

            elif cross_from_below and not long and tm.time() >= config['trade_start'] and tm.time() <= config['trade_end']:   
                long = True
                pending = True   
                continue                
                    
    print(f'{rt:.2f}')

    print(f'Total PnL: {rt:.2f}')
    print("="*50)
    print("")
    df_daily = pd.DataFrame(daily)
    # #df_daily.to_csv(rf'D:\test_data\futures\eff_noise_band\{symbol}\train{run}_{symbol}_daily_{minutes}min_.csv', index=False)
    df_daily.set_index('date', inplace=True)
    df_trades = pd.DataFrame(trades)
    # #df_trades.to_csv(rf'D:\test_data\futures\eff_noise_band\{symbol}\train{run}_{symbol}_trades_{minutes}min_.csv', index=False)
    port_stats, trade_stats = print_report(symbol, df_trades, df_daily, 'Futures Intraday', 'intraday', print_log=False)    
    summary = summarize(df_trades)
    
    #'Symbol','Run','Channel Len','Bar Count','Noise Band Mult','Minutes','PNL','# Trades','Win Rate','Profit Factor','EV','EV R','EV Pct','Max Drawdown R','Max Drawdown Pct'
    # row = [symbol,run,config['channel_len'],config['bar_length'],config['noise_band_mult'],config['minutes'],total_pnl,summary['n_trades'],summary['win_rate'],summary['profit_factor'],
    #             trade_stats['Expected Value'],summary['ev_R'],summary['ev_pct'],summary['max_dd_R'],summary['max_dd_pct']]
    # with open(fn_config, mode='a', newline='', encoding='utf-8') as f:
    #     writer = csv.writer(f)
    #     writer.writerow(row)
    
    all_trades = all_trades + trades
    all_daily = all_daily + daily
    
    print('='*50)
    
df_trades = pd.DataFrame(all_trades)
df_daily = pd.DataFrame(all_daily)
df_trades.to_csv(trades_fn, index=False)
df_daily.to_csv(daily_fn, index=False)
    # df_trades.to_csv(trades_fn, index=False)
    
    # df_daily.to_csv(daily_fn, index=True)
    
    # df_daily = df_daily.reset_index()
    # if daily_fn.exists():
    #     df_all_daily = pd.read_parquet(daily_fn, engine='pyarrow')
    #     df_daily = pd.concat([df_all_daily, df_daily])
    # df_daily.to_parquet(daily_fn, index=False, engine='pyarrow')
    
    # #'# Trades','Win Rate','Profit Factor','EV','Max Drawdown'
    # total_trades = trade_stats['Total trades']
    # win_rate = trade_stats['Win rate']
    # profit_factor = trade_stats['Profit factor']
    # ev = trade_stats['Expected Value']
    # dd = port_stats['Max drawdown'].split(' ')[0]
    # #[    'Symbol','Run','EMA Len',     'Channel Len',                        'Stop Loss ATR Mult','Trail ATR Mult',     'PNL','# Trades','Win Rate','Profit Factor','EV','Max Drawdown']
    # row = [symbol,run,config['ema_len'],config['channel_len'],config['er_th'],config['sl_atr_mult'],config['trail_atr_mult'],rt,total_trades,win_rate,profit_factor,ev,dd]
    # with open(fn_config, mode='a', newline='', encoding='utf-8') as f:
    #     writer = csv.writer(f)
    #     writer.writerow([symbol,run,config['ema_len'],config['channel_len'],config['er_th'],config['sl_atr_mult'],config['trail_atr_mult'],rt,
    #                        total_trades,win_rate,profit_factor,ev,dd])

        