import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import talib
from utility import print_report
import sys

def calculate_pnl(trade, direction):
    units = trade['units']
    qty = trade['qty'] / units
    prices = trade['fills']
    pnl = 0.0
    
    for p in prices:
        entry_ = p * qty
        end_ = t.close * qty
        if direction == 'long':
            pnl += end_ - entry_
        else:
            pnl += entry_ - end_
    
    return pnl

daily_prices_folder = Path(r'D:\stock_data\daily')

tickers = ['SPY', 'QQQ']
stop_atr = 4.0
risk = 0.01
risk_dollars = 1_000
breakout_len = 20
max_units = 3
ema_len = 100
start_date = datetime(2015, 1, 1)
end_date = datetime(2024, 12, 31)
long_only = True
short_only = False

dfs = []
for ticker in tickers:
    df = pd.read_parquet(daily_prices_folder.joinpath(f'{ticker}.parquet'))
    df = df[['symbol', 'quote_datetime', 'open', 'high', 'low', 'close', 'volume']]
    df['atr'] = talib.ATR(df['high'].to_numpy(float), df['low'].to_numpy(float), df['close'].to_numpy(float), timeperiod=breakout_len)
    df['ema'] = talib.EMA(df['close'].to_numpy(float), timeperiod=ema_len)
    df['highest'] = df['high'].rolling(breakout_len).max().shift(1)
    df['lowest'] = df['low'].rolling(breakout_len).min().shift(1)
    df['long_signal'] = (df['close'] > df['highest']) & (df['close'] > df['ema'])
    df['short_signal'] = (df['close'] < df['lowest']) & (df['close'] < df['ema'])
    df = df[(df['quote_datetime'] >= start_date) & (df['quote_datetime'] <= end_date)]
    df.set_index('quote_datetime', inplace=True)
df = pd.concat(dfs)

equity = 50_000

long = False
short = False
trade = None
trade_id = 1
trades = []
daily = []

for t in df.itertuples():
    
    dt = t.Index
    print(dt, equity)
        
    if long:
        stop_loss = trade['stop_loss']
        candidate_stop_loss = t.close - (t.atr*stop_atr)
        trade['stop_loss'] = candidate_stop_loss if candidate_stop_loss > stop_loss else stop_loss
        if t.close < stop_loss:
            long = False
            trade['exit_date'] = dt
            trade['exit_price'] = t.close
            units = trade['units']
            qty = trade['qty'] / units
            prices = trade['fills']
            trade['pnl'] = calculate_pnl(trade, 'long')
            trade['pnl_pct'] = trade['pnl'] / equity
            trade['exit_reason'] = 'stop loss'
            trade['holding_period'] = (dt - trade['entry_date']).days
            trade['R'] = trade['pnl'] / trade['R']
            trade['max_pnl'] = trade['pnl'] if trade['max_pnl'] is None else trade['max_pnl']
            trade['min_pnl'] = trade['pnl'] if trade['min_pnl'] is None else trade['min_pnl']
            equity += trade['pnl']
            trades.append(trade)
            trade = None
            
            
        else:
            pnl = calculate_pnl(trade, 'long')
            trade['max_pnl'] = pnl if trade['max_pnl'] is None else pnl if pnl > trade['max_pnl'] else trade['max_pnl']
            trade['min_pnl'] = pnl if trade['min_pnl'] is None else pnl if pnl < trade['min_pnl'] else trade['min_pnl']
            units = trade['units']
            last_fill = trade['fills'][-1]
            if units < 3:
                add_price = (atr * 0.5) + last_fill
                if t.close > add_price:
                    qty = trade['qty']
                    trade['units'] = units + 1
                    trade['fills'].append(t.close)
                    trade['qty'] = (qty / units) + qty
                    
    if short:
        stop_loss = trade['stop_loss']
        candidate_stop_loss = t.close + (t.atr*stop_atr)
        trade['stop_loss'] = candidate_stop_loss if candidate_stop_loss < stop_loss else stop_loss
        if t.close < stop_loss:
            short = False
            trade['exit_date'] = dt
            trade['exit_price'] = t.close
            units = trade['units']
            qty = trade['qty'] / units
            prices = trade['fills']
            trade['pnl'] = calculate_pnl(trade, 'short')
            trade['pnl_pct'] = trade['pnl'] / equity
            trade['exit_reason'] = 'stop loss'
            trade['holding_period'] = (dt - trade['entry_date']).days
            trade['R'] = trade['pnl'] / trade['R']
            trade['max_pnl'] = trade['pnl'] if trade['max_pnl'] is None else trade['max_pnl']
            trade['min_pnl'] = trade['pnl'] if trade['min_pnl'] is None else trade['min_pnl']            
            equity += trade['pnl']
            trades.append(trade)
            trade = None
           
            
        else:
            pnl = calculate_pnl(trade, 'short')
            trade['max_pnl'] = trade['pnl'] if trade['max_pnl'] is None else trade['max_pnl']
            trade['min_pnl'] = trade['pnl'] if trade['min_pnl'] is None else trade['min_pnl']
            units = trade['units']
            last_fill = trade['fills'][-1]
            if units < 3:
                add_price = (atr * 0.5) + last_fill
                if t.close < add_price:
                    qty = trade['qty']
                    trade['units'] = units + 1
                    trade['fills'].append(t.close)
                    trade['qty'] = (qty / units) + qty

        
    if t.long_signal and trade is None and not short_only:
        entry_price = t.close
        atr = t.atr
        stop_loss = entry_price - (atr*3)
        qty = max(1, int(np.floor((equity * risk)/(entry_price - stop_loss))))
        r = (atr*3) * qty
        trade = {
            'id': trade_id,
            'symbol': t.symbol,
            'entry_date': dt,
            'direction': 'long',
            'entry_price': entry_price,
            'fills': [entry_price,],
            'stop_loss': stop_loss,
            'qty': qty,
            'units': 1,
            'atr': atr,
            'R': r,
            'exit_reason': None,
            'max_pnl': None,
            'min_pnl': None,
        }
        
        trade_id += 1
        long = True
    
    if t.short_signal and trade is None and not long_only:
        entry_price = t.close
        atr = t.atr
        stop_loss = entry_price + (atr*3) 
        qty = max(1, int(np.floor((equity * risk)/(stop_loss - entry_price))))
        r = (atr*3) * qty
        trade = {
            'id': trade_id,
            'symbol': t.symbol,
            'entry_date': dt,
            'direction': 'short',
            'entry_price': entry_price,
            'fills': [entry_price,],
            'stop_loss': stop_loss,
            'qty': qty,
            'units': 1,
            'atr': atr,
            'R': r,
            'exit_reason': None,
            'max_pnl': None,
            'min_pnl': None,
        }
        
        trade_id += 1
        short = True
        
    daily_record = {"date": dt,  "close": t.close, "portfolio_value": equity, "in_trade": trade is not None}
    daily.append(daily_record)

open_trades = [t for t in trades if t['exit_reason'] is None]
for tr in open_trades:
    tr['exit_dt'] = dt
    tr['exit_price'] = t.close
    units = tr['units']
    qty = tr['qty'] / units
    prices = tr['fills']
    pnl = 0.0
    for p in prices:
        entry_ = p * qty
        end_ = t.close * qty
        pnl += end_ - entry_
    tr['pnl'] = pnl
    tr['exit_reason'] = 'end of run'
        
df_trades = pd.DataFrame(trades)
df_daily = pd.DataFrame(daily)
df_daily.set_index('date', inplace=True)


port_stats, trade_stats = print_report(ticker, df_trades, df_daily, 'Trends')
output_folder = Path(r'D:\test_data\basic\trend')
df_trades.to_csv(output_folder.joinpath(f'train_all_trend_trades.csv'), index=False)
df_daily.to_csv(output_folder.joinpath(f'train_all_trend_daily.csv'), index=True)