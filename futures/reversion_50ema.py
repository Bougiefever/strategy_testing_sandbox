import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time, timedelta
import pickle
from collections import deque
from utility import first_true_ts, print_report
import talib

def calculate_keltner_channels(df, ema_period=20, atr_period=10, multiplier=2):
    closes = df['close'].to_numpy()
    highs = df['high'].to_numpy()
    lows = df['low'].to_numpy()
    
    middle_line = talib.EMA(closes, timeperiod=ema_period)
    atr = talib.ATR(highs, lows, closes, timeperiod=atr_period)
    upper_band = middle_line + (multiplier * atr)
    lower_band = middle_line - (multiplier * atr)
    
    df['kc_middle'] = middle_line
    df['kc_upper'] = upper_band
    df['kc_lower'] = lower_band
    df['kc_atr'] = atr

    return df


if __name__ == "__main__":
    start_date = datetime(2026, 6, 1)
    start_trade_time = time(6, 0)
    end_day_time = time(16, 59)
    end_trade_time = time(16, 0)
    flatten_time = time(16, 30)
    
    min_body_pct = 0.6
    atr_len = 200
    atr_mult = 1.5
    
    output_folder = Path(r'D:\test_data\futures\htf_pivots')
    fn = Path(r'D:\stock_data\futures\NQ.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df = df[df.index >= start_date]
    
    # current tf
    df['ema50'] = talib.EMA(df['close'].to_numpy(float), timeperiod=50)
    df['std50'] = df['close'].rolling(50).std(ddof=0)
    df['upper'] = df['ema50'] + (2 * df['std50'])
    df['lower'] = df['ema50'] - (2 * df['std50'])
    
    # 1 hour
    df_onehour = df.resample('1h').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
    df_onehour['ema50'] = talib.EMA(df_onehour['close'].to_numpy(float), timeperiod=50)
    df_mapped = df_onehour.reindex(df.index, method='ffill')
    df['ema50_1h'] = df_mapped['ema50']
    
    # 4 hour
    df_fourhour = df.resample('4h').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
    df_fourhour['ema50'] = talib.EMA(df_fourhour['close'].to_numpy(float), timeperiod=50)
    df_mapped = df_fourhour.reindex(df.index, method='ffill')
    df['ema50_4h'] = df_mapped['ema50']
    
    # daily
    df_daily = df.resample('d').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
    df_daily['ema50'] = talib.EMA(df_daily['close'].to_numpy(float), timeperiod=50)
    df_mapped = df_daily.reindex(df.index, method='ffill')
    df['ema50_d'] = df_mapped['ema50']
    
    
    df['session'] = df.index.normalize() #(df.index + pd.Timedelta(hours=6)).normalize()
    session_groups = list(df.groupby('session'))
    trade_id = 1
    trades = []
    daily_record = []
    running_total = 0
    for i in range(1, len(session_groups) - 1):
        dt = session_groups[i][0].date()
        print(dt)
        session = session_groups[i][1]
        start_tm = pd.Timestamp(f'{str(dt)} {start_trade_time}')
        eod_tm = pd.Timestamp(f'{str(dt)} {end_day_time}')
        stop_trade_time = pd.Timestamp(f'{str(dt)} {end_trade_time}')
        flatten_time = pd.Timestamp(f'{str(dt)} {flatten_time}')

        if session.iloc[0].name > eod_tm:
            continue
        
        session = session[(session.index >= start_tm) & (session.index <= eod_tm)]
        if session.empty:
            continue
    
        df_dt = df[(df.index >= start_tm) & (df.index <= eod_tm)]
        in_trade = False
        pending_short = False
        pending_long = False
        position = None
        for t in df_dt.itertuples():
            current_tm = t.Index
            ema_50 = t.ema50
            upper = t.upper
            lower = t.lower
            open_ = t.open
            high = t.high
            low = t.low
            close = t.close
            
            # try to open new position
            if position is None and current_tm < stop_trade_time:
                if close > upper:
                    pending_short = True
                    pending_long = False
                elif close < lower:
                    pending_long = True
                    pending_short = False
                
                elif pending_short and close < upper and close > ema_50:
                    position = {
                        'id': trade_id,
                        'entry_dt': current_tm,
                        'entry_px': close,
                        'profit_px': ema_50,
                        'sl_px': high,
                        'direction': 'short',
                        'qty': 1,
                        'fees': 0.78,
                        # 'exit_dt': None,
                        # 'exit_px': None,
                        # 'exit_reason': None,
                        # 'pnl': None,
                        # 'pnl_pct': None,
                        # 'net_pnl': None,
                        # 'holding_period': None, # int(np.floor((exit_tm - tm).total_seconds() / 60)),    
                    }
                    
                elif pending_long and close > lower and close < ema_50:
                    position = {
                        'id': trade_id,
                        'entry_dt': current_tm,
                        'entry_px': close,
                        'profit_px': ema_50,
                        'sl_px': low,
                        'direction': 'long',
                        'qty': 1,
                        'fees': 0.78,
                        # 'exit_dt': None,
                        # 'exit_px': None,
                        # 'exit_reason': None,
                        # 'pnl': None,
                        # 'pnl_pct': None,
                        # 'net_pnl': None,
                        # 'holding_period': None, # int(np.floor((exit_tm - tm).total_seconds() / 60)),    
                    }
                if position is not None:
                    trade_id += 1
                    
            elif position is not None:
                # check for profit target
                direction = position['direction']
                stop_loss = position['sl_px']
                exit_reason = None
                
                if current_tm == flatten_time:
                    position['exit_px'] = close
                    exit_reason = 'eod'
                else:
                    if direction == 'long':

                        if low < stop_loss:
                            position['exit_px'] = stop_loss
                            exit_reason = 'stop loss'
                        elif high > ema_50:
                            position['exit_px'] = ema_50
                            exit_reason = 'profit'
                            
                    elif direction == 'short':

                        if high > stop_loss:
                            position['exit_px'] = stop_loss
                            exit_reason = 'stop loss'
                        elif low < ema_50:
                            position['exit_px'] = ema_50
                            exit_reason = 'profit'
                        
                
                if exit_reason is not None:
                    entry_tm = position['entry_dt']
                    pnl = (position['exit_px'] - position['entry_px']) * 20
                    if direction == 'short':
                        pnl = pnl * -1
                    position['pnl'] = pnl
                    position['exit_dt'] = current_tm
                    position['holding_period'] =int(np.floor((current_tm - entry_tm).total_seconds() / 60))
                    trades.append(position)
                    position = None
                        
                        
        pass    
            
            # open_trades = [x for x in trades if x['exit_dt'] is None]
            # for trade in open_trades:
            #     direction = trade['direction']
            #     profit_px = trade['profit_px']
            #     sl_px = trade['sl_px']
            #     exit_reason = None
            #     if current_tm.time() >= stop_time:
            #         exit_reason = 'eod'
            #         exit_px = close
                    
            #     if direction == 'bearish':
            #         if high >= sl_px:
            #             exit_px = sl_px
            #             exit_reason = 'loss'
            #         elif low <= profit_px:
            #             exit_px = profit_px
            #             exit_reason = 'profit'
                            
            #     if not exit_reason is None:
            #         pnl = (exit_px - trade['entry_px'] ) * 20
            #         pnl = pnl if direction == 'bullish' else pnl * -1
            #         trade['exit_px'] = exit_px
            #         trade['exit_dt'] = current_tm
            #         trade['exit_reason'] = exit_reason
            #         trade['pnl']
            #         trade['holding_period'] = int(np.floor((current_tm - trade['entry_dt']).total_seconds() / 60)),
            #         trade_id += 1
            #         in_trade = False
                
            
            # if t.price_outside_ema_upper and t.price_outside_kc_upper and t.kc_outside_ema_upper and not in_trade and not pending_bearish:
            #     pending_bearish = True
            #     # if ema_50 - close >= 10.0:
                
                    
            # if pending_bearish and close < upper:
            #     in_trade = True
            #     profit_px = ema_50
            #     sl_px = high
            #     pending_bearish = False
            #     trade = {
                
            #         'id': trade_id,
            #         'entry_dt': current_tm,
            #         'entry_px': close,
            #         'profit_px': profit_px,
            #         'sl_px': sl_px,
            #         'direction': 'bearish',
            #         'qty': 1,
            #         'fees': 0.78,
            #         'exit_dt': None,
            #         'exit_px': None,
            #         'exit_reason': None,
            #         'pnl': None,
            #         'pnl_pct': None,
            #         'net_pnl': None,
            #         'holding_period': None, # int(np.floor((exit_tm - tm).total_seconds() / 60)),    
            #     }
            #     trades.append(trade)
    
            # pass
    
    
    # df['atr'] = talib.ATR(df['high'].to_numpy(float), df['low'].to_numpy(float), df['close'].to_numpy(float), timeperiod=atr_len)
    # df['candle_range'] = df['high'] - df['low']
    # df['body'] = df.apply(lambda x: abs(x['close'] - x['open']), axis=1)
    # df['body_pct'] = df.apply(lambda x: 0 if x['candle_range'] == 0 else x['body'] / x['candle_range'], axis=1)
    # df['big_bull'] = df.apply(lambda x: (x['body_pct'] >= min_body_pct) & (x['close'] > x['open']), axis=1)
    # df['big_bear'] = df.apply(lambda x: (x['body_pct'] >= min_body_pct) & (x['open'] > x['close']), axis=1)
    # df['big_range'] = df.apply(lambda x: x['atr'] < 0 and x['candle_range'] >= x['atr'] * atr_mult, axis=1)
    # df['displ_bull'] = df.apply(lambda x: x['big_range'] and x['big_bull'], axis=1)
    # df['displ_bear'] = df.apply(lambda x: x['big_range'] and x['big_bear'], axis=1)