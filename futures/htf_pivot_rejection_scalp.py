import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time, timedelta
import pickle
from collections import deque
from utility import first_true_ts, print_report, drop_opposing_overlaps
import talib


def get_source_bar(row, signal_type):
    src_bar = pd.NaT
    if signal_type == "pivot_low":
        pl = row['pl']
        pl_from_current = row['pl_from_current']
        if pl and pl_from_current:
            src_bar = row.name
        elif pl and not pl_from_current:
            src_bar = row['prev_idx']
    else:
        ph = row['ph']
        ph_from_current = row['ph_from_current']
        if ph and ph_from_current:
            src_bar = row.name
        elif ph and not ph_from_current:
            src_bar = row['prev_idx']
            
    return src_bar


def get_exact_time(row, signal_type): #df_htf['t_low'] = df.apply(lambda x: x['t_low'] if x['pl'] else pd.NaT, axis=1)
    exact_time = pd.NaT
    if signal_type == "pivot_low":
        pl = row['pl']
        if pl:
            exact_time = row['t_low']
    else:
        ph = row['ph']
        if ph:
            exact_time = row['t_high']
            
    return exact_time
    

params = {
    'symbol': 'NQ',
    'htf': 5,
    'max_pivots': 20,
    'vol_threshold': 5.0,
    'vol_ma_window': 20,
    'start_trade_time': time(8,0),
    'end_trade_time': time(15, 0),
    'eod': time(16,0),
    'session_start_time': time(18, 0),
    'session_stop_time': time(17, 0),
    'fee_per_trade': 2.58,
    'futures_multiple': 20,
    'margin_required': 1_000,
    'profit_points': 15,
    'sl_points': 30,
    'slippage': 1.0,
}

trade_id = 1


def get_htf_pivots(df, df_htf):
    df_htf['open_1'] = df_htf['open'].shift(1)
    df_htf['high_1'] = df_htf['high'].shift(1)
    df_htf['low_1'] = df_htf['low'].shift(1)  
    df_htf['close_1'] = df_htf['close'].shift(1)

    df_htf['prev_idx'] = df_htf.index.shift(-1, freq='5min')
    df_htf['confirm_tm'] = df_htf.index.shift(1, freq='5min')

    df_htf['bullish'] = df_htf['close'] > df_htf['open']
    df_htf['prev_bullish'] = df_htf['close_1'] > df_htf['open_1']

    df_htf['pl'] = df_htf['bullish'] & ~df_htf['prev_bullish'] & pd.notna(df_htf['low_1'])
    df_htf['pl_from_current'] = df_htf['low'] <= df_htf['low_1']
    df_htf['pl_src_bar'] = df_htf.apply(lambda x: get_source_bar(x, "pivot_low"), axis=1)
    df_htf['pl_price'] = df_htf.apply(lambda x: (min(x['low'], x['low_1'])), axis=1) 

    df_htf['ph'] = ~df_htf['bullish'] & df_htf['prev_bullish'] & pd.notna(df_htf['high_1'])
    df_htf['ph_from_current'] = df_htf['high'] >= df_htf['high_1']
    df_htf['ph_src_bar'] = df_htf.apply(lambda x: get_source_bar(x, "pivot_high"), axis=1)
    df_htf['ph_price'] = df_htf.apply(lambda x: (max(x['high'], x['high_1'])), axis=1) 

    bucket = df.index.floor('5min')

    t_low = df['low'].groupby(bucket).idxmin().reindex(df_htf.index)
    df_htf['t_low'] = t_low.where(df_htf['pl_from_current'], t_low.shift(1)).where(df_htf['pl'])
    t_high = df['high'].groupby(bucket).idxmax().reindex(df_htf.index)
    df_htf['t_high'] = t_high.where(df_htf['ph_from_current'], t_high.shift(1)).where(df_htf['ph'])

    pivot_lows = []
    pivot_highs = []
    pivot_id = 1
    for _, row in df_htf.iterrows():
        pl = row['pl']
        ph = row['ph']
        if pl or ph:
            pivot_type = 'low' if pl else 'high'
            p_tm = row['t_low'] if pl else row['t_high']
            price = row['pl_price'] if pl else row['ph_price']
            
            pivot = {
                'id': pivot_id,
                'pivot_type': pivot_type,
                'pivot_price': price,
                'pivot_time': p_tm,
                'confirm_tm': row['confirm_tm'],
                'interacted': False,
            }
            
            if pl:
                pivot_lows.append(pivot)
            else:
                pivot_highs.append(pivot)
            
            pivot_id += 1
    
    return pivot_lows, pivot_highs



def get_exit(profit_dt, stop_dt, eod_dt, profit_px, stop_px, eod_px):
    if pd.notna(profit_dt):
        if (pd.isna(stop_dt) or profit_dt < stop_dt) and profit_dt < eod_dt:
            exit_px = profit_px
            exit_dt = profit_dt
            exit_reason = 'profit'
            return exit_px, exit_dt, exit_reason
    if pd.notna(stop_dt) and stop_dt < eod_dt:
        exit_px = stop_px
        exit_dt = stop_dt
        exit_reason = 'stopped'
        return exit_px, exit_dt, exit_reason

    return eod_px, eod_dt, 'eod close'


def trim_pivots(pivots, dt, df):
    # remove old pivots
    trim_dt = dt - pd.Timedelta(days=1)
    pivots = [x for x in pivots if x['pivot_time'] >= trim_dt]
    df_dt = df.loc[:dt]
    # remove pivots that have been hit
    for p in [p for p in pivots if p['interacted'] == False]:
        pivot_dt = p['confirm_tm']
        price = p['pivot_price']
        scan_window = df_dt.loc[pivot_dt:]
        scan = scan_window['low'] < price if p['pivot_type'] == 'low' else scan_window['high'] > price
        touch_dt = first_true_ts(scan)
        if not pd.isna(touch_dt):
            p['interacted'] = True
    
    pivots = [x for x in pivots if x['interacted'] == False]
    return pivots

def evaluate_pivot(pivot, data, df):
    tm = data.Index
    eod_tm = df.iloc[-1].name
    eod_px = df.iloc[-1].close
    pivot_id = pivot['id']
    pivot_type = pivot['pivot_type']
    price = pivot['pivot_price']
    tm_created = pivot['pivot_time']
    direction = 'long' if pivot_type == 'low' else 'short'
    
    if pivot_type == 'low':
        price_touched = data.low < price
    else:
        price_touched = data.high > price
        
    if not price_touched:
        return None
    
    # set price target and stop loss
    profit_px = price + params['profit_points'] if pivot_type == 'low' else price - params['profit_points']
    sl_px = price - params['sl_points'] if pivot_type == 'low' else price + params['sl_points']
    
    # create scan for which price gets hit first
    scan_start = tm + pd.Timedelta(minutes=1)
    profit_scan_window = df.loc[scan_start:]
    sl_scan_window = df.loc[tm:]
    profit_scan = profit_scan_window['high'] > profit_px if pivot_type == 'low' else profit_scan_window['low'] < profit_px
    sl_scan = sl_scan_window['low'] < sl_px if pivot_type == 'low' else sl_scan_window['high'] > sl_px
    
    # run scan to find time
    profit_tm = first_true_ts(profit_scan)
    sl_tm = first_true_ts(sl_scan)
    
    # get result of the trade
    exit_px, exit_tm, exit_reason = get_exit(profit_tm, sl_tm, eod_tm, profit_px, sl_px, eod_px)
    
    if direction == "long":
        points = exit_px - price
        
    if direction == "short":
        points = price - exit_px
        
    pnl = points * params['futures_multiple']
    fees = 1.32
    pnl_pct = pnl / params['margin_required']
    net_pnl = pnl - fees
    
    pivot_duration = (exit_tm - tm_created).total_seconds()
    
    global trade_id
    trade = {
        'id': trade_id,
        'pivot_id': pivot_id,
        'pivot_tm': pivot['pivot_time'],
        'pivot_type': pivot_type,
        'symbol': params['symbol'],
        'entry_dt': tm,
        'time': tm.time(),
        'exit_dt': exit_tm,
        'entry_px': price,
        'exit_px': exit_px,
        'profit_target': profit_px,
        'stop_loss_target': sl_px,
        'exit_reason': exit_reason,
        'pnl': pnl,
        'pnl_pct': pnl_pct,
        'net_pnl': net_pnl,
        'direction': direction,
        'qty': 1,
        'fees': 0.78,
        'holding_period': int(np.floor((exit_tm - tm).total_seconds() / 60)),    
        'pivot_duration': pivot_duration,
    }
    
    pivot['interacted'] = True
    trade_id += 1
    
    return trade

        
if __name__ == "__main__":
    start_date = datetime(2023, 10, 1)
    output_folder = Path(r'D:\test_data\futures\htf_pivots')
    fn = Path(r'D:\stock_data\futures\NQ.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df = df[df.index >= start_date]
    df_htf = df.resample(f'{params['htf']}min').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
    
    fn_low_pkl = output_folder / f'pivot_lows_{params['htf']}.pkl'
    fn_high_pkl = output_folder / f'pivot_highs_{params['htf']}.pkl'
    if fn_low_pkl.exists() and fn_high_pkl.exists():
        with open(fn_low_pkl, 'rb') as f:
            pivot_lows = pickle.load(f)
        with open(fn_high_pkl, 'rb') as f:
            pivot_highs = pickle.load(f)
    else:
        pivot_lows, pivot_highs = get_htf_pivots(df, df_htf)
        with open(fn_low_pkl, 'wb') as f:
            pickle.dump(pivot_lows, f)
        with open(fn_high_pkl, 'wb') as f:
            pickle.dump(pivot_highs, f)

    df['volume_delta'] = df['volume'].diff()
    vol_up_delta_threshold = df['volume_delta'].clip(lower=0).rolling(window=params['vol_ma_window']).mean() * params['vol_threshold']
    vol_dn_delta_threshold = df['volume_delta'].clip(upper=0).rolling(window=params['vol_ma_window']).mean() * params['vol_threshold']
    df['lg_vol_up'] = df['volume_delta'] > vol_up_delta_threshold
    df['lg_vol_dn'] = df['volume_delta'] < vol_dn_delta_threshold
    df['vol_ma_20'] = talib.SMA(df['volume'].to_numpy(float), timeperiod=20)
    df['vol_ma_20'] = df['vol_ma_20'].shift()
    df['ema20'] = talib.EMA(df['close'].to_numpy(float), timeperiod=20)
    df['ema50'] = talib.EMA(df['close'].to_numpy(float), timeperiod=50)
    df['bullish'] = df['ema20'] > df['ema50']
    df['crossover'] = df['bullish'].ne(df['bullish'].shift())
    df['bars_since_cross'] = df.groupby(df['crossover'].cumsum()).cumcount()
    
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
        start_tm = pd.Timestamp(f'{str(dt)} {params['start_trade_time']}')
        eod_tm = pd.Timestamp(f'{str(dt)} {params['end_trade_time']}')

        if session.iloc[0].name > eod_tm:
            continue
        
        session = session[(session.index >= start_tm) & (session.index <= eod_tm)]
        if session.empty:
            continue

        pivot_lows = trim_pivots(pivot_lows, start_tm, df)
        pivot_highs = trim_pivots(pivot_highs, start_tm, df)
        eod_px = session.iloc[-1]['close']
        in_trade = False
        
        # get all pivots for today
        today_pivot_lows = [x for x in pivot_lows if x['confirm_tm'] <= eod_tm]
        today_pivot_highs = [x for x in pivot_highs if x['confirm_tm'] <= eod_tm]
        
        df_dt = df[(df.index >= start_tm) & (df.index <= eod_tm)]
        for t in df_dt.itertuples():
            current_tm = t.Index
            current_pl = [x for x in today_pivot_lows if x['confirm_tm'] <= current_tm and x['interacted'] == False]
            if len(current_pl) > 20:
                first_pivot = current_pl[-(params['max_pivots'])]['id'] 
                current_pl = [x for x in current_pl if x['id'] >= first_pivot]

            current_ph = [x for x in today_pivot_highs if x['confirm_tm'] <= current_tm and x['interacted'] == False]
            if len(current_ph) > 20:
                first_pivot = current_ph[-(params['max_pivots'])]['id'] 
                current_ph = [x for x in current_ph if x['id'] >= first_pivot]

            current_pivots = deque(current_pl + current_ph)
            
            while current_pivots:
                pivot = current_pivots.popleft()
                result = evaluate_pivot(pivot, t, df_dt)
                if result:
                    trades.append(result)
                    running_total += result['pnl']
                    
        daily_record.append({'date': dt, 'close': session.iloc[-1]['close'], "portfolio_value": running_total, 'in_trade': in_trade})
                    
    df_daily = pd.DataFrame(daily_record)
    df_daily.set_index('date', inplace=True)
    df_trades = pd.DataFrame(trades)
    df_trades = drop_opposing_overlaps(df_trades)
    print(df_trades['pnl'].sum())
    fn_trades = Path(rf'D:\test_data\futures\htf_pivots\htf_pivot_trades_rev_{params['htf']}_{params["profit_points"]}_{params['sl_points']}.csv')
    fn_daily = Path(rf'D:\test_data\futures\htf_pivots\htf_pivot_daily_rev.csv_{params['htf']}_{params["profit_points"]}_{params['sl_points']}.csv')
    
    df_trades.to_csv(fn_trades, index=False)
    df_daily.to_csv(fn_daily, index=True)
    
    port_stats, trade_stats = print_report('NQ', df_trades, df_daily, 'HTF Pivots', 'intraday', print_log=False)
    print(port_stats)
    print(trade_stats)
