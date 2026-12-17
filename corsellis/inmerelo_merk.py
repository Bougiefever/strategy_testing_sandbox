import pandas as pd
import numpy as np
from pathlib import Path
from merk import MerkParams, merk_momentum
from datetime import datetime
import talib

params = MerkParams()

if __name__ == "__main__":
    data_folder = Path(r'D:\stock_data\corsellis\dates_data')
    test_dt = datetime(2026, 10, 14)
    dt_str = datetime.strftime(test_dt, '%Y_%m_%d')
    date_tickers = data_folder / f'{dt_str}_corsellis_tickers.csv'
    df_tips = pd.read_csv(date_tickers, parse_dates=['date'])
    df_tips['first_seen'] = df_tips.apply(lambda x: pd.Timestamp(f'{x['date']} {x['first_seen']}'), axis=1)
    df_tips['removed'] = df_tips.apply(lambda x: pd.Timestamp(f'{x['date']} {x['removed']}'), axis=1)
    df_tips['completed'] = False
    df_tips = df_tips[df_tips['section'] == 'INMERELO']
    
    data_fn = data_folder / f'{dt_str}_data.csv'
    df = pd.read_csv(data_fn, parse_dates=['time'])
    df.set_index('time', inplace=True)
    
    
    
    symbol_grouped = {symbol: data for symbol, data in df.groupby('symbol')}

    symbols = list(symbol_grouped.keys())
    trade_id = 1
    positions = []
    for s in symbols:
        df_sym = symbol_grouped[s]
        df_sym['ema3'] = df_sym['pulse_band'].rolling(3).mean()
        prev_pulse_band_ema = None
        sym_tips = df_tips[df_tips['ticker'] == s]
        
        sym_tips.index = pd.RangeIndex(start=1, stop=len(sym_tips) + 1, step=1)
        
        tips = sym_tips.to_dict(orient='index')
        tip_keys = list(tips.keys())
        position = None
        for row in df_sym.itertuples():
            tm = row.Index
            pulse_band_ema = row.ema3
            pulse_band = row.pulse_band
            print(f'{s}, {tm}, {row.close}, {pulse_band:.2f}, {pulse_band_ema:.2f}')
            for k in tip_keys:
                t = tips[k]
                seen = t['first_seen']
                if tm >= seen and position == None:
                    if t['completed']:
                        continue
                    if pulse_band < -1:
                        if pulse_band_ema > prev_pulse_band_ema:
                            position = {
                                'id': trade_id,
                                'ticker': s,
                                'entry_dt': tm,
                                'entry_px': row.close,
                                'tip_id': k,
                                'tip_tm': seen,
                            }
            
            if position is not None and pulse_band > 0:
                if pulse_band < pulse_band_ema < prev_pulse_band_ema:
                    position['exit_dt'] = tm
                    position['exit_px'] = row.close
                    tip = tips[position['tip_id']]
                    tip['completed'] = True
                    positions.append(position)
                    position = None
                    trade_id += 1
                
                
            prev_pulse_band_ema = pulse_band_ema

        
    
df_trades = pd.DataFrame(positions)

df_trades.to_clipboard()