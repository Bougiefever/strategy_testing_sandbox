import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time
import talib

def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)

def hma(s: pd.Series, n: int) -> pd.Series:
    return wma(2 * wma(s, n // 2) - wma(s, n), int(np.sqrt(n)))

def trend_score(s: pd.Series, length: int) -> pd.Series:
    score = pd.Series(0.0, index=s.index)
    for i in range(length + 1):          # Pine's "0 to len" is inclusive
        score += np.where(s > s.shift(i), 1.0, -1.0)
    return score * (10 / length)

if __name__ == "__main__":

    start_date = datetime(2026, 9, 1)
    output_folder = Path(r'D:\test_data\futures\htf_pivots')
    fn = Path(r'D:\stock_data\futures\NQ.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df = df[df.index >= start_date]
    df = df.resample(f'5min').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna()
    
    length = 20
    df['hlc3'] = (df["high"] + df["low"] + df["close"]) / 3
    
    df['hma_'] = hma(df['hlc3'], 15)
    df['vol'] = hma(df["volume"], 15)

    df['trend'] = trend_score(df['hma_'], length)
    df['voltrend'] = trend_score(df['vol'], length)
    
    df = df.dropna()
    
    trades = []
    dt_prev = None
    running_points = 0
    prev_trend = np.nan
    prev_voltrend = np.nan
    trend_direction = np.nan
    prev_trend_direction = np.nan
    max_voltrend = np.nan
    for data in df.itertuples():
        tm = data.Index
        dt = tm.date()
        if dt != dt_prev:
            dt_prev = dt
            print(dt, running_points)
        # trend = data.trend
        # voltrend = data.voltrend
        # if trend > prev_trend:
        #     trend_direction = 1
        # elif trend < prev_trend:
        #     trend_direction = -1
        # else:
        #     trend_direction = 0
            
        # if trend > 0 and prev_trend <= 0:
        #     max_voltrend = voltrend
            
        # elif trend < 0 and prev_trend >= 0:
        #     max_voltrend = voltrend
            
        # max_voltrend = voltrend if voltrend > max_voltrend else max_voltrend
            
        # prev_trend = trend
        # prev_voltrend = voltrend
            
        
        
                
    dft = pd.DataFrame(trades)
    dft.to_clipboard()