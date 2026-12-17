import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time
import talib
from options_framework import get_market_dates

def resample_bars_minutes(df1, minutes):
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

def resample_bars_daily(df1):
    out = df1.resample("D", label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    return out.dropna(subset=["open"])


if __name__ == "__main__":
    
    data_fn  = Path(r'D:\stock_data\intraday\market\futures\YM.parquet')
    df = pd.read_parquet(data_fn, engine="pyarrow")
    df.set_index('quote_datetime', inplace=True)
    
    df_fifteen = resample_bars_minutes(df, 15)
    df_daily = resample_bars_daily(df)
    df_daily['atr'] = talib.ATR(df_daily['high'].to_numpy(float), df_daily['low'].to_numpy(float), df_daily['close'].to_numpy(float), timeperiod=14)
    df_daily['atr'].shift()
    
    start_date = datetime(2021, 1, 1)
    end_date = datetime(2023, 12, 31)
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    for dt in dts:
        atr = df_daily.loc[dt]['atr']
        half_atr = atr / 2
        df_fif_dt = df_fifteen[df_fifteen.index.date == dt.date()]
        open_tm = pd.Timestamp(f'{dt.date()} 09:30')
        first_fif_ = df_fif_dt.loc[open_tm]
        first_range = first_fif_['high'] - first_fif_['low']
        atr_ = atr * 0.2
        if first_range > atr_:
            pass
        pass
    
    pass