import pandas as pd
import numpy as np
from pathlib import Path
import datetime
import talib
from get_constituents import get_constituents_by_date

stock_folder = Path(r'D:\stock_data\daily')
calcs_folder = Path(r'D:\stock_data\calcs')
options_folder = Path(r'D:\options_data\daily')

spy_df = pd.read_parquet(stock_folder.joinpath('SPY.parquet'), engine="pyarrow")
dts = spy_df['quote_datetime'].dt.date.unique().tolist()

if __name__ == "__main__":
    start_date = datetime.date(2010, 6, 25)
    end_date = datetime.date(2023, 12, 31)
    
    dts = [dt for dt in dts if start_date <= dt <= end_date]
    
    all_tickers_collected = []
    
    
    for dt in dts:
        tickers = get_constituents_by_date(dt)
        tickers.sort()
        
        # # for all tickers find the ones with weekly options on this date
        # for t in tickers:
        #     iv_fn = options_folder.joinpath(t, f'{t}_iv.parquet')
        #     if not iv_fn.exists():
        #         continue
        #     print(dt, t)
        #     df_iv = pd.read_parquet(iv_fn, engine="pyarrow")
        #     df_iv_dt = df_iv[df_iv['quote_datetime'].dt.date == dt]
        #     if df_iv_dt[df_iv_dt['is_monthly'] == False].empty:
        #         continue
            
        #     df_calcs = pd.read_parquet(calcs_folder.joinpath(f'{t}_calcs.parquet'), engine="pyarrow")
            
        #     df = pd.read_parquet(stock_folder.joinpath(f'{t}.parquet'), engine="pyarrow")
        #     df['ema_10'] = talib.EMA(df['close'].to_numpy(float), timeperiod=10)
            
        #     df = df.merge(df_calcs[['quote_datetime', 'adr_pct']], on='quote_datetime', how='inner')
            
        #     # get ready to record signals
        #     df['ema_10'] = df['ema_10'].shift()
        #     df['adr_pct'] = df['adr_pct'].shift()
        #     df['adr2'] = df['adr_pct'] * df['close'] * 2
        #     df['ema_close'] = df['ema_10'] - df['close']
        #     df['signal'] = df['ema_close'].abs() > df['adr2']
            
        #     pass
        






