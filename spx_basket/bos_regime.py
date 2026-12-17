import pandas as pd
import numpy as np
from datetime import datetime, time
from pathlib import Path
from collections import namedtuple
import pickle

from options_framework import OptionPortfolio, Single, get_market_dates

def get_stats(dts, portfolio, df_intra, df_daily):
    pass

if __name__ == "__main__":
    ticker = 'QQQ'
    fn = Path(rf'E:\_data\thetadata\stock_data\data\{ticker}.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df.set_index('quote_datetime', inplace=True)
    
    fn_daily = Path(rf'D:\stock_data\daily\{ticker}.parquet')
    df_daily = pd.read_parquet(fn_daily, engine="pyarrow", columns=['quote_datetime', 'open', 'high', 'low', 'close', 'volume'])
    df_daily.set_index('quote_datetime', inplace=True)
    
    first_minute = time(9, 31)
    
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2023, 12, 31)
    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=50_000)
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    
        
                    