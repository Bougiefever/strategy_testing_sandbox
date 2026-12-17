"""
Position Details
SYMBOL
SPX
DTE
exactly 1 market day
STRATEGY
Long Call
LONG CALL
.33 delta
Capital
ALLOCATION
$100,000
POSITION SIZE
1 contract
Position Entry
ENTRY TRIGGER
Time
ENTRY TIME
12:45pm
TRADING DAYS
Mon-Fri
POSITION LIMIT
2 positions
SKIP EVENTS
PPI Release or Nonfarm Payrolls
SLIPPAGE
$0.15
Position Criteria
BID/ASK
$1.00
Entry Filters
IV RANK
* to 30
OPEN CHG %
-0.8% to 0.1%
ADX
13 to 36
MACD
-40 to 90
MOMENTUM
-155 to 95
STOCH
20 to 80
Exit Options
None
SLIPPAGE
$0.15

VIX CHANGE
* to 3
GEX ( 50 strikes, nearest ) gex ratio is less than -3
GEX ( 50 strikes, nearest ) sentiment is less than 32
Exit Options
None
"""


import pandas as pd
import numpy as np
from pathlib import Path
from options_framework import OptionPortfolio, Single, get_market_dates, get_market_holidays, OptionPositionType, settings, OptionStatus
from datetime import datetime, time, timedelta
from utility import snap, print_report, weekdays, on_expired, on_closed, is_monthly_expiration, is_first_weekly
import talib

class LongCall:
    params = {
        'start_date': datetime(2022, 1, 1),
        'end_date': datetime(2024, 12, 31),
        'open_time': time(12, 45),
        'expiration_time':time(16, 0),
        'dte': 1,
        'delta_limit':.33,
        'ticker': 'SPXW',
        'excluded_market_days': ['nfp'],
        'bid_ask_spread_max': 1.0,
        'iv_rank_max': 30,
        'spx_change_min': -0.008,
        'spx_change_max': 0.001,
        'adx_min': 13.0,
        'adx_max': 36.0,
        'macd_min': -40.0,
        'macd_max': 90,
        'momentum_min': -155.0,
        'momentum_max': 95,
        'stochastic_min': 15, 
        'stochastic_max': 85,
        'account_allocation': 0.05,
    }
    
    def __init__(self, portfolio, df, df_daily):
        self.trades = []
        self.daily_record = []
        self.current_value = portfolio.cash

if __name__ == "__main__":
    #settings['exclude_cpi'] = True

    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')

    df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
    df_daily = df_daily.drop_duplicates(subset='quote_datetime', keep='last')
    df_daily.set_index('quote_datetime', inplace=True)

    spx_fn = Path(r'E:\_data\thetadata\index_data\data\SPX.parquet')
    df_spx = pd.read_parquet(spx_fn, engine='pyarrow',columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
    df_spx.set_index('quote_datetime', inplace=True)
    df_spx.sort_index(inplace=True)


    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)



    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=50_000)
    portfolio.bind(position_expired=on_expired)

    dts = get_market_dates(start_date=start_date, end_date=end_date)