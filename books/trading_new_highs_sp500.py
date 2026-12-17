from datetime import datetime, date
import pandas as pd
import numpy as np
from pathlib import Path
from options_framework import OptionPortfolio, get_market_dates
from utility import get_constituents_by_date

start_date = datetime(2021, 1, 1)
end_date = datetime(2026, 8, 31)

crsi_limit = 15.0
days_since_high_limit = 20
vol_ma_limit = 500_000
iv_percentile_low = 50
iv_percentile_high = 90
spy_ma_len = 200
dte_target = 30
lo_dte_target = 21
hi_dte_target = 45
short_delta_target = 0.30
long_delta_target = 0.15

stock_folder = Path(r'D:\stock_data\daily')
stock_calcs_folder = Path(r'D:\stock_data\calcs')
options_folder = Path(r'D:\options_data\daily')

stock_files = list(stock_folder.glob('*.parquet'))
stock_calc_files = list(stock_calcs_folder.glob('*.parquet'))

# get list of tickers to trade during the time period
dts = get_market_dates(start_date=start_date, end_date=end_date)
tickers = []
