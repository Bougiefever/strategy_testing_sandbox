"""
PARAMS
    GAP_THRESHOLD   = 0.08
    TARGET_DTE      = 30          # pick expiry closest to 30, e.g. within 25–35
    HOLD_DAYS       = 10          # trading days ≈ 2 weeks
    ENTRY_DELAY_MIN = 5           # skip the opening print; enter at 9:35
    ALLOW_OVERLAP   = False       # one open trade per ticker at a time

FOR each trading_day D in backtest range:
    universe = sp500_constituents_as_of(D)          # point-in-time, no survivorship
    FOR each ticker T in universe:
        IF ALLOW_OVERLAP is False AND T has open position: CONTINUE

        prev_close = close(T, D-1)          # split-adjusted vs. today's open
        today_open = open(T, D)
        IF corporate_action(T, D) is a split/reverse split: CONTINUE
        gap = today_open / prev_close - 1
        IF gap < GAP_THRESHOLD: CONTINUE

        entry_time  = D 09:30 + ENTRY_DELAY_MIN
        spot        = price(T, entry_time)
        expiry      = expiration closest to D + TARGET_DTE calendar days
        strike      = listed put strike nearest spot
        quote       = option_quote(T, expiry, strike, PUT, entry_time)
        IF quote missing OR bid <= 0 OR spread too wide: log skip; CONTINUE
        entry_px    = ask (or mid + slippage)

        exit_day    = D + HOLD_DAYS trading days
        exit_time   = exit_day 15:45 (or same time-of-day as entry)
        exit_px     = bid of same contract at exit_time (or mid - slippage)

        record trade: T, D, gap, spot, strike, expiry, entry_px, exit_px,
                      pnl = (exit_px - entry_px) * 100 - fees,
                      return_on_premium = exit_px / entry_px - 1,
                      underlying_return = price(T, exit_time) / spot - 1,
                      entry_IV, exit_IV, earnings_flag

REPORT
    win rate, mean/median return on premium, profit factor, max drawdown
    split results by: earnings vs. non-earnings gap, gap size bucket, year
    compare against baseline: same put bought on random non-gap days
"""

from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime, date

data_path = Path(r'D:\stock_data')
constituents_file = 'sp500_constituents.csv'

df = pd.read_csv(data_path / constituents_file, parse_dates=['start_date', 'end_date'], engine="pyarrow")

def get_constituents_by_date(sp_date: date) -> list[str]:
    selected_tickers = []
    for _, item in df.iterrows():
        ticker = item['ticker']
        start_date = item['start_date']
        end_date = item['end_date']
        #print(ticker, start_date, end_date)
        if pd.isna(end_date):
            selected_tickers.append(ticker)
        elif end_date.date() > sp_date:
            selected_tickers.append(ticker)
            
    return selected_tickers

