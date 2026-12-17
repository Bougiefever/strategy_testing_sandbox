import pandas as pd
import numpy as np

from datetime import datetime, date
from pathlib import Path

data_path = Path(r'D:\stock_data')
constituents_file = 'sp500_constituents.csv'

df = pd.read_csv(data_path / constituents_file, parse_dates=['start_date', 'end_date'], engine="pyarrow")
df['end_date'] = pd.to_datetime(df['end_date'], errors='coerce')  # Convert end_date to datetime, handling NaT values

def get_constituents_by_date(sp_date: date) -> list[str]:
    selected_tickers = []
    _df = df[df['start_date'].dt.date <= sp_date]  # Skip tickers that started after the specified date
    for _, item in _df.iterrows():
        ticker = item['ticker']
        end_date = item['end_date']
        #print(ticker, start_date, end_date)
        if pd.isna(end_date):
            selected_tickers.append(ticker)
        elif end_date.date() > sp_date:
            selected_tickers.append(ticker)
            
    return selected_tickers
        
        
if __name__ == "__main__":
    tickers = get_constituents_by_date(date(2026, 9, 8))
    tickers.sort()
    for t in tickers:
        print(t)



