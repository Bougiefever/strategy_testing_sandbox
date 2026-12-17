from datetime import datetime, time
from pathlib import Path
import pandas as pd

class ORB15:
    def __init__(self, df: pd.DataFrame, start_time: time, end_time: time):
        self.df = df
        self.start_time = start_time
        self.end_time = end_time

    def calculate_orb(self):
        # Filter the DataFrame for the specified time range
        mask = (self.df.index.time >= self.start_time) & (self.df.index.time <= self.end_time)
        filtered_df = self.df.loc[mask]

        # Calculate the opening range high and low
        opening_range_high = filtered_df['high'].max()
        opening_range_low = filtered_df['low'].min()

        return opening_range_high, opening_range_low
    
    def next(self, dt):
        pass

if __name__ == '__main__':
    output_path = Path(r'D:\test_data\spx\orb')
    ticker = "SPY"
    orb_minutes = 15
    start_time = time(9, 31)
    orb_end_time = time(9, 45)
    fn = Path(rf'E:\_data\thetadata\stock_data\data\{ticker}.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df.set_index('quote_datetime', inplace=True)
    
    fn_trades = output_path / f'test_trades_{ticker}{orb_minutes}min_eod.csv'
    fn_daily = output_path / f'test_daily_{ticker}{orb_minutes}min_eod.csv'
    