import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from zscore import zscore_probability

data_folder = Path(r'D:\stock_data\futures')
fn = 'NQ_1000T.csv'
agg_rows = 2

df = pd.read_csv(data_folder / fn)
df = df.groupby(np.arange(len(df)) // agg_rows).agg({'time': 'first', 'open': 'first', 'high': 'max', 'low':'min', 'close': 'last', 'Volume': 'sum'})
df['time'] = pd.to_datetime(df['time'])
df.set_index("time", inplace=True)
df.index = df.index.tz_convert("America/New_York").tz_localize(None)
zscore = zscore_probability(df['close'], lookback=75, sma_length=14, fix_neutral_band=False, min_bars_for_levels=75)
dfz = pd.merge(left=df, right=zscore, left_index=True, right_index=True, how='inner')
dfz['prev_level'] = df['level'].shift()
dfz = dfz.dropna(subset=['z_sma'])


