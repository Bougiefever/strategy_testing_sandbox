import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from utility import first_true_ts


def get_exit(profit_dt, stop_dt, eod_dt, profit_px, stop_px, eod_px):
   if pd.notna(profit_dt):
      if pd.isna(stop_dt) or profit_dt < stop_dt:
         exit_px = profit_px
         exit_dt = profit_dt
         exit_reason = 'profit'
         return exit_px, exit_dt, exit_reason
   if pd.notna(stop_dt):
      exit_px = stop_px
      exit_dt = stop_dt
      exit_reason = 'stopped'
      return exit_px, exit_dt, exit_reason

   return eod_px, eod_dt, 'eod close'

folder = Path(r'D:\stock_data\futures')
# ticker = 'ES'
# agg_ticks = 3000
# price_per_tick = 12.50

ticker = 'NQ'
agg_ticks = 2000
price_per_tick = 5
tick_ratio = 0.25
fn = f'{ticker}_{agg_ticks}T.parquet'

cutoff_date = datetime(2026, 7, 28)

df = pd.read_parquet(folder / fn, engine='pyarrow')
df['time'] = df.index

# shift indicator values back one so we don't see into the future
df['tenkan_sen'] = df['tenkan_sen'].shift(1)
df['kijun_sen'] = df['kijun_sen'].shift(1)
df['supertrend_direction'] = df['supertrend_direction'].shift(1)
df['prev_close'] = df['close'].shift(1)

diff = df['kijun_sen'] - df['tenkan_sen']
sign = np.sign(diff)
sign_change = sign != sign.shift(1)

# Assign directions: 1 for Up crossover, -1 for Down crossover, 0 otherwise
df['tk_cross'] = np.where(sign_change & (sign == 1), 'bullish',
                               np.where(sign_change & (sign == -1), 'bearish', 'None'))
df['tk_span_side'] = df.apply(lambda x: 'bullish' if x['kijun_sen'] > x['tenkan_sen'] else 'bearish', axis=1)
df['cloud'] = df.apply(lambda x: 'bullish' if x['senkou_span_a'] > x['senkou_span_b'] else 'bearish', axis=1)
df['supertrend'] = df.apply(lambda x: 'bullish' if x['supertrend_direction'] == 1.0 else 'bearish', axis=1)
df = df[df.index >= cutoff_date]

trades = []

dts = [datetime(2026, 7, 28), datetime(2026, 7, 29), datetime(2026, 7, 30), datetime(2026, 7, 31),
       datetime(2026, 8, 3), datetime(2026, 8, 4)]

trades = []
for dt in dts:
    df_dt = df.loc[df.index.date == dt.date()]
    tm = df_dt.iloc[0]['time']

    in_trade = False
    for tm, row in df_dt.iterrows():
        tk_cross = row['tk_cross']
        tk_span_side = row['tk_span_side']
        cloud = row['cloud']
        trend = row['supertrend']
        close = row['close']
        prev_close = row['prev_close']
        low = row['low']
        high = row['high']
        t = row['tenkan_sen']
        k = row['kijun_sen']

        if in_trade:
            exit_reason = None
            if low <= stop_px:
                exit_px = stop_px
                exit_reason = 'stopped'
                pnl = trade['stretch'] * 20 * -1
            elif high >= profit_px:
                exit_px = profit_px
                exit_reason = 'profit'
                pnl = trade['stretch'] * 20
            if exit_reason:
                trade['exit_tm'] = tm
                trade['exit_px'] = exit_px
                trade['exit_reason'] = exit_reason
                trade['pnl'] = pnl
                trades.append(trade)
                in_trade = False
            continue

        action = None
        if tk_span_side == cloud == trend:
            pending_action = 'buy' if tk_cross == 'bullish' else 'sell'
            if pending_action == 'buy':
                if prev_close < k < close:
                    action = 'buy' # now buy @ close

            if pending_action == 'sell':
                if prev_close > k > close:
                    action = 'sell'

            if action:
                entry_px = close
                stop_px = t
                stretch = close - t if action == 'buy' else t - close
                profit_px = entry_px + stretch if action == 'buy' else entry_px - stretch
                in_trade = True
                trade = {
                    'entry_tm': tm,
                    'entry_px': entry_px,
                    'stop_px': stop_px,
                    'profit_px': profit_px,
                    'stretch': stretch,
                    'tk_span_side': tk_span_side,
                    'quantity': 1,
                }

df_trades = pd.DataFrame(trades)
pass








