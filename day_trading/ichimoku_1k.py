import pandas as pd
import numpy as np
from datetime import datetime, time
from pathlib import Path
import pandas_ta as ta
from utility import print_report

ticker = 'NQ'
agg_rows = 2
point_value = 20
folder = Path(r'D:\stock_data\futures')
f = folder / f'{ticker}_{agg_rows}000T.csv'

start_date = datetime(2026, 3, 19, 8, 0)
fast_period = 9 # conversion line
slow_period = 26 # baseline
b_span_period = 52
supertrend_atr_length = 10
factor = 3
atr_length = 20
start_session = time(9,30)
end_session = time(16,0)
slope_periods = [3, 5, 10, 26]


df = pd.read_csv(f)
# df = df[['time', 'open', 'high', 'low', 'close']]
df = df.groupby(np.arange(len(df)) // agg_rows).agg({'time': 'first', 'open': 'first', 'high': 'max', 'low':'min', 'close': 'last'})
df['time'] = pd.to_datetime(df['time'])
df.set_index("time", inplace=True)
df.index = df.index.tz_convert("America/New_York").tz_localize(None)

df['prev_close'] = df['close'].shift(1)

# Conversion Line, Tenkan-sen
df['conversion_line'] = (df['high'].rolling(fast_period).max() + df['low'].rolling(fast_period).min()) / 2
# Base Line, Kijun-sen
df['base_line'] = (df['high'].rolling(slow_period).max() + df['low'].rolling(slow_period).min()) / 2
df['tk_span'] = df.apply(lambda x: 'bullish' if x['conversion_line'] > x['base_line'] else 'bearish', axis=1)
df['span_a_edge'] = (df['conversion_line'] + df['base_line']) / 2
df['span_b_edge'] = (df['high'].rolling(b_span_period).max() + df['low'].rolling(b_span_period).min()) / 2
df['span_a'] = df['span_a_edge'].shift(slow_period)
df['span_b'] = df['span_b_edge'].shift(slow_period)
# lagging span
df['lagging_span'] = df['close'].shift(-slow_period)
supertrend = ta.supertrend(df['high'], df['low'], df['close'], length=supertrend_atr_length, multiplier=factor)
df['supertrend_direction'] = supertrend['SUPERTd_10_3']
df['cloud'] = df.apply(lambda x: 'bullish' if x['span_a_edge'] > x['span_b_edge'] else 'bearish', axis=1)
df['trend'] = df.apply(lambda x: 'bullish' if x['supertrend_direction'] == 1.0 else 'bearish', axis=1)
df['tm'] = df.index
df['prev_tm'] = df['tm'].shift(-1)
df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=atr_length)
df['hour'] = [x.hour for x in df.index.time]
df['minute'] = [x.minute for x in df.index.time]

filtered = df[df.index.time <= end_session]
idx = filtered.groupby(filtered.index.date).apply(lambda x: x.index.max())
df['last_bar'] = df.index.isin(idx)
df['session'] = 'extended'
row_indices = df.index.indexer_between_time("09:30", "15:59")
df.iloc[row_indices, df.columns.get_loc("session")] = 'RTH'
for p in slope_periods:
    df[f'base_line_slope_{p}'] = (df['base_line'] - df['base_line'].shift(p)) / p
    df[f'conversion_line_slope_{p}'] = (df['conversion_line'] - df['conversion_line'].shift(p)) / p


df = df[df.index.date >= start_date.date()]


def main(): 
    trade_id = 0
    filter = "cloud"
    pnl = 100_000
    fees = 0
    prev_dt = None
    dt = None
    open_trades = []
    daily_records = []
    closed_trades = []
    for tm, row in df.iterrows():
        dt = tm.date()

        market_time = tm.time()
        open_ = row['open']
        high = row['high']
        low = row['low']
        close = row['close']
        prev_close = row['prev_close']
        prev_time = row['prev_tm']
        bar_length_minutes = (prev_time - tm).total_seconds() / 60
        base_line = row['base_line']
        conversion_line = row['conversion_line']
        tk_span = row['tk_span']
        direction_filter = row[filter]
        atr = row['atr']
        bar = df.index.get_loc(tm)
        is_last_bar = row['last_bar']

        cloud = row['cloud']
        supertrend = row['trend']
        # print(tm, conversion_line, base_line, prev_close, close, tk_span, direction_filter)
        # print(row['Conversion Line'], row['Base Line'])

        if dt != prev_dt and market_time >= time(15, 59):
            daily_records.append({"date": dt, "close": close, "portfolio_value": pnl, "in_trade": len(open_trades) > 0})
            prev_dt = dt

        for trade in open_trades[:]:
            direction = trade['side']
            current_price = close
            current_pnl = (current_price - trade['entry_px']) *  (1 if direction == 'bullish' else -1)
            
            exit_reason = None
            if direction == 'bullish':
                if high > trade['profit_px']:
                    # winning
                    trade['pnl'] = trade['stretch'] 
                    exit_px = trade['profit_px']
                    exit_reason = 'profit'
                elif low < trade['stop_px']:
                    # losing
                    trade['pnl'] = trade['stretch']  * -1
                    exit_px = trade['stop_px']
                    exit_reason = 'stopped out'
            elif direction == 'bearish':
                if low < trade['profit_px']:
                    # winning
                    trade['pnl'] = trade['stretch']  * -1
                    exit_px = trade['profit_px']
                    exit_reason = 'profit'
                elif high > trade['stop_px']:
                    # losing
                    trade['pnl'] = trade['stretch'] 
                    exit_px = trade['stop_px']
                    exit_reason = 'stopped out'
            elif is_last_bar:
                exit_px = close
                exit_reason = 'eod'


            if exit_reason:
                exit_time = tm.to_pydatetime()
                entry_time = trade['entry_dt']
                hold_time = exit_time - entry_time
                hold_seconds = hold_time.total_seconds()
                hold_minutes = hold_seconds / 60
                pnl_points = abs(trade['entry_px'] - exit_px)
                trade['pnl_pct'] = abs(pnl_points) / abs(trade['stretch']) * -1 if exit_reason == 'stopped out' else 1
                trade['exit_bar_no'] = bar
                trade['exit_dt'] = exit_time
                trade['exit_px'] = exit_px
                trade['exit_reason'] = exit_reason
                trade['fees'] = 3.64 * 2
                trade['holding_period'] = int(hold_minutes)
                trade['holding_bars'] = trade['exit_bar_no'] - trade['entry_bar_no']
                trade['mfe'] = max(trade['mfe'], pnl)
                trade['mae'] = min(trade['mae'], pnl)
                #print(trade)
                pnl += trade['pnl']
                fees += trade['fees']
                closed_trades.append(trade)
                open_trades.remove(trade)

            else:
                trade['mfe'] = max(trade['mfe'], current_pnl)
                trade['mae'] = min(trade['mae'], current_pnl)

            #continue  # do not open another trade while one is open

        #in_trade = False

        # if market_time > time(15,30) or market_time < time(8, 0):
        #     continue

        if prev_close < conversion_line and close > conversion_line and tk_span == 'bullish':
            entry_px = close
            stretch = entry_px - base_line
            stop_px = base_line
            profit_px = entry_px + stretch
            tk_span_size = conversion_line - base_line
            t_span = abs(entry_px - conversion_line)
            k_span = abs(entry_px - base_line)

            trade_id = trade_id + 1
            trade = {'id': trade_id, 'entry_bar_no': bar, 'bar_length_minutes': bar_length_minutes, 'entry_dt': tm.to_pydatetime(), 'entry_px': close, 'stop_px': stop_px, 'profit_px': profit_px,
                     'base_line': base_line, 'conversion_line': conversion_line, 'stretch': stretch, 'atr': atr, 'side': tk_span,
                     'tk_span_size': tk_span_size, 't_px_span': t_span, 'k_px_span': k_span, 'cloud_direction': cloud, 'supertrend_direction': supertrend, 'mfe': 0, 'mae': 0,
                     }
            for p in slope_periods:
                trade[f'base_line_slope_{p}'] = row[f'base_line_slope_{p}']
                trade[f'conversion_line_slope_{p}'] = row[f'conversion_line_slope_{p}']
            open_trades.append(trade)
            
        if prev_close > conversion_line and close < conversion_line and tk_span == 'bearish':
            entry_px = close
            stretch = entry_px - base_line
            stop_px = base_line
            profit_px = entry_px + stretch
            tk_span_size = conversion_line - base_line
            t_span = abs(entry_px - conversion_line)
            k_span = abs(entry_px - base_line)

            trade_id = trade_id + 1
            trade = {'id': trade_id, 'entry_bar_no': bar, 'bar_length_minutes': bar_length_minutes, 'entry_dt': tm.to_pydatetime(), 'entry_px': close, 'stop_px': stop_px, 'profit_px': profit_px,
                     'base_line': base_line, 'conversion_line': conversion_line, 'stretch': stretch, 'atr': atr, 'side': tk_span,
                     'tk_span_size': tk_span_size, 't_px_span': t_span, 'k_px_span': k_span, 'cloud_direction': cloud, 'supertrend_direction': supertrend, 'mfe': 0, 'mae': 0,
                     }
            for p in slope_periods:
                trade[f'base_line_slope_{p}'] = row[f'base_line_slope_{p}']
                trade[f'conversion_line_slope_{p}'] = row[f'conversion_line_slope_{p}']
            open_trades.append(trade)
            


    df_trades = pd.DataFrame(closed_trades)
    df_trades.to_csv(folder / f'{ticker}_trades_{agg_rows}000T.csv', index=False)
    # df_daily = pd.DataFrame(daily_records)
    # df_daily.set_index('date', inplace=True)
    # df_daily.to_csv(folder / f'{ticker}_daily_{agg_rows}000T.csv')
    # port_stats, trade_stats = print_report('NQ', df_trades, df_daily, 'NQ 2000T Ichimoku', 'intraday')
    # port_stats.to_csv(folder / f'{ticker}_portfolio_stats_{agg_rows}000T.csv')
    # trade_stats.to_csv(folder / f'{ticker}_trade_stats_{agg_rows}000T.csv')
    
    
    print(f"{len(closed_trades)} trades")
    print(f" PNL: ${pnl:,.2f}")
    print(f'Fees: {fees:,.2f}')
    print(f"Net PNL: ${pnl-fees:,.2f}")
    
    

if __name__ == "__main__":
    main()