import pandas as pd
from utility import print_report
from datetime import time

params = {
    'symbol': 'NQ',
    'htf': 15,
    'max_pivots': 20,
    'vol_threshold': 5.0,
    'vol_ma_window': 20,
    'start_trade_time': time(8,0),
    'end_trade_time': time(16, 0),
    'eod': time(16,0),
    'session_start_time': time(18, 0),
    'session_stop_time': time(17, 0),
    'fee_per_trade': 2.58,
    'futures_multiple': 20,
    'margin_required': 1_000,
    'profit_points': 15,
    'sl_points': 30,
    'slippage': 1.0,
}

fn_d = rf'D:\test_data\futures\htf_pivots\htf_pivot_daily_rev.csv_{params['htf']}_{params["profit_points"]}_{params['sl_points']}.csv'
fn_t = rf'D:\test_data\futures\htf_pivots\htf_pivot_trades_rev_{params['htf']}_{params["profit_points"]}_{params['sl_points']}.csv'

df_daily = pd.read_csv(fn_d)
df_daily.set_index('date', inplace=True)
df_trades = pd.read_csv(fn_t)

port_report, trade_report = print_report("NQ", df_trades, df_daily, "HTF Pivots", 'intraday', print_log=False)

print(port_report)
print(trade_report)