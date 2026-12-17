"""
Option Alpha

SPX Long Put Low Delta Trade

Expiration: 0DTE
Delta: -0.03
Time: 10:30 ET
DOW: Wed/Thu/Fri
Skip: 3x Witching, Monthly Expiration

Many Rules:

1-minute timeframe

VIX >= 20
VIX Change -0.03
Change % > 0
Open Change % >= 0.55 %
SPX intraday ADX(14)  >= 10
SPX intraday CCI(20) <= 160
MACD (12,26,9) in range -25 to 90
Momentum (10) -50 to 247
RSI (14) >= 45
Stoch (14, 3, 3) >= 32
Stoch RSI (14, 14, 3, 3) >= 50
price > 50-day SMA
price > 200-day SMA
"""

import pandas as pd
import numpy as np
from pathlib import Path
import talib
from datetime import datetime, time, timedelta
import os
from options_framework import Single, OptionPortfolio, get_market_dates, get_day_times, is_monthly_expiration, settings, OptionPositionType

from utility import print_report, snap, calculate_stoch_rsi


settings['exclude_witching'] = True

# daily SPX prices
daily_stock_dir = Path(r'D:\stock_data\daily\SPX.parquet')
df_daily = pd.read_parquet(daily_stock_dir, engine='pyarrow', columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
df_daily = df_daily.drop_duplicates(subset='quote_datetime', keep='last')
df_daily.set_index('quote_datetime', inplace=True)
df_daily.sort_index(inplace=True)

# intraday SPX prices
spx_prices = Path(r'D:\stock_data\intraday\market\indices\SPX.parquet')
df1 = pd.read_parquet(spx_prices, engine='pyarrow', columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
spx_prices2 = Path(r'E:\_data\thetadata\index_data\data\SPX.parquet')
df2 = pd.read_parquet(spx_prices2, engine='pyarrow', columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
df = pd.concat([df1, df2], ignore_index=True)
df = df.drop_duplicates(subset='quote_datetime', keep='last')
df.set_index('quote_datetime', inplace=True)
df.sort_index(inplace=True)

# Get VIX prices
vix_daily_fn = Path(r'D:\stock_data\daily\VIX.parquet')
df_vix_daily = pd.read_parquet(vix_daily_fn, engine='pyarrow', columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
df_vix_daily.set_index('quote_datetime', inplace=True)
df_vix_daily.sort_index(inplace=True)

# vix_prices = Path(r'E:\_data\thetadata\index_data\data\VIX.parquet')
# df_vix = pd.read_parquet(vix_prices, engine='pyarrow',columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
# df_vix.set_index('quote_datetime', inplace=True)
# df_vix.sort_index(inplace=True)

sg_levels_fn = Path(r'D:\stock_data\spotgamma_scanner\SPX_levels_historical.csv')
df_sg = pd.read_csv(sg_levels_fn, parse_dates=['Trade Date', 'Data Release'])
df_sg = df_sg.drop_duplicates(subset='Trade Date', keep='last')
df_sg.set_index('Trade Date', inplace=True)
df_sg.sort_index(inplace=True)
df_sg['Net Gamma'] = df_sg['Net Gamma'].shift()

option_stats_fn = Path(r'D:\options_data\daily\SPX\SPX_optionstats.parquet')
df_stats = pd.read_parquet(option_stats_fn, engine='pyarrow')
df_stats = df_stats.drop_duplicates(subset='quote_datetime', keep='last')
df_stats.set_index('quote_datetime', inplace=True)
df_stats.sort_index(inplace=True)

start_date = datetime(2018, 1, 1)
end_date = datetime(2025, 7, 31)

starting_cash = 100_000
ticker = 'SPXW'
open_trade_time = time(10, 30)

# indicator thresholds
vix_max = 20
macd_min = -25
stoch_min = 32
stoch_max = 90
target_delta = -0.03
max_risk_pct = 0.005
max_risk = 2_500 

def on_expired(position):
   position.user_defined['exit_reason'] = 'expired'
   position.user_defined['option_spot_close'] = position.spot_price
   pnl = position.get_profit_loss()
   position.user_defined['exit_reason'] = 'expired'
   print(f'expired {position} pnl: {pnl:.2f}')

# Add indicators for SPX daily prices
df_daily['200SMA'] = talib.SMA(df_daily['close'].to_numpy(), timeperiod=200)
df_daily['macd'], signal, hist = talib.MACD(df_daily['close'].to_numpy(), fastperiod=12, slowperiod=26, signalperiod=9)
df_daily['stoch'], _ = talib.STOCH(high=df_daily['high'].to_numpy(),
                          low=df_daily['low'].to_numpy(),
                          close=df_daily['close'].to_numpy(),
                          fastk_period=14,
                          slowk_period=3,
                          slowk_matype=talib.MA_Type.SMA,
                          slowd_period=3,
                          slowd_matype=talib.MA_Type.SMA)


df_daily = df_daily.loc[(df_daily.index >= start_date) & (df_daily.index <= end_date)]
df = df[(df.index >= start_date) & (df.index <= end_date+timedelta(days=1))]

df_dates = pd.Series(df_daily.index.date, index=df_daily.index)
df['200MA'] = df.index.normalize().map(df_daily['200SMA'])
df['macd'] = df.index.normalize().map(df_daily['macd'].shift())
df['stoch'] = df.index.normalize().map(df_daily['stoch'].shift())
df['net_gamma'] = df.index.normalize().map(df_sg['Net Gamma'])


#df_vix = df_vix[(df_vix.index >= start_date) & (df_vix.index <= end_date+timedelta(days=1))]

portfolio = OptionPortfolio(cash=starting_cash, start_date=start_date, end_date=end_date)
portfolio.bind(position_expired=on_expired)

dts = get_market_dates(start_date=start_date, end_date=end_date)

consecutive_streak = 0
target_deltas = [-0.01, -0.02, -0.03, -0.04, -0.05,-0.06,-0.07,-0.08,-0.09]
target_deltas = [-0.02, -0.03, -0.04]

all_trades = []
for target_delta in target_deltas:
   portfolio = OptionPortfolio(cash=starting_cash, start_date=start_date, end_date=end_date, check_margin_on_open=False)
   portfolio.bind(position_expired=on_expired)
   daily_records = []
   for dt in dts[1:]:
      print(dt)
      dt_yesterday = dts[dts.index(dt)-1]
      yesterday = df_daily.loc[dt_yesterday]
      # yesterday_close = yesterday['close']
      today = df_daily.loc[dt]
      if dt in df_vix_daily.index:
         vix = df_vix_daily.loc[dt, 'close']
      # vix_yesterday = df_vix_daily.loc[dt_yesterday]

      # find out if today is a 0dte day
      dt_tm = datetime.combine(dt, open_trade_time)
      portfolio.next(dt_tm, ticker)
      option_chain = portfolio.option_chains.get(ticker)
      expirations = option_chain.expirations
      if len(expirations) == 0:
         daily_records.append(
            {"date": dt, "close": today['close'], "portfolio_value": portfolio.current_value, "in_trade": False})
         continue
      expiration = snap(dt.date(), expirations)

      # Check if this is a 0DTE day
      if expiration != dt.date():
         daily_records.append(
            {"date": dt, "close": today['close'], "portfolio_value": portfolio.current_value, "in_trade": False})
         continue

      df_tm = df.loc[dt_tm]
      close = df_tm['close']
      #df_vix_tm = df_vix.loc[dt_tm]

      # check that price is above the 200-day MA
      yesterday_200MA = yesterday['200SMA']
      cond_gt_200ma =  close > yesterday_200MA

      # check vix maximum rule: VIX <= 20 (vix_max)
      # vix = df_vix_tm['close']
      cond_vix_lt_20 = vix < vix_max

      # check macd level: MACD (12,26,9) is less than -25
      macd = today['macd']
      cond_macd = macd > macd_min # macd_min = -25

      # check stochastic level: Stoch (14, 3, 3) < 90
      stoch = today['stoch']
      cond_stoch = stoch < stoch_max # stoch_max = 90

      net_gamma = df_tm['net_gamma']
      cond_net_gamma = df_tm['net_gamma'] < 2

      # check all conditions
      if cond_gt_200ma & cond_vix_lt_20 & cond_macd & cond_stoch & cond_net_gamma:

         exp_tm = datetime.combine(dt, time(15, 59))
         df_tm = df.loc[exp_tm]
         # all conditions are true, find option at this expiration with the closest delta, and open a position
         options = [x for x in option_chain.options if x['option_type'] == 'put' and x['expiration'] == expiration]
         options = sorted(options, key=lambda x: x['delta'], reverse=True)

         option_data = next(x for x in options if x['delta'] < target_delta)
         strike = option_data['strike']
         delta = option_data['delta']
         print(target_delta, delta)
         if strike >= close:
            raise ValueError("this is very bad.")

         option = Single.create(option_chain, expiration, strike, 'put')

         px = option.option.get_open_price(position_type=OptionPositionType.LONG)
         
         qty = max(1, int(np.floor(max_risk / (px * 100))))

         portfolio.open_position(option, quantity=qty, open_delta=delta, target_delta=target_delta,
                                 vix=vix, ma200=yesterday_200MA,
                                 macd=macd,stoch=stoch,
                                 net_gamma=net_gamma)

         # Set time to EOD so the option expires
         portfolio.next(datetime.combine(dt, time(16, 0)))

         daily_records.append(
            {"date": dt, "close": today['close'], "portfolio_value": portfolio.current_value, "in_trade": True})
      else:
         daily_records.append(
            {"date": dt, "close": today['close'], "portfolio_value": portfolio.current_value, "in_trade": False})

   closed_positions = portfolio.closed_positions.copy()

   trades = []
   for x in closed_positions:
      history = x.get_history()
      max_profit = max(x['pnl'] for x in history)
      max_pct = max(x['pnl_pct'] for x in history)
      trade = {
         'id': x.instance_id,
         'option_id': x.option.option_id,
         'symbol': x.symbol,
         'expiration': x.expiration,
         'strike': x.strike,
         'option_type': x.option_type,
         'entry_dt': x.get_open_datetime(),
         'exit_dt': x.get_close_datetime(),
         'open_premium': x.get_trade_premium(),
         'open_spot_price': x.option.trade_open_info.spot_price,
         'close_spot_price': x.spot_price,
         'entry_px': x.get_trade_price(),
         'exit_px': x.get_closed_price(),
         'pnl': x.get_profit_loss(),
         'pnl_pct': x.get_profit_loss_percent(),
         'qty': x.option.trade_open_info.quantity,
         'fees': x.get_fees(),
         'target_delta': x.user_defined['target_delta'],
         'delta': x.user_defined['open_delta'],
         'vix': x.user_defined['vix'],
         'ma200': x.user_defined['ma200'],
         'macd': x.user_defined['macd'],
         'stoch': x.user_defined['stoch'],
         'net_gamma': x.user_defined['net_gamma'],
         'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
         'exit_reason': x.user_defined['exit_reason']
      }
      trades.append(trade)

   all_trades = all_trades + trades

   # df_trades = pd.DataFrame(trades)
   # df_trades.to_csv(rf'D:\test_data\day_trading\spx_low_delta\filtered_trades_test_data_{abs(target_delta)*100}_delta.csv', index=False)
   #
   # df_daily_records = pd.DataFrame(daily_records)
   # df_daily_records.set_index('date', inplace=True)
   # df_daily_records.to_csv(rf'D:\test_data\day_trading\spx_low_delta\daily_balance_{abs(target_delta)*100}_delta.csv', index=True)
   #
   # portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily_records,
   #                                              f"SPX Low Delta Long Put {abs(target_delta)*100} Delta", frequency='intraday')
   # portfolio_stats.to_csv(rf'D:\test_data\day_trading\spx_low_delta\filtered_portstats_test_data_{abs(target_delta)*100}_delta.csv', index=True)
   # trade_stats.to_csv(rf'D:\test_data\day_trading\spx_low_delta\filtered_trade_stats_test_data_{abs(target_delta)*100}_delta.csv')

df_all_trades = pd.DataFrame(all_trades)
df_all_trades.to_csv(rf'D:\test_data\day_trading\spx_low_delta\unfiltered_trades_test_data_all_deltas.csv', index=False)