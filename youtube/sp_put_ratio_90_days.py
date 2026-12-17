"""
SPX Put Ratio 90 DTE

Every Friday sell 1 SPX put ratio:
    * Nearest to 90 DTE expiration
    * Long strike: nearest to 14 delta, alternatively 200 points from short strike
    * Short strike: nearest to 10-11 delta
    * Exit @ 21 DTE, 50% profit, or hold till expiration
    
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from utility import *

from options_framework import OptionPortfolio, Ratio, OptionPositionType, settings, get_market_dates

stock_data_folder = Path(r'D:\stock_data\daily')
spx_fn = stock_data_folder / 'SPX.parquet'

df = pd.read_parquet(spx_fn, engine='pyarrow')
df.set_index("quote_datetime", inplace=True)
df.sort_index(inplace=True)


start_date = datetime(2015, 1, 1)
end_date = datetime(2026, 8, 31)
ticker = "SPXW"
settings['data_frequency'] = 'daily'
settings['exclude_shortdays'] = False
settings['exclude_economic'] = False

starting_cash = 100_000
target_dte = 90
target_short_delta = -0.15
target_long_strike_distance = 100
target_close_dte = 21

def on_expiration(expired_position):
    print(f'expired: {expired_position} {expired_position.get_profit_loss():.2f}')
    expired_position.user_defined["exit_reason"] = "expired"
    
dts = get_market_dates(start_date=start_date, end_date=end_date)
portfolio = OptionPortfolio(cash=starting_cash, start_date=start_date, end_date=end_date)
portfolio.bind(position_expired=on_expiration)

daily_records = []
for dt in dts:
    pd_dt = pd.Timestamp(dt.date())
    if pd_dt in df.index:
        df_dt = df.loc[pd.Timestamp(dt.date())]
        close = df_dt['close']
    open_positions = portfolio.positions.copy()
    for p in open_positions:
        dte = p.get_dte()
        pnl = p.get_profit_loss()
        pnl_pct = p.get_profit_loss_percent()
        exit_reason = None
        if dte <= target_close_dte:
            exit_reason="dte"
        elif pnl_pct <= -10.0:
            exit_reason="big_loss"
        if exit_reason is not None:
            portfolio.close_position(p, exit_reason=exit_reason)
            print(f'{p.instance_id} {dt.date()} closed position due to DTE={dte}, pnl={pnl:.2f}')
            
    weekday = dt.weekday()
    if weekday == 4:  # Friday
        portfolio.next(dt, ticker)
        option_chain = portfolio.option_chains[ticker]
        
        # find expiration date
        expirations = option_chain.expirations
        if len(expirations) == 0:
            daily_records.append({"date": dt, "portfolio_value": portfolio.current_value, "in_trade": len(portfolio.positions) > 0, "close": close})
            continue
        exp_target_dt = dt + timedelta(days=target_dte)
        expiration =  min(expirations, key=lambda x: abs(x - exp_target_dt.date()).days)
        
        # find short option
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put']
        deltas = [x['delta'] for x in options]
        
        deltas.sort()
        try:
            short_option = next(x for x in options if x['delta'] < -0.10)
        except StopIteration:
            daily_records.append({"date": dt, "portfolio_value": portfolio.current_value, "in_trade": len(portfolio.positions) > 0, "close": close})
            continue
        short_strike = short_option['strike']
        
        # find long option
        strikes = option_chain.expiration_strikes[expiration]
        target_strike = short_strike + target_long_strike_distance
        long_strike = min(strikes, key=lambda x: abs(x - target_strike))
        try:
            long_option = next(x for x in options if x['strike'] == long_strike)
        except StopIteration:
            daily_records.append({"date": dt, "portfolio_value": portfolio.current_value, "in_trade": len(portfolio.positions) > 0, "close": close})
            continue
        
        ratio = Ratio.create(option_chain=option_chain, expiration=expiration, option_type='put', 
                             long_strike=long_strike, short_strike=short_strike, ratio=2)
        
        short_price = ratio.short_option.get_open_price()
        long_price = ratio.long_option.get_open_price()
        premium = (short_price * 2) - long_price
        if premium <= 3:
            print(f'{ratio.instance_id} {dt.date()} {ticker} not enough premium for ratio spread: short={short_price:.2f}, long={long_price:.2f}')
            daily_records.append({"date": dt, "portfolio_value": portfolio.current_value, "in_trade": len(portfolio.positions) > 0, "close": close})
            continue
        
        portfolio.open_position(ratio, quantity=1)
        print(f'{ratio.instance_id} {dt.date()} {premium:.2f}')
        daily_records.append({"date": dt, "portfolio_value": portfolio.current_value, "in_trade": len(portfolio.positions) > 0, "close": close})
        
for p in portfolio.positions.copy():
    pnl = p.get_profit_loss()
    portfolio.close_position(p, exit_reason="end_of_backtest")
    print(f'{p.instance_id} {dt.date()} closed position due to end of backtest, pnl={pnl:.2f}')
    
print(portfolio.current_value)

closed_positions = portfolio.closed_positions.copy()
trades = []

for x in closed_positions:
    history = x.get_history()
        
    pnls = [x['pnl'] for x in history]
    min_pnl = min(pnls)
    max_pnl = max(pnls)
    min_h = next(x for x in history if x['pnl'] == min_pnl)
    max_h = next(x for x in history if x['pnl'] == max_pnl)
    
    trade = {
        'id': x.instance_id,
        'symbol': x.symbol,
        'expiration': x.expiration,
        'short_strike': x.short_option.strike,
        'long_strike': x.long_option.strike,
        'entry_dt': x.get_open_datetime(),
        'exit_dt': x.get_close_datetime(),
        'open_premium': x.get_trade_premium(),
        'open_spot_price': x.short_option.trade_open_info.spot_price,
        'close_spot_price': x.spot_price,
        'entry_px': x.get_trade_price(),
        'exit_px': x.get_closed_price(),
        'pnl': x.get_profit_loss(),
        'pnl_pct': x.get_profit_loss_percent(),
        'qty': x.long_option.trade_open_info.quantity,
        'fees': x.get_fees(),
        'exit_reason': x.user_defined['exit_reason'],
        'holding_period': (x.get_close_datetime().date() - x.get_open_datetime().date()).days,
        'min_pnl': min_h['pnl'],
        'min_pnl_pct': min_h['pnl_pct'],
        'max_pnl': max_h['pnl'],
        'max_pnl_pct': max_h['pnl_pct'],
    }
    trades.append(trade)
    
df_trades = pd.DataFrame(trades)
df_daily = pd.DataFrame(daily_records)
df_daily.set_index("date", inplace=True)

trade_summary = trade_stats(df_trades)
print(trade_summary)
df_daily.to_csv(r'D:\test_data\basic\pcs_sp_idx_90_days\daily.csv', index=True)
df_trades.to_csv(r'D:\test_data\basic\pcs_sp_idx_90_days\trades.csv', index=False)

