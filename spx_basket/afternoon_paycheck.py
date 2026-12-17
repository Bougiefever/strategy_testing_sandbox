"""
Position Details
SYMBOL
SPX
DTE
exactly 0 days
STRATEGY
Short Put Spread
LONG PUT
$10.00 below short put leg
SHORT PUT
-.40 delta
Capital
ALLOCATION
$100,000
POSITION SIZE
1 contract
Position Entry
ENTRY TRIGGER
Time
ENTRY TIME
1:00pm
TRADING DAYS
Mon/Tue/Fri
POSITION LIMIT
1 position
SLIPPAGE
$0.05
Position Criteria
BID/ASK
$2.00
Entry Filters
RSI
* to 70
GEX ( 50 strikes, nearest ) gex ratio is greater than 0
GEX ( 50 strikes, above ) sentiment is less than 100
Exit Options
None
"""

import pandas as pd
import numpy as np
from datetime import datetime, time
from options_framework import Vertical
import talib
from pathlib import Path
from options_framework import OptionPortfolio, Vertical, get_market_dates
from utility import weekdays, snap

class AfternoonPaycheck:
    params = {
        'open_time': time(13,0),
        'expiration_time': time(16, 0),
        'dow_allowed': ['Monday', 'Tuesday', 'Friday'],
        'ticker': 'SPXW',
        'delta_target': -0.40,
        'spread_width_target': 10.0,
        'max_bid_ask_spread': 2.0,
        'max_rsi': 70,
        'gex_ratio_min': 0,
        'gex_sentiment_max': 100
    }
    
    def __init__(self, dts, portfolio, df, df_daily):
        self.dts = dts
        self.portfolio = portfolio
        df_daily['rsi'] = talib.RSI(df_daily['close'].to_numpy(float), timeperiod=14)
        df_daily['rsi'] = df_daily['rsi'].shift()
        self.df_daily = df_daily
        self.df = df
        self.daily_record = []
        self.current_value = portfolio.current_value
        
    def calculate_gex(self, option):
        gamma = option['gamma']
        oi = option['open_interest']
        spot = option['spot_price']
        
        gex = gamma * oi * 100 * (spot ** 2 * 0.01)
        return gex
        
    def next(self, dt):
        pdt = pd.Timestamp(f'{str(dt.date())}')
        today_close = self.df_daily.loc[pdt, 'close']
        dow = weekdays[dt.weekday()]
        if dow not in self.params['dow_allowed']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        rsi = self.df_daily.loc[pdt, 'rsi']
        if rsi > self.params['max_rsi']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # gex calculations
        open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')
        exp_tm = pd.Timestamp(f'{str(dt)} {str(self.params['expiration_time'])}')        
        
        self.portfolio.next(open_tm, self.params['ticker'])
        option_chain = self.portfolio.option_chains.get(self.params['ticker'])
        expirations = option_chain.expirations
        if len(expirations) == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
            
        try:
            expiration = next(x for x in expirations if x == dt.date())
        except StopIteration:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return    
        
        options = [x for x in option_chain.options if x['expiration'] == expiration]
        spot_price = options[0]['spot_price']
        strikes = option_chain.expiration_strikes[expiration]
        atm_strike = snap(spot_price, strikes)
        atm_idx = strikes.index(atm_strike)
        if atm_idx < 50:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return 
        
        gex_strikes = strikes[atm_idx - 50: atm_idx + 50]
        put_gex = 0.0
        call_gex = 0.0
        for gs in gex_strikes:
            put = next(x for x in options if x['option_type'] == 'put' and x['strike'] == gs)
            put_gex += self.calculate_gex(put)
            call = next(x for x in options if x['option_type'] == 'call' and x['strike'] == gs)
            call_gex += self.calculate_gex(call)
        ratio = call_gex / put_gex
        if ratio < self.params['gex_ratio_min']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return 
        
        gex_strikes = strikes[atm_idx:atm_idx + 50]     
        positive = 0
        negative = 0
        for gs in gex_strikes:
            put = next(x for x in options if x['option_type'] == 'put' and x['strike'] == gs)
            put_gex += self.calculate_gex(put)
            call = next(x for x in options if x['option_type'] == 'call' and x['strike'] == gs)
            call_gex += self.calculate_gex(call)
            if call_gex > put_gex:
                positive += 1
            elif call_gex < put_gex:
                negative += 1
        if negative == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return             
        pass
    
if __name__ == "__main__":
    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')
    df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
    df_daily.set_index('quote_datetime', inplace=True)

    spx_fn = Path(r'E:\_data\thetadata\index_data\data\SPX.parquet')
    df = pd.read_parquet(spx_fn, engine='pyarrow',columns=['quote_datetime', 'symbol', 'close'])
    df.set_index('quote_datetime', inplace=True)
    df.sort_index(inplace=True)
    
    
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2026, 3, 31)
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=100_000)
    
    strat = AfternoonPaycheck(dts, portfolio, df, df_daily)
    
    for dt in dts:
        strat.next(dt)
        pass
    
        