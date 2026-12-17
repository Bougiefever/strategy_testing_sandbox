"""
Position Details
SYMBOL
SPX
DTE
exactly 0 days
STRATEGY
Iron Condor
LONG PUT
$5.00 below short put leg exactly
SHORT PUT
$5.00 below underlying price
SHORT CALL
$10.00 above short put leg exactly
LONG CALL
$5.00 above short call leg exactly
Capital
ALLOCATION
$100,000
POSITION SIZE
1 contract
Position Entry
ENTRY TRIGGER
Time
ENTRY TIME
1:45pm
TRADING DAYS
Mon/Tue/Thu/Fri
POSITION LIMIT
1 position
SLIPPAGE
$0.05
Position Criteria
REWARD/RISK
100%
Entry Filters
VIX
* to 20
EMA(10)
Above
Exit Options
None
"""
import pandas as pd
import numpy as np
from pathlib import Path
from options_framework import IronCondor, get_market_dates, OptionPositionType, OptionStatus, OptionPortfolio
from datetime import datetime, time, timedelta
from utility import snap, print_report, weekdays, on_expired, on_closed
import talib

class AfternoonIronCondor:
    params = {
        'open_time': time(13, 45),
        'expiration_time': time(16, 0),
        'ticker': 'SPXW',
        'wing_width': 5.0,
        'entry_price_below_spot': 5.0,
        'condor_width': 10.0,
        'dow_allowed': ['Monday', 'Tuesday', 'Thursday', 'Friday'],
        'vix_max': 20.0,
        'ema_length': 10,
        'account_allocation': 0.04,
    }
    
    def __init__(self, dts, portfolio, df, df_daily, df_vix):
        self.dts = dts
        self.portfolio = portfolio
        self.df = df
        self.df_daily = df_daily
        self.df_vix = df_vix
        self.trades = []
        self.daily_record = []
        self.current_value = portfolio.cash
        
        self.df_daily['ema10'] = talib.EMA(self.df_daily['close'].to_numpy(), timeperiod=self.params['ema_length'])
        
    def next(self, dt):
        today_close = self.df_daily.loc[pd.Timestamp(f'{str(dt.date())}'), 'close']
        if self.dts.index(dt) == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return # we need to get yesterday's prices, so if this is day 1, we cannot trade
        
        
        dow = weekdays[dt.weekday()]
        #print(dt, dow)
        if dow not in self.params['dow_allowed']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return

        open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')
        exp_tm = pd.Timestamp(f'{str(dt)} {str(self.params['expiration_time'])}')
        
        yesterday = self.dts[self.dts.index(dt) - 1]
        if yesterday not in self.df_daily.index:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return    
        if open_tm not in self.df.index:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        spx = self.df.loc[open_tm, 'close']
        vix = self.df_vix.loc[open_tm, 'close']
        ema = self.df_daily.loc[pd.Timestamp(f'{str(yesterday.date())}'), 'ema10']
        
        if spx < ema:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
                
        if vix > self.params['vix_max']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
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
        
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put']  
        spot_price = options[0]['spot_price']
        strikes = option_chain.expiration_strikes[expiration]
        
        short_put_strike = snap(spot_price - self.params['entry_price_below_spot'], strikes)
        short_call_strike = snap(short_put_strike + self.params['condor_width'], strikes)
        long_put_strike = snap(short_put_strike - self.params['wing_width'], strikes)
        long_call_strike = snap(short_call_strike + self.params['wing_width'], strikes)
        
        try:
            condor = IronCondor.create(option_chain=option_chain, expiration=expiration, lower_put_strike=long_put_strike, upper_put_strike=short_put_strike,
                                    lower_call_strike=short_call_strike, upper_call_strike=long_call_strike, 
                                    position_type=OptionPositionType.SHORT)
        except Exception as e:
            print(e)
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        max_loss = condor.max_loss
        max_profit = condor.max_profit
        required_margin = condor.get_required_margin(quantity=1)
        if required_margin == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return

        margin_allowed = self.params['account_allocation'] * self.portfolio.current_value
        quantity = max(1, int(np.floor(margin_allowed / required_margin)))
        
        if max_profit < max_loss:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return            
            
        self.portfolio.open_position(condor, quantity=quantity, strategy=str(type(self).__name__))
        required_margin = condor.get_required_margin(quantity=quantity)
        condor.user_defined['required_margin'] = required_margin
        
        # move to expiration
        self.portfolio.next(exp_tm)
        
        if OptionStatus.TRADE_IS_CLOSED in condor.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == condor.instance_id)
            trade = {
                'id': x.instance_id,
                'symbol': x.symbol,
                'expiration': x.expiration,
                'entry_dt': x.get_open_datetime(),
                'exit_dt': x.get_close_datetime(),
                'open_premium': x.get_trade_premium(),
                'open_spot_price': x.options[0].trade_open_info.spot_price,
                'close_spot_price': x.spot_price,
                'entry_px': x.get_trade_price(),
                'exit_px': x.get_closed_price(),
                'pnl': x.get_profit_loss(),
                'pnl_pct': x.get_profit_loss_percent(),
                'qty': x.options[0].trade_open_info.quantity,
                'fees': x.get_fees(),
                'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
                'exit_reason': x.user_defined['exit_reason'],
                'required_margin': x.user_defined['required_margin'],
                'strategy': x.user_defined['strategy'],
            }
            self.trades.append(trade)   
            self.current_value += trade['pnl'] 
        
        self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": True})
        

if __name__ == "__main__":
    
    start_date = datetime(2024, 12, 1)
    end_date = datetime(2024, 12, 31)
    open_time = time(13, 45)
    expiration_time = time(16, 0)
    ticker = 'SPXW'
    wing_width = 5.0
    entry_price_below_spot = 5.0
    condor_width = 10.0
    dow_allowed = ['Monday', 'Tuesday', 'Thursday', 'Friday']
    vix_max = 20.0
    ema_length = 10

    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')

    df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
    df_daily.set_index('quote_datetime', inplace=True)
    df_daily['ema10'] = talib.EMA(df_daily['close'].to_numpy(), timeperiod=ema_length)
    
    spx_fn = Path(r'E:\_data\thetadata\index_data\data\SPX.parquet')
    df_spx = pd.read_parquet(spx_fn, engine='pyarrow',columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
    df_spx.set_index('quote_datetime', inplace=True)
    df_spx.sort_index(inplace=True)
    
    vix_prices = Path(r'E:\_data\thetadata\index_data\data\VIX.parquet')
    df_vix = pd.read_parquet(vix_prices, engine='pyarrow',columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
    df_vix.set_index('quote_datetime', inplace=True)
    df_vix.sort_index(inplace=True)
    
    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=100_000)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    daily_record = []
        
    for dt in dts[1:]:
        today_close = df_daily.loc[pd.Timestamp(str(dt.date())), 'close']
        
        dow = weekdays[dt.weekday()]
        if dow not in dow_allowed:
            daily_record.append( {"date": dt, "close": today_close, "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
        
        open_tm = pd.Timestamp(f'{str(dt)} {str(open_time)}')
        exp_tm = pd.Timestamp(f'{str(dt)} {str(expiration_time)}')
        
        yesterday = dts[dts.index(dt) - 1]
        spx = df_spx.loc[open_tm, 'close']
        vix = df_vix.loc[open_tm, 'close']
        ema = df_daily.loc[pd.Timestamp(f'{str(yesterday.date())}'), 'ema10']
        
        if spx < ema:
            daily_record.append( {"date": dt, "close": today_close, "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
                
        if vix > vix_max:
            daily_record.append( {"date": dt, "close": today_close, "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
                    
        portfolio.next(open_tm, ticker)
        option_chain = portfolio.option_chains.get(ticker)
        expirations = option_chain.expirations
        if len(expirations) == 0:
            daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
            
        try:
            expiration = next(x for x in expirations if x == dt.date())
        except StopIteration:
            daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
        
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put']  
        spot_price = options[0]['spot_price']
        strikes = option_chain.expiration_strikes[expiration]
        
        short_put_strike = snap(spot_price - entry_price_below_spot, strikes)
        short_call_strike = snap(short_put_strike + condor_width, strikes)
        long_put_strike = snap(short_put_strike - wing_width, strikes)
        long_call_strike = snap(short_call_strike + wing_width, strikes)
        
        condor = IronCondor.create(option_chain=option_chain, expiration=expiration, outside_put_strike=long_put_strike, inside_put_strike=short_put_strike,
                                   inside_call_strike=short_call_strike, outside_call_strike=long_call_strike, 
                                   position_type=OptionPositionType.SHORT)
        
        max_loss = condor.max_loss
        max_profit = condor.max_profit
        required_margin = condor.get_required_margin(quantity=1)
        
        
        if max_profit < max_loss:
            daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
            continue            
        
        portfolio.open_position(condor, quantity=1, required_margin=required_margin)
        
        portfolio.next(exp_tm)
        daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
        
    closed_positions = portfolio.closed_positions.copy()

    trades = []
    for x in closed_positions:
        history = x.get_history()
        max_profit = max(x['pnl'] for x in history)
        max_pct = max(x['pnl_pct'] for x in history)
        trade = {
            'id': x.instance_id,
            'symbol': x.symbol,
            'expiration': x.expiration,
            'entry_dt': x.get_open_datetime(),
            'exit_dt': x.get_close_datetime(),
            'open_premium': x.get_trade_premium(),
            'open_spot_price': x.options[0].trade_open_info.spot_price,
            'close_spot_price': x.spot_price,
            'entry_px': x.get_trade_price(),
            'exit_px': x.get_closed_price(),
            'pnl': x.get_profit_loss(),
            'pnl_pct': x.get_profit_loss_percent(),
            'qty': x.options[0].trade_open_info.quantity,
            'fees': x.get_fees(),
            'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
            'exit_reason': x.user_defined['exit_reason'],
            'required_margin': x.user_defined['required_margin'],
        }
        trades.append(trade)

    df_trades = pd.DataFrame(trades)
    df_daily = pd.DataFrame(daily_record)
    df_daily.set_index('date', inplace=True)

    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Flat Fly', 'intraday')
    print(portfolio_stats)
    print(trade_stats)

