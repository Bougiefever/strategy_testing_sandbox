"""
Position Details
SYMBOL
SPX
DTE
exactly 0 days
STRATEGY
Long Put
LONG PUT
-.10 delta or higher
Capital
ALLOCATION
$20,000
POSITION SIZE
Up to $300
Position Entry
ENTRY TRIGGER
Time
ENTRY TIME
10:30am
TRADING DAYS
Wed/Thu/Fri
POSITION LIMIT
1 position
SKIP EVENTS
CPI Release or Monthly Expiration
SLIPPAGE
$0.05
Position Criteria
None
Entry Filters
VIX CHANGE %: * to 0
CHANGE %: 0% to *
Exit Options
None

"""

from datetime import time, timedelta
from utility import weekdays
import pandas as pd
import numpy as np
from options_framework import Single, Straddle, OptionStatus, IronButterfly, OptionPositionType
from utility import is_monthly_expiration, is_first_weekly, snap


class LongPut:
    params = {
        'open_time': time(10, 30),
        'expiration_time':time(16, 0),
        'delta_limit': -0.10,
        'max_allocation': 300.0,
        'dow_allowed': ['Wednesday', 'Thursday', 'Friday'],
        'ticker': 'SPXW'
    }
    
    def __init__(self, dts, portfolio, df, df_daily, df_vix, df_vix_daily):
        self.dts = dts
        self.portfolio = portfolio
        self.df = df
        self.df_daily = df_daily
        self.df_vix = df_vix
        self.df_vix_daily = df_vix_daily
        self.trades = []
        self.daily_record = []
        self.current_value = portfolio.cash
        
        
    def next(self, dt):
        if self.dts.index(dt) == 0:
            return # we need to get yesterday's prices, so if this is day 1, we cannot trade
        
        today_close = self.df_daily.loc[pd.Timestamp(f'{str(dt.date())}'), 'close']
        dow = weekdays[dt.weekday()]
        #print(dt, dow)
        if dow not in self.params['dow_allowed']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        if dow == 'Friday':
            if is_monthly_expiration(pd.Timestamp(f'{str(dt.date())}')):
                self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
                return
            if is_first_weekly(pd.Timestamp(f'{str(dt.date())}')):
                self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
                return
        #print(dt, 'long put')
        
        yesterday = self.dts[self.dts.index(dt) - 1]
        yesterday_close = self.df_daily.loc[yesterday, 'close']
        yesterday_vix = self.df_vix_daily.loc[yesterday, 'close']
        
        open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')
        exp_tm = pd.Timestamp(f'{str(dt)} {str(self.params['expiration_time'])}')
        
        spx = self.df.loc[open_tm, 'close']
        vix = self.df_vix.loc[open_tm, 'close']
        
        # SPX CHANGE %: 0% to *
        if spx < yesterday_close:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # VIX CHANGE %: * to 0
        if vix > yesterday_vix:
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
        
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put' and x['delta'] >= self.params['delta_limit']] 
        options = sorted(options, key=lambda x: x['delta'])
        
        option = options[0]
        price = option['price']
        cost = price * 100
        
        quantity = max(1, int(np.floor(300.0/cost)))
        if quantity == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        put = Single.create(option_chain=option_chain, expiration=expiration, strike=option['strike'], option_type='put', vix=vix)
        instance_id = put.instance_id
        self.portfolio.open_position(put, quantity=quantity, strategy="LongPut", required_margin=0)
        
        # move to expired time to close position
        self.portfolio.next(exp_tm)
        if OptionStatus.TRADE_IS_CLOSED in put.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == instance_id)
            trade = trade = {
                    'id': x.instance_id,
                    'symbol': x.symbol,
                    'expiration': x.expiration,
                    'strike': x.strike,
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
                    'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
                    'exit_reason': x.user_defined['exit_reason'],
                    'required_margin': x.user_defined['required_margin'],
                    'vix': x.user_defined['vix']
                }
            self.trades.append(trade)
            self.current_value += trade['pnl']
        
        self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": True})

class FlatFly:
    params = {
        "open_time": time(10, 0),
        'expiration_time':time(16, 0),
        'min_expected_move': 0.0035,
        'min_sd_chg': -1.1,
        'max_sd_chg': 1.1,
        'max_ib_price': 9.65,
        'max_bid_ask_spread': 2.0,
        'max_risk': 150,
        'dow_allowed':['Monday', 'Wednesday', 'Friday'],
        'wing_width': 10,
        'ticker': 'SPXW',
    }
    
    def __init__(self, dts, portfolio, df_daily):
        self.dts = dts
        self.portfolio = portfolio
        self.df_daily = df_daily
        self.current_value = portfolio.current_value
        self.trades = []
        self.daily_record = []
        
        daily_returns = df_daily['close'].pct_change()
        self.daily_std = daily_returns.rolling(20).std()
        
    def next(self, dt):
        dow = weekdays[dt.weekday()]
        today_close = self.df_daily.loc[pd.Timestamp(f'{str(dt.date())}'), 'close']
        if dow not in self.params['dow_allowed']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        yesterday = self.dts[self.dts.index(dt) - 1]
        yesterday_close = self.df_daily.loc[yesterday, 'close']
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
            exp_30_target = dt.date() + timedelta(days=30)
            exp_30_days = snap(exp_30_target, expirations)
        except StopIteration:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        options = [x for x in option_chain.options if x['expiration'] == expiration]
            
        # find expected move - calculated from 30dte straddle price
        strikes = option_chain.expiration_strikes[exp_30_days]
        spot_price = options[0]['spot_price']
        strike = snap(spot_price, strikes)
        straddle = Straddle.create(option_chain=option_chain, expiration=exp_30_days, strike=strike)
        straddle_px = straddle.price
        exp_move = straddle_px / spot_price
        if exp_move < self.params['min_expected_move']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # find pct change from yesterday standard deviation
        std_dev = self.daily_std.loc[yesterday]
        pct_std_dev = self.pct_of_std(spot_price, yesterday_close, std_dev)
        if pct_std_dev < self.params['min_sd_chg'] or pct_std_dev > self.params['max_sd_chg']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        strikes = option_chain.expiration_strikes[expiration]
        center_strike = snap(yesterday_close, strikes)
        long_call_strike = snap((center_strike + self.params['wing_width']), strikes)
        long_put_strike = snap((center_strike - self.params['wing_width']), strikes)
        try:
            ib = IronButterfly.create(option_chain=option_chain, 
                                    expiration=expiration, 
                                    center_strike=center_strike, 
                                    lower_strike=long_put_strike, 
                                    upper_strike=long_call_strike, 
                                    OptionPositionType=OptionPositionType.SHORT)
        except Exception as e:
            #print(dt, e, f'{long_put_strike}/{center_strike}/{long_call_strike}')
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # find bid/ask spread for the iron butterfly position - if it is greater than 2, then do not take the trade
        legs = {
            'short_call': {'bid': ib.center_call.bid, 'ask': ib.center_call.ask},
            'short_put': {'bid': ib.center_put.bid, 'ask': ib.center_put.ask},
            'long_call': {'bid': ib.upper_call.bid, 'ask': ib.upper_call.ask},
            'long_put': {'bid': ib.lower_put.bid, 'ask': ib.lower_put.ask}
        }
        
        combo_spread = sum(leg['ask'] - leg['bid'] for leg in legs.values())
        if combo_spread > self.params['max_bid_ask_spread']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # if the price of the iron butterfly is > 9.65, do not take the trade
        if ib.price > self.params['max_ib_price']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
    
        required_margin = ib.get_required_margin(quantity=1)
        quantity = int(np.floor(self.params['max_risk'] / required_margin))
        
        if quantity == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        self.portfolio.open_position(ib, quantity=quantity, required_margin=(required_margin*quantity))
        instance_id = ib.instance_id
        
        # move time to expired to expire position
        self.portfolio.next(exp_tm)
        if OptionStatus.TRADE_IS_CLOSED in ib.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == instance_id)
            trade = {
                    'id': x.instance_id,
                    'symbol': x.symbol,
                    'expiration': x.expiration,
                    'center_strike': x.center_strike,
                    'entry_dt': x.get_open_datetime(),
                    'exit_dt': x.get_close_datetime(),
                    'open_premium': x.get_trade_premium(),
                    'open_spot_price': x.center_call.trade_open_info.spot_price,
                    'close_spot_price': x.spot_price,
                    'open_anchor_price': yesterday_close,
                    'entry_px': x.get_trade_price(),
                    'exit_px': x.get_closed_price(),
                    'pnl': x.get_profit_loss(),
                    'pnl_pct': x.get_profit_loss_percent(),
                    'qty': x.center_call.trade_open_info.quantity,
                    'fees': x.get_fees(),
                    'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
                    'exit_reason': x.user_defined['exit_reason'],
                    'required_margin': x.user_defined['required_margin']
                }
            self.trades.append(trade)
            self.current_value += trade['pnl']
            
        self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": True})
        
    
    def pct_of_std(self, current_price: float, prior_close: float, prior_std: float) -> float:
        """
        % of one standard deviation that the current move represents,
        relative to the prior day's close.
        """
        pct_move = (current_price - prior_close) / prior_close
        return pct_move / prior_std  