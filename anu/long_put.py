"""
Position Details
SYMBOL
SPX
DTE
exactly 0 days
STRATEGY
Long Put
LONG PUT
-.08 delta
Capital
ALLOCATION
$20,000
POSITION SIZE
Up to $500
Position Entry
ENTRY TRIGGER
Time
ENTRY TIME
10:27am
TRADING DAYS
Mon/Wed/Thu/Fri
POSITION LIMIT
1 position
SKIP EVENTS
CPI Release, Monthly Expiration, First Weekly or Full Moon
SLIPPAGE
$0.05
Position Criteria
None
Entry Filters
VIX
* to 25
VIX CHANGE %
* to 0
CHANGE %
0% to *
SMA(50)
Above
SMA(200)
Above
Symbol trading range is less than 2% since previous close
Exit Options
None

"""
import pandas as pd
import numpy as np
from pathlib import Path
from options_framework import OptionPortfolio, Single, get_market_dates, get_market_holidays, OptionPositionType, settings, OptionStatus
from datetime import datetime, time, timedelta
from utility import snap, print_report, weekdays, on_expired, on_closed, is_monthly_expiration, is_first_weekly
import talib

class LongPut:
    params = {
        'start_date': datetime(2022, 1, 1),
        'end_date': datetime(2024, 12, 31),
        'open_time': time(10, 27),
        'expiration_time':time(16, 0),
        'delta_limit': -0.08,
        'max_position_size': 500.0,
        'dow_allowed': ['Monday', 'Wednesday', 'Thursday', 'Friday'],
        'ticker': 'SPXW',
        'fast_sma': 50,
        'slow_sma': 200,
        'excluded_market_days': ['cpi', 'full moon'],
        'exclude_short_days': True,
        'vix_max': 25.0,
        'vix_change_max': 0.0,
        'spx_change_min': 0.0,
        'spx_prev_close_range_max': 0.02,
        'account_allocation': 0.03,
    }
    
    def __init__(self, dts, portfolio, df, df_daily, df_vix, df_vix_daily):
        df_daily['fast_ema'] = talib.SMA(df_daily['close'].to_numpy(float), timeperiod=self.params['fast_sma'])
        df_daily['fast_ema'] = df_daily['fast_ema'].shift()
        df_daily['slow_ema'] = talib.SMA(df_daily['close'].to_numpy(float), timeperiod=self.params['slow_sma'])
        df_daily['slow_ema'] = df_daily['slow_ema'].shift()
        self.dts = dts
        self.portfolio = portfolio
        self.df = df
        self.df_daily = df_daily
        self.df_vix = df_vix
        self.df_vix_daily = df_vix_daily
        self.trades = []
        self.daily_record = []
        self.current_value = portfolio.cash
        self.market_holidays = get_market_holidays(start_date=self.params['start_date'], end_date=self.params['end_date'])
        

    def next(self, dt):
        pdt = pd.Timestamp(f'{str(dt.date())}')
        if pdt not in self.df_daily.index:
            #print(dt, "long put: today not found in daily df")
            self.daily_record.append( {"date": dt, "close": 0, "portfolio_value": self.current_value, "in_trade": False})
            return # we need to get yesterday's prices, so if this is day 1, we cannot trade
        df_dt = self.df_daily.loc[pdt]
        today_close = df_dt['close']
        if self.dts.index(dt) == 0:
            #print(dt, "long put: cannot find yesterday")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return                
        yesterday = self.dts[self.dts.index(dt) - 1]
        if yesterday not in self.df_daily.index:
            #print(dt, "long put: cannot find yesterday")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return    
        yesterday_close = self.df_daily.loc[yesterday, 'close']
        
        
        dow = weekdays[dt.weekday()]

        # check for day of week
        if dow not in self.params['dow_allowed']:
            #print(dt, dow, "long put: dow not allowed")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # check for expiration Friday and First Friday
        if dow == 'Friday':
            if is_monthly_expiration(pd.Timestamp(f'{str(dt.date())}')):
                #print(dt, dow, "long put: monthly expiration")
                self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
                return
            if is_first_weekly(pd.Timestamp(f'{str(dt.date())}')):
                #print(dt, dow, "first weekly expiration")
                self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
                return

        # check for excluded market days
        holidays = self.market_holidays[self.market_holidays.index.date == dt.date()]
        for holiday in self.params['excluded_market_days']:
            h = holidays[holidays['holiday_name'] == holiday]
            if not h.empty:
                #print(dt, h, "long put: cannot trade on this day")
                self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
                return
            
        # check for short days
        if self.params['exclude_short_days']:
            short_days = holidays[holidays['status'] == 'short day']
            if not short_days.empty:
                print(dt, "long put: short day")
                self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
                return
            
        # check that price is > SMAs
        
        fast_ema = df_dt['fast_ema']
        slow_ema = df_dt['slow_ema']
        if yesterday_close < fast_ema or yesterday_close < slow_ema:
            #print(dt, "long put: price < fast_ema or slow_ema")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return

        open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')

        # check rule: Symbol trading range is less than 2% since previous close
        if yesterday not in self.df_vix_daily.index:
            #print(dt, "long put: vix yesterday not found")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return    
                    
        yesterday_vix = self.df_vix_daily.loc[yesterday, 'close']
        spx = self.df.loc[open_tm, 'close']
        vix = self.df_vix.loc[open_tm, 'close']
        
        # Rule: vix max
        if vix > self.params['vix_max']:
            #print(dt, "long put: vix over max")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # SPX CHANGE %: 0% to *
        if spx < yesterday_close:
            #print(dt, "long put: spx < yesterday close")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # VIX CHANGE %: * to 0
        if vix > yesterday_vix:
            #print(dt, "long put: vix > yesterday vix")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        
        exp_tm = pd.Timestamp(f'{str(dt)} {str(self.params['expiration_time'])}')
        self.portfolio.next(open_tm, self.params['ticker'])
        option_chain = self.portfolio.option_chains.get(self.params['ticker'])
        expirations = option_chain.expirations
        if len(expirations) == 0:
            print(dt, "long put: no options found")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
            
        try:
            expiration = next(x for x in expirations if x == dt.date())
        except StopIteration:
            print(dt, "long put: not 0DTE day")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put' and x['delta'] >= self.params['delta_limit']] 
        options = sorted(options, key=lambda x: x['delta'])
        
        option = next(x for x in options)
        
        put = Single.create(option_chain=option_chain, expiration=expiration, strike=option['strike'], option_type='put', vix=vix)
        amount_allowed = self.params['account_allocation'] * self.portfolio.current_value
        open_premium = put.option.get_open_price(OptionPositionType.LONG) * 100
        quantity = int(np.floor(amount_allowed / open_premium))
        if quantity == 0:
            print(dt, "long put: quantity is 0")
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        instance_id = put.instance_id
        strategy = str(type(self).__name__)
        self.portfolio.open_position(put, quantity=quantity, strategy=strategy)
        required_margin = put.get_trade_premium()
        put.user_defined['required_margin'] = required_margin
        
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
                    'vix': x.user_defined['vix'],
                    'strategy': x.user_defined['strategy'],
                }
            self.trades.append(trade)
            self.current_value += trade['pnl']
        
        self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": True})    

if __name__ == "__main__":
    #settings['exclude_cpi'] = True

    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')

    df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
    df_daily = df_daily.drop_duplicates(subset='quote_datetime', keep='last')
    df_daily.set_index('quote_datetime', inplace=True)

    spx_fn = Path(r'E:\_data\thetadata\index_data\data\SPX.parquet')
    df_spx = pd.read_parquet(spx_fn, engine='pyarrow',columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
    df_spx.set_index('quote_datetime', inplace=True)
    df_spx.sort_index(inplace=True)

    vix_fn = Path(r'D:\stock_data\daily\VIX.parquet')
    df_vix_daily = pd.read_parquet(vix_fn, engine="pyarrow")
    df_vix_daily.set_index('quote_datetime', inplace=True)

    vix_prices = Path(r'E:\_data\thetadata\index_data\data\VIX.parquet')
    df_vix = pd.read_parquet(vix_prices, engine='pyarrow',columns=['quote_datetime', 'symbol', 'open', 'high', 'low', 'close'])
    df_vix.set_index('quote_datetime', inplace=True)
    df_vix.sort_index(inplace=True)

    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 3, 31)
    open_time = time(10, 27)
    expiration_time = time(16, 0)
    ticker = 'SPXW'


    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=50_000)
    portfolio.bind(position_expired=on_expired)

    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    long_put_strategy = LongPut(dts, portfolio, df_spx, df_daily, df_vix, df_vix_daily)
    long_put_strategy.params['account_allocation'] = 0.03
    
    for dt in dts:
        long_put_strategy.next(dt)
        
    df_trades = pd.DataFrame(long_put_strategy.trades)
    df_daily = pd.DataFrame(long_put_strategy.daily_record)
    df_daily.set_index('date', inplace=True)

    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Long Put', 'intraday')
    print(portfolio_stats)
    print(trade_stats)
        
    # daily_record = []
    # for dt in dts[1:]:
    #     dow = weekdays[dt.weekday()]
    #     #print(dt, dow)
    #     if dow not in ['Wednesday', 'Thursday', 'Friday']:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
    #     if dow == 'Friday':
    #         if is_monthly_expiration(pd.Timestamp(f'{str(dt.date())}')):
    #             daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #             continue
    #         if is_first_weekly(pd.Timestamp(f'{str(dt.date())}')):
    #             daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #             continue
                
            
    #     yesterday = dts[dts.index(dt) - 1]
    #     yesterday_close = df_daily.loc[yesterday, 'close']
    #     yesterday_vix = df_vix_daily.loc[yesterday, 'close']
        
    #     open_tm = pd.Timestamp(f'{str(dt)} {str(open_time)}')
    #     exp_tm = pd.Timestamp(f'{str(dt)} {str(expiration_time)}')
        
    #     spx = df_spx.loc[open_tm, 'close']
    #     vix = df_vix.loc[open_tm, 'close']
        
    #     # SPX CHANGE %: 0% to *
    #     if spx < yesterday_close:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     # VIX CHANGE %: * to 0
    #     if vix > yesterday_vix:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue        
        
    #     portfolio.next(open_tm, ticker)
    #     option_chain = portfolio.option_chains.get(ticker)
    #     expirations = option_chain.expirations
    #     if len(expirations) == 0:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
            
    #     try:
    #         expiration = next(x for x in expirations if x == dt.date())
    #     except StopIteration:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put' and x['delta'] >= -0.10] 
    #     options = sorted(options, key=lambda x: x['delta'])
        
    #     option = options[0]
    #     price = option['price']
    #     cost = price * 100
        
    #     quantity = max(1, int(np.floor(300.0/cost)))
    #     if quantity == 0:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     put = Single.create(option_chain=option_chain, expiration=expiration, strike=option['strike'], option_type='put', vix=vix)
    #     portfolio.open_position(put, quantity=quantity)
        
    #     portfolio.next(exp_tm)
    #     daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})

    # closed_positions = portfolio.closed_positions.copy()

    # trades = []
    # for x in closed_positions:
    #     history = x.get_history()
    #     max_profit = max(x['pnl'] for x in history)
    #     max_pct = max(x['pnl_pct'] for x in history)
    #     trade = {
    #         'id': x.instance_id,
    #         'symbol': x.symbol,
    #         'expiration': x.expiration,
    #         'strike': x.strike,
    #         'entry_dt': x.get_open_datetime(),
    #         'exit_dt': x.get_close_datetime(),
    #         'open_premium': x.get_trade_premium(),
    #         'open_spot_price': x.center_call.trade_open_info.spot_price,
    #         'close_spot_price': x.spot_price,
    #         'entry_px': x.get_trade_price(),
    #         'exit_px': x.get_closed_price(),
    #         'pnl': x.get_profit_loss(),
    #         'pnl_pct': x.get_profit_loss_percent(),
    #         'qty': x.center_call.trade_open_info.quantity,
    #         'fees': x.get_fees(),
    #         'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
    #         'exit_reason': x.user_defined['exit_reason'],
    #         'required_margin': x.user_defined['margin_required'],
    #         'vix': x.user_defined['vix']
    #     }
    #     trades.append(trade)



