"""
Option Alpha - Flat Fly Lean $150
Sell 0DTE ATM call/put with $10 wings at 10:00 ET on Mon/Wed/Fri

Spend up to $150, but only buy 1 position

Price: max price of 9.65
Bid/Ask spread <= 2.00

Change in standard deviation between -1.1 and +1.1
Expected move for expiration is >= 0.35%

"""

import pandas as pd
import numpy as np
from pathlib import Path
from options_framework import OptionPortfolio, IronButterfly, Straddle, get_market_dates, OptionPositionType, OptionStatus
from datetime import datetime, time, timedelta
from utility import snap, print_report, weekdays, on_expired

class FlatFly:
    params = {
        "open_time": time(10, 0),
        'expiration_time':time(16, 0),
        'min_expected_move': 0.0035,
        'min_sd_chg': -1.1,
        'max_sd_chg': 1.1,
        #'max_ib_price': 9.65,
        'max_bid_ask_spread': 2.0,
        'max_risk': 150,
        'dow_allowed':['Monday', 'Wednesday', 'Friday'],
        'wing_width': 10,
        'ticker': 'SPXW',
        'account_allocation': 0.03,
    }
    
    def __init__(self, dts, portfolio, df_daily, risk_level):
        self.dts = dts
        self.portfolio = portfolio
        self.df_daily = df_daily
        self.current_value = portfolio.current_value
        self.trades = []
        self.daily_record = []
        self.risk_level = risk_level
        
        daily_returns = df_daily['close'].pct_change()
        self.daily_std = daily_returns.rolling(20).std()
        
    def next(self, dt):
        dow = weekdays[dt.weekday()]
        pdt = pd.Timestamp(f'{str(dt.date())}')
        if pdt not in self.df_daily.index:
            self.daily_record.append( {"date": dt, "close": 0, "portfolio_value": self.current_value, "in_trade": False})
            return        
        today_close = self.df_daily.loc[pdt, 'close']
        yesterday = self.dts[self.dts.index(dt) - 1]
        if yesterday not in self.df_daily.index:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return    
        
        if yesterday.month != dt.month:
            self.risk_level = self.current_value * self.params['account_allocation']        
        
        if dow not in self.params['dow_allowed']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
            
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
        
        options = [x for x in option_chain.options if x['expiration'] == exp_30_days]
            
        # find expected move - calculated from 30dte straddle price
        strikes = option_chain.expiration_strikes[exp_30_days]
        spot_price = options[0]['spot_price']
        strike = snap(spot_price, strikes)
        try:
            straddle = Straddle.create(option_chain=option_chain, expiration=exp_30_days, strike=strike)
        except Exception as e:
            print(e)
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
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
        
            """
            option_chain: OptionChain,
                        expiration: datetime.date = None,
                        center_strike: int | float = None,
                        lower_put_strike: int | float = None,
                        upper_call_strike: int | float = None,
                        position_type: OptionPositionType = None,
            """
            ib = IronButterfly.create(option_chain=option_chain, 
                                    expiration=expiration, 
                                    center_strike=center_strike, 
                                    lower_put_strike=long_put_strike, 
                                    upper_call_strike=long_call_strike, 
                                    OptionPositionType=OptionPositionType.SHORT)
        except Exception as e:
            #print(dt, e, f'{long_put_strike}/{center_strike}/{long_call_strike}')
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # find bid/ask spread for the iron butterfly position - if it is greater than 2, then do not take the trade
        legs = {
            'short_call': {'bid': ib.lower_call.bid, 'ask': ib.lower_call.ask},
            'short_put': {'bid': ib.upper_put.bid, 'ask': ib.upper_put.ask},
            'long_call': {'bid': ib.upper_call.bid, 'ask': ib.upper_call.ask},
            'long_put': {'bid': ib.lower_put.bid, 'ask': ib.lower_put.ask}
        }
        
        combo_spread = sum(leg['ask'] - leg['bid'] for leg in legs.values())
        if combo_spread > self.params['max_bid_ask_spread']:
            print(dt, f'flat fly bid/ask spread: {combo_spread:.2f}')
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        # if the price of the iron butterfly is > 9.65, do not take the trade
        # if ib.price > self.params['max_ib_price']:
        #     print(dt, 'flat fly price lt max price', ib.price)
        #     self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
        #     return
    
        required_margin = ib.get_required_margin(quantity=1)
        margin_allowed = self.risk_level #self.params['account_allocation'] * self.portfolio.current_value
        quantity = max(1, int(np.floor(margin_allowed / required_margin)))
        
        if quantity == 0:
            print(dt, 'flat fly zero quantity:', quantity)
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        print(dt, f'flat fly open price: {ib.price}, quantity: {quantity}')
        self.portfolio.open_position(ib, quantity=quantity, strategy=str(type(self).__name__))
        required_margin = ib.get_required_margin(quantity=quantity)
        ib.user_defined['required_margin'] = required_margin
        instance_id = ib.instance_id
        
        # move time to expired to expire position
        self.portfolio.next(exp_tm)
        print(dt, f'flat fly: premium: {ib.get_trade_premium()} close price: {ib.price}, pnl_pct: {ib.get_profit_loss_percent()}, pnl: {ib.get_profit_loss()}')
        if OptionStatus.TRADE_IS_CLOSED in ib.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == instance_id)
            trade = {
                    'id': x.instance_id,
                    'symbol': x.symbol,
                    'expiration': x.expiration,
                    'center_strike': x.center_strike,
                    'entry_dt': x.get_open_datetime(),
                    'exit_dt': x.get_close_datetime(),
                    'open_price': x.get_trade_price(),
                    'open_premium': x.get_trade_premium(),
                    'open_spot_price': x.lower_call.trade_open_info.spot_price,
                    'close_spot_price': x.spot_price,
                    'open_anchor_price': yesterday_close,
                    'entry_px': x.get_trade_price(),
                    'exit_px': x.get_closed_price(),
                    'pnl': x.get_profit_loss(),
                    'pnl_pct': x.get_profit_loss_percent(),
                    'qty': x.lower_call.trade_open_info.quantity,
                    'fees': x.get_fees(),
                    'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
                    'exit_reason': x.user_defined['exit_reason'],
                    'required_margin': x.user_defined['required_margin'],
                    'strategy': x.user_defined['strategy']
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

if __name__ == "__main__":

    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')

    df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
    df_daily.set_index('quote_datetime', inplace=True)
    # daily_returns = df_daily['close'].pct_change()
    # daily_std = daily_returns.rolling(20).std()
    
    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 3, 31)
    starting_cash = 50_000
    prefix = 'single_'
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    portfolio = OptionPortfolio(cash=starting_cash, start_date=starting_cash, end_date=end_date)
    portfolio.bind(position_expired=on_expired)
    

    strat = FlatFly(dts, portfolio, df_daily, 1_000)
    for dt in dts:
        strat.next(dt)
    
    df_trades = pd.DataFrame(strat.trades)
    df_daily = pd.DataFrame(strat.daily_record)
    df_daily.set_index('date', inplace=True)
    
    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Flat Fly', 'intraday', print_log=False)
    print(portfolio_stats)
    print(trade_stats)
    
    df_trades.to_csv(rf'D:\test_data\spx\combo\{prefix}flat_fly_trades.csv', index=False)
    df_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}flat_fly_daily.csv')
    



    # def pct_of_std(current_price: float, prior_close: float, prior_std: float) -> float:
    #     """
    #     % of one standard deviation that the current move represents,
    #     relative to the prior day's close.
    #     """
    #     pct_move = (current_price - prior_close) / prior_close
    #     return pct_move / prior_std  

    # start_date = datetime(2022, 1, 1)
    # end_date = datetime(2024, 12, 31)
    # open_time = time(10, 0)
    # expiration_time = time(16, 0)
    # ticker = 'SPXW'
    # min_expected_move = 0.0035
    # min_sd_chg = -1.1
    # max_sd_chg = 1.1
    # max_ib_price = 9.65
    # max_bid_ask_spread = 2.0
    # max_risk = 150

    # portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=100_000)
    # portfolio.bind(position_expired=on_expired)

    # dts = get_market_dates(start_date=start_date, end_date=end_date)
    # daily_record = []
    # for dt in dts[1:]:
    #     dow = weekdays[dt.weekday()]
    #     if dow not in ['Monday', 'Wednesday', 'Friday']:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
    #     yesterday = dts[dts.index(dt) - 1]
    #     yesterday_close = df_daily.loc[yesterday, 'close']
    #     open_tm = pd.Timestamp(f'{str(dt)} {str(open_time)}')
    #     exp_tm = pd.Timestamp(f'{str(dt)} {str(expiration_time)}')
    #     portfolio.next(open_tm, ticker)
    #     option_chain = portfolio.option_chains.get(ticker)
    #     expirations = option_chain.expirations
    #     if len(expirations) == 0:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     try:
    #         expiration = next(x for x in expirations if x == dt.date())
    #         exp_30_target = dt.date() + timedelta(days=30)
    #         exp_30_days = snap(exp_30_target, expirations)
    #     except StopIteration:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     options = [x for x in option_chain.options if x['expiration'] == expiration]
        
    #     # find expected move - calculated from 30dte straddle price
    #     strikes = option_chain.expiration_strikes[exp_30_days]
    #     spot_price = options[0]['spot_price']
    #     strike = snap(spot_price, strikes)
    #     straddle = Straddle.create(option_chain=option_chain, expiration=exp_30_days, strike=strike)
    #     straddle_px = straddle.price
    #     exp_move = straddle_px / spot_price
    #     if exp_move < min_expected_move:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     # find pct change from yesterday standard deviation
    #     std_dev = daily_std.loc[yesterday]
    #     pct_std_dev = pct_of_std(spot_price, yesterday_close, std_dev)
    #     if pct_std_dev < min_sd_chg or pct_std_dev > max_sd_chg:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue

    #     strikes = option_chain.expiration_strikes[expiration]
    #     center_strike = snap(yesterday_close, strikes)
    #     long_call_strike = snap((center_strike + 10), strikes)
    #     long_put_strike = snap((center_strike - 10), strikes)
    #     try:
    #         ib = IronButterfly.create(option_chain=option_chain, 
    #                                 expiration=expiration, 
    #                                 center_strike=center_strike, 
    #                                 lower_strike=long_put_strike, 
    #                                 upper_strike=long_call_strike, 
    #                                 OptionPositionType=OptionPositionType.SHORT)
    #     except Exception as e:
    #         print(dt, e, f'{long_put_strike}/{center_strike}/{long_call_strike}')
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     # find bid/ask spread for the iron butterfly position - if it is greater than 2, then do not take the trade
    #     legs = {
    #         'short_call': {'bid': ib.center_call.bid, 'ask': ib.center_call.ask},
    #         'short_put': {'bid': ib.center_put.bid, 'ask': ib.center_put.ask},
    #         'long_call': {'bid': ib.upper_call.bid, 'ask': ib.upper_call.ask},
    #         'long_put': {'bid': ib.lower_put.bid, 'ask': ib.lower_put.ask}
    #     }
        
    #     combo_spread = sum(leg['ask'] - leg['bid'] for leg in legs.values())
    #     if combo_spread > max_bid_ask_spread:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     # if the price of the iron butterfly is > 9.65, do not take the trade
    #     if ib.price > max_ib_price:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     required_margin = ib.get_required_margin(quantity=1)
    #     quantity = int(np.floor(max_risk / required_margin))
        
        
    #     # max_loss = ib.max_loss
    #     # if max_loss > max_loss_max:
    #     #     print(dt, f'skipped: max loss: {max_loss}')
        
    #     if quantity == 0:
    #         daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
    #         continue
        
    #     portfolio.open_position(ib, quantity=quantity, margin_required=(required_margin*quantity))
        
    #     # move time to expired to expire position
    #     portfolio.next(exp_tm)
    #     daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": True})
        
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
    #         'center_strike': x.center_strike,
    #         'entry_dt': x.get_open_datetime(),
    #         'exit_dt': x.get_close_datetime(),
    #         'open_premium': x.get_trade_premium(),
    #         'open_spot_price': x.center_call.trade_open_info.spot_price,
    #         'close_spot_price': x.spot_price,
    #         'open_anchor_price': yesterday_close,
    #         'entry_px': x.get_trade_price(),
    #         'exit_px': x.get_closed_price(),
    #         'pnl': x.get_profit_loss(),
    #         'pnl_pct': x.get_profit_loss_percent(),
    #         'qty': x.center_call.trade_open_info.quantity,
    #         'fees': x.get_fees(),
    #         'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
    #         'exit_reason': x.user_defined['exit_reason'],
    #         'required_margin': x.user_defined['margin_required']
    #     }
    #     trades.append(trade)

    # df_trades = pd.DataFrame(trades)
    # df_daily = pd.DataFrame(daily_record)
    # df_daily.set_index('date', inplace=True)

    # portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Flat Fly', 'intraday')
    # print(portfolio_stats)
    # print(trade_stats)
    # pass