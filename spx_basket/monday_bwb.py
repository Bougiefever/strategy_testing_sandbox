import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
from options_framework import OptionPortfolio,Butterfly, get_market_dates, OptionPositionType, OptionStatus, get_market_holidays
from utility import weekdays, on_expired, on_closed, snap, first_true_ts, print_report
from pathlib import Path
import talib
from datetime import datetime

class MondayButterfly:
    params = {
        'open_time': time(15, 45),
        'expiration_time': time(16, 0),
        'ticker': 'SPXW',
        'fast_ema_length': 3,
        'slow_ema_length': 8,
        'target_delta': -0.25,
        'upper_wing_width': 30.0,
        'lower_wing_width': 60.0,
        'dte_target': 4,
        'dow_allowed':['Monday'],
        'account_allocation': 0.2,
        'ticker': 'SPXW',
    }
        
    def __init__(self, dts, portfolio, df_daily, df):
        self.dts = dts
        self.portfolio = portfolio
        self.current_value = portfolio.current_value
        df_daily['ema_fast'] = talib.EMA(df_daily['close'], timeperiod=self.params['fast_ema_length'])
        df_daily['ema_slow'] = talib.EMA(df_daily['close'], timeperiod=self.params['slow_ema_length'])
        self.df_daily = df_daily
        self.df = df
        
        self.trades = []
        self.options = []
        self.daily_record = []
        
        
    def next(self, dt):
        dow = weekdays[dt.weekday()]
        pdt = pd.Timestamp(f'{str(dt.date())}')
        if pdt not in self.df_daily.index:
            #self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
                    
        today_close = self.df_daily.loc[pdt, 'close']
        
        if dow not in self.params['dow_allowed']:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            #print('bwb not monday')
            return
        
        
        # just use EOD daily EMAs since we're opening right before market close
        ema_fast = self.df_daily.loc[pdt, 'ema_fast']
        ema_slow = self.df_daily.loc[pdt, 'ema_slow']
        if ema_fast < ema_slow:
            option_type = 'call'
        else:
            option_type = 'put'
            # self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            # print('bwb ema not aligned')
            # return    
        
        open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')
        self.portfolio.next(open_tm, self.params['ticker'])
        option_chain = self.portfolio.option_chains.get(self.params['ticker'])
        expirations = option_chain.expirations
        if len(expirations) == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            print('bwb no expiration found')
            return
        
        friday_dt = dt + timedelta(days=4)
        if friday_dt not in self.dts:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            print('bwb: no Friday found')
            return            

        try:
            expiration = next(x for x in expirations if x == friday_dt.date())
        except StopIteration:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            print('bwb no expiration found')
            return
        
        options = [x for x in option_chain.options if x['option_type'] == option_type and x['expiration'] == expiration]
        deltas = [x['delta'] for x in options]
        target_delta = self.params['target_delta'] if option_type == 'put' else self.params['target_delta']*-1
        delta = snap(target_delta, deltas)
        center_option = next(x for x in options if x['delta'] == delta)
        center_strike = center_option['strike']
        
        strikes = option_chain.expiration_strikes[expiration]
        lower_wing_width = self.params['lower_wing_width'] if option_type == 'put' else self.params['upper_wing_width']
        upper_wing_width = self.params['upper_wing_width'] if option_type == 'put' else self.params['lower_wing_width']
        lower_strike_target = center_strike - lower_wing_width
        upper_strike_target = center_strike + upper_wing_width
        lower_strike = snap(lower_strike_target, strikes)
        upper_strike = snap(upper_strike_target, strikes)
    
        butterfly = Butterfly.create(option_chain=option_chain, expiration=expiration, option_type=option_type,
                                     center_strike=center_strike, lower_strike=lower_strike,
                                     upper_strike=upper_strike, position_type=OptionPositionType.SHORT)
        
        price = butterfly.price
        if price == 0.0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            print('bwb: price is 0.0')
            return    
        required_margin = butterfly.get_required_margin(quantity=1)
        margin_allowed = self.params['account_allocation'] * self.portfolio.current_value
        quantity = 1 # max(1, int(np.floor(margin_allowed / required_margin)))
        
        self.portfolio.open_position(butterfly, quantity=quantity, strategy=str(type(self).__name__))
        required_margin = butterfly.get_required_margin(quantity=quantity)
        butterfly.user_defined['required_margin'] = required_margin
        
        exp_tm = pd.Timestamp(f'{str(friday_dt.date())} {str(self.params['expiration_time'])}')
        self.portfolio.next(exp_tm)
        
        if OptionStatus.TRADE_IS_CLOSED in butterfly.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == butterfly.instance_id)
        
            trade = {
                    'id': x.instance_id,
                    'symbol': x.symbol,
                    'option_type': x.option_type,
                    'expiration': x.expiration,
                    'entry_dt': x.get_open_datetime(),
                    'exit_dt': x.get_close_datetime(),
                    'open_premium': x.get_trade_premium(),
                    'open_spot_price': x.options[0].trade_open_info.spot_price,
                    'close_spot_price': x.spot_price,
                    'center_strike': x.center_strike,
                    'upper_strike': x.upper_strike,
                    'lower_strike': x.lower_strike,
                    'entry_px': x.get_trade_price(),
                    'exit_px': x.get_closed_price(),
                    'pnl': x.get_profit_loss(),
                    'pnl_pct': x.get_profit_loss_percent(),
                    'pnl_per_contract': x.get_profit_loss() / (x.center_option.trade_open_info.quantity),
                    'qty': x.center_option.trade_open_info.quantity,
                    'fees': x.get_fees(),
                    'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
                    'exit_reason': x.user_defined['exit_reason'],
                    'required_margin': x.user_defined['required_margin'],
                    'strategy': x.user_defined['strategy'],
                }
            self.trades.append(trade)
            self.current_value += trade['pnl']
            self.options.append(butterfly)

        self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": True})
    
    
if __name__ == "__main__":
    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')
    df_daily = pd.read_parquet(daily_fn, engine="pyarrow", columns=['quote_datetime', 'symbol', 'close'])
    df_daily = df_daily.drop_duplicates(subset='quote_datetime', keep='last')
    df_daily.set_index('quote_datetime', inplace=True)

    spx_fn = Path(r'D:\stock_data\intraday\market\indices\SPX.parquet')
    df = pd.read_parquet(spx_fn, engine='pyarrow',columns=['quote_datetime', 'symbol', 'close'])
    
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2026, 3, 31)
    starting_cash = 50_000
    prefix = 'single_'

    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=starting_cash)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)

    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    strat = MondayButterfly(dts, portfolio, df_daily, df)
    
    for dt in dts:
        strat.next(dt)
        print(dt, f'{portfolio.current_value:,.2f}')
        
    # closed_positions = strat.options.copy()

    # trades = []
    # for x in closed_positions:
    #     history = x.get_history()
    #     max_profit = max(x['pnl'] for x in history)
    #     o_max = next(x for x in history if x['pnl'] == max_profit)
    #     max_pct = max(x['pnl_pct'] for x in history)
    #     min_profit = min(x['pnl'] for x in history)
    #     o_min = next(x for x in history if x['pnl'] == min_profit)
        
    #     trade = {
    #         'id': x.instance_id,
    #         'symbol': x.symbol,
    #         'option_type': x.option_type,
    #         'expiration': x.expiration,
    #         'entry_dt': x.get_open_datetime(),
    #         'exit_dt': x.get_close_datetime(),
    #         'open_premium': x.get_trade_premium(),
    #         'open_spot_price': x.options[0].trade_open_info.spot_price,
    #         'close_spot_price': x.spot_price,
    #         'center_strike': x.center_strike,
    #         'upper_strike': x.upper_strike,
    #         'lower_strike': x.lower_strike,
    #         'entry_px': x.get_trade_price(),
    #         'exit_px': x.get_closed_price(),
    #         'pnl': x.get_profit_loss(),
    #         'pnl_pct': x.get_profit_loss_percent(),
    #         'pnl_per_contract': x.get_profit_loss() / (x.center_option.trade_open_info.quantity),
    #         'qty': x.center_option.trade_open_info.quantity,
    #         'fees': x.get_fees(),
    #         'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
    #         'exit_reason': x.user_defined['exit_reason'],
    #         'required_margin': x.user_defined['required_margin'],
    #     }
    #     trades.append(trade)

    df_trades = pd.DataFrame(strat.trades)
    df_daily = pd.DataFrame(strat.daily_record)
    df_daily.set_index('date', inplace=True)

    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Combo', 'intraday', print_log=False)    
    
    df_trades.to_csv(rf'D:\test_data\spx\combo\{prefix}monday_bwb_trades.csv', index=False)
    df_daily.to_csv(rf'D:\test_data\spx\combo\{prefix}monday_bwb.csv', index=True)
        
        
    
    
    
    
    
        