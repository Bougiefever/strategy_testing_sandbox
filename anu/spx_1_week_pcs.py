"""
Anu: SPX 1-week trade:


Position Details
SYMBOL: SPX
DTE: exactly 7 days
STRATEGY: Short Put Spread
LONG PUT: $10.00 below short put leg exactly
SHORT PUT:-.15 delta
POSITION SIZE: 1 contract
ENTRY TRIGGER: Time
ENTRY TIME:10:15am
TRADING DAYS:Mon-Fri
POSITION LIMIT:5 positions

Position Criteria
TRADE FREQUENCY:1 market day

Exit Options
PROFIT TAKING:50%
STOP LOSS:300%

"""

import pandas as pd
import numpy as np
from datetime import datetime, time, timedelta
from options_framework import OptionPortfolio, Vertical, get_market_dates, OptionPositionType, OptionStatus
from utility import weekdays, on_expired, on_closed, snap, first_true_ts, print_report
from pathlib import Path

class SPXWeeklyPutCreditSpread:
    params = {
        'open_time': time(10, 15),
        'expiration_time':time(16, 0),
        'ticker': 'SPXW',
        'profit_pct_target': 0.50,
        'sl_pct_target': -3.0,
        'pcs_width': 10,
        'delta_target': -0.15,
        'dte_target': 7,
        'account_allocation': 0.04,
    }
    
    def __init__(self, dts, portfolio, df_daily):
        self.dts = dts
        self.portfolio = portfolio
        self.df_daily = df_daily
        self.trades = []
        self.daily_record = []
        self.current_value = portfolio.cash
        
    def next(self, dt):
        today_close = self.df_daily.loc[pd.Timestamp(str(dt.date())), 'close']
        open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')
        self.portfolio.next(open_tm, self.params['ticker'])
        option_chain = self.portfolio.option_chains.get(self.params['ticker'])
        expirations = option_chain.expirations
        if len(expirations) == 0:
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        try:
            exp = dt + timedelta(days=self.params['dte_target'])
            expiration = next(x for x in expirations if x == exp.date())
        except StopIteration:
            # that expiration does not exist
            print(dt, f'SPX weekly - cannot find expiration {exp.date()}')
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
        
        exp_tm = pd.Timestamp(f'{str(expiration)} {str(self.params['expiration_time'])}')
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put' and x['delta'] < self.params['delta_target']]
        options = sorted(options, key=lambda x: x['delta'], reverse=True)      
        
        short_option = options[0]
        short_strike = short_option['strike']
        long_strike = short_strike - self.params['pcs_width']
              
        try:
            pcs = Vertical.create(option_chain=option_chain, expiration=expiration, option_type='put', long_strike=long_strike, short_strike=short_strike, position_type=OptionPositionType.SHORT)
        except Exception as e:
            #print(dt, e)
            self.daily_record.append( {"date": dt, "close": today_close, "portfolio_value": self.current_value, "in_trade": False})
            return
            
        required_margin = pcs.get_required_margin(quantity=1)
        margin_allowed = self.params['account_allocation'] * self.portfolio.current_value
        quantity = max(1, int(np.floor(margin_allowed / required_margin)))
        
        self.portfolio.open_position(pcs, quantity=quantity, strategy=str(type(self).__name__))
        required_margin = pcs.get_required_margin(quantity=quantity)
        pcs.user_defined['required_margin'] = required_margin
        
        # search the updates for the profit and stop loss targets
        updates = pcs.get_updates()
        df_updates = pd.DataFrame(updates)
        df_updates.set_index('quote_datetime', inplace=True)
        profit_scan = df_updates['pnl_pct'] >= self.params['profit_pct_target']
        profit_dt = first_true_ts(profit_scan)
        sl_scan = df_updates['pnl_pct'] <= self.params['sl_pct_target']
        sl_dt = first_true_ts(sl_scan)   
        
        # Find time of closing event: profit was hit, sl was hit, or expiration
        if pd.notna(profit_dt):
            if pd.isna(sl_dt) or profit_dt < sl_dt:
                exit_dt = profit_dt
                exit_reason = 'profit'
            elif sl_dt < profit_dt:
                exit_dt = sl_dt
                exit_reason = 'loss'
        elif pd.notna(sl_dt):
            exit_dt = sl_dt
            exit_reason = 'loss'
        else:
            exit_dt = exp_tm
            exit_reason = 'expired'    
            
        self.portfolio.next(exit_dt)
        if pcs.status == OptionStatus.TRADE_IS_OPEN:
            self.portfolio.close_position(pcs, exit_reason=exit_reason)
        if OptionStatus.TRADE_IS_CLOSED in pcs.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == pcs.instance_id)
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
                'qty': x.short_option.trade_open_info.quantity,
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

    daily_fn = Path(r'D:\stock_data\daily\SPX.parquet')

    df_daily = pd.read_parquet(daily_fn, engine="pyarrow")
    df_daily.set_index('quote_datetime', inplace=True)

    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)
    open_time = time(10, 15)
    expiration_time = time(16, 0)
    ticker = 'SPXW'
    profit_pct_target = 0.50
    sl_pct_target = -3.0

    pcs_width = 10
    delta_target = -0.15
    dte_target = 7

    dts = get_market_dates(start_date=start_date, end_date=end_date)

    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=100_000)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)

    daily_record = []
    for dt in dts:
        dow = weekdays[dt.weekday()]
        open_tm = pd.Timestamp(f'{str(dt)} {str(open_time)}')
        portfolio.next(open_tm, ticker)
        option_chain = portfolio.option_chains.get(ticker)
        expirations = option_chain.expirations
        if len(expirations) == 0:
            daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
        
        try:
            exp = dt + timedelta(days=7)
            expiration = next(x for x in expirations if x == exp.date())
        except StopIteration:
            # that expiration does not exist
            print(dt, f'cannot find expiration {exp.date()}')
            daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
        
        # when the option expires
        exp_tm = pd.Timestamp(f'{str(expiration)} {str(expiration_time)}')
        options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == 'put' and x['delta'] < -0.15]
        options = sorted(options, key=lambda x: x['delta'], reverse=True)
        
        short_option = options[0]
        short_strike = short_option['strike']
        long_strike = short_strike - pcs_width
        
        try:
            pcs = Vertical.create(option_chain=option_chain, expiration=expiration, option_type='put', long_strike=long_strike, short_strike=short_strike, position_type=OptionPositionType.SHORT)
        except Exception as e:
            print(dt, e)
            daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": False})
            continue
            
        margin_required = pcs.get_required_margin(quantity=1)
        portfolio.open_position(pcs, quantity=1, margin_required=margin_required)
        
        # search the updates for the profit and stop loss targets
        updates = pcs.get_updates()
        df_updates = pd.DataFrame(updates)
        df_updates.set_index('quote_datetime', inplace=True)
        profit_scan = df_updates['pnl_pct'] >= profit_pct_target
        profit_dt = first_true_ts(profit_scan)
        sl_scan = df_updates['pnl_pct'] <= sl_pct_target
        sl_dt = first_true_ts(sl_scan)
        
        # Find time of closing event: profit was hit, sl was hit, or eod
        if pd.notna(profit_dt):
            if pd.isna(sl_dt) or profit_dt < sl_dt:
                exit_dt = profit_dt
                exit_reason = 'profit'
            elif sl_dt < profit_dt:
                exit_dt = sl_dt
                exit_reason = 'loss'
        elif pd.notna(sl_dt):
            exit_dt = sl_dt
            exit_reason = 'loss'
        else:
            exit_dt = exp_tm
            exit_reason = 'expired'

                
        portfolio.next(exit_dt)
        if pcs.status == OptionStatus.TRADE_IS_OPEN:
            portfolio.close_position(pcs, exit_reason=exit_reason)
            
        daily_record.append( {"date": dt, "close": df_daily.loc[pd.Timestamp(str(dt.date())), 'close'], "portfolio_value": portfolio.current_value, "in_trade": True})

        
    closed_positions = portfolio.closed_positions.copy()

    trades = []
    for x in closed_positions:
        #print('closed position', x.instance_id)
        history = x.get_history()
        max_profit = max(x['pnl'] for x in history)
        max_pct = max(x['pnl_pct'] for x in history)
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
            'qty': x.short_option.trade_open_info.quantity,
            'fees': x.get_fees(),
            'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
            'exit_reason': x.user_defined['exit_reason'],
            'required_margin': x.user_defined['margin_required']
        }
        trades.append(trade)    
        
    df_trades = pd.DataFrame(trades) 
    df_daily = pd.DataFrame(daily_record)
    df_daily.set_index('date', inplace=True)
    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Flat Fly', 'intraday')
    print(portfolio_stats)
    print(trade_stats)
    pass