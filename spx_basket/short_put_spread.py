"""
Position Details
SYMBOL
SPX
DTE
exactly 0 days
STRATEGY
Short Put Spread
LONG PUT
$5.00 below short put leg exactly
SHORT PUT
-.65 delta or lower
Capital
ALLOCATION
$25,000
POSITION SIZE
10% of capital, up to $10,000
Position Entry
ENTRY TRIGGER
Time
ENTRY TIME
11:30am
TRADING DAYS
Tue/Wed/Thu/Fri
POSITION LIMIT
1 position
SKIP EVENTS
CPI Release, PCE Release, End of Month, First Weekly or Full Moon
SLIPPAGE
$0.10
Position Criteria
REWARD/RISK
20% - 200
BID/ASK
$1.20
Entry Filters
VIX
* to 30
CHANGE %
0% to *
OPEN CHG %
0.1% to *
CCI
-100 to 200
CMO
-100 to 60
RSI
* to 69.99
STOCH
40 to *
SMA(10)
Above
GEX ( 10 strikes, above ) net gex is greater than GEX ( 10 strikes, below ) net gex
Exit Options
None
"""

from datetime import datetime, time
from pathlib import Path
from options_framework import OptionPortfolio, OptionStatus, Vertical, OptionPositionType, get_market_holidays, get_market_dates
from utility import weekdays, is_first_weekly, on_closed, on_expired, print_report, snap
from utility import first_true_ts, calculate_gex

import numpy as np
import pandas as pd
import talib


class PutCreditSpreadStrategy:
    params = {
        "open_time": time(11, 30),
        'expiration_time':time(16, 0),
        'target_delta': -0.65,
        'max_bid_ask_spread': 1.2,
        'max_risk': 150,
        'dow_allowed':['Tuesday', 'Wednesday', 'Thursday', 'Friday'],
        'wing_width': 5,
        'ticker': 'SPXW',
        'account_allocation': 0.05,
        'risk_reward_range': (0.2, 2.0),
        'vix_max': 30,
        
    }
    
    def _skip(self, dt, close, reason):
        self.skips.append((dt, reason))
        self.daily_record.append({"date": dt, "close": close,
                                  "portfolio_value": self.portfolio.current_value, "in_trade": False})
    
    def __init__(self, dts, portfolio, df_daily, spx, vix, holidays):
            self.dts = dts
            self.portfolio = portfolio
            self.df_daily = df_daily
            self.spx = spx
            self.vix = vix
            self.current_value = portfolio.current_value
            self.trades = []
            self.daily_record = []
            self.holidays = holidays
            self.skips = []

    def next(self, dt):
            dow = weekdays[dt.weekday()]
            pdt = pd.Timestamp(f'{str(dt.date())}')
            if pdt not in self.df_daily.index:
                self._skip(dt, 0, "daily record does not exist")
                return
        
            today = self.df_daily.loc[pdt]        
            today_close = today['close']
            today_open = today['open']
            yesterday = self.dts[self.dts.index(dt) - 1]
            if yesterday not in self.df_daily.index:
                self._skip(dt, today_close, "First record, cannot get yesterday's values")
                return    
            
            if yesterday.month != dt.month:
                self.risk_level = self.current_value * self.params['account_allocation']        
            
            if dow not in self.params['dow_allowed']:
                self._skip(dt, today_close, f"{dow} not traded")
                return
            
            today_holidays = self.holidays[self.holidays.index.date == dt.date()]
            cpi_day = today_holidays[today_holidays['holiday_name'] == 'cpi']
            if not cpi_day.empty:
                self._skip(dt, today_close, "cpi")
                return
            
            if is_first_weekly(pdt) and dow == 'Friday':
                self._skip(dt, today_close, f"first weekly {dow}")
                return            
                
            yesterday_close = self.df_daily.loc[yesterday, 'close']
            open_tm = pd.Timestamp(f'{str(dt)} {str(self.params['open_time'])}')
            spx_dt = self.spx.loc[open_tm]
            vix_dt = self.vix.loc[open_tm]
            vix = vix_dt['close']
            
            #VIX * to 30
            if vix >= self.params['vix_max']:
                self._skip(dt, today_close, f'VIX > {self.params['vix_max']}: {vix}')
                return  
            
            spx_close = spx_dt['close']
            
            #CHANGE % 0% to *
            spx_pct_chg_yesterday = (spx_close - yesterday_close) / yesterday_close
            if spx_pct_chg_yesterday < 0:
                self._skip(dt, today_close, f'SPX pct change from yesterday close < 0. Yesterday close: {yesterday_close}. SPX: {spx_close}, Pct: {spx_pct_chg_yesterday:.2%}')
                return              
            
            #OPEN CHG % 0.1% to *
            spx_pct_chg_open = (spx_close - today_open) / today_open
            if spx_pct_chg_open < 0.001:
                self._skip(dt, today_close, f'SPX pct change from today open < 0.1%.  Today open: {today_open}. SPX: {spx_close}, Pct: {spx_pct_chg_open:.2%}')
                return                      
            
            #CCI -100 to 200
            cci = today['cci']
            if cci < -100 or cci > 200:
                self._skip(dt, today_close, f'cci < -100 or cci > 200: {cci:.2f}')
                return        
            
            #CMO -100 to 60     
            cmo = today['cmo']    
            if cmo < -100 or cmo > 60:
                self._skip(dt, today_close, f'cmo < -100 or cmo > 60: {cmo}')
                return                 
            
            #RSI * to 69.99
            rsi = today['rsi']
            if rsi > 70:
                self._skip(dt, today_close, f'rsi < 70: {rsi}')
                return 
            
            #STOCH 40 to *
            stoch = today['stoch']
            if stoch < 40:
                self._skip(dt, today_close, f'stoch < 40: {stoch}')
                return                 
            
            #SMA(10) Above
            ma_10 = today['ma_10']
            if spx_close < ma_10:
                self._skip(dt, today_close, f'10-day MA: {ma_10} SPX: {spx_close}')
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
            
            options = [x for x in option_chain.options if x['expiration'] == expiration]
            strikes = option_chain.expiration_strikes[expiration]
            deltas = [x['delta'] for x in options if x['delta'] <= -0.65 and x['option_type'] == 'put']
            deltas.sort(reverse=True)
            
            selected_delta = deltas[0]
            
            short_option_data = next(x for x in options if x['delta'] == selected_delta)
            short_strike = short_option_data['strike']
            
            idx = strikes.index(short_strike)
            #GEX ( 10 strikes, above ) net gex is greater than GEX ( 10 strikes, below ) net gex
            gex_under_strikes = strikes[idx - 10: idx]
            gex_over_strikes = strikes[idx + 1: idx + 11]
            
            put_gex = 0.0
            call_gex = 0.0
            for gs in gex_under_strikes:
                put = next(x for x in options if x['option_type'] == 'put' and x['strike'] == gs)
                put_gex += calculate_gex(put)
                call = next(x for x in options if x['option_type'] == 'call' and x['strike'] == gs)
                call_gex += calculate_gex(call)
                
            gex_under = put_gex + call_gex
                
            for gs in gex_over_strikes:
                put = next(x for x in options if x['option_type'] == 'put' and x['strike'] == gs)
                put_gex += calculate_gex(put)
                call = next(x for x in options if x['option_type'] == 'call' and x['strike'] == gs)
                call_gex += calculate_gex(call)
                
            gex_over = put_gex + call_gex
            
            if gex_under >= gex_over:
                self._skip(dt, today_close, f'GEX: gex under: {gex_under}, gex over: {gex_over}')
                return                   
            
            target_long_strike = short_strike - self.params['wing_width']
            try:
                long_strike = next(x for x in strikes if x == target_long_strike)
            except StopIteration:
                self._skip(dt, today_close, f'long strike not found: {target_long_strike}')
                return    
            
            put_vertical = Vertical.create(option_chain=option_chain, expiration=expiration, option_type='put', long_strike=long_strike,
                                           short_strike=short_strike, position_type=OptionPositionType.SHORT)            
            
            max_loss = put_vertical.max_loss
            max_profit = put_vertical.max_profit
            risk_reward = abs(max_loss / max_profit)
            
            if risk_reward < 0.20 or risk_reward > 2.0:
                self._skip(dt, today_close, f'risk/reward < 0.20 or > 2.0: {risk_reward}')
                return   
                            
            
            short_bid_ask = put_vertical.short_option.bid - put_vertical.short_option.ask
            long_bid_ask = put_vertical.long_option.bid - put_vertical.long_option.ask
            bid_ask_spread = abs(short_bid_ask + long_bid_ask)
            
            if bid_ask_spread > 1.20:
                self._skip(dt, today_close, f'bid ask spread > 1.20: {bid_ask_spread} short({short_bid_ask}) long({long_bid_ask})')
                return
            
            required_margin = put_vertical.get_required_margin(quantity=1)      
            risk_amount = self.portfolio.current_value * self.params['account_allocation']      
            quantity = max(1, int(np.floor(risk_amount / required_margin)))
            
            # passes all tests, open the position
            portfolio.open_position(put_vertical, quantity=quantity, required_margin=required_margin, pct_chg_yesterday=spx_pct_chg_yesterday,
                                    pct_chg_open=spx_pct_chg_open, vix=vix, cci=cci, cmo=cmo, rsi=rsi, stoch=stoch, ma_10=ma_10,
                                    gex_under=gex_under, gex_over=gex_over, risk_reward=risk_reward, bid_ask_spread=bid_ask_spread)
            
            # Exit if it goes against us by 70% of premium
            updates = put_vertical.get_updates()
            df_updates = pd.DataFrame(updates)
            df_updates.set_index('quote_datetime', inplace=True)
            
            sl_scan = df_updates['pnl_pct'] < -0.7
            sl_dt = first_true_ts(sl_scan)
   
            if pd.notna(sl_dt):
                exit_tm = sl_dt
                exit_reason = 'stop loss'
            else:
                exit_tm = pd.Timestamp(f'{str(dt)} {str(self.params['expiration_time'])}')
                
            portfolio.next(exit_tm)
            
            # If position is not expired, then close it here
            if OptionStatus.TRADE_IS_OPEN in put_vertical.status:
                portfolio.close_position(put_vertical, exit_reason=exit_reason)
                
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == put_vertical.instance_id)
            trade = trade = {
                    'id': x.instance_id,
                    'symbol': x.symbol,
                    'expiration': x.expiration,
                    'short_strike': x.short_option.strike,
                    'long_strike': x.long_option.strike,
                    'entry_dt': x.get_open_datetime(),
                    'exit_dt': x.get_close_datetime(),
                    'open_premium': x.get_trade_premium(),
                    'open_spot_price': x.long_option.trade_open_info.spot_price,
                    'close_spot_price': x.spot_price,
                    'entry_px': x.get_trade_price(),
                    'exit_px': x.get_closed_price(),
                    'pnl': x.get_profit_loss(),
                    'pnl_pct': x.get_profit_loss_percent(),
                    'qty': x.long_option.trade_open_info.quantity,
                    'fees': x.get_fees(),
                    'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
                    'exit_reason': x.user_defined['exit_reason'],
                    'required_margin': x.user_defined['required_margin'],
                    'pct_chg_yesterday': x.user_defined['pct_chg_yesterday'],
                    'pct_chg_open': x.user_defined['pct_chg_open'],
                    'vix': x.user_defined['vix'],
                    'cci': x.user_defined['cci'],
                    'cmo': x.user_defined['cmo'],
                    'rsi': x.user_defined['rsi'],
                    'stoch': x.user_defined['stoch'],
                    'ma_10': x.user_defined['ma_10'],
                    'gex_under': x.user_defined['gex_under'],
                    'gex_over': x.user_defined['gex_over'],
                    'risk_reward': x.user_defined['risk_reward'],
                    'bid_ask_spread': x.user_defined['bid_ask_spread'],
                    'strategy': str(type(self).__name__),
                    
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
    df_daily['cmo'] = talib.CMO(df_daily['close'].to_numpy(), timeperiod=9)
    df_daily['cmo'] = df_daily['cmo'].shift()
    df_daily['rsi'] = talib.RSI(df_daily['close'].to_numpy(), timeperiod=14)
    df_daily['rsi'] = df_daily['rsi'].shift()
    df_daily['cci'] = talib.CCI(df_daily['high'].to_numpy(), df_daily['low'].to_numpy(), df_daily['close'].to_numpy(), timeperiod=20)
    df_daily['cci'] = df_daily['cci'].shift()
    df_daily['stoch'], _ = talib.STOCH(high=df_daily['high'].to_numpy(),
                    low=df_daily['low'].to_numpy(),
                    close=df_daily['close'].to_numpy(),
                    fastk_period=14,
                    slowk_period=3,
                    slowk_matype=talib.MA_Type.DEMA,
                    slowd_period=3,
                    slowd_matype=talib.MA_Type.DEMA)
    df_daily['stoch'] = df_daily['stoch'].shift()
    df_daily['ma_10'] = talib.SMA(df_daily['close'].to_numpy(), timeperiod=10)
    df_daily['ma_10'] = df_daily['ma_10'].shift()    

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

    start_date = datetime(2022, 1, 2)
    end_date = datetime(2025, 1, 1)
    open_time = time(10, 27)
    expiration_time = time(16, 0)
    ticker = 'SPXW'


    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=50_000)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)

    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    holidays = get_market_holidays(start_date, end_date)
    
    strat = PutCreditSpreadStrategy(dts, portfolio, df_daily, df_spx, df_vix, holidays)  
    
    for dt in dts:
        strat.next(dt)
        
    df_trades = pd.DataFrame(strat.trades)
    df_daily = pd.DataFrame(strat.daily_record)
    df_daily.set_index('date', inplace=True)
    
    df_skips = pd.DataFrame(strat.skips)
    df_skips.to_clipboard(index=False)

    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Long Put', 'intraday')
    print(portfolio_stats)
    print(trade_stats) 
    
    df_trades.to_csv(r'D:\test_data\spx\short_put_spread\trades.csv', index=False)       
    df_daily.to_csv(r'D:\test_data\spx\short_put_spread\daily_record.csv', index=True)
    df_skips.to_csv(r'D:\test_data\spx\short_put_spread\skipped.csv', index=False)