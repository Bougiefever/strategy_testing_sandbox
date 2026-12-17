"""
ShortPut: sell the ~8-delta 0DTE SPXW put on the days the LongPut filter does
NOT select, hold to expiration.

Written to drop into the same framework as LongPut (portfolio, option_chain,
Single, OptionPositionType, get_market_holidays, is_monthly_expiration,
is_first_weekly, weekdays, talib). Lines marked  # FRAMEWORK  use calls I
inferred from LongPut; check them against your library.

The day filter is factored into longput_day_filter() so LongPut and ShortPut
always agree on which days are "selected". You can switch LongPut over to it
too, so a future change to the rules can't make the two drift apart.
"""

from datetime import datetime, time
from pathlib import Path
from options_framework import OptionPortfolio, OptionStatus, Vertical, OptionPositionType, get_market_holidays, get_market_dates
from utility import weekdays, is_first_weekly, is_monthly_expiration, on_closed, on_expired, print_report, snap, first_true_ts

import numpy as np
import pandas as pd
import talib


# ---------------------------------------------------------------------------
# Shared day filter (identical rules to LongPut.next)
# ---------------------------------------------------------------------------
LONGPUT_FILTER_PARAMS = {
    'dow_allowed': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'],
    'excluded_market_days': ['cpi', 'full moon'],
    'exclude_short_days': True,
    'vix_max': 25.0,
    # vix must be <= yesterday's close, spx must be >= yesterday's close
    # (LongPut's vix_change_max = 0.0 and spx_change_min = 0.0)
    # NOTE: LongPut defines spx_prev_close_range_max but never applies it;
    # it is left out here too so the two filters match.
}


def longput_day_filter(dt, holidays, yesterday_close, fast_sma, slow_sma,
                       spx, vix, yesterday_vix, p=LONGPUT_FILTER_PARAMS):
    """Return (selected, reason). selected=True means LongPut would BUY today."""
    dow = weekdays[dt.weekday()]
    if dow not in p['dow_allowed']:
        return False, 'dow'
    if dow == 'Friday':
        day = pd.Timestamp(dt.date())
        if is_monthly_expiration(day):
            return False, 'monthly_expiration'
        if is_first_weekly(day):
            return False, 'first_weekly'
    for name in p['excluded_market_days']:
        if not holidays[holidays['holiday_name'] == name].empty:
            return False, f'event:{name}'
    if p['exclude_short_days'] and not holidays[holidays['status'] == 'short day'].empty:
        return False, 'short_day'
    if yesterday_close < fast_sma or yesterday_close < slow_sma:
        return False, 'below_sma'
    if vix > p['vix_max']:
        return False, 'vix_max'
    if spx < yesterday_close:
        return False, 'spx_down'
    if vix > yesterday_vix:
        return False, 'vix_up'
    return True, 'selected'


# ---------------------------------------------------------------------------
class ShortPut:
    params = {
        'start_date': datetime(2022, 1, 1),
        'end_date': datetime(2026, 3, 20),
        'open_time': time(10, 27),
        'expiration_time': time(16, 0),
        'delta_limit': -0.08,
        'ticker': 'SPXW',
        'fast_sma': 50,
        'slow_sma': 200,
        'min_credit': 0.30,            # skip if the bid is below this

        # Which days to sell on
        'sell_when_longput_selected': False,   # False = only sell on the days LongPut skips
        'skip_reasons': [],            # optional extra exclusions for the SELL side, using the
                                       # filter's reason codes, e.g. ['vix_max', 'below_sma']

        # Sizing
        'contracts': 1,                # naked: fixed contract count
        'spread_width': None,          # set (e.g. 5, 10, 20) when you switch to a vertical;
                                       # then size by max loss instead of fixed contracts
        'account_allocation': 0.15,    # share of account risked per trade (spread mode)
        'spread_width': 20,
        'vix_max': 25.0,
        'max_loss_pct': -4.0,
    }

    def __init__(self, dts, portfolio, df, df_daily, df_vix, df_vix_daily):
        closes = df_daily['close'].to_numpy(float)
        df_daily['fast_sma'] = pd.Series(talib.SMA(closes, timeperiod=self.params['fast_sma']),
                                         index=df_daily.index).shift()
        df_daily['slow_sma'] = pd.Series(talib.SMA(closes, timeperiod=self.params['slow_sma']),
                                         index=df_daily.index).shift()
        self.dts = dts
        self.dt_pos = {x: i for i, x in enumerate(dts)}       # O(1) lookup of yesterday
        self.portfolio = portfolio
        self.df = df
        self.df_daily = df_daily
        self.df_vix = df_vix
        self.df_vix_daily = df_vix_daily
        self.trades = []
        self.daily_record = []
        self.skips = []                # (date, reason) for every day not traded
        self.current_value = portfolio.cash
        self.market_holidays = get_market_holidays(start_date=self.params['start_date'],
                                                   end_date=self.params['end_date'])

    # -----------------------------------------------------------------------
    def _skip(self, dt, close, reason):
        self.skips.append((dt, reason))
        self.daily_record.append({"date": dt, "close": close,
                                  "portfolio_value": self.current_value, "in_trade": False})

    def _quantity(self, credit_per_contract):
        width = self.params['spread_width']
        if width is None:
            return self.params['contracts']
        max_loss = width * 100 - credit_per_contract          # per contract, after credit
        if max_loss <= 0:
            return 0
        risk = self.params['account_allocation'] * self.portfolio.current_value
        return int(np.floor(risk / max_loss))

    # -----------------------------------------------------------------------
    def next(self, dt):
        p = self.params
        pdt = pd.Timestamp(dt.date())
        if pdt not in self.df_daily.index:
            return self._skip(dt, 0, 'no_daily_bar')
        today_close = self.df_daily.loc[pdt, 'close']

        i = self.dt_pos.get(dt, 0)
        if i == 0:
            return self._skip(dt, today_close, 'no_yesterday')
        yesterday = self.dts[i - 1]
        if yesterday not in self.df_daily.index or yesterday not in self.df_vix_daily.index:
            return self._skip(dt, today_close, 'no_yesterday')
        yesterday_close = self.df_daily.loc[yesterday, 'close']
        yesterday_vix = self.df_vix_daily.loc[yesterday, 'close']

        open_tm = pd.Timestamp.combine(dt.date(), p['open_time'])
        exp_tm = pd.Timestamp.combine(dt.date(), p['expiration_time'])
        if open_tm not in self.df.index or open_tm not in self.df_vix.index:
            return self._skip(dt, today_close, 'no_intraday_bar')
        spx = self.df.loc[open_tm, 'close']
        vix = self.df_vix.loc[open_tm, 'close']
        if not vix or vix <= 0 or vix > p['vix_max']:                       # VIX feed sometimes reports 0
            return self._skip(dt, today_close, f'vix_missing or vix > max {vix}')

        holidays = self.market_holidays[self.market_holidays.index.date == dt.date()]
        selected, reason = longput_day_filter(
            dt, holidays, yesterday_close,
            self.df_daily.loc[pdt, 'fast_sma'], self.df_daily.loc[pdt, 'slow_sma'],
            spx, vix, yesterday_vix)

        if selected and not p['sell_when_longput_selected']:
            return self._skip(dt, today_close, 'longput_day')
        if reason in p['skip_reasons']:
            return self._skip(dt, today_close, f'sell_excluded:{reason}')

        # ---- find today's expiration and the ~8-delta put ---------------------
        self.portfolio.next(open_tm, p['ticker'])                         # FRAMEWORK
        option_chain = self.portfolio.option_chains.get(p['ticker'])      # FRAMEWORK
        expiration = next((x for x in option_chain.expirations if x == dt.date()), None)
        if expiration is None:
            return self._skip(dt, today_close, 'not_0dte')

        puts = [x for x in option_chain.options
                if x['expiration'] == expiration and x['option_type'] == 'put'
                and x['delta'] >= p['delta_limit']]
        if not puts:
            return self._skip(dt, today_close, 'no_strike')
        option = min(puts, key=lambda x: x['delta'])   # closest to -0.08 from the OTM side
        short_strike = option['strike']
        long_strike = snap(short_strike - p['spread_width'], option_chain.expiration_strikes[expiration])
        if long_strike >= short_strike:
            return self._skip(dt, today_close, 'long strike not found')

        # put = Single.create(option_chain=option_chain, expiration=expiration,      # FRAMEWORK
        #                     strike=option['strike'], option_type='put', vix=vix)
        
        pcs = Vertical.create(option_chain=option_chain, expiration=expiration, option_type='put',
                              long_strike=long_strike, short_strike=short_strike, position_type=OptionPositionType.SHORT)
        
        
        credit = pcs.get_trade_price() * 100             # FRAMEWORK: bid
        if credit is None or credit*-1 < p['min_credit']:
            return self._skip(dt, today_close, 'credit_too_small')

        quantity = self._quantity(credit * 100)
        if quantity == 0:
            return self._skip(dt, today_close, 'quantity_0')

        instance_id = pcs.instance_id
        # FRAMEWORK: however your library marks a position as short, e.g. a
        # position_type argument here or on Single.create
        self.portfolio.open_position(pcs, quantity=quantity,
                                     position_type=OptionPositionType.SHORT)
        pcs.user_defined['required_margin'] = pcs.get_trade_premium()
        #pcs.user_defined['filter_reason'] = reason      # why LongPut skipped this day
        
        updates = pcs.get_updates()
        df_updates = pd.DataFrame(updates)
        df_updates.set_index('quote_datetime', inplace=True)
        stop_loss_scan = df_updates['pnl_pct'] < p['max_loss_pct']
        stop_loss_dt = first_true_ts(stop_loss_scan)
        if pd.notna(stop_loss_dt):
            self.portfolio.next(stop_loss_dt)
            self.portfolio.close_position(pcs, exit_reason='stop loss')
        else:
            # ---- hold to expiration ---------------------------------------------------
            self.portfolio.next(exp_tm)
        if OptionStatus.TRADE_IS_CLOSED in pcs.status:
            x = next(x for x in self.portfolio.closed_positions if x.instance_id == instance_id)
            trade = {
                'id': x.instance_id,
                'symbol': x.symbol,
                'expiration': x.expiration,
                'short_strike': x.short_option.strike,
                'long_strike': x.long_option.strike,
                'entry_dt': x.get_open_datetime(),
                'exit_dt': x.get_close_datetime(),
                'credit': credit,
                'open_premium': x.get_trade_premium(),
                'open_spot_price': x.long_option.trade_open_info.spot_price,
                'close_spot_price': x.spot_price,
                'entry_px': x.get_trade_price(),
                'exit_px': x.get_closed_price(),
                'pnl': x.get_profit_loss(),
                'pnl_pct': x.get_profit_loss_percent(),
                'qty': x.long_option.trade_open_info.quantity,
                'fees': x.get_fees(),
                'exit_reason': x.user_defined.get('exit_reason'),
                'filter_reason': reason,
                'required_margin': x.user_defined['required_margin'],
                'vix': vix,
                'strategy': type(self).__name__,
                'holding_period': int(np.floor((x.get_close_datetime() - x.get_open_datetime()).total_seconds() / 60)),
            }
            self.trades.append(trade)
            self.current_value += trade['pnl']

        self.daily_record.append({"date": dt, "close": today_close,
                                  "portfolio_value": self.current_value, "in_trade": True})


# ---------------------------------------------------------------------------
# After a run: results by the reason LongPut skipped the day. This shows
# which kinds of skipped days are good to sell and which are dangerous
# (e.g. 'vix_max' and 'below_sma' are the stressed-market days).
#
#   t = pd.DataFrame(strategy.trades)
#   print(t.groupby('filter_reason')['pnl'].agg(['count', 'mean', 'sum', 'min']))
# ---------------------------------------------------------------------------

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

    start_date = datetime(2022, 6, 1)
    end_date = datetime(2025, 9, 30)
    open_time = time(10, 27)
    expiration_time = time(16, 0)
    ticker = 'SPXW'


    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=100_000)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)

    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    short_put_strategy = ShortPut(dts, portfolio, df_spx, df_daily, df_vix, df_vix_daily)
    short_put_strategy.params['account_allocation'] = 0.15
    
    for dt in dts:
        short_put_strategy.next(dt)
        
    df_trades = pd.DataFrame(short_put_strategy.trades)
    df_daily = pd.DataFrame(short_put_strategy.daily_record)
    df_daily.set_index('date', inplace=True)

    portfolio_stats, trade_stats = print_report('SPX', df_trades, df_daily, 'SPX Short Put', 'intraday')
    print(portfolio_stats)
    print(trade_stats)
