import pandas as pd
import numpy as np
from datetime import datetime, time
from pathlib import Path
from collections import namedtuple
import pickle
import psutil
import os
import csv
import sys
import talib as ta

from options_framework import OptionPortfolio, Single, OptionPositionType, get_market_dates, get_day_times

from utility import snap, print_report, weekdays, on_expired, on_closed, is_monthly_expiration, is_first_weekly
from chop_features import add_chop_features, feature_table



SESSION_START = "04:30"            # NY session (ET)
SESSION_END = "16:00"

output_path = Path(r'D:\test_data\spx\bos')

# ────────────────────────────────────────────
#  HELPERS
# ────────────────────────────────────────────
def to_minutes(hhmm):
    hh, mm = hhmm.split(":")
    return ((int(hh) * 60) + int(mm))


def minutes_of_day(index):
    return ((index.hour * 60) + index.minute).to_numpy()

def session_mask(index):
    mins = minutes_of_day(index)
    return ((mins >= to_minutes(SESSION_START)) & (mins < to_minutes(SESSION_END)))

def resample_bars(df1, minutes):
    if (minutes == 1):
        return df1
    out = df1.resample(f"{minutes}min", label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    return out.dropna(subset=["open"])


# ────────────────────────────────────────────
#  PIVOTS  (ta.pivothigh / ta.pivotlow)
# ────────────────────────────────────────────
def confirmed_pivots(df, pp):
    """
    ph[i] is True when the bar at i - pp is the highest high of the
    window [i - 2pp, i]. Same for pl with lows. This is the bar on which
    Pine's ta.pivothigh(high, pp, pp) returns a value.
    """
    win = ((2 * pp) + 1)
    roll_max = df["high"].rolling(win).max()
    roll_min = df["low"].rolling(win).min()
    center_high = df["high"].shift(pp)
    center_low = df["low"].shift(pp)

    ph = (center_high == roll_max).to_numpy()
    pl = (center_low == roll_min).to_numpy()
    return ph, pl


# ────────────────────────────────────────────
#  BOS DETECTION
# ────────────────────────────────────────────
def detect_bos(df, pp):
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()
    ph, pl = confirmed_pivots(df, pp)

    minor_high_level = np.nan
    minor_high_index = -1
    minor_low_level = np.nan
    minor_low_index = -1
    lock_break = 0

    events = []
    for i in range(len(df)):
        if ph[i]:
            minor_high_level = high[i - pp]
            minor_high_index = (i - pp)

        if pl[i]:
            minor_low_level = low[i - pp]
            minor_low_index = (i - pp)

        bull_bos = ((not np.isnan(minor_high_level))
                    and (minor_high_level < close[i])
                    and (lock_break != minor_high_index))

        if (bull_bos):
            lock_break = minor_high_index
            events.append({
                "bar_pos": i,
                "direction": 1,
                "level": minor_high_level,
                "pivot_pos": minor_high_index,
                "stop_ref": minor_low_level,
                "close": close[i],
                "volume": volume[i],
            })

        bear_bos = ((not np.isnan(minor_low_level))
                    and (minor_low_level > close[i])
                    and (lock_break != minor_low_index))

        if (bear_bos):
            lock_break = minor_low_index
            events.append({
                "bar_pos": i,
                "direction": -1,
                "level": minor_low_level,
                "pivot_pos": minor_low_index,
                "stop_ref": minor_high_level,
                "close": close[i],
                "volume": volume[i],
            })

    ev = pd.DataFrame(events)
    if ev.empty:
        return ev

    ev.insert(0, "time", df.index[ev["bar_pos"].to_numpy()])
    ev["pivot_time"] = df.index[ev["pivot_pos"].to_numpy()]
    ev["bars_since_pivot"] = (ev["bar_pos"] - ev["pivot_pos"])

    ev["in_session"] = session_mask(pd.DatetimeIndex(ev["time"]))
    return ev


# ────────────────────────────────────────────
#  CONTINUATION vs CHANGE OF CHARACTER
# ────────────────────────────────────────────
def add_structure_columns(ev):
    dirs = ev["direction"].to_numpy()
    n = len(dirs)
    streak = np.zeros(n, dtype=int)
    prev_dir = np.zeros(n, dtype=int)
    prior_run = np.zeros(n, dtype=int)

    for k in range(n):
        if (k == 0):
            streak[k] = 1
        elif (dirs[k] == dirs[k - 1]):
            streak[k] = (streak[k - 1] + 1)
            prev_dir[k] = dirs[k - 1]
            prior_run[k] = prior_run[k - 1]
        else:
            streak[k] = 1
            prev_dir[k] = dirs[k - 1]
            prior_run[k] = streak[k - 1]

    ev["side"] = np.where((dirs == 1), "Bull", "Bear")
    ev["prev_direction"] = prev_dir
    ev["streak"] = streak
    ev["prior_run"] = prior_run
    ev["structure"] = np.where((prev_dir == 0), "First",
                               np.where((dirs == prev_dir), "Continuation", "CHoCH"))
    return ev



class BOSOptions:
    params = {
        'expiration_time':time(16, 0),
        'ticker': 'QQQ',
        'start_time': time(9, 30),
        'end_time': time(16, 0),
        'end_trade_time': time(15, 30),
        'close_trade_time': time(15,55),
        'target_delta': 0.5,
        'unit_multiplier': 1,
        'loss_limit': -500.0,
        'ema_period': 200,
    }
    
    Event = namedtuple('Event', ['time', 'bar_pos', 'direction', 'level', 'pivot_pos', 'stop_ref', 'close', 'volume', 'pivot_time', 
                                 'bars_since_pivot', 'in_session', 'side', 'prev_direction', 'streak', 'prior_run', 'structure',
                                 'atr', 'er_30','rvol_tod', 'rvol_z', 'rvol_w15', 'rvol_z15', 'rvol_max3','rvol_win_bars', 
                                 'break_atr', 'depth_atr', 'flips_60'])

    def on_closed(self, position):
        pnl = position.get_profit_loss()
        self.cum_pnl += pnl
        print(f'closed {position} pnl: {pnl:.2f} cum_pnl: {self.cum_pnl:.2f}')

    def __init__(self, dts, portfolio, events, trades_writer, daily_writer, ticker, minutes, df):
        portfolio.bind(position_closed=self.on_closed)
        self.params['ticker'] = ticker
        keys, starts, counts = np.unique(events["time"].to_numpy(),
                                 return_index=True, return_counts=True)
        self.events = events
        self._event_spans = {pd.Timestamp(k): (int(s), int(s + c)) for k, s, c in zip(keys, starts, counts)}
        self._no_event = self.events.iloc[0:0]
        self.portfolio = portfolio
        self.dts = dts
        self.trades = []
        self.daily_records = []
        self.month = None
        self.trades_writer = trades_writer
        self.daily_writer = daily_writer
        self.loss_limit = self.params['loss_limit'] * self.params['unit_multiplier']
        self.cum_pnl = 0
        self.minutes = minutes
        self.df = df
        
    def next(self, dt):
        month = dt.month
        if month != self.month:
            self.month = month
            mem = psutil.Process().memory_info().rss
            print(f'Current Memory Usage: {mem:,.0f}')
            
        #bos_events = self.events[self.events['time'].dt.date == dt.date()]
        start_time = pd.Timestamp(f'{dt.date()} {self.params["start_time"]}')
        end_time = pd.Timestamp(f'{dt.date()} {self.params["end_time"]}')
        #bos_events = bos_events[(bos_events['time'] >= start_time) & (bos_events['time'] <= end_time)]
        dt_times = get_day_times(dt, start_time=self.params['start_time'], end_time=self.params['end_time'], granularity=self.minutes)
        
        # try to get today's expiration - quit if no 0DTE expiration
        self.portfolio.next(dt_times[0], self.params['ticker']) 
        option_chain = self.portfolio.option_chains.get(self.params['ticker'])
        expirations = option_chain.expirations
        try:
            expiration = next(x for x in expirations if x == dt.date())
        except StopIteration:
            print(dt, "not 0DTE day")
            return        
        
        pending_trade = False
        pending_trade_units = 0
        ev = None
        self.cum_pnl = 0
        for tm in dt_times:
            df_tm = self.df.loc[tm]
            close = df_tm['close']
            self.portfolio.next(tm, self.params['ticker']) 
            open_positions = self.portfolio.positions.copy()
            cum_pnl = self.cum_pnl
            for pos in open_positions:
                cum_pnl += pos.get_profit_loss()
                if cum_pnl < self.loss_limit:
                    self.portfolio.close_position(pos, exit_reason='dll')

        
            # See if there is an event 
            span = self._event_spans.get(tm)
            ev = self.events.iloc[span[0]:span[1]] if span else self._no_event
            # check for last candle of day - expiration of 0DTE
            #if tm.time() == self.params['expiration_time']:   
            if tm.time() >= self.params['close_trade_time']: # close 5 min before market close
                
                
                open_positions = self.portfolio.positions.copy()
                if len(open_positions) > 0:
                    self.portfolio.next(tm, self.params['ticker']) 
                    option_chain = self.portfolio.option_chains.get(self.params['ticker'])
                    close_price = option_chain.options[0]['spot_price']
                
                    for pos in open_positions:
                        self.portfolio.close_position(pos, exit_reason='eod')

                closed_today = [x for x in self.portfolio.closed_positions if x.get_close_datetime().date() == dt.date()]

                pnl_today = 0
                for x in closed_today:
                    ev = x.user_defined['event']
                    hist =  x.get_history()
                    max_pnl_pct = max(x['pnl_pct'] for x in hist)
                    max_option_price = max(x['price'] for x in hist)
                    min_option_price = min(x['price'] for x in hist)
                    min_pnl_pct = min(x['pnl_pct'] for x in hist)
                    
                    trade = trade = {
                            'id': x.instance_id,
                            'symbol': x.symbol,
                            'expiration': x.expiration,
                            'strike': x.strike,
                            'option_type': x.option_type,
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
                            'event_type': ev.structure,
                            'streak_count': ev.streak,
                            'prior_run': ev.prior_run,
                            'bars_since_pivot': ev.bars_since_pivot,
                            'max_pnl_pct': max_pnl_pct,
                            'best_option_px': max_option_price,
                            'min_pnl_pct': min_pnl_pct,
                            'worst_option_px': min_option_price,
                            'delta': x.user_defined['delta'],
                            'atr': ev.atr,
                            'er_30': ev.er_30,
                            'rvol_tod': ev.rvol_tod,
                            'rvol_z': ev.rvol_z, 
                            'rvol_w15': ev.rvol_w15, 
                            'rvol_z15': ev.rvol_z15, 
                            'rvol_max3': ev.rvol_max3,
                            'rvol_win_bars': ev.rvol_win_bars,
                            'break_atr': ev.break_atr,
                            'depth_atr': ev.depth_atr,
                            'flips_60': ev.flips_60,
                        }
                    
                    self.trades_writer.writerow(list(trade.values()))
                    pnl_today += trade['pnl']

                print(f'{dt.date()}: Today PNL: ${pnl_today:,.2f}, Portfolio Value: ${self.portfolio.current_value:,.2f}')
                # self.trades = self.trades + _trades
                daily_record = {"date": dt, "dt_pnl": pnl_today, "close": close, "portfolio_value": self.portfolio.current_value, "in_trade": True}
                self.daily_writer.writerow(list(daily_record.values()))
                return


            elif not ev.empty and not pending_trade:
                event = self.Event._make(ev.iloc[0])
                self.portfolio.next(tm, self.params['ticker']) # update so closing trades get latest prices
                open_positions = self.portfolio.positions.copy()

                for pos in open_positions:
                    pos_event = pos.user_defined['event']
                    if event.direction != pos_event.direction:
                        self.portfolio.close_position(pos, exit_reason='direction_change')
 
                skip = (event.structure == "Continuation") and (event.flips_60 >= 2) and (event.rvol_tod < 1.8)
                units = 0 if skip else (3 if event.rvol_tod >= 1.8 else 1)
                if units > 0:
                    pending_trade = True
                    pending_trade_units = units * self.params['unit_multiplier']
                    

            elif pending_trade  and tm.time() < self.params['end_trade_time'] and self.cum_pnl > self.loss_limit:
                self.portfolio.next(tm, self.params['ticker']) # update to get current prices to open new trade
                option_chain = self.portfolio.option_chains.get(self.params['ticker'])

                option_type = 'call' if event.direction == 1 else 'put'
                target_delta = self.params['target_delta'] 
                target_delta = target_delta if option_type == 'call' else target_delta * -1
                option_data = option_chain.options.nearest("delta", target_delta, option_type=option_type, expiration=expiration)
                
                try:
                    single = Single.create(option_data=option_data, position_type=OptionPositionType.LONG)
                    self.portfolio.open_position(single, quantity=pending_trade_units, event=event, event_bar=event.bar_pos, stop_loss=event.stop_ref, delta=single.option.delta, streak=event.streak)
                except Exception as e:
                    print(f"Error opening position for {dt}: {e}")
                
                pending_trade = False


    
if __name__ == "__main__":
    args = sys.argv
    remove_existing = True
    minutes = 2
    if len(args) >= 2:
        ticker = args[1]
    else:
        ticker = 'SPY'
    if len(args) >= 3:
        starting_balance = float(args[2])
        remove_existing = False
    else:
        starting_balance = 50_000
    fn = Path(rf'E:\_data\thetadata\stock_data\data\{ticker}.parquet')
    #fn = Path(rf'D:\stock_data\intraday\SPY.parquet')
    #fn = Path(rf'E:\_data\thetadata\index_data\data\SPX.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df.set_index('quote_datetime', inplace=True)
    if minutes > 1:
        df = resample_bars(df, minutes)

    
    fn_trades = output_path / f'train_trades_{ticker}{minutes}min_4.csv'
    fn_daily = output_path / f'train_daily_{ticker}{minutes}min_4.csv'
    
    if fn_trades.exists() and remove_existing:
        os.remove(fn_trades)
        
    if fn_daily.exists() and remove_existing:
        os.remove(fn_daily)
        
    trade_headers = ['id', 'symbol', 'expiration', 'strike', 'option_type', 'entry_dt', 'exit_dt', 'open_premium', 'open_spot_price', 'close_spot_price', 
                     'entry_px', 'exit_px', 'pnl', 'pnl_pct', 'qty', 'fees', 'holding_period', 'exit_reason', 'event_type', 'streak_count', 'prior_run', 
                     'bars_since_pivot', 'max_pnl_pct', 'best_spot_price', 'best_tm', 'best_option_px', 'delta', 'atr', 'er_30', 'rvol_tod', 'rvol_z', 
                     'rvol_w15', 'rvol_z15', 'rvol_max3', 'rvol_win_bars', 'break_atr', 'depth_atr', 'flips_60']
    trade_file = open(fn_trades, "w", newline="", encoding="utf-8")
    trades_writer = csv.writer(trade_file)
    trades_writer.writerow(trade_headers)
    
    daily_headers = ['date','dt_pnl','close','portfolio_value','in_trade']
    daily_file = open(fn_daily, "w", newline="", encoding="utf-8")
    daily_writer = csv.writer(daily_file)
    daily_writer.writerow(daily_headers)
    
    events_pkl = output_path / f"{ticker}_bos_events_{minutes}min.pkl"
    if events_pkl.exists():
        with open(events_pkl, 'rb') as f:
            events = pickle.load(f)
    else:
        events = detect_bos(df, 5)
        events = add_structure_columns(events)
        events = add_chop_features(events, df)
        events = events.sort_values("time", kind="stable")
        #events["time"] = events["time"] + pd.Timedelta(minutes=minutes)
        with open(events_pkl, 'wb') as f:
            pickle.dump(events, f)
            
    start_date = datetime(2022, 1, 1)
    end_date = datetime(2024, 12, 31)
    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=starting_balance, check_margin_on_open=False)
    portfolio.bind(position_expired=on_expired)
    # portfolio.bind(position_closed=on_closed)
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    strat = BOSOptions(dts=dts, portfolio=portfolio, events=events, trades_writer=trades_writer, daily_writer=daily_writer, ticker=ticker, minutes=minutes, df=df)
    
    for dt in dts:
        strat.next(dt)
        trade_file.flush()
        daily_file.flush()
        
    
    trade_file.close()
    daily_file.close()
    
    df_trades = pd.read_csv(fn_trades)
    df_daily = pd.read_csv(fn_daily)
    df_daily.set_index("date", inplace=True)
    # df_trades = pd.DataFrame(strat.trades)
    # df_daily = pd.DataFrame(strat.daily_records)
    # df_daily.set_index("date", inplace=True)
    
    port_stats, trade_stats = print_report(ticker, df_trades, df_daily, 'BOS Options ATM', 'intraday', print_log=False)
    print(port_stats)
    print(trade_stats)
    
    # df_trades.to_csv(output_path / f'train_trades_{ticker}.csv', index=False)
    # df_daily.to_csv(output_path / f'train_daily_{ticker}.csv', index=True)
    