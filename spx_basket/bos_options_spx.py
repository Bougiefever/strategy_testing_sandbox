import pandas as pd
import numpy as np
from datetime import datetime, time
from pathlib import Path
from collections import namedtuple
import pickle
import psutil
import os
import gc
import csv

from options_framework import OptionPortfolio, Single, get_market_dates, get_day_times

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

process = psutil.Process(os.getpid())

def print_memory(label):
    print(f"{label}: {process.memory_info().rss / 1024**3:.2f} GB")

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
        'max_position_size': 500.0,
        'ticker': 'SPY',
        'start_time': time(9, 31),
        'end_time': time(16, 0),
        'end_trade_time': time(15, 30),
        'start_choch_time': time(10,0),
        'end_choch_time': time(15, 0),
        'target_delta': 0.5,
        'unit_multiplier': 1,
    }
    
    Event = namedtuple('Event', ['time', 'bar_pos', 'direction', 'level', 'pivot_pos', 'stop_ref', 'close', 'volume', 'pivot_time', 
                                 'bars_since_pivot', 'in_session', 'side', 'prev_direction', 'streak', 'prior_run', 'structure',
                                 'atr', 'er_30', 'rvol_tod', 'break_atr', 'depth_atr', 'flips_60'])

    def __init__(self, dts, portfolio, events, trades_writer, daily_writer):
        self.events = events
        self.portfolio = portfolio
        self.dts = dts
        self.trades = []
        self.daily_records = []
        self.month = None
        self.trades_writer = trades_writer
        self.daily_writer = daily_writer

    def next(self, dt):
        month = dt.month
        if month != self.month:
            self.month = month
            mem = psutil.Process().memory_info().rss
            print(f'Current Memory Usage: {mem:,.0f}')
            
        bos_events = self.events[self.events['time'].dt.date == dt.date()]
        start_time = pd.Timestamp(f'{dt.date()} {self.params["start_time"]}')
        end_time = pd.Timestamp(f'{dt.date()} {self.params["end_time"]}')
        #bos_events = bos_events[(bos_events['time'] >= start_time) & (bos_events['time'] <= end_time)]
        dt_times = get_day_times(dt, start_time=self.params['start_time'], end_time=self.params['end_time'], granularity=1)
        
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
        pending_trade_mult = 0
        ev = None
        for tm in dt_times:
            
            # See if there is an event 
            ev = bos_events[bos_events['time'] == tm]
            
            # check for last candle of day - expiration of 0DTE
            if tm.time() == self.params['expiration_time']:   
                self.portfolio.next(tm, self.params['ticker']) # trigger all open positions to expire
                option_chain = self.portfolio.option_chains.get(self.params['ticker'])
                close_price = option_chain.options[0]['spot_price']

                closed_today = [x for x in self.portfolio.closed_positions if x.get_close_datetime().date() == dt.date()]
                _trades = []
                for x in closed_today:
                    ev = x.user_defined['event']
                    hist =  x.get_history()
                    max_pnl_pct = max(x['pnl_pct'] for x in hist)
                    if x.option_type == 'call':
                        max_spot_price = max(x['spot_price'] for x in hist)
                    else:
                        max_spot_price = min(x['spot_price'] for x in hist)
                    max_tm = next(x['quote_datetime'] for x in hist if x['spot_price'] == max_spot_price)
                    max_px = next(x['price'] for x in hist if x['quote_datetime'] == max_tm)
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
                            'best_spot_price': max_spot_price,
                            'best_tm': max_tm,
                            'best_option_px': max_px,
                            'delta': x.user_defined['delta'],
                            'atr': ev.atr,
                            'er_30': ev.er_30,
                            'rvol_tod': ev.rvol_tod,
                            'break_atr': ev.break_atr,
                            'depth_atr': ev.depth_atr,
                            'flips_60': ev.flips_60,
                        }
                    
                    self.trades_writer.writerow(list(trade.values()))
                    # _trades.append(trade)
                pnl_today = sum(x['pnl'] for x in _trades)
                print(f'{dt.date()}: Today PNL: ${pnl_today:,.2f}, Portfolio Value: ${self.portfolio.current_value:,.2f}')
                # self.trades = self.trades + _trades
                daily_record = {"date": dt, "dt_pnl": pnl_today, "close": close_price, "portfolio_value": self.portfolio.current_value, "in_trade": True}
                self.daily_writer.writerow(list(daily_record.values()))

            
            elif not ev.empty and not pending_trade:
                event = self.Event._make(ev.iloc[0])
                self.portfolio.next(tm, self.params['ticker']) # update so closing trades get latest prices
                open_positions = self.portfolio.positions.copy()

                for pos in open_positions:
                    pos_event = pos.user_defined['event']
                    if event.direction != pos_event.direction:
                        self.portfolio.close_position(pos, exit_reason='direction_change')
 
                # skip opening CHoCH events
                if event.structure == "CHoCH":

                    # Do not trade if 9+ flips in last 60 minutes: Chop
                    # Do not take if this is reversion streak of 5 or higher
                    if event.flips_60 < 9 and event.prior_run < 5:
                        if event.rvol_tod >= 1.8:
                            pending_trade_mult = 4 * self.params['unit_multiplier']
                        else:
                            pending_trade_mult = 1 * self.params['unit_multiplier']
                        pending_trade = True

                elif event.structure == "Continuation":
                    if event.rvol_tod >= 1.8:
                        pending_trade_mult = 4 * self.params['unit_multiplier']
                    else:
                        pending_trade_mult = 2 * self.params['unit_multiplier']
                        
                    pending_trade = True

                
            elif pending_trade  and tm.time() < self.params['end_trade_time']:
                self.portfolio.next(tm, self.params['ticker']) # update to get current prices to open new trade
                option_chain = self.portfolio.option_chains.get(self.params['ticker'])

                option_type = 'call' if event.direction == 1 else 'put'
                options = [x for x in option_chain.options if x['expiration'] == expiration and x['option_type'] == option_type]
                deltas = [abs(x['delta']) for x in options]
                selected_delta = snap(self.params['target_delta'], deltas)
                option_data = next(x for x in options if abs(x['delta']) == selected_delta)
                strike = option_data['strike']
                
                try:
                    single = Single.create(option_chain=option_chain, expiration=expiration, strike=strike, option_type=option_type)
                    self.portfolio.open_position(single, quantity=pending_trade_mult, event=event, event_bar=event.bar_pos, stop_loss=event.stop_ref, delta=selected_delta, streak=event.streak)
                except Exception as e:
                    print(f"Error opening position for {dt}: {e}")
                
                pending_trade = False
                pending_trade_mult = 0
                
            gc.collect()

    
if __name__ == "__main__":
    ticker = 'SPY'
    
    fn_trades = output_path / f'train_trades_{ticker}_3.csv'
    fn_daily = output_path / f'train_daily_{ticker}_3.csv'
    
    if fn_trades.exists():
        os.remove(fn_trades)
        
    if fn_daily.exists():
        os.remove(fn_daily)
        
    trade_headers = ['id', 'symbol', 'expiration', 'strike', 'option_type', 'entry_dt', 'exit_dt', 'open_premium', 'open_spot_price', 'close_spot_price', 'entry_px', 'exit_px', 'pnl', 'pnl_pct', 'qty', 'fees', 'holding_period', 'exit_reason', 'event_type', 'streak_count', 'prior_run', 'bars_since_pivot', 'max_pnl_pct', 'best_spot_price', 'best_tm', 'best_option_px', 'delta', 'atr', 'er_30', 'rvol_tod', 'break_atr', 'depth_atr', 'flips_60']
    trade_file = open(fn_trades, "w", newline="", encoding="utf-8")
    trades_writer = csv.writer(trade_file)
    trades_writer.writerow(trade_headers)
    
    daily_headers = ['date','dt_pnl','close','portfolio_value','in_trade']
    daily_file = open(fn_daily, "w", newline="", encoding="utf-8")
    daily_writer = csv.writer(daily_file)
    daily_writer.writerow(daily_headers)
    
    fn = Path(rf'E:\_data\thetadata\index_data\data\{ticker}.parquet')
    df = pd.read_parquet(fn, engine='pyarrow')
    df.set_index('quote_datetime', inplace=True)
    events_pkl = output_path / f"{ticker}_bos_events.pkl"
    if events_pkl.exists():
        with open(events_pkl, 'rb') as f:
            events = pickle.load(f)
    else:
        events = detect_bos(df, 5)
        events = add_structure_columns(events)
        events = add_chop_features(events, df)
        with open(events_pkl, 'wb') as f:
            pickle.dump(events, f)
            
    start_date = datetime(2024, 1, 1)
    end_date = datetime(2026, 3, 31)
    portfolio = OptionPortfolio(start_date=start_date, end_date=end_date, cash=50_000, check_margin_on_open=False)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)
    
    dts = get_market_dates(start_date=start_date, end_date=end_date)
    
    strat = BOSOptions(dts=dts, portfolio=portfolio, events=events, trades_writer=trades_writer, daily_writer=daily_writer)
    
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
    
    port_stats, trade_stats = print_report('QQQ', df_trades, df_daily, 'BOS Options ATM', 'intraday', print_log=False)
    print(port_stats)
    print(trade_stats)
    
    # df_trades.to_csv(output_path / f'train_trades_{ticker}_2.csv', index=False)
    # df_daily.to_csv(output_path / f'train_daily_{ticker}_2.csv', index=True)
    