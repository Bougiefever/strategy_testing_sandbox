import pickle
import numpy as np
import pandas as pd
from chop_features import add_chop_features
from pathlib import Path
from collections import namedtuple

# ────────────────────────────────────────────
#  CONFIG
# ────────────────────────────────────────────
INSTRUMENT = "NQ"                  # added to output file names so markets don't overwrite each other
DATA_PATH = r"D:\stock_data\futures\NQ.parquet"
EVENT_PATH = r"D:\test_data\futures\bos\nq_events.pkl"
OUTPUT_PATH = r"D:\test_data\futures\bos"

TRADE_START_DATE = "2022-01-01"    # None for no limit
TRADE_END_DATE = "2026-11-02"              # e.g. "2024-12-31" to keep a holdout period unseen

SESSION_START = "09:30"            # NY session (ET)
SESSION_END = "16:00"
ENTRY_START = "09:30"              # first bar time an entry may fill
ENTRY_END = "15:45"                # last bar time an entry may fill
EXIT_BY = "16:00"                  # flat at the close of the last bar ending by this time

SL_POINTS = 25.0
TP_POINTS = 38.0

BARS_TO_RETOUCH = 3

Event = namedtuple('Event', ['time', 'bar_pos', 'direction', 'level', 'pivot_pos', 'stop_ref', 'close', 'volume', 'pivot_time', 
                                 'bars_since_pivot', 'in_session', 'side', 'prev_direction', 'streak', 'prior_run', 'structure',
                                 'atr', 'er_30', 'rvol_tod', 'break_atr', 'depth_atr', 'flips_60'])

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

if __name__ == "__main__":
    trade_id = 1
    date_start = pd.Timestamp(TRADE_START_DATE).date() if TRADE_START_DATE else None
    date_end = pd.Timestamp(TRADE_END_DATE).date() if TRADE_END_DATE else None
    
    df = pd.read_parquet(DATA_PATH)
    
    
    events_pkl = Path(EVENT_PATH)
    if events_pkl.exists():
        with open(events_pkl, 'rb') as f:
            events = pickle.load(f)
    else:
        events = detect_bos(df, 5)
        events = add_structure_columns(events)
        events = add_chop_features(events, df)
        with open(events_pkl, 'wb') as f:
            pickle.dump(events, f)
            
    df = df[df.index.date >= date_start]
    events.set_index('time', inplace=True)
    
    dts = pd.date_range(date_start, date_end, freq="D", normalize=True).date.tolist()
    trades = []
    for dt in dts:
        
        df_dt = df[df.index.date == dt]
        if df_dt.empty:
            continue
        print(dt)
        ev_tod = events[events.index.date == dt]
        open_trades = []
        pending_trades = []
        for record in df_dt.itertuples():
            tm = record.Index
            df_tm = df.loc[tm]
            high = df_tm['high']
            low = df_tm['low']
            if tm in ev_tod.index:
                
                ev = ev_tod.loc[tm:tm] if tm in ev_tod.index else None
                ev.reset_index(drop=False, inplace=True)
                ev = Event._make(ev.iloc[0])
            else:
                ev = None
                
            pending_trades_copy = pending_trades.copy()
            for p in pending_trades:
                direction = p['direction']
                if ev is not None:
                    if ev.direction != direction:
                        pending_trades.remove(p)
                        continue
                level = p['pivot_level']
                px = p['entry_px']
                bars_from_pivot = p['bars_from_pivot'] + 1
                
                if bars_from_pivot > BARS_TO_RETOUCH:
                    pending_trades.remove(p)
                    continue
                
                if (direction == 1 and low < level and high > px) or (direction == -1 and high > level and low < px):
                    p['entry_dt'] = tm
                    p['bars_from_pivot'] = bars_from_pivot
                    pending_trades.remove(p)
                    open_trades.append(p)

                p['bars_from_pivot'] = bars_from_pivot
                 
            check_open_trades = open_trades.copy()
            
            for t in check_open_trades:
                try:
                    close_trade = False
                    t_dir = t['direction']
                    if t['direction'] == 1:
                        
                        if record.low < t['sl_px']:
                            t['exit_px'] = t['sl_px']
                            t['exit_reason'] = 'stop loss'
                            close_trade = True
                        elif record.high > t['tp_px']:
                            t['exit_px'] = t['tp_px']
                            t['exit_reason'] = 'profit'                    
                            close_trade = True
                    
                    elif t['direction'] == -1:
                        if record.high > t['sl_px']:
                            t['exit_px'] = t['sl_px']
                            t['exit_reason'] = 'stop loss'
                            close_trade = True
                        elif record.low < t['tp_px']:
                            t['exit_px'] = t['tp_px']
                            t['exit_reason'] = 'profit'                    
                            close_trade = True
                    if ev is not None and close_trade == False:
                        if ev.direction != t['direction']:
                            t['exit_px'] = df_dt.loc[tm]['close']
                            t['exit_reason'] = 'direction change'
                            close_trade = True
                            
                    if close_trade:
                        points = (t['exit_px'] - t['entry_px']) * t['direction']
                        t['exit_dt'] = tm
                        t['pnl_pct'] = points / SL_POINTS
                        t['pnl'] = points * 20
                        t['holding_period'] = (tm - t['entry_dt']).total_seconds() / 60
                        trades.append(t)
                        open_trades.remove(t)
                except:
                    print('exception', t['id'], t['direction'], ev.bar_pos, ev.direction)
            
            if ev is not None:
                if ev.in_session == True:
                    
                    trade = {
                                'id': trade_id,
                                'symbol': 'NQ',
                                'direction': ev.direction,
                                'entry_dt': tm,
                                'exit_dt': None,
                                'entry_px': ev.level,
                                'pivot_level': ev.level,
                                'sl_px': ev.level - (SL_POINTS * ev.direction),
                                'tp_px': ev.level + (TP_POINTS * ev.direction),
                                'exit_px': None,
                                'pnl': None,
                                'pnl_pct': None,
                                'qty': 1,
                                'fees': 3.0,
                                'holding_period': None,
                                'exit_reason': None,
                                'event_type': ev.structure,
                                'streak_count': ev.streak,
                                'prior_run': ev.prior_run,
                                'bars_since_pivot': ev.bars_since_pivot,
                                'atr': ev.atr,
                                'er_30': ev.er_30,
                                'rvol_tod': ev.rvol_tod,
                                'break_atr': ev.break_atr,
                                'depth_atr': ev.depth_atr,
                                'flips_60': ev.flips_60,
                                'bars_from_pivot': 0,
                            }
                    trade_id += 1
                    pending_trades.append(trade)
            
    df_trades = pd.DataFrame(trades)
    df_trades.to_csv(Path(OUTPUT_PATH).joinpath('nq_retouch.csv'), index=False)
    pass