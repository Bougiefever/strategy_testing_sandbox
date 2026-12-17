"""
bos_1m_backtest.py

Basic 1-minute backtest of the SMC_Casper Minor BoS signal.

Events:
  - ta.pivothigh / ta.pivotlow with pp left and right bars
  - Confirmed levels update when a pivot confirms (pp bars after the pivot)
  - bullBos = high level < close and LockBreak != high index
  - bearBos = low level  > close and LockBreak != low index
  - One shared LockBreak for both sides, bull checked before bear (same as Pine)
  - Every BOS gets: side, streak, prev_direction, prior_run, structure (CHoCH / Continuation)

Trades (one position at a time):
  - Every BOS in the NY session opens a trade if flat (bull and bear, CHoCH and continuation)
    Filter the trades file by side / structure afterwards; the sequence matches the tested model
  - Signal on the BOS bar close, entry at the next bar's open
  - Stop = opposite confirmed level at signal time, target = rr x risk
  - Flat at the close of the last 1-minute bar before exit_by
  - Stop and target touched in the same bar: stop is assumed first
  - A stop gapped through after the entry bar fills at the bar's open
"""

import numpy as np
import pandas as pd
from utility import print_report

DATA_PATH = r"D:\stock_data\futures\NQ.parquet"
FUTURES_MULTIPLIER = 20            # $ per point (NQ 20, MNQ 2, ES 50, MES 5)


# ────────────────────────────────────────────
#  DATA
# ────────────────────────────────────────────
def load_bars(path):
    df = pd.read_parquet(path)
    df.columns = [c.strip().lower() for c in df.columns]

    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    return df


# ────────────────────────────────────────────
#  HELPERS
# ────────────────────────────────────────────
def to_minutes(hhmm):
    hh, mm = hhmm.split(":")
    return ((int(hh) * 60) + int(mm))


def minutes_of_day(index):
    return ((index.hour * 60) + index.minute).to_numpy()


# ── Trading-day clock ──
# day_start = when the trading day begins. "00:00" is the plain calendar day (the default).
# "18:00" is the CME trading day: bars from 18:00 ET belong to the NEXT day's session, so a
# window like 18:00 -> 16:40 is one continuous session. All times are shifted so the trading
# day starts at minute 0; comparisons then work across midnight.
def day_offset(day_start):
    return to_minutes(day_start)


def session_minutes(index, day_start="00:00"):
    """Minutes since the start of the trading day."""
    return ((minutes_of_day(index) - day_offset(day_start)) % 1440)


def session_dates(index, day_start="00:00"):
    """Trading date of each bar (evening bars after day_start get the next date)."""
    shift = ((1440 - day_offset(day_start)) % 1440)
    return (pd.DatetimeIndex(index) + pd.Timedelta(minutes=shift)).date


def to_session_minutes(hhmm, day_start="00:00"):
    return ((to_minutes(hhmm) - day_offset(day_start)) % 1440)


# ────────────────────────────────────────────
#  PIVOTS  (ta.pivothigh / ta.pivotlow)
# ────────────────────────────────────────────
def confirmed_pivots(df, pp):
    """ph[i] is True when bar i - pp is the highest high of [i - 2pp, i]. Same for pl with lows."""
    win = ((2 * pp) + 1)
    roll_max = df["high"].rolling(win).max()
    roll_min = df["low"].rolling(win).min()
    ph = (df["high"].shift(pp) == roll_max).to_numpy()
    pl = (df["low"].shift(pp) == roll_min).to_numpy()
    return ph, pl


# ────────────────────────────────────────────
#  EVENTS
# ────────────────────────────────────────────
def detect_bos(df, pp=5, session_start="09:30", session_end="16:00", day_start="00:00"):
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    ph, pl = confirmed_pivots(df, pp)

    hi_level = np.nan
    hi_index = -1
    lo_level = np.nan
    lo_index = -1
    lock_break = 0

    events = []
    for i in range(len(df)):
        if ph[i]:
            hi_level = high[i - pp]
            hi_index = (i - pp)
        if pl[i]:
            lo_level = low[i - pp]
            lo_index = (i - pp)

        if ((not np.isnan(hi_level)) and (hi_level < close[i]) and (lock_break != hi_index)):
            lock_break = hi_index
            events.append((i, 1, hi_level, hi_index, lo_level))

        # checked after the bull block, as in the original (shared LockBreak)
        if ((not np.isnan(lo_level)) and (lo_level > close[i]) and (lock_break != lo_index)):
            lock_break = lo_index
            events.append((i, -1, lo_level, lo_index, hi_level))

    ev = pd.DataFrame(events, columns=["bar_pos", "direction", "level", "pivot_pos", "stop_ref"])
    if ev.empty:
        return ev

    ev.insert(0, "time", df.index[ev["bar_pos"].to_numpy()])
    ev["pivot_time"] = df.index[ev["pivot_pos"].to_numpy()]
    ev["close"] = close[ev["bar_pos"].to_numpy()]

    mins = session_minutes(pd.DatetimeIndex(ev["time"]), day_start)
    ev["in_session"] = ((mins >= to_session_minutes(session_start, day_start))
                        & (mins < to_session_minutes(session_end, day_start)))

    # streak / continuation vs CHoCH (counts every BOS, in or out of session)
    dirs = ev["direction"].to_numpy()
    n = len(dirs)
    streak = np.ones(n, dtype=int)
    prev_dir = np.zeros(n, dtype=int)
    prior_run = np.zeros(n, dtype=int)
    for k in range(1, n):
        prev_dir[k] = dirs[k - 1]
        if (dirs[k] == dirs[k - 1]):
            streak[k] = (streak[k - 1] + 1)
            prior_run[k] = prior_run[k - 1]
        else:
            prior_run[k] = streak[k - 1]

    ev["side"] = np.where((dirs == 1), "Bull", "Bear")
    ev["streak"] = streak
    ev["prev_direction"] = prev_dir
    ev["prior_run"] = prior_run
    ev["structure"] = np.where((prev_dir == 0), "First",
                               np.where((dirs == prev_dir), "Continuation", "CHoCH"))
    return ev


# ────────────────────────────────────────────
#  TRADES
# ────────────────────────────────────────────
def walk_trade(entry_pos, direction, stop, target, o, h, l, c, mins, dates, flatten_start):
    entry_date = dates[entry_pos]
    n = len(c)
    j = entry_pos

    while (j < n):
        if (dates[j] != entry_date):
            return (j - 1), c[j - 1], "eod"

        if (direction == 1):
            hit_stop = (l[j] <= stop)
            hit_target = (h[j] >= target)
            stop_fill = min(o[j], stop) if (j > entry_pos) else stop
        else:
            hit_stop = (h[j] >= stop)
            hit_target = (l[j] <= target)
            stop_fill = max(o[j], stop) if (j > entry_pos) else stop

        if hit_stop:
            return j, stop_fill, "stop"
        if hit_target:
            return j, target, "target"
        if (mins[j] >= flatten_start):
            return j, c[j], "eod"
        j += 1

    return (n - 1), c[n - 1], "end_of_data"


def run_trades(df, ev, rr=2.0, entry_start="09:30", entry_end="15:45", exit_by="16:00",
               start_date=None, end_date=None, day_start="00:00"):
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    mins = session_minutes(df.index, day_start)          # minutes since the trading day began
    dates = session_dates(df.index, day_start)            # trading date of each bar
    n = len(df)

    entry_start_m = to_session_minutes(entry_start, day_start)
    entry_end_m = to_session_minutes(entry_end, day_start)
    flatten_start = (to_session_minutes(exit_by, day_start) - 1)   # last 1-minute bar before exit_by
    d_start = pd.Timestamp(start_date).date() if start_date else None
    d_end = pd.Timestamp(end_date).date() if end_date else None

    status = []
    trades = []
    last_exit_pos = -1

    for e in ev.itertuples(index=False):
        sig = e.bar_pos
        entry_pos = (sig + 1)

        if (not e.in_session):
            status.append("outside_session")
            continue
        if (entry_pos >= n):
            status.append("no_next_bar")
            continue
        if (((d_start is not None) and (dates[entry_pos] < d_start))
                or ((d_end is not None) and (dates[entry_pos] > d_end))):
            status.append("outside_date_range")
            continue
        if ((dates[entry_pos] != dates[sig])
                or (mins[entry_pos] < entry_start_m)
                or (mins[entry_pos] > entry_end_m)
                or (mins[entry_pos] >= flatten_start)):
            status.append("outside_entry_window")
            continue
        if (entry_pos <= last_exit_pos):
            status.append("in_position")
            continue
        if np.isnan(e.stop_ref):
            status.append("no_stop_level")
            continue

        direction = e.direction
        entry = o[entry_pos]
        stop = e.stop_ref
        risk = ((entry - stop) * direction)
        if (risk <= 0):
            status.append("invalid_risk")
            continue

        target = (entry + (direction * rr * risk))
        exit_pos, exit_price, reason = walk_trade(entry_pos, direction, stop, target,
                                                  o, h, l, c, mins, dates, flatten_start)
        last_exit_pos = exit_pos
        pnl_pts = ((exit_price - entry) * direction)

        trades.append({
            "signal_time": e.time,
            "trading_date": dates[entry_pos],
            "entry_time": df.index[entry_pos],
            "exit_time": df.index[exit_pos],
            "side": e.side,
            "structure": e.structure,
            "streak": e.streak,
            "prior_run": e.prior_run,
            "bos_level": e.level,
            "entry": entry,
            "stop": stop,
            "target": target,
            "risk_pts": risk,
            "exit": exit_price,
            "exit_reason": reason,
            "pnl_pts": pnl_pts,
            "pnl": (pnl_pts * FUTURES_MULTIPLIER),
            "r_mult": (pnl_pts / risk),
            "holding_period": ((df.index[exit_pos] - df.index[entry_pos]).total_seconds() / 60.0),
            "qty": 1,
        })
        status.append("traded")

    ev = ev.copy()
    ev["trade_status"] = status
    return pd.DataFrame(trades), ev


def run_trades_layered(df, ev, rr=2.0, entry_start="09:30", entry_end="15:45", exit_by="16:00",
                       start_date=None, end_date=None, day_start="00:00"):
    """
    Layered version:
      - Flat: any BOS opens a position with its own stop and target (the "original").
      - In a position, SAME-direction BOS: add one contract with the original's stop and target.
        All layers exit together with the original.
      - In a position, OPPOSITE-direction BOS: skipped (status "opposite_while_open").
      - After the group exits, the next BOS starts a new position with a new stop and target.
    risk_pts / r_mult are each contract's OWN risk (entry to the shared stop), so R is honest
    for layers; orig_risk_pts is the original trade's risk.
    """
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    mins = session_minutes(df.index, day_start)          # minutes since the trading day began
    dates = session_dates(df.index, day_start)            # trading date of each bar
    n = len(df)

    entry_start_m = to_session_minutes(entry_start, day_start)
    entry_end_m = to_session_minutes(entry_end, day_start)
    flatten_start = (to_session_minutes(exit_by, day_start) - 1)
    d_start = pd.Timestamp(start_date).date() if start_date else None
    d_end = pd.Timestamp(end_date).date() if end_date else None

    status = []
    trades = []

    # the open position group
    pos_dir = 0
    pos_stop = np.nan
    pos_target = np.nan
    pos_risk = np.nan
    pos_exit_pos = -1
    pos_id = 0
    pos_layers = 0

    for e in ev.itertuples(index=False):
        sig = e.bar_pos
        entry_pos = (sig + 1)

        if (not e.in_session):
            status.append("outside_session")
            continue
        if (entry_pos >= n):
            status.append("no_next_bar")
            continue
        if (((d_start is not None) and (dates[entry_pos] < d_start))
                or ((d_end is not None) and (dates[entry_pos] > d_end))):
            status.append("outside_date_range")
            continue
        if ((dates[entry_pos] != dates[sig])
                or (mins[entry_pos] < entry_start_m)
                or (mins[entry_pos] > entry_end_m)
                or (mins[entry_pos] >= flatten_start)):
            status.append("outside_entry_window")
            continue

        direction = e.direction
        entry_px = o[entry_pos]
        in_position = (entry_pos <= pos_exit_pos)

        if in_position:
            if (direction != pos_dir):
                status.append("opposite_while_open")
                continue
            # same direction: layer in with the original's stop and target
            stop_px = pos_stop
            target_px = pos_target
            risk = ((entry_px - stop_px) * direction)
            if (risk <= 0):
                status.append("invalid_risk")
                continue
            pos_layers += 1
            layer = pos_layers
        else:
            if np.isnan(e.stop_ref):
                status.append("no_stop_level")
                continue
            stop_px = e.stop_ref
            risk = ((entry_px - stop_px) * direction)
            if (risk <= 0):
                status.append("invalid_risk")
                continue
            target_px = (entry_px + (direction * rr * risk))
            pos_id += 1
            pos_layers = 0
            layer = 0

        exit_pos, exit_price, reason = walk_trade(entry_pos, direction, stop_px, target_px,
                                                  o, h, l, c, mins, dates, flatten_start)

        if (not in_position):
            pos_dir = direction
            pos_stop = stop_px
            pos_target = target_px
            pos_risk = risk
            pos_exit_pos = exit_pos

        pnl_pts = ((exit_price - entry_px) * direction)
        trades.append({
            "position_id": pos_id,
            "layer": layer,                    # 0 = original, 1 = first add, ...
            "signal_time": e.time,
            "trading_date": dates[entry_pos],
            "entry_time": df.index[entry_pos],
            "exit_time": df.index[exit_pos],
            "side": e.side,
            "structure": e.structure,
            "streak": e.streak,
            "prior_run": e.prior_run,
            "bos_level": e.level,
            "entry": entry_px,
            "stop": stop_px,
            "target": target_px,
            "risk_pts": risk,
            "orig_risk_pts": pos_risk,
            "exit": exit_price,
            "exit_reason": reason,
            "pnl_pts": pnl_pts,
            "pnl": (pnl_pts * FUTURES_MULTIPLIER),
            "r_mult": (pnl_pts / risk),
            "holding_period": ((df.index[exit_pos] - df.index[entry_pos]).total_seconds() / 60.0),
            "qty": 1,
        })
        status.append("traded")

    ev = ev.copy()
    ev["trade_status"] = status
    return pd.DataFrame(trades), ev


def daily_equity(trades):
    """
    One row per day a trade closed:
      pnl             : $ P&L of everything that closed that day
      portfolio_value : running total of pnl
      trades          : contracts closed that day (originals + layers)
      positions       : positions closed that day (an original and its layers count once)
      layers          : added contracts closed that day (trades - positions)
    Works with both run_trades (no layers) and run_trades_layered.
    """
    cols = ["date", "pnl", "portfolio_value", "trades", "positions", "layers"]
    if trades.empty:
        return pd.DataFrame(columns=cols)

    t = trades.copy()
    if ("trading_date" in t.columns):
        t["date"] = pd.to_datetime(t["trading_date"]).dt.date     # all trades of one session together
    else:
        t["date"] = pd.DatetimeIndex(t["exit_time"]).date
    if ("pnl" not in t.columns):
        t["pnl"] = (t["pnl_pts"] * FUTURES_MULTIPLIER)
    if ("position_id" not in t.columns):
        t["position_id"] = np.arange(len(t))        # no layering: every trade is its own position

    d = t.groupby("date").agg(
        pnl=("pnl", "sum"),
        trades=("pnl", "size"),
        positions=("position_id", "nunique"),
    ).reset_index()
    d["layers"] = (d["trades"] - d["positions"])
    d["portfolio_value"] = d["pnl"].cumsum()
    return d[cols]


# ────────────────────────────────────────────
#  ONE CALL WITH ALL PARAMETERS
# ────────────────────────────────────────────
def run_backtest(df, pp=5, rr=2.0, session_start="09:30", session_end="16:00",
                 entry_start="09:30", entry_end="15:45", exit_by="16:00",
                 start_date=None, end_date=None, layered=False, day_start="00:00"):
    """
    day_start="18:00" runs on the CME trading day, so sessions can cross midnight, e.g.
    session_start="18:00", session_end="16:10", entry_start="18:00", entry_end="15:55", exit_by="16:10".
    start_date / end_date then refer to trading dates (Sunday 18:00 belongs to Monday).
    """
    ev = detect_bos(df, pp, session_start, session_end, day_start)
    if ev.empty:
        return ev, pd.DataFrame()
    runner = run_trades_layered if layered else run_trades
    trades, ev = runner(df, ev, rr, entry_start, entry_end, exit_by, start_date, end_date, day_start)
    return ev, trades


if __name__ == "__main__":
    df = load_bars(DATA_PATH)

    ev, trades = run_backtest(df, pp=5, rr=2.0, day_start="18:00",
                          session_start="18:00", session_end="16:10",
                          entry_start="18:00", entry_end="15:55", exit_by="16:10",
                          start_date="2016-01-01", end_date="2022-12-31")
    
    trades['pnl_pct'] = trades['r_mult']
    daily_records = daily_equity(trades)
    daily_records.set_index("date", inplace=True)
    daily_records['in_trade'] = daily_records['positions'] > 0
    daily_records['close'] = 0
    
    port_stats, trade_stats = print_report('NQ', trades, daily_records, 'BOS 1m Backtest', 'intraday', print_log=False)

    ev.to_csv("bos_events_1m.csv", index=False)
    trades.to_csv("bos_trades_1m.csv", index=False)
    print(f"{len(ev)} events, {len(trades)} trades")
    print(ev["trade_status"].value_counts())