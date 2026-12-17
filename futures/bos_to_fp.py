"""
fair_price_bos.py

BOS toward the fair price, NY open.

Fair price (FP): the BODY of the 09:29 ET 1-minute candle, from min(open, close) to max(open, close).

Rule:
  - Price has moved away from the FP: at the BOS bar's close, price is above the FP top
    (or below the FP bottom) by at least min_distance_pts.
  - A BOS fires TOWARD the FP: a bear BOS when price is above, a bull BOS when price is below.
    BOS in the other direction, or with price inside the body, are ignored.
  - Signal on the BOS bar's close (09:30 bar or later), entry at the next bar's open.
    Entries only in the first 90 minutes (entry_end), trades can stay open until exit_by.
  - Fixed brackets (use_fixed_brackets=True, the default), by distance from the FP at the signal:
        distance <  35        : risk 12.5, reward 19   points
        35 <= distance <= 75  : risk 25,   reward 38   points
        distance >  75        : risk 25,   reward 100  points
    Stop and target are measured from the entry price.
  - use_fixed_brackets=False: stop = opposite structure level, target = the FP
    (target_mode = "near" edge, "mid", or "far" edge of the body).
  - Exit: target, stop, or time exit at the close of the last bar before exit_by.
  - One position at a time; max_trades_per_day limits trades per day (None = no limit).
  - Same-bar stop and target: stop is assumed first. A stop gapped through fills at the open.

BOS detection and the trade walk come from bos_1m_backtest.py (keep both files in one folder).
"""

import numpy as np
import pandas as pd

from bos_1m import (DATA_PATH, FUTURES_MULTIPLIER, load_bars, detect_bos,
                             walk_trade, to_minutes, minutes_of_day, daily_equity)


# ────────────────────────────────────────────
#  FAIR PRICE (09:29 candle body)
# ────────────────────────────────────────────
def fair_price_by_day(df, fp_time="09:29"):
    """One row per date: fp_low / fp_high = body of the fp_time candle."""
    fp_min = to_minutes(fp_time)
    bars = df[(minutes_of_day(df.index) == fp_min)]
    fp = pd.DataFrame({
        "fp_low": np.minimum(bars["open"].to_numpy(), bars["close"].to_numpy()),
        "fp_high": np.maximum(bars["open"].to_numpy(), bars["close"].to_numpy()),
    }, index=pd.Index(bars.index.date, name="date"))
    return fp[~fp.index.duplicated(keep="first")]


# (risk_pts, reward_pts) by distance from the FP at the signal bar's close
NEAR_MAX = 35.0                    # distance <  NEAR_MAX         -> NEAR_BRACKET
MID_MAX = 75.0                     # NEAR_MAX <= distance <= MID_MAX -> MID_BRACKET, above -> FAR_BRACKET
NEAR_BRACKET = (12.5, 19.0)
MID_BRACKET = (25.0, 38.0)
FAR_BRACKET = (25.0, 100.0)


def bracket_for(distance):
    if (distance < NEAR_MAX):
        return "<35", NEAR_BRACKET
    if (distance <= MID_MAX):
        return "35-75", MID_BRACKET
    return ">75", FAR_BRACKET


def fp_target(fp_low, fp_high, direction, target_mode):
    """direction = trade direction (1 long toward FP from below, -1 short toward FP from above)."""
    if (target_mode == "mid"):
        return ((fp_low + fp_high) / 2.0)
    if (target_mode == "far"):
        return fp_high if (direction == 1) else fp_low
    return fp_low if (direction == 1) else fp_high          # "near": first edge price reaches


# ────────────────────────────────────────────
#  TRADES
# ────────────────────────────────────────────
def run_fair_price_trades(df, ev, fp, entry_start="09:30", entry_end="10:59", exit_by="16:40",
                          target_mode="near", min_distance_pts=0.0, min_rr=0.0,
                          max_trades_per_day=None, start_date=None, end_date=None,
                          use_fixed_brackets=True, take_trade_numbers=None, skip_first_signals=0):
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    mins = minutes_of_day(df.index)
    dates = df.index.date
    n = len(df)

    entry_start_m = to_minutes(entry_start)
    entry_end_m = to_minutes(entry_end)
    flatten_start = (to_minutes(exit_by) - 1)               # last 1-minute bar before exit_by
    d_start = pd.Timestamp(start_date).date() if start_date else None
    d_end = pd.Timestamp(end_date).date() if end_date else None

    status = []
    trades = []
    last_exit_pos = -1
    day_counts = {}
    signal_counts = {}

    for e in ev.itertuples(index=False):
        sig = e.bar_pos
        entry_pos = (sig + 1)

        if (entry_pos >= n):
            status.append("no_next_bar")
            continue
        day = dates[sig]
        if (((d_start is not None) and (day < d_start)) or ((d_end is not None) and (day > d_end))):
            status.append("outside_date_range")
            continue
        if ((dates[entry_pos] != day)
                or (mins[sig] < entry_start_m)               # signal bar must be 09:30 or later
                or (mins[entry_pos] < entry_start_m)
                or (mins[entry_pos] > entry_end_m)
                or (mins[entry_pos] >= flatten_start)):
            status.append("outside_entry_window")
            continue
        if (day not in fp.index):
            status.append("no_fair_price")
            continue

        fp_low = fp.at[day, "fp_low"]
        fp_high = fp.at[day, "fp_high"]
        px = c[sig]
        direction = e.direction

        # price must be away from the FP, and the BOS must point toward it
        if (px > (fp_high + min_distance_pts)):
            toward = (direction == -1)
            distance = (px - fp_high)
        elif (px < (fp_low - min_distance_pts)):
            toward = (direction == 1)
            distance = (fp_low - px)
        else:
            status.append("near_fair_price")
            continue
        if (not toward):
            status.append("away_from_fair_price")
            continue

        if (entry_pos <= last_exit_pos):
            status.append("in_position")
            continue
        if ((max_trades_per_day is not None) and (day_counts.get(day, 0) >= max_trades_per_day)):
            status.append("daily_limit")
            continue
        entry = o[entry_pos]
        bucket, (b_risk, b_reward) = bracket_for(distance)

        if use_fixed_brackets:
            stop = (entry - (direction * b_risk))
            target = (entry + (direction * b_reward))
        else:
            if np.isnan(e.stop_ref):
                status.append("no_stop_level")
                continue
            stop = e.stop_ref
            target = fp_target(fp_low, fp_high, direction, target_mode)

        risk = ((entry - stop) * direction)
        reward = ((target - entry) * direction)
        if (risk <= 0):
            status.append("invalid_risk")
            continue
        if (reward <= 0):
            status.append("opened_past_target")
            continue
        planned_rr = (reward / risk)
        if (planned_rr < min_rr):
            status.append("below_min_rr")
            continue

        # skip_first_signals: the first N signals of the day that would have opened a trade
        # are ignored completely (no paper trade, nothing blocked)
        signal_counts[day] = (signal_counts.get(day, 0) + 1)
        if (signal_counts[day] <= skip_first_signals):
            status.append("skipped_signal")
            continue

        exit_pos, exit_price, reason = walk_trade(entry_pos, direction, stop, target,
                                                  o, h, l, c, mins, dates, flatten_start)
        last_exit_pos = exit_pos
        day_counts[day] = (day_counts.get(day, 0) + 1)
        pnl_pts = ((exit_price - entry) * direction)

        trades.append({
            "date": day,
            "signal_time": e.time,
            "entry_time": df.index[entry_pos],
            "exit_time": df.index[exit_pos],
            "side": e.side,
            "structure": e.structure,
            "streak": e.streak,
            "prior_run": e.prior_run,
            "fp_low": fp_low,
            "fp_high": fp_high,
            "distance_from_fp": distance,
            "bracket": bucket,
            "trade_of_day": day_counts[day],
            "signal_of_day": signal_counts[day],
            "entry": entry,
            "stop": stop,
            "target": target,
            "risk_pts": risk,
            "reward_pts": reward,
            "planned_rr": planned_rr,
            "exit": exit_price,
            "exit_reason": reason.replace("eod", "time_exit"),
            "pnl_pts": pnl_pts,
            "pnl": (pnl_pts * FUTURES_MULTIPLIER),
            "r_mult": (pnl_pts / risk),
            "holding_period": ((df.index[exit_pos] - df.index[entry_pos]).total_seconds() / 60.0),
        })
        status.append("traded")

    ev = ev.copy()
    ev["trade_status"] = status

    # take_trade_numbers, e.g. (2,): only those trades of the day are real.
    # The others are paper trades: not placed, but they still block new entries until they
    # would have closed, so the sequence of trades is unchanged.
    tr = pd.DataFrame(trades)
    if (not tr.empty):
        if (take_trade_numbers is None):
            tr["taken"] = True
        else:
            tr["taken"] = tr["trade_of_day"].isin(list(take_trade_numbers))
    return tr, ev


# ────────────────────────────────────────────
#  ONE CALL WITH ALL PARAMETERS
# ────────────────────────────────────────────
def run_fair_price_backtest(df, pp=5, fp_time="09:29", entry_start="09:30", entry_end="10:59",
                            exit_by="16:40", target_mode="near", min_distance_pts=0.0, min_rr=0.0,
                            max_trades_per_day=None, start_date=None, end_date=None,
                            use_fixed_brackets=True, take_trade_numbers=None, skip_first_signals=0):
    ev = detect_bos(df, pp)
    if ev.empty:
        return ev, pd.DataFrame()
    fp = fair_price_by_day(df, fp_time)
    trades, ev = run_fair_price_trades(df, ev, fp, entry_start, entry_end, exit_by, target_mode,
                                       min_distance_pts, min_rr, max_trades_per_day,
                                       start_date, end_date, use_fixed_brackets, take_trade_numbers,
                                       skip_first_signals)
    return ev, trades


def summary(trades, by):
    return (trades.groupby(by)
                  .agg(trades=("r_mult", "size"),
                       win_rate=("r_mult", lambda x: (x > 0).mean()),
                       avg_r=("r_mult", "mean"),
                       total_r=("r_mult", "sum"),
                       avg_planned_rr=("planned_rr", "mean"),
                       avg_pts=("pnl_pts", "mean"),
                       total_pnl=("pnl", "sum"))
                  .round(3))


if __name__ == "__main__":
    df = load_bars(DATA_PATH)

    # Two ways to skip the first trade of the day:
    #   take_trade_numbers=(2,)  : first trade is a paper trade that still blocks, take the second
    #   skip_first_signals=1     : first signal is ignored completely, take the next one
    # max_trades_per_day=1 keeps it to one real trade per day.
    ev, trades = run_fair_price_backtest(df, pp=5, start_date="2023-01-01", end_date="2026-12-31",
                                         skip_first_signals=1, max_trades_per_day=1)
    
    #trades = trades[trades["bracket"] == ">75"]

    ev.to_csv("fp_bos_events.csv", index=False)
    trades.to_csv("fp_bos_trades.csv", index=False)       # all trades; 'taken' marks the real ones

    print(ev["trade_status"].value_counts())
    if (not trades.empty):
        print("\n=== every trade by trade of the day (real and paper) ===")
        print(summary(trades, "trade_of_day"))

        real = trades[trades["taken"]].copy()
        real["all"] = "All"
        print(f"\n######## REAL TRADES ONLY: {len(real)} ########")
        for by in ["all", "bracket", "side", "structure", "exit_reason"]:
            print(f"\n=== {by} ===")
            print(summary(real, by))
        print("\n=== daily equity, real trades (last rows) ===")
        print(daily_equity(real).tail())