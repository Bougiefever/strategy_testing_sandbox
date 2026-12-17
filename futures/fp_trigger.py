"""
FBT | Fair Price Engulfings v3 -- Python backtest

Translation of the Pine v6 indicator into a tradeable backtest.

Fair price range : body of the 9:29 NY 1-minute candle (fp_top / fp_bottom).
Trigger          : bearish / bullish engulfing signal (same rules as the Pine script).
Target           : the fair price range.
Session          : signals 09:30-11:29 bars; any open position is flattened at 11:30.

Assumptions not defined by the indicator (change in CONFIG):
  * Entry   = open of the bar after the signal bar (signal only exists on bar close).
  * Stop    = signal candle extreme (high for shorts, low for longs).
  * Target  = nearest edge of the fair price range (fp_top for shorts, fp_bottom for longs).
  * One position at a time; signals while in a trade are ignored.
  * If stop and target are both touched in the same bar, the stop is assumed to fill first.
"""

import numpy as np
import pandas as pd

# =========================== CONFIG ===========================
DATA_FILE = r"D:\stock_data\futures\NQ.parquet"
TIME_COL = "quote_datetime"
DATA_TZ = "America/New_York"   # used only if timestamps in the file are tz-naive
BAR_LABEL = "open"             # "open" = timestamp is bar open (TradingView); "close" = bar close (NinjaTrader)

TZ = "America/New_York"
SESSION_START = "09:30"        # first signal bar (open time)
SESSION_END = "11:30"          # session end; bars with open time < this are in session

MINIMUM_DISTANCE = 50.0        # points beyond fair price
MAXIMUM_WICK_PCT = 20.0        # max signal-side wick (%)
TRADE_BEAR = True
TRADE_BULL = True
 
TARGET_EDGE = "near"           # "near" = closest FP edge, "far" = opposite FP edge
TARGET_FRACTION = 0.5          # fraction of the distance from entry to the FP edge (1.0 = full, 0.5 = halfway)
STOP_MODE = "rr"               # "rr" = stop sized from target via RR_RATIO, "candle" = signal candle extreme
RR_RATIO = 1.5            # reward : risk when STOP_MODE == "rr" (1.0 = 1:1)
POINT_VALUE = 20.0             # NQ = 20, MNQ = 2
COMMISSION_RT = 1.0          # $ per contract round trip
SLIPPAGE_PTS = 0.25            # per side on market fills (entry, stop, time exit)
 
OUTPUT_FILE = "fbt_trades.csv"
# ==============================================================


def load_data(path):
    df = pd.read_parquet(path)
    df.columns = [c.lower() for c in df.columns]
    # t = pd.to_datetime(df[TIME_COL.lower()])
    # if t.dt.tz is None:
    #     t = t.dt.tz_localize(DATA_TZ, ambiguous="NaT", nonexistent="shift_forward")
    # t = t.dt.tz_convert(TZ)
    # if BAR_LABEL == "close":
    #     t = t - pd.Timedelta(minutes=1)   # convert to bar-open labeling to match Pine
    # df.index = t
    df = df[df.index.notna()].sort_index()
    return df[["open", "high", "low", "close"]].astype(float)



def add_signals(df):
    d = df.copy()
    d["date"] = d.index.date
    hhmm = pd.Series(d.index.strftime("%H:%M"), index=d.index)
 
    # --- Fair price: 9:29 candle body, valid only on its own date ---
    is929 = (hhmm == "09:29")
    fp = d.loc[is929, ["date", "open", "close"]].drop_duplicates("date", keep="last").set_index("date")
    d["fp_top"] = d["date"].map(np.maximum(fp["open"], fp["close"]))
    d["fp_bottom"] = d["date"].map(np.minimum(fp["open"], fp["close"]))
    valid_fp = d["fp_top"].notna()
 
    d["in_session"] = ((hhmm >= SESSION_START) & (hhmm < SESSION_END))
 
    # --- Wicks ---
    candle_range = (d["high"] - d["low"])
    rng = candle_range.where(candle_range > 0)          # na when range == 0, like Pine
    lower_wick_pct = ((np.minimum(d["open"], d["close"]) - d["low"]) / rng) * 100.0
    upper_wick_pct = ((d["high"] - np.maximum(d["open"], d["close"])) / rng) * 100.0
 
    # --- Engulfings (previous bar = previous row, same as Pine [1]) ---
    p_open = d["open"].shift(1)
    p_close = d["close"].shift(1)
    p_high = d["high"].shift(1)
    p_low = d["low"].shift(1)
 
    bear_engulfs = ((p_close > p_open) & (d["close"] < d["open"]) & (d["close"] < p_low))
    bull_engulfs = ((p_close < p_open) & (d["close"] > d["open"]) & (d["close"] > p_high))
 
    bear = (d["in_session"] & valid_fp & bear_engulfs
            & (lower_wick_pct < MAXIMUM_WICK_PCT)
            & (d["close"] >= (d["fp_top"] + MINIMUM_DISTANCE)))
    bull = (d["in_session"] & valid_fp & bull_engulfs
            & (upper_wick_pct < MAXIMUM_WICK_PCT)
            & (d["close"] <= (d["fp_bottom"] - MINIMUM_DISTANCE)))
 
    d["bear_signal"] = bear if TRADE_BEAR else False
    d["bull_signal"] = bull if TRADE_BULL else False
    return d
 
 
def run_backtest(d):
    trades = []
    skipped = 0
 
    for day, g in d[d["in_session"]].groupby("date"):
        if g["fp_top"].isna().all():
            continue
 
        times = g.index
        o = g["open"].to_numpy()
        h = g["high"].to_numpy()
        l = g["low"].to_numpy()
        c = g["close"].to_numpy()
        bear = g["bear_signal"].to_numpy(dtype=bool)
        bull = g["bull_signal"].to_numpy(dtype=bool)
        fp_top = g["fp_top"].iloc[0]
        fp_bottom = g["fp_bottom"].iloc[0]
        n = len(g)
 
        i = 0
        while i < (n - 1):            # signal on the last session bar cannot be entered
            if not (bear[i] or bull[i]):
                i += 1
                continue
 
            direction = -1 if bear[i] else 1
            entry_i = i + 1
            entry_raw = o[entry_i]
 
            if direction == -1:
                fp_edge = fp_top if (TARGET_EDGE == "near") else fp_bottom
            else:
                fp_edge = fp_bottom if (TARGET_EDGE == "near") else fp_top
 
            # Distance from entry to the FP edge, positive when the FP is in the trade's favor
            full_dist = (direction * (fp_edge - entry_raw))
            reward = (full_dist * TARGET_FRACTION)
            target = (entry_raw + (direction * reward))
 
            if STOP_MODE == "rr":
                risk = (reward / RR_RATIO)
                stop = (entry_raw - (direction * risk))
            else:
                stop = h[i] if (direction == -1) else l[i]
                risk = (direction * (entry_raw - stop))
 
            if (risk <= 0) or (reward <= 0):  # gapped through stop or target at entry
                skipped += 1
                i += 1
                continue
 
            entry_fill = (entry_raw + (direction * SLIPPAGE_PTS))
            exit_i, exit_px, reason = None, None, None
 
            for j in range(entry_i, n):
                if direction == -1:
                    stop_hit = (h[j] >= stop)
                    tgt_hit = (l[j] <= target)
                    stop_px = max(stop, o[j]) if (j > entry_i) else stop
                else:
                    stop_hit = (l[j] <= stop)
                    tgt_hit = (h[j] >= target)
                    stop_px = min(stop, o[j]) if (j > entry_i) else stop
 
                if stop_hit:
                    exit_i, reason = j, "stop"
                    exit_px = (stop_px - (direction * SLIPPAGE_PTS))
                    break
                if tgt_hit:
                    exit_i, reason = j, "target"
                    exit_px = target                     # limit fill, no slippage
                    break
 
            if exit_i is None:                           # flat at 11:30 (close of 11:29 bar)
                exit_i, reason = (n - 1), "time"
                exit_px = (c[n - 1] - (direction * SLIPPAGE_PTS))
 
            pnl_pts = (direction * (exit_px - entry_fill))
            trades.append({
                "date": day,
                "side": "short" if (direction == -1) else "long",
                "signal_time": times[i],
                "entry_time": times[entry_i],
                "exit_time": times[exit_i],
                "fp_top": fp_top,
                "fp_bottom": fp_bottom,
                "entry": entry_fill,
                "stop": stop,
                "target": target,
                "exit": exit_px,
                "exit_reason": reason,
                "risk_pts": risk,
                "reward_pts": reward,
                "pnl_pts": pnl_pts,
                "r_multiple": (pnl_pts / risk),
                "pnl_usd": ((pnl_pts * POINT_VALUE) - COMMISSION_RT),
            })
 
            # Resume on the exit bar: a signal confirmed at its close may be taken next bar
            i = exit_i if (reason != "time") else n
 
    return pd.DataFrame(trades), skipped
 
 
def summarize(d, t, skipped):
    n_bear = int(d["bear_signal"].sum())
    n_bull = int(d["bull_signal"].sum())
    print(f"Signals: {n_bear} bear, {n_bull} bull | trades taken: {len(t)} | skipped at entry: {skipped}")
    if t.empty:
        print("No trades.")
        return
 
    wins = (t["pnl_pts"] > 0)
    gross_win = t.loc[wins, "pnl_usd"].sum()
    gross_loss = -t.loc[~wins, "pnl_usd"].sum()
    pf = (gross_win / gross_loss) if (gross_loss > 0) else np.inf
    equity = t["pnl_usd"].cumsum()
    max_dd = (equity - equity.cummax()).min()
 
    print(f"Win rate      : {wins.mean() * 100:.1f}%")
    print(f"Total points  : {t['pnl_pts'].sum():.2f}")
    print(f"Avg points    : {t['pnl_pts'].mean():.2f}")
    print(f"Avg R         : {t['r_multiple'].mean():.2f}")
    print(f"Net $         : {t['pnl_usd'].sum():,.2f}")
    print(f"Profit factor : {pf:.2f}")
    print(f"Max DD $      : {max_dd:,.2f}")
    print("\nBy side:")
    print(t.groupby("side")["pnl_pts"].agg(["count", "sum", "mean"]))
    print("\nExit reasons:")
    print(t["exit_reason"].value_counts())
 
 
if __name__ == "__main__":
    df = load_data(DATA_FILE)
    d = add_signals(df)
    trades, skipped = run_backtest(d)
    summarize(d, trades, skipped)
    trades.to_csv(OUTPUT_FILE, index=False)
    print(f"\nTrades written to {OUTPUT_FILE}")