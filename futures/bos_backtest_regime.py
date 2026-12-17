"""
bos_backtest.py

Python backtest of the SMC_Casper "Minor BoS" Pine indicator.

Translated logic (confirmed levels only, the part of the script that drives BOS):
  - ta.pivothigh / ta.pivotlow with pp = 5 left and right bars
  - Minor_HighLevel / Minor_LowLevel update when a pivot confirms (pp bars after the pivot)
  - bullBos = Minor_HighLevel < close and LockBreak_m != Minor_HighIndex
  - bearBos = Minor_LowLevel  > close and LockBreak_m != Minor_LowIndex
  - One shared LockBreak_m for both sides, bull checked before bear, same as Pine

The "live / candidate" orange lines in the Pine script are drawing-only and do not
affect the BOS triggers, so they are not translated.

Timeframes:
  - The data file is 1-minute bars. TIMEFRAME builds N-minute bars from it
    (open first, high max, low min, close last, volume summed), stamped at bar open.
    Bars are aligned to midnight ET, so 2/3/5/10/15-minute bars all start at 09:30.
  - RUN_SWEEP = True runs every timeframe in SWEEP_TIMEFRAMES and prints one
    comparison table; False runs TIMEFRAME alone with the full summary.

Trade model:
  - Signal on the close of the BOS bar, entry at the next bar's open
  - New entries only inside the NY session entry window, and only on a bar that
    starts before the flatten bar
  - Stop at the opposite confirmed structure level at signal time
    (bull BOS -> current Minor_LowLevel, bear BOS -> current Minor_HighLevel)
  - Target = RR x risk
  - Flat at the close of the last bar that ends by EXIT_BY, one position at a time
    (1m: the 15:59 bar, 15m: the 15:45 bar, when EXIT_BY = 16:00)
  - If stop and target are both touched in the same N-minute bar, the 1-minute bars
    inside it decide which came first. If both are touched in the same 1-minute
    bar, the stop is assumed first.
  - TRADE_START_DATE / TRADE_END_DATE limit which entries are taken. Structure is
    still built from the whole file so levels and streaks are warmed up.

Structure tracking on every BOS event:
  - side          : Bull / Bear
  - prev_direction: direction of the previous BOS (0 for the first one)
  - streak        : count of same-direction BOS in a row, including this one
  - prior_run     : length of the opposite-direction run that came before this run
  - structure     : "Continuation" (same as previous BOS) or "CHoCH" (flipped)

High-volume candle filter (from the VSC "Volume Strength Candles" indicator):
  - avrg = sma(volume, 13)
  - hi-vol bull candle: volume > avrg * 1.5 and close > open   (colu1, dark green)
  - hi-vol bear candle: volume > avrg * 1.5 and close < open   (cold1, maroon)
  - Range checked: pivot bar of the broken level through the BOS bar, inclusive
  - hv_agrees is True when the LATEST hi-vol candle in that range matches the
    BOS direction (False if it disagrees or there is no hi-vol candle at all)
  - REQUIRE_HV_AGREE = True skips any trade where hv_agrees is False
  - HV_AVG_RTH_ONLY = True builds the volume average from session bars only, and
    only session bars can be hi-vol (keeps quiet overnight bars from making the
    open look like high volume)
"""

import numpy as np
import pandas as pd

# ────────────────────────────────────────────
#  CONFIG
# ────────────────────────────────────────────
INSTRUMENT = "NQ"                  # added to output file names so markets don't overwrite each other
DATA_PATH = r"D:\stock_data\futures\NQ.parquet"
TIME_COL = "quote_datetime"        # not used by the parquet loader (time is the index)
DATA_IS_UTC = False                # True for Databento files: converts UTC times to New York
LABEL_IS_CLOSE = False             # True if bars are stamped at close time (NinjaTrader exports)

TIMEFRAME = 5                      # minutes, used when RUN_SWEEP is False
RUN_SWEEP = True                   # True: run every timeframe below and compare
SWEEP_TIMEFRAMES = [1, 2, 3, 5, 10, 15]

PP = 5                             # pivot left/right bars (pp in Pine)
SHOW_BULL = True                   # showBull
SHOW_BEAR = True                   # showBear

SESSION_START = "09:30"            # NY session (ET)
SESSION_END = "16:00"
ENTRY_START = "09:30"              # first bar time an entry may fill
ENTRY_END = "15:45"                # last bar time an entry may fill
EXIT_BY = "16:00"                  # flat at the close of the last bar ending by this time

TRADE_START_DATE = "2016-01-01"    # None for no limit
TRADE_END_DATE = None              # e.g. "2024-12-31" to keep a holdout period unseen

# False: pivots/BOS are built from every bar in the file (like an ETH chart),
#        trades are still only taken in the session.
# True : bars outside the session are dropped first (like an RTH-only chart).
RTH_ONLY_STRUCTURE = False

RR = 2.0                           # target as a multiple of risk
STREAK_CAP = 5                     # streaks >= this are grouped as "5+" in the summary

# Regime columns (tagging only, they never change which trades are taken).
# Built from daily bars of completed trading days BEFORE the trade's day.
# A trading day runs 18:00 ET to 17:00 ET (CME), so evening bars belong to the next day.
REGIME_PP = 5                      # pivot bars for the daily BOS (same logic as the intraday BOS)
REGIME_MA = 50                     # prior day's close vs this many-day simple average
REGIME_HTF_MIN = 240               # intraday higher timeframe for a second BOS regime (240 = 4 hour)
                                   # bars start at 18:00 ET like TradingView futures (18, 22, 2, 6, 10, 14)

VOL_LENGTH = 13                    # VSC length (sma of volume)
VOL_HI_MULT = 1.5                  # hi-vol when volume > avrg * this
REQUIRE_HV_AGREE = False           # True: only trade when the latest hi-vol candle agrees
HV_AVG_RTH_ONLY = False            # True: volume average from session bars only

EVENTS_OUT = "onepos_{inst}_events_{tf}m.csv"
TRADES_OUT = "onepos_{inst}_trades_{tf}m.csv"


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


def to_ns(index):
    return index.to_numpy(dtype="datetime64[ns]").astype(np.int64)


# ────────────────────────────────────────────
#  DATA
# ────────────────────────────────────────────
def load_bars(path):
    df = pd.read_parquet(path)
    df.columns = [c.strip().lower() for c in df.columns]

    df = df[["open", "high", "low", "close", "volume"]].sort_index()
    return df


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


def filter_session(df):
    return df[session_mask(df.index)]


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
#  HI-VOLUME CANDLES  (VSC vold1 / volu1)
# ────────────────────────────────────────────
def hi_vol_direction(df):
    """
    +1 = volu1 (volume > avrg*1.5 and close > open)
    -1 = vold1 (volume > avrg*1.5 and close < open)
     0 = anything else (including bars where avrg is na,
         and doji bars where close == open, which VSC leaves uncolored)
    """
    vol = df["volume"]
    if HV_AVG_RTH_ONLY:
        rth = session_mask(df.index)
        avrg = vol[rth].rolling(VOL_LENGTH).mean().reindex(df.index)
    else:
        avrg = vol.rolling(VOL_LENGTH).mean()

    hi = (vol > (avrg * VOL_HI_MULT))
    up = (df["close"] > df["open"])
    dn = (df["close"] < df["open"])
    hv = np.where((hi & up), 1, np.where((hi & dn), -1, 0))
    return hv.astype(int)


def hv_in_range(hv, start, end):
    """
    Look at bars start..end inclusive.
    Returns (count of hi-vol candles, direction of the latest one, its position).
    Direction 0 and position -1 when there are none.
    """
    seg = hv[start:(end + 1)]
    hits = np.flatnonzero(seg != 0)
    if (len(hits) == 0):
        return 0, 0, -1
    last = hits[-1]
    return len(hits), int(seg[last]), (start + last)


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

        if (bull_bos and SHOW_BULL):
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

        if (bear_bos and SHOW_BEAR):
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

    # hi-vol candles from the pivot bar of the broken level through the BOS bar
    hv = hi_vol_direction(df)
    hv_rows = [hv_in_range(hv, p, b)
               for p, b in zip(ev["pivot_pos"].to_numpy(), ev["bar_pos"].to_numpy())]
    ev["hv_count"] = [r[0] for r in hv_rows]
    ev["hv_latest_dir"] = [r[1] for r in hv_rows]
    hv_pos = np.array([r[2] for r in hv_rows])
    ev["hv_latest_time"] = pd.Series(df.index[np.clip(hv_pos, 0, None)]).where((hv_pos >= 0)).to_numpy()
    ev["hv_agrees"] = (ev["hv_latest_dir"] == ev["direction"])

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


# ────────────────────────────────────────────
#  SAME-BAR STOP / TARGET RESOLUTION
# ────────────────────────────────────────────
def make_resolver(df_tf, df1, minutes):
    """
    For an N-minute bar that touches both stop and target, walk the 1-minute bars
    inside it and return whichever was hit first. Returns None on 1-minute bars.
    """
    if (minutes == 1):
        return None

    t1 = to_ns(df1.index)
    starts = to_ns(df_tf.index)
    ends = (starts + (minutes * 60 * 1_000_000_000))
    lo = np.searchsorted(t1, starts, side="left")
    hi = np.searchsorted(t1, ends, side="left")
    o1 = df1["open"].to_numpy()
    h1 = df1["high"].to_numpy()
    l1 = df1["low"].to_numpy()

    def resolve(j, direction, stop, target, is_entry_bar):
        for k in range(lo[j], hi[j]):
            first = (is_entry_bar and (k == lo[j]))
            if (direction == 1):
                if (l1[k] <= stop):
                    return "stop", (stop if first else min(o1[k], stop))
                if (h1[k] >= target):
                    return "target", target
            else:
                if (h1[k] >= stop):
                    return "stop", (stop if first else max(o1[k], stop))
                if (l1[k] <= target):
                    return "target", target
        return "stop", stop

    return resolve


# ────────────────────────────────────────────
#  TRADES
# ────────────────────────────────────────────
def walk_trade(entry_pos, direction, stop, target, o, h, l, c, mins, dates,
               flatten_start, resolve):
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

        if (hit_stop and hit_target and (resolve is not None)):
            reason, fill = resolve(j, direction, stop, target, (j == entry_pos))
            return j, fill, reason
        if hit_stop:
            return j, stop_fill, "stop"
        if hit_target:
            return j, target, "target"
        if (mins[j] >= flatten_start):
            return j, c[j], "eod"
        j += 1

    return (n - 1), c[n - 1], "end_of_data"


def run_trades(df, ev, minutes, resolve):
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    l = df["low"].to_numpy()
    c = df["close"].to_numpy()
    mins = minutes_of_day(df.index)
    dates = df.index.date
    n = len(df)

    entry_start = to_minutes(ENTRY_START)
    entry_end = to_minutes(ENTRY_END)
    # start time of the last bar that ends by EXIT_BY
    flatten_start = (((to_minutes(EXIT_BY) // minutes) * minutes) - minutes)

    date_start = pd.Timestamp(TRADE_START_DATE).date() if TRADE_START_DATE else None
    date_end = pd.Timestamp(TRADE_END_DATE).date() if TRADE_END_DATE else None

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
        if (((date_start is not None) and (dates[entry_pos] < date_start))
                or ((date_end is not None) and (dates[entry_pos] > date_end))):
            status.append("outside_date_range")
            continue
        if ((dates[entry_pos] != dates[sig])
                or (mins[entry_pos] < entry_start)
                or (mins[entry_pos] > entry_end)
                or (mins[entry_pos] >= flatten_start)):
            status.append("outside_entry_window")
            continue
        if (entry_pos <= last_exit_pos):
            status.append("in_position")
            continue
        if np.isnan(e.stop_ref):
            status.append("no_stop_level")
            continue
        if (REQUIRE_HV_AGREE and (not e.hv_agrees)):
            status.append("hv_filtered")
            continue

        direction = e.direction
        entry = o[entry_pos]
        stop = e.stop_ref
        risk = ((entry - stop) * direction)
        if (risk <= 0):
            status.append("invalid_risk")
            continue

        target = (entry + (direction * RR * risk))
        exit_pos, exit_price, reason = walk_trade(entry_pos, direction, stop, target,
                                                  o, h, l, c, mins, dates,
                                                  flatten_start, resolve)
        last_exit_pos = exit_pos
        pnl_pts = ((exit_price - entry) * direction)

        trades.append({
            "signal_time": e.time,
            "entry_time": df.index[entry_pos],
            "exit_time": df.index[exit_pos],
            "side": e.side,
            "structure": e.structure,
            "streak": e.streak,
            "prior_run": e.prior_run,
            "bos_level": e.level,
            "signal_volume": e.volume,
            "hv_count": e.hv_count,
            "hv_latest_dir": e.hv_latest_dir,
            "hv_latest_time": e.hv_latest_time,
            "hv_agrees": e.hv_agrees,
            "entry": entry,
            "stop": stop,
            "target": target,
            "risk_pts": risk,
            "exit": exit_price,
            "exit_reason": reason,
            "pnl_pts": pnl_pts,
            "r_mult": (pnl_pts / risk),
        })
        status.append("traded")

    ev = ev.copy()
    ev["trade_status"] = status
    return pd.DataFrame(trades), ev


# ────────────────────────────────────────────
#  REGIME (daily, prior completed days only)
# ────────────────────────────────────────────
def trading_day(index):
    """CME trading day: bars from 18:00 ET belong to the next calendar day."""
    return (pd.DatetimeIndex(index) + pd.Timedelta(hours=6)).normalize()


def daily_bars(df1):
    day = trading_day(df1.index)
    daily = df1.groupby(day).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    daily.index.name = None
    return daily


def build_regime(df1):
    """
    One row per trading day D with the regime known before D opens:
      regime_day_bos : direction of the last daily BOS on a day before D (Bull / Bear / None)
      regime_ma      : prior day's close vs its REGIME_MA-day average (Above / Below / None)
      regime_prev_day: prior day's close vs the close the day before it (Up / Down / None)
    """
    daily = daily_bars(df1)
    reg = pd.DataFrame(index=daily.index)

    # daily BOS, same logic as the intraday BOS; known at the close of the day it fires
    ev = detect_bos(daily, REGIME_PP)
    bos_dir = pd.Series(0, index=daily.index, dtype=int)
    if (not ev.empty):
        last = ev.groupby("bar_pos")["direction"].last()   # both on one day: the later (bear) one wins
        bos_dir.iloc[last.index.to_numpy()] = last.to_numpy()
    bos_dir = bos_dir.replace(0, np.nan).ffill()

    sma = daily["close"].rolling(REGIME_MA).mean()
    above = np.where(sma.isna(), np.nan, (daily["close"] > sma).astype(float))

    # shift by one day: day D only sees what was known at the close of day D-1
    reg["regime_day_bos"] = bos_dir.shift(1).map({1.0: "Bull", -1.0: "Bear"}).fillna("None")
    reg["regime_ma"] = pd.Series(above, index=daily.index).shift(1).map({1.0: "Above", 0.0: "Below"}).fillna("None")

    chg = daily["close"].diff()
    up = np.where(chg.isna(), np.nan, (chg > 0).astype(float))
    reg["regime_prev_day"] = pd.Series(up, index=daily.index).shift(1).map({1.0: "Up", 0.0: "Down"}).fillna("None")
    return reg


def add_regime(trades, reg):
    if trades.empty:
        return trades
    day = trading_day(pd.DatetimeIndex(trades["entry_time"]))
    r = reg.reindex(day)
    trades = trades.copy()
    trades["regime_day_bos"] = r["regime_day_bos"].fillna("None").to_numpy()
    trades["regime_ma"] = r["regime_ma"].fillna("None").to_numpy()
    trades["regime_prev_day"] = r["regime_prev_day"].fillna("None").to_numpy()
    return trades


def build_htf_regime(df1, minutes):
    """
    BOS direction on an intraday higher timeframe (e.g. 4 hour), same pivot/BOS logic.
    Returns a Series of +1/-1 indexed by the time each BOS became known:
    the CLOSE of the higher-timeframe bar it fired on.
    """
    off = ((18 * 60) % minutes)
    bars = df1.resample(f"{minutes}min", label="left", closed="left", offset=f"{off}min").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open"])

    ev = detect_bos(bars, REGIME_PP)
    if ev.empty:
        return pd.Series(dtype=float)
    last = ev.groupby("bar_pos")["direction"].last()   # both on one bar: the later (bear) one wins
    known = (bars.index[last.index.to_numpy()] + pd.Timedelta(minutes=minutes))
    return pd.Series(last.to_numpy(), index=known).sort_index()


def add_htf_regime(trades, htf):
    """Latest higher-timeframe BOS that was known at or before the trade's entry time."""
    if trades.empty:
        return trades
    trades = trades.copy()
    if htf.empty:
        trades["regime_htf_bos"] = "None"
        return trades
    t = pd.DatetimeIndex(trades["entry_time"])
    pos = (htf.index.searchsorted(t, side="right") - 1)
    vals = np.where((pos >= 0), htf.to_numpy()[np.clip(pos, 0, None)], 0)
    trades["regime_htf_bos"] = pd.Series(vals).map({1: "Bull", -1: "Bear"}).fillna("None").to_numpy()
    return trades


REGIME_COLS = [
    ("regime_htf_bos", f"{REGIME_HTF_MIN // 60}h BOS regime"),
    ("regime_day_bos", "daily BOS regime"),
    ("regime_prev_day", "prior day up/down"),
    ("regime_ma", f"prior close vs {REGIME_MA}-day average"),
]

TRADE_GROUPS = {
    "Bull Continuation": (lambda t: t[((t["side"] == "Bull") & (t["structure"] == "Continuation"))]),
    "Bull CHoCH": (lambda t: t[((t["side"] == "Bull") & (t["structure"] == "CHoCH"))]),
    "Bear Continuation": (lambda t: t[((t["side"] == "Bear") & (t["structure"] == "Continuation"))]),
    "Bear CHoCH": (lambda t: t[((t["side"] == "Bear") & (t["structure"] == "CHoCH"))]),
}


# ────────────────────────────────────────────
#  SUMMARY
# ────────────────────────────────────────────
def add_derived(trades):
    t = trades.copy()
    t["win"] = (t["r_mult"] > 0)
    t["all"] = "All"
    t["streak_bucket"] = np.where((t["streak"] >= STREAK_CAP), f"{STREAK_CAP}+",
                                  t["streak"].astype(str))
    t["hv_state"] = np.where((t["hv_latest_dir"] == 0), "None",
                             np.where(t["hv_agrees"], "Agrees", "Disagrees"))
    return t


def stats(t, by):
    return t.groupby(by).agg(
        trades=("r_mult", "size"),
        win_rate=("win", "mean"),
        avg_r=("r_mult", "mean"),
        total_r=("r_mult", "sum"),
        avg_risk_pts=("risk_pts", "mean"),
        avg_pts=("pnl_pts", "mean"),
        total_pts=("pnl_pts", "sum"),
    ).round(3)


def summarize(trades):
    if trades.empty:
        print("No trades.")
        return

    t = add_derived(trades)

    print("\n=== Overall ===")
    print(stats(t, "all"))
    print("\n=== By side ===")
    print(stats(t, "side"))
    print("\n=== Continuation vs CHoCH ===")
    print(stats(t, "structure"))
    print("\n=== Side x structure ===")
    print(stats(t, ["side", "structure"]))
    print("\n=== Side x streak (same-direction BOS in a row) ===")
    print(stats(t, ["side", "streak_bucket"]))
    print("\n=== Latest hi-vol candle vs trade direction ===")
    print(stats(t, "hv_state"))
    print("\n=== Structure x hi-vol ===")
    print(stats(t, ["structure", "hv_state"]))
    for name, pick in TRADE_GROUPS.items():
        g = pick(t)
        if g.empty:
            continue
        for col, label in REGIME_COLS:
            print(f"\n=== {name} x {label} ===")
            print(stats(g, col))
    print("\n=== Exit reasons ===")
    print(t["exit_reason"].value_counts())


def compare_timeframes(results):
    """results: list of (minutes, trades). One table per group, one row per timeframe."""
    groups = {
        "All": (lambda t: t),
        "Bull": (lambda t: t[(t["side"] == "Bull")]),
        "Bull Continuation": (lambda t: t[((t["side"] == "Bull") & (t["structure"] == "Continuation"))]),
        "Bull CHoCH": (lambda t: t[((t["side"] == "Bull") & (t["structure"] == "CHoCH"))]),
        "Bear": (lambda t: t[(t["side"] == "Bear")]),
        "Bear Continuation": TRADE_GROUPS["Bear Continuation"],
        "Bear CHoCH": TRADE_GROUPS["Bear CHoCH"],
    }

    for name, pick in groups.items():
        rows = []
        for minutes, trades in results:
            if trades.empty:
                continue
            g = pick(add_derived(trades))
            if g.empty:
                continue
            g = g.assign(timeframe=f"{minutes}m")
            rows.append(stats(g, "timeframe"))
        if rows:
            print(f"\n=== {name} by timeframe ===")
            print(pd.concat(rows))

    # regime splits, one row per timeframe x regime, for each bull/bear group
    for name, pick in TRADE_GROUPS.items():
        for col, label in REGIME_COLS:
            rows = []
            for minutes, trades in results:
                if trades.empty:
                    continue
                g = pick(add_derived(trades))
                if g.empty:
                    continue
                g = g.assign(timeframe=f"{minutes}m")
                rows.append(stats(g, ["timeframe", col]))
            if rows:
                print(f"\n=== {name} by timeframe x {label} ===")
                print(pd.concat(rows))


# ────────────────────────────────────────────
#  MAIN
# ────────────────────────────────────────────
def run_one(df1, minutes, reg, htf):
    df = resample_bars(df1, minutes)
    if RTH_ONLY_STRUCTURE:
        df = filter_session(df)

    ev = detect_bos(df, PP)
    if ev.empty:
        return pd.DataFrame(), ev

    ev = add_structure_columns(ev)
    resolve = make_resolver(df, df1, minutes)
    trades, ev = run_trades(df, ev, minutes, resolve)
    trades = add_regime(trades, reg)
    trades = add_htf_regime(trades, htf)

    ev.to_csv(EVENTS_OUT.format(inst=INSTRUMENT, tf=minutes), index=False)
    trades.to_csv(TRADES_OUT.format(inst=INSTRUMENT, tf=minutes), index=False)
    return trades, ev


def main():
    df1 = load_bars(DATA_PATH)
    reg = build_regime(df1)
    htf = build_htf_regime(df1, REGIME_HTF_MIN)

    if RUN_SWEEP:
        results = []
        for minutes in SWEEP_TIMEFRAMES:
            trades, ev = run_one(df1, minutes, reg, htf)
            print(f"{minutes}m: {len(trades)} trades")
            results.append((minutes, trades))
        compare_timeframes(results)
        print(f"\nSaved onepos_{INSTRUMENT}_events_<tf>m.csv and onepos_{INSTRUMENT}_trades_<tf>m.csv for each timeframe")
        return

    trades, ev = run_one(df1, TIMEFRAME, reg, htf)
    if ev.empty:
        print("No BOS events found.")
        return

    print(f"=== {TIMEFRAME}m: BOS events -> trades ===")
    print(ev["trade_status"].value_counts())
    print("\n=== BOS events by side x structure (all events, in session) ===")
    print(ev[ev["in_session"]].groupby(["side", "structure"]).size())

    summarize(trades)
    print(f"\nSaved {EVENTS_OUT.format(inst=INSTRUMENT, tf=TIMEFRAME)} and {TRADES_OUT.format(inst=INSTRUMENT, tf=TIMEFRAME)}")


if __name__ == "__main__":
    main()