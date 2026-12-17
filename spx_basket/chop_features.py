"""
chop_features.py

Adds "is the market trending or chopping?" measures to a BOS events table, using only bars
up to and including each event bar (no lookahead).

Inputs
  df : 1-minute bars (open, high, low, close, volume), DatetimeIndex in New York time.
       Must be the SAME bars the events were detected on, so ev["bar_pos"] lines up.
  ev : events table from detect_bos (needs time, bar_pos, direction, level, stop_ref, close, structure).

Columns added
  er_30       efficiency ratio over the last ER_BARS bars, same day only:
              |close now - close ER_BARS ago| / sum of |minute-to-minute moves|.
              ~1 = clean trend, ~0 = sideways chop.
  flips_60    number of CHoCH events (bull or bear) in the FLIP_MINUTES before this event,
              same day, not counting this event. More flips = more chop.
  break_atr   how far the BOS candle closed past the broken level, in ATR:
              (close - level) x direction / ATR.  Small = barely broke.
  depth_atr   size of the structure: |level - stop_ref| / ATR. Small = shallow swings.
  atr         the ATR used above (Wilder ATR_LEN, seeded with a simple average).

Relative-volume family. All compare against the same baseline: the mean and standard deviation
of volume for the SAME minute of the day over the previous RVOL_DAYS days (today excluded).
  rvol_tod      volume / mean. 1.0 = normal for that time of day. Noisy: one bar only.
  rvol_z        (volume - mean) / sd. Same bar, but scaled by how variable that minute usually
                is, so 09:31 and 12:15 are judged on the same footing.
  rvol_w15      sum of volume over the last RVOL_WINDOW bars / sum of their means.
                Ratio of sums, not mean of ratios, so one tiny denominator can't dominate.
  rvol_z15      (sum of volume - sum of means) / sqrt(sum of variances) over the same window.
  rvol_max3     highest single-bar rvol_tod in the last RVOL_MAX_BARS bars. Catches a spike a
                few bars before the event. Biased upward, so keep the window short.
  rvol_win_bars how many bars the window measures actually used (< RVOL_WINDOW early in the
                session, since windows never cross the day boundary).

The RVOL_WINDOW measures have a much tighter spread than rvol_tod, so the 1.8 cutoff does NOT
carry over. Set each one's cutoff by percentile on the training years (e.g. the top 20%).

Usage
  ev = add_chop_features(ev, df)
  # copy the columns onto your trades (e.g. by event time), then on 2020-2023:
  print(feature_table(trades, "er_30"))
"""

import numpy as np
import pandas as pd

ER_BARS = 30
ER_MIN_BARS = 10          # early in the day, use at least this many bars (else NaN)
FLIP_MINUTES = 60
ATR_LEN = 14
RVOL_DAYS = 20
RVOL_WINDOW = 15          # bars in the windowed relative-volume measures
RVOL_MAX_BARS = 3         # bars in the trailing-max measure
RVOL_MIN_WIN = 5          # fewest bars a window may use (early in the session)


# ────────────────────────────────────────────
#  BAR-LEVEL MEASURES
# ────────────────────────────────────────────
def wilder_atr(df, n=ATR_LEN):
    """
    Wilder ATR (RMA of true range), seeded with the simple average of the first n true ranges.
    The first bar of each day uses high - low only, so overnight gaps (or missing days in the data,
    e.g. a file with only expiration days) don't inflate the ATR at the open.
    """
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    prev_c = np.concatenate(([np.nan], c[:-1]))
    day = pd.Index(df.index.date)
    new_day = np.concatenate(([True], (day[1:] != day[:-1])))
    prev_c[new_day] = np.nan
    tr = np.nanmax(np.vstack([(h - l), np.abs(h - prev_c), np.abs(l - prev_c)]), axis=0)

    atr = np.full(len(tr), np.nan)
    if (len(tr) < n):
        return atr
    atr[n - 1] = np.mean(tr[:n])
    for i in range(n, len(tr)):
        atr[i] = (((atr[i - 1] * (n - 1)) + tr[i]) / n)
    return atr


def efficiency_ratio(df, n=ER_BARS, min_bars=ER_MIN_BARS):
    """Per bar, within the same calendar day only."""
    c = df["close"]
    day = df.index.date
    step = c.diff().abs()
    step[pd.Series(day, index=df.index).ne(pd.Series(day, index=df.index).shift())] = np.nan   # no cross-day step

    out = pd.Series(np.nan, index=df.index)
    for d, idx in pd.Series(np.arange(len(df)), index=df.index).groupby(day):
        pos = idx.to_numpy()
        cc = c.iloc[pos].to_numpy()
        ss = step.iloc[pos].to_numpy(copy=True)
        ss[0] = 0.0
        csum = np.cumsum(ss)
        for k in range(len(pos)):
            back = min(n, k)
            if (back < min_bars):
                continue
            path = (csum[k] - csum[k - back])
            if (path > 0):
                out.iloc[pos[k]] = (abs(cc[k] - cc[k - back]) / path)
    return out


def volume_baseline(df, days=RVOL_DAYS):
    """
    Per bar: the mean and standard deviation of volume for the SAME minute of the day over the
    previous `days` days. Today is excluded (.shift(1) on the per-minute series), so nothing
    here uses information from the bar itself or later.
    """
    v = df["volume"].astype(float)
    key = pd.DataFrame({"date": df.index.date,
                        "minute": ((df.index.hour * 60) + df.index.minute),
                        "vol": v.to_numpy()})
    wide = key.pivot_table(index="date", columns="minute", values="vol", aggfunc="sum")
    min_p = max(5, (days // 2))
    roll = wide.rolling(days, min_periods=min_p)
    mean_w = roll.mean().shift(1)                       # previous days only
    sd_w = roll.std().shift(1)

    look = (mean_w.stack().rename("mean_vol").reset_index()
            .merge(sd_w.stack().rename("sd_vol").reset_index(), on=["date", "minute"], how="outer"))
    key = key.merge(look, on=["date", "minute"], how="left")
    return (pd.Series(key["mean_vol"].to_numpy(), index=df.index),
            pd.Series(key["sd_vol"].to_numpy(), index=df.index))


def relative_volume_tod(df, days=RVOL_DAYS):
    """Bar volume / average volume of the same minute over the previous `days` days."""
    mean_v, _ = volume_baseline(df, days)
    return (df["volume"].astype(float) / mean_v)


def rvol_variants(df, days=RVOL_DAYS, win=RVOL_WINDOW, max_bars=RVOL_MAX_BARS, min_win=RVOL_MIN_WIN):
    """
    All the relative-volume measures, as columns on df's index. Every rolling window is taken
    within one day, so none of them reaches back past the session open.
    """
    mean_v, sd_v = volume_baseline(df, days)
    vol = df["volume"].astype(float)
    day = pd.Series(df.index.date, index=df.index)

    def roll_day(s, n, how, min_periods):
        r = s.groupby(day).rolling(n, min_periods=min_periods)
        out = getattr(r, how)().reset_index(level=0, drop=True)
        return out.reindex(s.index)        # keep the original bar order

    out = pd.DataFrame(index=df.index)
    out["rvol_tod"] = (vol / mean_v)
    out["rvol_z"] = ((vol - mean_v) / sd_v)

    sum_vol = roll_day(vol, win, "sum", min_win)
    sum_mean = roll_day(mean_v, win, "sum", min_win)
    sum_var = roll_day((sd_v ** 2), win, "sum", min_win)

    out[f"rvol_w{win}"] = (sum_vol / sum_mean)
    out[f"rvol_z{win}"] = ((sum_vol - sum_mean) / np.sqrt(sum_var))
    out[f"rvol_max{max_bars}"] = roll_day(out["rvol_tod"], max_bars, "max", max_bars)
    out["rvol_win_bars"] = roll_day(vol.notna().astype(float), win, "sum", min_win)
    return out


# ────────────────────────────────────────────
#  EVENT-LEVEL FEATURES
# ────────────────────────────────────────────
def add_chop_features(ev, df):
    ev = ev.copy()
    pos = ev["bar_pos"].to_numpy()

    atr = wilder_atr(df)
    er = efficiency_ratio(df).to_numpy()
    rv = rvol_variants(df)

    ev["atr"] = atr[pos]
    ev["er_30"] = er[pos]
    for col in rv.columns:
        ev[col] = rv[col].to_numpy()[pos]
    ev["break_atr"] = (((ev["close"] - ev["level"]) * ev["direction"]) / ev["atr"])
    ev["depth_atr"] = ((ev["level"] - ev["stop_ref"]).abs() / ev["atr"])

    # CHoCH events in the previous FLIP_MINUTES, same day, excluding this event
    times = pd.DatetimeIndex(ev["time"])
    choch_times = times[(ev["structure"] == "CHoCH").to_numpy()].sort_values()

    # window starts FLIP_MINUTES before this event, but never before this day's first minute
    win_start = (times - pd.Timedelta(minutes=FLIP_MINUTES))
    day_start = times.normalize()
    start = pd.DatetimeIndex(np.where((win_start > day_start), win_start, day_start))

    lo = choch_times.searchsorted(start, side="left")
    hi = choch_times.searchsorted(times, side="left")     # strictly before this event's bar time
    ev["flips_60"] = (hi - lo)
    return ev


# ────────────────────────────────────────────
#  ANALYSIS HELPER
# ────────────────────────────────────────────
def feature_table(trades, col, q=5, net_col=None):
    """Trades split into q equal-size groups of `col`: count, total and average net, win rate."""
    t = trades.copy()
    if (net_col is None):
        t["_net"] = (t["pnl"] - t["fees"]) if ("fees" in t.columns) else t["pnl"]
        net_col = "_net"
    groups = pd.qcut(t[col], q, duplicates="drop")
    return (t.groupby(groups, observed=True)
             .agg(trades=(net_col, "size"),
                  net=(net_col, "sum"),
                  avg=(net_col, "mean"),
                  win_rate=(net_col, lambda x: (x > 0).mean()))
             .round(3))