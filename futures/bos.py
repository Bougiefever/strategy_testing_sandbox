"""
Python translation of "SMC_Casper - Minor BoS" (Pine Script v5).

Chart/plotting logic (lines, labels, colors) is intentionally omitted —
this only detects Break of Structure (BoS) events and reports the
trigger bar/time and the price level that was broken.

Usage:
    import pandas as pd
    from minor_bos import detect_minor_bos

    df = pd.DataFrame(...)  # columns: high, low, close; sorted oldest -> newest
    events = detect_minor_bos(df, pp=5)
    for e in events:
        print(e)
"""

import numpy as np
import pandas as pd


def find_pivots(high: pd.Series, low: pd.Series, pp: int = 5):
    """
    Replicates Pine's ta.pivothigh(high, pp, pp) / ta.pivotlow(low, pp, pp).

    A pivot high at bar j requires j to hold the unique highest value in the
    window [j-pp, j+pp]; a pivot low requires the unique lowest value in that
    same window for `low`. In Pine, this can only be *known* once `pp` bars
    after j have printed — so the returned boolean arrays mark True at index
    (j + pp), i.e. the bar on which the pivot becomes confirmed/usable, not
    the pivot bar itself.

    Returns
    -------
    (is_pivot_high_confirmed, is_pivot_low_confirmed): tuple of np.ndarray[bool]
        Same length as `high`/`low`. True at position i means "a pivot at
        bar (i - pp) was just confirmed."
    """
    n = len(high)
    h = high.to_numpy()
    l = low.to_numpy()

    is_pivot_high = np.zeros(n, dtype=bool)
    is_pivot_low = np.zeros(n, dtype=bool)

    for j in range(pp, n - pp):
        window_h = h[j - pp: j + pp + 1]
        center_h = h[j]
        if center_h == window_h.max() and np.count_nonzero(window_h == center_h) == 1:
            is_pivot_high[j + pp] = True

        window_l = l[j - pp: j + pp + 1]
        center_l = l[j]
        if center_l == window_l.min() and np.count_nonzero(window_l == center_l) == 1:
            is_pivot_low[j + pp] = True

    return is_pivot_high, is_pivot_low


def detect_minor_bos(df: pd.DataFrame, pp: int = 5):
    """
    Detect Minor Break of Structure events, mirroring the Pine script's
    state machine (Minor_HighLevel/Index, Minor_LowLevel/Index, LockBreak_m).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'high', 'low', 'close' columns, sorted oldest -> newest.
        The DataFrame index (e.g. datetimes) is used for 'trigger_time' /
        'pivot_time' if present; otherwise it falls back to integer position.
    pp : int
        Pivot lookback/lookforward, matches Pine's `pp = 5`.

    Returns
    -------
    list[dict]
        One entry per BoS trigger, in chronological order:
            trigger_index : int        - bar position where BoS fired
            trigger_time  : any        - df.index value at trigger_index
            type          : str        - 'bullish' or 'bearish'
            level         : float      - the swing level that was broken
            pivot_index   : int        - bar position of the swing pivot
            pivot_time    : any        - df.index value at pivot_index
            close         : float      - close price that triggered the break
    """
    high = df['high']
    low = df['low']
    close = df['close']
    n = len(df)

    confirmed_high, confirmed_low = find_pivots(high, low, pp)

    h = high.to_numpy()
    l = low.to_numpy()
    c = close.to_numpy()
    idx = df.index

    minor_high_level = None
    minor_high_index = None
    minor_low_level = None
    minor_low_index = None
    lock_break = None
    internal_trend = "No Trend"  # kept for parity with the original; not returned

    events = []

    for i in range(n):
        j = i - pp  # pivot bar this confirmation (if any) refers to

        if confirmed_high[i]:
            minor_high_level = h[j]
            minor_high_index = j

        if confirmed_low[i]:
            minor_low_level = l[j]
            minor_low_index = j

        # Bullish Minor BoS: close breaks above the last unbroken swing high
        if (minor_high_level is not None
                and c[i] > minor_high_level
                and lock_break != minor_high_index):
            lock_break = minor_high_index
            internal_trend = "Up Trend"
            events.append({
                'trigger_index': i,
                'trigger_time': idx[i],
                'type': 'bullish',
                'level': float(minor_high_level),
                'pivot_index': int(minor_high_index),
                'pivot_time': idx[minor_high_index],
                'close': float(c[i]),
            })

        # Bearish Minor BoS: close breaks below the last unbroken swing low
        if (minor_low_level is not None
                and c[i] < minor_low_level
                and lock_break != minor_low_index):
            lock_break = minor_low_index
            internal_trend = "Down Trend"
            events.append({
                'trigger_index': i,
                'trigger_time': idx[i],
                'type': 'bearish',
                'level': float(minor_low_level),
                'pivot_index': int(minor_low_index),
                'pivot_time': idx[minor_low_index],
                'close': float(c[i]),
            })

    return events


if __name__ == "__main__":
    # Quick smoke test with synthetic data.
    rng = np.random.default_rng(7)
    n = 300
    price = 100 + np.cumsum(rng.normal(0, 1, n))
    high = price + rng.uniform(0.1, 1.0, n)
    low = price - rng.uniform(0.1, 1.0, n)
    close = price + rng.normal(0, 0.3, n)

    dates = pd.date_range("2024-01-01", periods=n, freq="5min")
    df = pd.DataFrame({"high": high, "low": low, "close": close}, index=dates)

    events = detect_minor_bos(df, pp=5)
    print(f"{len(events)} BoS events detected")
    for e in events[:10]:
        print(e)