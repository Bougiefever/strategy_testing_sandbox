"""
ST_SqueezePRO -- Python port of the Simpler Trading ThinkScript study.

Original: (c) 2019 Simpler Trading, LLC. This is a functional translation of the
calculation logic; plotting/painting directives are returned as label columns.

Translation notes (these are where naive ports usually go wrong):

  * ThinkScript Inertia(x, n) is the LINEAR REGRESSION ENDPOINT over the last n
    bars -- the value of the least-squares line evaluated at the current bar.
    It is not an SMA/EMA. Equivalent to TA-Lib's LINEARREG.
  * ThinkScript StDev() is the POPULATION standard deviation (ddof=0).
    pandas .std() defaults to ddof=1 and will make your bands slightly too wide.
  * ToS KeltnerChannels defaults to a SIMPLE average of TrueRange, not Wilder's
    smoothing. talib.ATR() uses Wilder's and will NOT reproduce the squeeze dots.
  * ToS computes indicators on partial windows at the start of a series; this
    port emits NaN until the window is full. Expect the first `length` bars to
    disagree with a ToS chart.

Squeeze nomenclature (counterintuitive but matches the original):
    nK_High = 1.0  -> narrowest Keltner  -> tightest/"high" squeeze  (orange)
    nK_Mid  = 1.5  -> standard squeeze                              (red)
    nK_Low  = 2.0  -> loosest                                       (black)
    no squeeze                                                      (green)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- defaults from the ThinkScript ------------------------------------------
NBB = 2.0
LENGTH = 20
NK_HIGH = 1.0
NK_MID = 1.5
NK_LOW = 2.0

# oscillator.DefineColor(...) -> RGB tuples
OSC_COLORS = {
    "Up": (0, 255, 255),            # cyan   -- positive and rising
    "UpDecreasing": (0, 0, 255),    # blue   -- positive and falling
    "Down": (255, 0, 0),            # red    -- negative and falling
    "DownDecreasing": (255, 255, 0),  # yellow -- negative and rising
}

# squeeze.DefineColor(...) -> RGB tuples
SQUEEZE_COLORS = {
    "NoSqueeze": (0, 255, 0),
    "SqueezeLow": (0, 0, 0),
    "SqueezeMid": (255, 0, 0),
    "SqueezeHigh": (255, 165, 0),
}


# --- primitives --------------------------------------------------------------
def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _stdev_pop(s: pd.Series, n: int) -> pd.Series:
    """ThinkScript StDev: population standard deviation."""
    return s.rolling(n, min_periods=n).std(ddof=0)


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """ToS TrueRange(high, close, low) = Max(high, close[1]) - Min(low, close[1])."""
    prev_close = close.shift(1)
    upper = pd.concat([high, prev_close], axis=1).max(axis=1)
    lower = pd.concat([low, prev_close], axis=1).min(axis=1)
    return upper - lower


def linreg_endpoint(series: pd.Series, length: int) -> pd.Series:
    """
    ThinkScript Inertia(series, length): value of the least-squares regression
    line at the most recent bar of each rolling window.

    Vectorized via convolution -- O(n) rather than a rolling polyfit.
    """
    y = np.asarray(series, dtype=float)
    n = int(length)
    if n < 2:
        raise ValueError("length must be >= 2")

    finite = np.isfinite(y)
    y0 = np.where(finite, y, 0.0)

    x = np.arange(n, dtype=float)
    sum_x = x.sum()
    sum_x2 = float((x * x).sum())
    denom = n * sum_x2 - sum_x ** 2

    sum_y = pd.Series(y0).rolling(n, min_periods=n).sum().to_numpy()
    # conv[t] = sum_i i * y[t-n+1+i]  -> weights are x reversed
    sum_xy = np.convolve(y0, x[::-1])[: len(y0)]

    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    out = intercept + slope * (n - 1)

    valid = pd.Series(finite.astype(float)).rolling(n, min_periods=n).sum().to_numpy()
    out[~(valid == n)] = np.nan
    return pd.Series(out, index=series.index, name="oscillator")


# --- main study --------------------------------------------------------------
def st_squeeze_pro(
    df: pd.DataFrame,
    length: int = LENGTH,
    nbb: float = NBB,
    nk_high: float = NK_HIGH,
    nk_mid: float = NK_MID,
    nk_low: float = NK_LOW,
    price_col: str = "close",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> pd.DataFrame:
    """
    Compute the ST_SqueezePRO study.

    Parameters
    ----------
    df : DataFrame with OHLC columns, indexed chronologically (ascending).

    Returns
    -------
    DataFrame indexed like `df` with:
        oscillator          TTM_Squeeze histogram value
        osc_color           'Up' | 'UpDecreasing' | 'Down' | 'DownDecreasing'
        osc_rgb             RGB tuple for the above
        squeeze_state       'high' | 'mid' | 'low' | 'none'
        squeeze_color       'SqueezeHigh' | 'SqueezeMid' | 'SqueezeLow' | 'NoSqueeze'
        squeeze_rgb         RGB tuple for the above
        bb_upper, kc_upper_{high,mid,low}
        delta_{high,mid,low}    BB upper minus Keltner upper (<= 0 means squeeze)
        entered_{high,mid,low}_squeeze / exited_{high,mid,low}_squeeze : bool
        in_squeeze          True if any squeeze level is active
    """
    high = df[high_col].astype(float)
    low = df[low_col].astype(float)
    close = df[close_col].astype(float)
    price = df[price_col].astype(float)

    # --- Bollinger / Keltner ------------------------------------------------
    basis = _sma(close, length)
    bb_upper = basis + nbb * _stdev_pop(close, length)

    tr_avg = _sma(true_range(high, low, close), length)
    kc_upper_high = basis + nk_high * tr_avg
    kc_upper_mid = basis + nk_mid * tr_avg
    kc_upper_low = basis + nk_low * tr_avg

    delta_high = bb_upper - kc_upper_high
    delta_mid = bb_upper - kc_upper_mid
    delta_low = bb_upper - kc_upper_low

    # --- TTM_Squeeze histogram ----------------------------------------------
    donchian_mid = (
        high.rolling(length, min_periods=length).max()
        + low.rolling(length, min_periods=length).min()
    ) / 2.0
    baseline = (donchian_mid + basis) / 2.0
    oscillator = linreg_endpoint(price - baseline, length)

    # --- histogram coloring --------------------------------------------------
    # if osc[1] < osc  -> rising:  >=0 -> Up,           <0 -> DownDecreasing
    # else                        >=0 -> UpDecreasing,  <0 -> Down
    rising = oscillator > oscillator.shift(1)
    non_neg = oscillator >= 0
    osc_color = pd.Series(
        np.select(
            [rising & non_neg, rising & ~non_neg, ~rising & non_neg],
            ["Up", "DownDecreasing", "UpDecreasing"],
            default="Down",
        ),
        index=df.index,
        dtype=object,
    )
    osc_color[oscillator.isna()] = None

    # --- squeeze dot ---------------------------------------------------------
    known = delta_high.notna() & delta_mid.notna() & delta_low.notna()
    squeeze_state = pd.Series(
        np.select(
            [delta_high <= 0, delta_mid <= 0, delta_low <= 0],
            ["high", "mid", "low"],
            default="none",
        ),
        index=df.index,
        dtype=object,
    )
    squeeze_state[~known] = None
    state_to_color = {
        "high": "SqueezeHigh",
        "mid": "SqueezeMid",
        "low": "SqueezeLow",
        "none": "NoSqueeze",
    }
    squeeze_color = squeeze_state.map(state_to_color)

    # --- transitions ---------------------------------------------------------
    def _entered(d: pd.Series) -> pd.Series:
        return ((d <= 0) & (d.shift(1) > 0)).fillna(False)

    def _exited(d: pd.Series) -> pd.Series:
        return ((d > 0) & (d.shift(1) <= 0)).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["oscillator"] = oscillator
    out["osc_color"] = osc_color
    out["osc_rgb"] = osc_color.map(OSC_COLORS)
    out["bb_upper"] = bb_upper
    out["kc_upper_high"] = kc_upper_high
    out["kc_upper_mid"] = kc_upper_mid
    out["kc_upper_low"] = kc_upper_low
    out["delta_high"] = delta_high
    out["delta_mid"] = delta_mid
    out["delta_low"] = delta_low
    out["squeeze_state"] = squeeze_state
    out["squeeze_color"] = squeeze_color
    out["squeeze_rgb"] = squeeze_color.map(SQUEEZE_COLORS)
    out["in_squeeze"] = squeeze_state.isin(["high", "mid", "low"])

    out["entered_high_squeeze"] = _entered(delta_high)
    out["entered_mid_squeeze"] = _entered(delta_mid)
    out["entered_low_squeeze"] = _entered(delta_low)
    out["exited_high_squeeze"] = _exited(delta_high)
    out["exited_mid_squeeze"] = _exited(delta_mid)
    out["exited_low_squeeze"] = _exited(delta_low)

    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 300
    close = pd.Series(100 + np.cumsum(rng.normal(0, 0.5, n)))
    high = close + rng.uniform(0.05, 0.6, n)
    low = close - rng.uniform(0.05, 0.6, n)
    idx = pd.date_range("2025-01-02 09:30", periods=n, freq="1min")
    bars = pd.DataFrame(
        {"high": high.values, "low": low.values, "close": close.values}, index=idx
    )

    res = st_squeeze_pro(bars)
    print(res[["oscillator", "osc_color", "squeeze_state", "delta_mid"]].tail(10))
    print("\nsqueeze state counts:")
    print(res["squeeze_state"].value_counts(dropna=False))