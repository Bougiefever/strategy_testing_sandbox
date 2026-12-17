"""
Candle Displacement / FVG detection.

Port of the Pine v6 "Candle Displacement" indicator, stripped of all plotting.
Returns both the boolean flags and the underlying continuous measures, so the
latter can be carried as context columns rather than thresholded away.

v1.0.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Pine ta.tr: first bar falls back to high - low."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]
    return tr


def rma(series: pd.Series, length: int) -> pd.Series:
    """
    Wilder's smoothing, matching Pine's ta.rma: seeded with the SMA of the
    first `length` values, then recursive. A plain ewm() is close but drifts
    for hundreds of bars at length=300, so the seed is done explicitly.
    """
    values = series.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    if len(values) < length:
        return pd.Series(out, index=series.index)

    alpha = 1.0 / length
    out[length - 1] = values[:length].mean()
    for i in range(length, len(values)):
        out[i] = out[i - 1] + alpha * (values[i] - out[i - 1])
    return pd.Series(out, index=series.index)


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    return rma(true_range(df["high"], df["low"], df["close"]), length)


def displacement(
    df: pd.DataFrame,
    min_body_pct: float = 60.0,
    require_fvg: bool = True,
    fvg_atr_filter: float = 0.3,
    require_break: bool = True,
    swing_lookback: int = 15,
    atr_len: int = 300,
    atr_mult: float = 1.5,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df : DataFrame with columns open, high, low, close (any DatetimeIndex or RangeIndex).

    Returns
    -------
    DataFrame indexed like `df`, with:

      Continuous context
        atr           : Wilder ATR
        body_pct      : body as % of the bar's range
        range_atr     : bar range / atr  (the raw version of the bigRange test)
        fvg_up_size   : size of the upward gap, in ATR units, on the gap's third bar
        fvg_dn_size   : same for downward gaps

      Flags, aligned to the DISPLACEMENT bar
        displ_bull, displ_bear
        displ_bull_break, displ_bear_break
        displ_signal  : -1 / 0 / +1 convenience column

      Execution alignment
        known_at_bar  : the flags are only decidable one bar later when
                        require_fvg is True; see note below.
    """
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    a = atr(df, atr_len)

    candle_range = h - l
    body = (c - o).abs()
    body_pct = np.where(candle_range > 0, body / candle_range * 100, 0.0)
    body_pct = pd.Series(body_pct, index=df.index)

    big_body_bull = (body_pct >= min_body_pct) & (c > o)
    big_body_bear = (body_pct >= min_body_pct) & (c < o)

    range_atr = candle_range / a
    big_range = (a > 0) & (candle_range >= a * atr_mult)

    # --- Fair value gaps, evaluated on the gap's third (closing) bar ---
    gap_up = l - h.shift(2)
    gap_dn = l.shift(2) - h
    fvg_up = (h.shift(1) > h.shift(2)) & (l > h.shift(2)) & (gap_up > a * fvg_atr_filter)
    fvg_dn = (l.shift(1) < l.shift(2)) & (h < l.shift(2)) & (gap_dn > a * fvg_atr_filter)

    # Shift back one bar so the gap test lands on the middle (displacement) bar.
    fvg_up_next = fvg_up.shift(-1).fillna(False).astype(bool)
    fvg_dn_next = fvg_dn.shift(-1).fillna(False).astype(bool)

    # --- Break of recent structure, current bar excluded ---
    prior_high = h.shift(1).rolling(swing_lookback).max()
    prior_low = l.shift(1).rolling(swing_lookback).min()
    broke_up = h > prior_high
    broke_down = l < prior_low

    if require_fvg:
        displ_bull = big_range & big_body_bull & fvg_up_next
        displ_bear = big_range & big_body_bear & fvg_dn_next
    else:
        displ_bull = big_range & big_body_bull
        displ_bear = big_range & big_body_bear

    displ_bull_break = displ_bull & broke_up
    displ_bear_break = displ_bear & broke_down

    if not require_break:
        displ_bull_break = pd.Series(False, index=df.index)
        displ_bear_break = pd.Series(False, index=df.index)

    out = pd.DataFrame(
        {
            "atr": a,
            "body_pct": body_pct,
            "range_atr": range_atr,
            "fvg_up_size": (gap_up / a).shift(-1),
            "fvg_dn_size": (gap_dn / a).shift(-1),
            "big_range": big_range,
            "broke_up": broke_up,
            "broke_down": broke_down,
            "displ_bull": displ_bull,
            "displ_bear": displ_bear,
            "displ_bull_break": displ_bull_break,
            "displ_bear_break": displ_bear_break,
        },
        index=df.index,
    )
    out["displ_signal"] = out["displ_bull"].astype(int) - out["displ_bear"].astype(int)
    out["known_at_bar"] = np.arange(len(df)) + (1 if require_fvg else 0)
    return out


def as_tradeable(flags: pd.DataFrame, require_fvg: bool = True) -> pd.DataFrame:
    """
    Shift the flags forward to the bar on which they are actually decidable.

    With require_fvg=True the FVG test needs the bar AFTER the displacement bar,
    so a flag sitting on bar t was not knowable until bar t+1 closed. Use this
    for anything that touches PnL; use the raw flags for labelling and study.
    """
    if not require_fvg:
        return flags.copy()
    cols = [
        "displ_bull",
        "displ_bear",
        "displ_bull_break",
        "displ_bear_break",
        "displ_signal",
    ]
    shifted = flags.copy()
    shifted[cols] = flags[cols].shift(1).fillna(0)
    for col in cols[:-1]:
        shifted[col] = shifted[col].astype(bool)
    return shifted