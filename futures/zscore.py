"""
Z-Score Probability Indicator -- Python translation of the ThinkScript study
originally by Steversteves (converted to ThinkScript by sam4Cok/Samer800, 06/2023).

Charting/plotting/labels/bubbles are intentionally omitted; this returns the
underlying numeric series and boolean state flags for backtesting.

Translation notes (ThinkScript semantics that differ from naive pandas):
  * Average(x, n)  -> simple moving average, min_periods = n (NaN until warm).
  * StDev(x, n)    -> POPULATION standard deviation (ddof=0). pandas defaults to
                      ddof=1, which would make z-scores slightly too small.
  * Highest(x, n)  -> rolling max INCLUDING the current bar.
  * BarNumber()    -> 1-based. The original gates price levels on
                      `bar_index >= 75` (hardcoded 75, NOT LookbackLength), which
                      is 0-based position >= 74. Reproduced via min_bars_for_levels.

Known bug in the source, reproduced by default:
  `def zero = z >= 0.99 and z <= -0.99;` is unsatisfiable -- no value is both
  >= 0.99 and <= -0.99, so the `neutral` flag is always False. The author almost
  certainly meant `z <= 0.99 and z >= -0.99`. Pass fix_neutral_band=True to get
  the intended behavior.

No lookahead: every output at bar i uses only bars <= i.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["zscore_probability", "ZScoreState"]

def find_bucket(row):
    if pd.isna(row['level_neg3']):
        return np.nan
    close = row['close']
    neg3 = row['level_neg3']
    neg2 = row['level_neg2']
    neg1 = row['level_neg1']
    zero = row['level_zero']
    pos1 = row['level_pos1']
    pos2 = row['level_pos2']
    pos3 = row['level_pos3']
    levels = [x for x in range(-4, 5, 1)]
    level = None
    match close:
        case close if close < neg3:
            level = levels[0]
        case close if (close >= neg3) & (close < neg2):
            level = levels[1]
        case close if (close >= neg2) & (close < neg1):
            level = levels[2]
        case close if (close >= neg1) & (close < zero):
            level = levels[3]
        case close if close == zero:
            level = levels[4]
        case close if (close > zero) & (close < pos1):
            level = levels[5]
        case close if (close >= pos1) & (close < pos2):
            level = levels[6]
        case close if (close >= pos2) & (close < pos3):
            level = levels[7]
        case close if close > pos3:
            level = levels[8]
        
    return level
        

def zscore_probability(
    close,
    lookback: int = 75,
    sma_length: int = 14,
    fix_neutral_band: bool = False,
    min_bars_for_levels: int | None = 75,
) -> pd.DataFrame:
    """Compute the Z-Score Probability indicator.

    Parameters
    ----------
    close : pd.Series | np.ndarray | sequence
        Close prices, in chronological order. If a Series, its index is preserved.
    lookback : int, default 75
        LookbackLength -- window for the price SMA and standard deviation.
    sma_length : int, default 14
        smaLength -- window for the SMA applied to the z-score itself, and the
        lookback for the `rising` test.
    fix_neutral_band : bool, default False
        False reproduces the source's unsatisfiable `zero` condition (always
        False). True uses the intended -0.99 <= z <= 0.99.
    min_bars_for_levels : int | None, default 75
        Bars required before the sigma price levels are emitted (the source
        hardcodes 75). None disables the gate, leaving only the natural
        warmup NaNs from the rolling windows.

    Returns
    -------
    pd.DataFrame with columns:
        close, sma, sd, z, z_sma, rising,
        level_neg3 ... level_pos3   (price at each sigma band),
        f_zero_one, f_two_three, f_three, f_neutral,
        f_neg_zero_one, f_neg_two_three, f_neg_three
    """
    if not isinstance(close, pd.Series):
        close = pd.Series(np.asarray(close, dtype=float))
    close = close.astype(float)

    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    if sma_length < 1:
        raise ValueError("sma_length must be >= 1")

    # --- Core: Average() and StDev() -------------------------------------
    cl_sma = close.rolling(lookback, min_periods=lookback).mean()
    cl_sd = close.rolling(lookback, min_periods=lookback).std(ddof=0)  # population

    # Flat window -> zero sd -> undefined z. Emit NaN rather than +/-inf.
    safe_sd = cl_sd.where(cl_sd > 0)
    z = (close - cl_sma) / safe_sd

    zsma = z.rolling(sma_length, min_periods=sma_length).mean()

    # Highest(z_sma, smaLength) includes the current bar, so `rising` is true
    # exactly when z_sma is at a new sma_length-bar high.
    z_sma_high = zsma.rolling(sma_length, min_periods=sma_length).max()
    rising = zsma >= z_sma_high

    # --- Logical assessments (band membership flags) ---------------------
    f_zero_one = (z >= 0) & (z < 1)
    f_two_three = (z >= 2) & (z < 3.01)
    f_three = z >= 3
    if fix_neutral_band:
        f_neutral = (z <= 0.99) & (z >= -0.99)
    else:
        # Faithful to source: `z >= 0.99 and z <= -0.99` -- never true.
        f_neutral = (z >= 0.99) & (z <= -0.99)
    f_neg_zero_one = (z < 0) & (z > -1)
    f_neg_two_three = (z <= -2) & (z > -3)
    f_neg_three = z <= -3
    
    

    # Flags are only meaningful where z is defined; NaN comparisons already
    # yield False, which matches ThinkScript's treatment of NaN in conditions.
    out = pd.DataFrame(
        {
            "close": close,
            "sma": cl_sma,
            "sd": cl_sd,
            "z": z,
            "z_sma": zsma,
            "rising": rising.fillna(False).astype(bool),
            "f_zero_one": f_zero_one,
            "f_two_three": f_two_three,
            "f_three": f_three,
            "f_neutral": f_neutral,
            "f_neg_zero_one": f_neg_zero_one,
            "f_neg_two_three": f_neg_two_three,
            "f_neg_three": f_neg_three,
        }
    )

    # --- Sigma price levels ----------------------------------------------
    levels = {
        "level_neg3": -3.0,
        "level_neg2": -2.0,
        "level_neg1": -1.0,
        "level_zero": 0.0,
        "level_pos1": 1.0,
        "level_pos2": 2.0,
        "level_pos3": 3.0,
    }
    for name, k in levels.items():
        out[name] = cl_sma + k * cl_sd

    if min_bars_for_levels is not None:
        # BarNumber() is 1-based; `bar_index >= 75` == 0-based position >= 74.
        warm = np.arange(len(out)) >= (min_bars_for_levels - 1)
        out.loc[~warm, list(levels)] = np.nan
    levels = [x for x in range(-4, 5, 1)]
    out['level'] = out.apply(lambda x: find_bucket(x), axis=1)

    return out


class ZScoreState:
    """Incremental (streaming) version, for bar-by-bar backtest loops.

    Holds a rolling buffer of closes and z-values so you can call update()
    once per bar instead of recomputing the whole frame. Produces identical
    values to zscore_probability() on the same input.
    """

    def __init__(
        self,
        lookback: int = 75,
        sma_length: int = 14,
        fix_neutral_band: bool = False,
        min_bars_for_levels: int | None = 75,
    ):
        self.lookback = lookback
        self.sma_length = sma_length
        self.fix_neutral_band = fix_neutral_band
        self.min_bars_for_levels = min_bars_for_levels
        self._closes: list[float] = []
        self._zs: list[float] = []
        self._zsmas: list[float] = []
        self.n_bars = 0

    def update(self, close: float) -> dict:
        self.n_bars += 1
        self._closes.append(float(close))
        if len(self._closes) > self.lookback:
            self._closes.pop(0)

        z = np.nan
        sma = np.nan
        sd = np.nan
        if len(self._closes) == self.lookback:
            arr = np.asarray(self._closes)
            sma = arr.mean()
            sd = arr.std(ddof=0)
            if sd > 0:
                z = (close - sma) / sd

        self._zs.append(z)
        if len(self._zs) > self.sma_length:
            self._zs.pop(0)

        z_sma = np.nan
        if len(self._zs) == self.sma_length and not np.isnan(self._zs).any():
            z_sma = float(np.mean(self._zs))

        self._zsmas.append(z_sma)
        if len(self._zsmas) > self.sma_length:
            self._zsmas.pop(0)

        rising = False
        if len(self._zsmas) == self.sma_length and not np.isnan(self._zsmas).any():
            rising = z_sma >= max(self._zsmas)

        levels_ok = (
            self.min_bars_for_levels is None
            or self.n_bars >= self.min_bars_for_levels
        ) and not np.isnan(sd)

        def lvl(k: float) -> float:
            return sma + k * sd if levels_ok else np.nan

        if self.fix_neutral_band:
            f_neutral = (z <= 0.99) and (z >= -0.99) if not np.isnan(z) else False
        else:
            f_neutral = False  # source condition is unsatisfiable

        return {
            "close": close,
            "sma": sma,
            "sd": sd,
            "z": z,
            "z_sma": z_sma,
            "rising": bool(rising),
            "f_zero_one": bool(0 <= z < 1) if not np.isnan(z) else False,
            "f_two_three": bool(2 <= z < 3.01) if not np.isnan(z) else False,
            "f_three": bool(z >= 3) if not np.isnan(z) else False,
            "f_neutral": bool(f_neutral),
            "f_neg_zero_one": bool(-1 < z < 0) if not np.isnan(z) else False,
            "f_neg_two_three": bool(-3 < z <= -2) if not np.isnan(z) else False,
            "f_neg_three": bool(z <= -3) if not np.isnan(z) else False,
            "level_neg3": lvl(-3),
            "level_neg2": lvl(-2),
            "level_neg1": lvl(-1),
            "level_zero": lvl(0),
            "level_pos1": lvl(1),
            "level_pos2": lvl(2),
            "level_pos3": lvl(3),
        }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    px = pd.Series(100 + np.cumsum(rng.normal(0, 1, 500)))

    df = zscore_probability(px)
    print(df.tail(3).to_string())

    # Verify the streaming version matches the vectorized one.
    st = ZScoreState()
    rows = [st.update(p) for p in px]
    inc = pd.DataFrame(rows)
    cols = ["z", "z_sma", "level_pos2", "level_neg2"]
    diff = (df[cols] - inc[cols]).abs().max().max()
    print("\nmax |vectorized - incremental| =", diff)
    assert diff < 1e-9
    assert (df["rising"] == inc["rising"]).all()
    print("streaming/vectorized agreement: OK")