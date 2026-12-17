"""
MERK Momentum - Dual-Kernel Pulse and Drive
Python translation of the Pine Script v6 indicator (calculations + alert conditions only;
all plotting / color logic omitted).

Input: DataFrame with columns 'open', 'high', 'low', 'close' (lowercase), in chronological order.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


@dataclass
class MerkParams:
    # ① Pulse
    fast_k: int = 4            # Fast kernel · linear (WMA)
    slow_k: int = 15           # Slow kernel · triangular (SMA of SMA)
    feed: str = "close"        # column name, or "hl2" / "hlc3" / "ohlc4"
    cmp_len: int = 60          # Compression window
    tight: float = 1.0         # Coil ratio
    # ② Drive
    eq_len: int = 20           # Equilibrium window · Hann
    drv_len: int = 14          # Drive smoothing · linear
    gain: float = 1.2          # Drive gain
    # ③ Price coil
    rng_len: int = 20          # Range window
    rng_mult: int = 4          # Baseline ×
    px_tight: float = 0.75     # Range ratio
    # Note: 'zoom', trim options, and all palette/canvas inputs are display-only in the
    # original and do not affect any state or alert, so they are not included.


# ───────────────────────────── BUILDING BLOCKS ──────────────────────

def _sma(x: pd.Series, n: int) -> pd.Series:
    # ta.sma: na until n valid values; na if any na in window
    return x.rolling(n, min_periods=n).mean()


def _wma(x: pd.Series, n: int) -> pd.Series:
    # ta.wma: linear weights, most recent bar weighted n, oldest weighted 1
    vals = x.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    if len(vals) >= n:
        w = np.arange(1, n + 1, dtype=float)
        win = sliding_window_view(vals, n)          # rows: oldest -> newest
        out[n - 1:] = win @ w / w.sum()             # NaN in window propagates
    return pd.Series(out, index=x.index)


def _hann(x: pd.Series, length: int) -> pd.Series:
    # Pine: for i = 1..len: w = 1 - cos(2π·i/(len+1)); num += w * nz(x[i-1])
    # nz() on history before the first bar -> 0, so pad with zeros (matches Pine warm-up).
    vals = np.nan_to_num(x.to_numpy(dtype=float), nan=0.0)
    i = np.arange(1, length + 1, dtype=float)
    w = 1.0 - np.cos(2.0 * np.pi * i / (length + 1))   # w[k] applies to lag k = i-1
    padded = np.concatenate([np.zeros(length - 1), vals])
    win = sliding_window_view(padded, length)            # rows: oldest -> newest
    num = win @ w[::-1]                                  # newest gets w[0] (lag 0)
    return pd.Series(num / w.sum(), index=x.index)


def _heading(x: pd.Series) -> pd.Series:
    # int(nz(math.sign(ta.change(x))))
    return np.sign(x.diff()).fillna(0).astype(int)


def _fresh(b: pd.Series) -> pd.Series:
    # b and not b[1]  (b[1] on first bar treated as false)
    return b & ~b.shift(1, fill_value=False)


def _source(df: pd.DataFrame, name: str) -> pd.Series:
    if name == "hl2":
        return (df["high"] + df["low"]) / 2.0
    if name == "hlc3":
        return (df["high"] + df["low"] + df["close"]) / 3.0
    if name == "ohlc4":
        return (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    return df[name].astype(float)


# ───────────────────────────── MAIN ─────────────────────────────────

def merk_momentum(df: pd.DataFrame, p: MerkParams = MerkParams()) -> pd.DataFrame:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    feed = _source(df, p.feed)
    hlc3 = (high + low + close) / 3.0

    # PULSE + COMPRESSION
    pulse = _wma(feed, p.fast_k) - _sma(_sma(feed, p.slow_k), p.slow_k)
    cmp = np.sqrt(_sma(pulse * pulse, p.cmp_len))
    cmp_avg = _sma(cmp, p.cmp_len * 2)
    coiled = (p.tight * cmp_avg - cmp > 0).fillna(False)

    # DRIVE
    equil = _hann(hlc3, p.eq_len)
    drive = p.gain * _wma(close - equil, p.drv_len)

    # PRICE COIL
    prev_close = close.shift(1)
    span = (np.maximum(high, prev_close.fillna(high))
            - np.minimum(low, prev_close.fillna(low)))
    rng_ratio = _sma(span, p.rng_len) / _sma(span, p.rng_len * p.rng_mult)
    px_coil = (rng_ratio < p.px_tight).fillna(False)
    deep = coiled & px_coil

    # STATE
    mP = _heading(pulse)
    mD = _heading(drive)

    side = pd.Series(
        np.where(cmp.isna(), 0,
                 np.where(pulse > cmp, 1,
                          np.where(pulse < -cmp, -1, 0))),
        index=df.index).astype(int)

    accord = pd.Series(np.where(mP * mD == 1, mP, 0), index=df.index).astype(int)
    drv_side = pd.Series(np.where(drive >= 0, 1, -1), index=df.index)   # na -> -1, as in Pine

    waning = (accord != 0) & (np.sign(pulse) == -accord) & (drv_side == -accord)
    turn = (side != 0) & (accord == -side)

    # Regime code behind the Pulse line color: 2 = waning, else accord, else side
    tone = pd.Series(np.where(waning, 2, np.where(accord != 0, accord, side)),
                     index=df.index).astype(int)

    out = pd.DataFrame({
        "pulse": pulse,
        "cmp": cmp,
        "cmp_avg": cmp_avg,
        "equil": equil,
        "drive": drive,
        # Percent of price (removes price level; still differs with each ticker's volatility)
        "pulse_pct": 100.0 * pulse / close,
        "cmp_pct": 100.0 * cmp / close,
        "drive_pct": 100.0 * drive / close,
        # Relative to the Compression band (removes price level AND volatility)
        # |pulse_band| > 1 is the same condition as side != 0
        "pulse_band": pulse / cmp,
        "drive_band": drive / cmp,
        "rng_ratio": rng_ratio,
        "coiled": coiled,
        "px_coil": px_coil,
        "deep": deep,
        "mP": mP,
        "mD": mD,
        "side": side,
        "accord": accord,
        "waning": waning,
        "turn": turn,
        "tone": tone,
        # ALERTS
        "top_turn": _fresh(turn & (side == 1)),
        "bottom_turn": _fresh(turn & (side == -1)),
        "upswing_waning": _fresh(waning & (accord == -1)),
        "downswing_waning": _fresh(waning & (accord == 1)),
        "compression_coil": _fresh(coiled),
        "price_coil": _fresh(px_coil),
        "deep_compression": _fresh(deep),
    }, index=df.index)

    return out