"""
Bar-data profiler -- characterize an ES 1-minute file before trusting a backtest.

Answers the questions that decide whether a fixed-point bracket is even
measurable on a given stretch of data:

  * What tick size is actually present? (inferred, not assumed)
  * How many bars are flat (high == low), i.e. minutes with no real trade?
  * How many expected minutes are missing entirely?
  * What is the price level and typical range, and therefore what does a
    3-point bracket mean RELATIVE to the market at that time?
  * Where are the contract-roll discontinuities?

Usage:
    from profile_bars import profile
    profile(bars, bracket_pts=3.0)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def infer_tick(prices: np.ndarray, sample: int = 200_000) -> float:
    """
    Infer the minimum price increment from observed prices.

    Uses the GCD of price differences scaled to integers, which is robust to
    the fact that not every possible tick is visited.
    """
    p = prices[np.isfinite(prices)]
    if len(p) > sample:
        p = p[:: max(1, len(p) // sample)]
    # scale to integer hundredths; ES has never quoted finer than 0.01
    ints = np.round(p * 100).astype(np.int64)
    d = np.diff(np.unique(ints))
    d = d[d > 0]
    if len(d) == 0:
        return float("nan")
    g = np.gcd.reduce(d)
    return g / 100.0


def profile(
    bars: pd.DataFrame,
    bracket_pts: float = 3.0,
    freq: str = "1min",
    group: str = "YE",
) -> pd.DataFrame:
    """
    Per-period data quality and scale report.

    `group` is a pandas offset alias: 'YE' yearly, 'QE' quarterly, 'ME' monthly.
    """
    b = bars.sort_index()
    rows = []

    for period, g in b.groupby(pd.Grouper(freq=group)):
        if g.empty:
            continue

        rng = g["high"] - g["low"]
        flat = (g["high"] == g["low"]).sum()

        # missing minutes: compare observed count against the span actually
        # covered, per session, rather than assuming session hours
        sessions = g.index.normalize().nunique()
        by_day = g.groupby(g.index.normalize())
        expected = 0
        for _, day in by_day:
            span = pd.date_range(day.index.min(), day.index.max(), freq=freq)
            expected += len(span)
        missing = expected - len(g)

        atr_proxy = rng.mean()
        px = g["close"].mean()

        row = {
            "period": period.date(),
            "bars": len(g),
            "sessions": sessions,
            "bars_per_session": round(len(g) / max(sessions, 1), 1),
            "inferred_tick": infer_tick(g["close"].to_numpy(float)),
            "flat_bars": int(flat),
            "flat_pct": round(100.0 * flat / len(g), 2),
            "missing_min": int(missing),
            "missing_pct": round(100.0 * missing / max(expected, 1), 2),
            "mean_price": round(px, 1),
            "mean_bar_range": round(atr_proxy, 3),
            # what the bracket actually means at this price level / volatility
            "bracket_pct_of_px": round(100.0 * bracket_pts / px, 4),
            "bracket_in_bar_ranges": round(bracket_pts / atr_proxy, 1)
            if atr_proxy > 0
            else np.nan,
        }
        if "volume" in g.columns:
            row["median_vol"] = float(g["volume"].median())
            row["zero_vol_pct"] = round(100.0 * (g["volume"] == 0).mean(), 2)
        rows.append(row)

    return pd.DataFrame(rows).set_index("period")


def find_gaps(bars: pd.DataFrame, threshold_pts: float = 10.0) -> pd.DataFrame:
    """
    Session-to-session close-to-open jumps beyond `threshold_pts`.

    On a spliced continuous contract these are usually roll dates, not real
    moves. Signals spanning a roll are artifacts.
    """
    b = bars.sort_index()
    daily = b.groupby(b.index.normalize()).agg(open=("open", "first"), close=("close", "last"))
    jump = daily["open"] - daily["close"].shift(1)
    out = daily.assign(gap_pts=jump)
    return out[out["gap_pts"].abs() >= threshold_pts]


def flat_bar_runs(bars: pd.DataFrame, min_len: int = 5) -> pd.DataFrame:
    """Locate consecutive runs of flat (high == low) bars."""
    flat = (bars["high"] == bars["low"]).to_numpy()
    runs = []
    i = 0
    while i < len(flat):
        if flat[i]:
            j = i
            while j + 1 < len(flat) and flat[j + 1]:
                j += 1
            if (j - i + 1) >= min_len:
                runs.append(
                    {
                        "start": bars.index[i],
                        "end": bars.index[j],
                        "length": j - i + 1,
                        "price": bars["close"].iloc[i],
                    }
                )
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(runs)


if __name__ == "__main__":
    # Illustrative contrast: thin 1997-like data vs modern data.
    rng = np.random.default_rng(11)

    def make(days, start_date, level, vol, flat_prob, tick):
        frames = []
        for d in pd.bdate_range(start_date, periods=days):
            n = 390
            idx = pd.date_range(f"{d.date()} 09:30", periods=n, freq="1min")
            px = level + np.cumsum(rng.normal(0, vol, n))
            op = px + rng.normal(0, vol * 0.3, n)
            hi = np.maximum(op, px) + rng.uniform(0, vol * 2, n)
            lo = np.minimum(op, px) - rng.uniform(0, vol * 2, n)
            flat = rng.random(n) < flat_prob
            hi = np.where(flat, px, hi)
            lo = np.where(flat, px, lo)
            op = np.where(flat, px, op)
            df = pd.DataFrame(
                {"open": op, "high": hi, "low": lo, "close": px}, index=idx
            )
            frames.append((df / tick).round() * tick)
        return pd.concat(frames)

    old = make(60, "1997-10-01", 950.0, 0.25, 0.35, 0.25)
    new = make(60, "2026-01-02", 6000.0, 1.2, 0.002, 0.25)
    bars = pd.concat([old, new])

    print(profile(bars, bracket_pts=3.0).to_string())
    print("\nflat-bar runs >= 10 bars (first 5):")
    print(flat_bar_runs(bars, min_len=10).head().to_string())