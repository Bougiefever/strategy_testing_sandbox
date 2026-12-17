"""
OHLC integrity validator.

Checks the invariants that every bar must satisfy. Violations are silent --
they do not raise, they just produce plausible-looking numbers downstream --
so this needs running before any indicator is trusted.

Invariants:
    high >= low
    high >= open, high >= close
    low  <= open, low  <= close
    all prices > 0 and finite
    index strictly increasing, no duplicates
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def validate_ohlc(bars: pd.DataFrame, verbose: bool = True) -> dict:
    o, h, l, c = (bars[k].astype(float) for k in ("open", "high", "low", "close"))

    checks = {
        "high_lt_low": h < l,
        "high_lt_open": h < o,
        "high_lt_close": h < c,
        "low_gt_open": l > o,
        "low_gt_close": l > c,
        "nonpositive_price": (o <= 0) | (h <= 0) | (l <= 0) | (c <= 0),
        "nonfinite": ~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)),
        "flat_bar": (h == l),
    }

    counts = {k: int(v.sum()) for k, v in checks.items()}
    counts["duplicate_timestamps"] = int(bars.index.duplicated().sum())
    counts["out_of_order"] = int((~bars.index.to_series().diff().dropna().gt(pd.Timedelta(0))).sum())
    counts["total_bars"] = len(bars)

    bad = checks["high_lt_low"] | checks["high_lt_open"] | checks["high_lt_close"] \
        | checks["low_gt_open"] | checks["low_gt_close"] | checks["nonpositive_price"] \
        | checks["nonfinite"]
    counts["any_violation"] = int(bad.sum())

    if verbose:
        print(f"bars: {counts['total_bars']:,}")
        for k in ("high_lt_low", "high_lt_open", "high_lt_close", "low_gt_open",
                  "low_gt_close", "nonpositive_price", "nonfinite",
                  "duplicate_timestamps", "out_of_order"):
            n = counts[k]
            flag = "  <-- PROBLEM" if n else ""
            print(f"  {k:22s} {n:>10,}{flag}")
        print(f"  {'flat_bar (high==low)':22s} {counts['flat_bar']:>10,}"
              f"   ({100*counts['flat_bar']/max(len(bars),1):.2f}%)")
        print(f"\n  any_violation: {counts['any_violation']:,} "
              f"({100*counts['any_violation']/max(len(bars),1):.3f}%)")

        if counts["any_violation"]:
            print("\nfirst 10 violating bars:")
            print(bars.loc[bad].head(10).to_string())
            yrs = bars.loc[bad].index.year.value_counts().sort_index()
            print("\nviolations by year:")
            print(yrs.to_string())

    return counts


def negative_range_windows(bars: pd.DataFrame, length: int = 20) -> pd.DataFrame:
    """
    Locate windows where the rolling mean of (high - low) is <= 0.

    This is what produces impossible positive values of osc_depth_norm, since
    the oscillator at a DownDecreasing signal is always negative.
    """
    rng = (bars["high"] - bars["low"]).rolling(length, min_periods=length).mean()
    bad = rng <= 0
    return pd.DataFrame({"bar_range_20": rng[bad]})


if __name__ == "__main__":
    idx = pd.date_range("2026-01-02 09:30", periods=8, freq="1min")
    df = pd.DataFrame(
        {
            "open": [100, 101, 102, 103, 104, 105, 106, 107.0],
            "high": [101, 102, 101, 104, 105, 106, 107, 108.0],  # row 2: high < low
            "low": [99, 100, 103, 102, 103, 104, 105, 106.0],
            "close": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5, 106.5, 107.5],
        },
        index=idx,
    )
    validate_ohlc(df)