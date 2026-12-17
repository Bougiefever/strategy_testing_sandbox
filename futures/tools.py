"""
Session handling for 24-hour futures data + depth-sign diagnostic.

Two separate problems this addresses:

1. `index.normalize()` splits a futures day at MIDNIGHT, but the ES session
   boundary is 18:00 ET. Any code that groups by calendar date will split the
   evening session in half and attach the two pieces to different days. Use
   `session_date()` instead.

2. `osc_depth_norm` cannot be positive. At a DownDecreasing signal the
   oscillator is negative, and the 20-bar mean of (high - low) is non-negative
   whenever the OHLC invariants hold. Positive values mean the numerator and
   the bar it was taken from have come apart. `check_depth_sign` locates it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def last_bar(df: pd.DataFrame, end_time_str: str="17:00"):
    end_time = pd.to_datetime(end_time_str).time()
    filtered = df[df.index.time < end_time]
    idx = filtered.groupby(filtered.index.date).apply(lambda x: x.index.max())
    last_bars = df.index.isin(idx)
    return last_bars
    


def rth_only(bars: pd.DataFrame, start: str = "09:30", end: str = "16:00") -> pd.DataFrame:
    """Keep only regular-hours bars. Index must be naive Eastern."""
    t = bars.index.time
    lo, hi = pd.to_datetime(start).time(), pd.to_datetime(end).time()
    return bars[(t >= lo) & (t < hi)]


def session_date(index: pd.DatetimeIndex, boundary_hour: int = 18) -> pd.DatetimeIndex:
    """
    Map each timestamp to its FUTURES session date.

    Bars at or after `boundary_hour` belong to the next calendar day's session,
    matching the CME convention where Sunday 18:00 opens Monday's session.
    """
    shifted = index + pd.Timedelta(hours=24 - boundary_hour)
    return shifted.normalize()


def session_breakdown(bars: pd.DataFrame) -> pd.DataFrame:
    """Bar count and flat-bar rate by hour of day -- shows where the junk lives."""
    b = bars.copy()
    b["hour"] = b.index.hour
    b["flat"] = (b["high"] == b["low"]).astype(float)
    b["rng"] = b["high"] - b["low"]
    g = b.groupby("hour").agg(
        bars=("flat", "size"),
        flat_pct=("flat", lambda s: round(100.0 * s.mean(), 2)),
        mean_range=("rng", "mean"),
        median_range=("rng", "median"),
    )
    return g


def check_depth_sign(res: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """
    Verify the invariants that make osc_depth_norm necessarily negative.

    Any non-zero count here localizes the bug.
    """
    out = {}

    # (a) does the indicator itself ever label a non-negative bar DownDecreasing?
    bad_label = (res["osc_color"] == "DownDecreasing") & (res["oscillator"] >= 0)
    out["res_downdecreasing_but_nonneg"] = int(bad_label.sum())

    if trades.empty:
        return out

    # (b) does any recorded signal carry a non-negative oscillator?
    out["trades_osc_at_signal_positive"] = int((trades["osc_at_signal"] > 0).sum())
    out["trades_osc_at_signal_zero"] = int((trades["osc_at_signal"] == 0).sum())

    # (c) is the denominator ever negative?
    out["trades_bar_range_negative"] = int((trades["bar_range_20"] < 0).sum())

    # (d) the symptom
    out["trades_depth_positive"] = int((trades["osc_depth_norm"] > 0).sum())

    # (e) does the recorded osc match the indicator at that timestamp?
    #     a mismatch means res and bars were not aligned when trades were built
    lookup = res["oscillator"].reindex(trades["signal_time"]).to_numpy()
    recorded = trades["osc_at_signal"].to_numpy()
    both = np.isfinite(lookup) & np.isfinite(recorded)
    out["trades_osc_mismatch_vs_res"] = int(
        (~np.isclose(lookup[both], recorded[both], rtol=1e-9, atol=1e-9)).sum()
    )
    return out


def report_depth_sign(res: pd.DataFrame, trades: pd.DataFrame) -> None:
    d = check_depth_sign(res, trades)
    print("depth-sign diagnostic")
    for k, v in d.items():
        flag = "  <-- LOCATES THE BUG" if v else ""
        print(f"  {k:34s} {v:>8,}{flag}")
    if d.get("trades_depth_positive") and not any(
        d[k] for k in d if k != "trades_depth_positive"
    ):
        print("\n  positive depth with all inputs valid -> the division is not")
        print("  operating on the rows you think it is; check that `trades` and")
        print("  `res` came from the SAME run over the SAME bars.")


if __name__ == "__main__":
    idx = pd.to_datetime(
        ["2026-01-05 17:59", "2026-01-05 18:00", "2026-01-05 23:59",
         "2026-01-06 00:01", "2026-01-06 09:30", "2026-01-06 17:59"]
    )
    print("calendar date vs session date:")
    for ts, sd in zip(idx, session_date(pd.DatetimeIndex(idx))):
        print(f"  {ts}  calendar={ts.date()}  session={sd.date()}")