"""_summary_

From Anu

Look for squeeze on 5-min chart on RTY, NQ, and ES all at the same time. Check the histogram. If the color is yellow, Go long ES or RTY. 

Take profit: 3 points
Stop loss: 3 points
"""

import pandas as pd
import numpy as np
from pathlib import Path
from futures.squeeze import st_squeeze_pro
from datetime import datetime
from futures.profile_bars import profile, flat_bar_runs, find_gaps
from futures.validate import validate_ohlc
from futures.tools import *

def _red_run_length(colors: pd.Series, i: int) -> int:
    """How many consecutive 'Down' (red) bars immediately preceded bar i."""
    n = 0
    j = i - 1
    vals = colors.to_numpy()
    while j >= 0 and vals[j] == "Down":
        n += 1
        j -= 1
    return n

def backtest_bracket(
    bars: pd.DataFrame,
    res: pd.DataFrame,
    signals: pd.DataFrame,
    target_pts: float = 3.0,
    stop_pts: float = 3.0,
    tick: float = 0.25,
    session_cutoff: str = "15:55",
    ambiguous_policy: str = "stop",
    allow_overlap: bool = False,
    max_hold_bars: int | None = None,
) -> pd.DataFrame:
    """
    Simulate the fixed bracket on every signal.

    Parameters
    ----------
    bars : OHLC DataFrame, naive-Eastern DatetimeIndex, ascending.
    res  : output of st_squeeze_pro(bars).
    target_pts / stop_pts : bracket distance in points ("handles").
    tick : instrument tick size, used to round bracket levels. ES/XSP = 0.25.
    session_cutoff : force flat at/after this clock time each day.
    ambiguous_policy : 'stop' (conservative), 'target', or 'drop'.
    allow_overlap : if False, a new signal is skipped while a trade is open.
    max_hold_bars : optional cap on holding period, exits at that bar's close.

    Returns
    -------
    One row per trade with entry/exit detail and context columns.
    """
    if ambiguous_policy not in {"stop", "target", "drop"}:
        raise ValueError("ambiguous_policy must be 'stop', 'target', or 'drop'")

    idx = bars.index
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    c = bars["close"].to_numpy(float)

    cutoff = pd.to_datetime(session_cutoff).time()
    times = idx.time
    dates = idx.normalize()

    sig_pos = np.flatnonzero(signals.to_numpy())
    trades = []
    busy_until = -1

    for s in sig_pos:
        e = s + 1  # entry bar = next bar
        if e >= len(idx):
            continue
        if dates[e] != dates[s]:
            continue  # signal was the last bar of the session
        if times[e] >= cutoff:
            continue
        if not allow_overlap and e <= busy_until:
            continue

        entry = o[e]
        target = entry + target_pts
        stop = entry - stop_pts

        outcome = "timeout"
        exit_price = np.nan
        exit_i = None

        last_i = e
        for i in range(e, len(idx)):
            if dates[i] != dates[e] or times[i] >= cutoff:
                break
            if max_hold_bars is not None and (i - e) >= max_hold_bars:
                break
            last_i = i

            hit_t = h[i] >= target
            hit_s = l[i] <= stop

            if hit_t and hit_s:
                outcome = "ambiguous"
                exit_i = i
                # resolved below, after policy
                break
            if hit_t:
                outcome = "target"
                # limit order: fills at the level even on a gap through
                exit_price = target
                exit_i = i
                break
            if hit_s:
                outcome = "stop"
                # stop order: a gap through fills worse than the level
                exit_price = min(stop, o[i])
                exit_i = i
                break

        if outcome == "timeout":
            exit_i = last_i
            exit_price = c[last_i]
        elif outcome == "ambiguous":
            if ambiguous_policy == "drop":
                exit_price = np.nan
            elif ambiguous_policy == "stop":
                exit_price = min(stop, o[exit_i])
            else:
                exit_price = target

        busy_until = exit_i if exit_i is not None else e

        trades.append(
            {
                "signal_time": idx[s],
                "entry_time": idx[e],
                "exit_time": idx[exit_i],
                "bars_held": exit_i - e + 1,
                "entry": entry,
                "target": target,
                "stop": stop,
                "exit_price": exit_price,
                "outcome": outcome,
                "pnl_pts": exit_price - entry,
                # --- context columns, tabulated not enforced ---
                "osc_at_signal": res["oscillator"].iloc[s],
                "osc_prev": res["oscillator"].iloc[s - 1] if s > 0 else np.nan,
                "osc_delta": res["oscillator"].iloc[s]
                - (res["oscillator"].iloc[s - 1] if s > 0 else np.nan),
                "red_run_len": _red_run_length(res["osc_color"], s),
                "squeeze_state": res["squeeze_state"].iloc[s],
                "in_squeeze": res["in_squeeze"].iloc[s],
                "session": dates[s],
            }
        )

    out = pd.DataFrame(trades)
    if out.empty:
        return out

    if ambiguous_policy == "drop":
        out = out[out["outcome"] != "ambiguous"].copy()

    # depth normalized by recent volatility -- raw oscillator magnitude is
    # scale-dependent and will not compare across symbols or vol regimes
    tr = (bars["high"] - bars["low"]).rolling(20, min_periods=20).mean()
    out["bar_range_20"] = tr.reindex(out["signal_time"]).to_numpy()
    out["osc_depth_norm"] = out["osc_at_signal"] / out["bar_range_20"]

    return out.reset_index(drop=True)


def summarize(trades: pd.DataFrame) -> pd.DataFrame:
    """Per-session and overall tally. Sessions, not trades, are the unit."""
    if trades.empty:
        return pd.DataFrame()
 
    resolved = trades[trades["outcome"] != "ambiguous"]
    rows = {
        "trades": len(trades),
        "sessions": trades["session"].nunique(),
        "target": (trades["outcome"] == "target").sum(),
        "stop": (trades["outcome"] == "stop").sum(),
        "timeout": (trades["outcome"] == "timeout").sum(),
        "ambiguous": (trades["outcome"] == "ambiguous").sum(),
        "ambiguous_pct": 100.0 * (trades["outcome"] == "ambiguous").mean(),
        "win_rate_pct": 100.0 * (trades["pnl_pts"] > 0).mean(),
        "total_pts": trades["pnl_pts"].sum(),
        "mean_pts": trades["pnl_pts"].mean(),
        "median_bars_held": trades["bars_held"].median(),
    }
    return pd.Series(rows).to_frame("value")
 
 
def by_depth_bucket(trades: pd.DataFrame, q: int = 4) -> pd.DataFrame:
    """
    Test the 'deeper is better' hypothesis rather than assuming it.
    Buckets trades by normalized oscillator depth and reports outcome per bucket.
    """
    if trades.empty or "osc_depth_norm" not in trades:
        return pd.DataFrame()
 
    # np.isfinite excludes NaN AND +/-inf; dropna() alone would let inf through
    # and qcut would fail with "missing values must be missing in the same
    # location both left and right sides".
    finite = np.isfinite(trades["osc_depth_norm"].to_numpy(dtype=float))
    dropped = int((~finite).sum())
    if dropped:
        print(
            f"[by_depth_bucket] excluded {dropped} of {len(trades)} trades with "
            f"non-finite depth (flat 20-bar range at signal) -- check for "
            f"forward-filled zero-volume bars in the input."
        )
 
    t = trades.loc[finite].copy()
    if len(t) < q:
        return pd.DataFrame()
    t["depth_bucket"] = pd.qcut(t["osc_depth_norm"], q, duplicates="drop")
    return t.groupby("depth_bucket", observed=True).agg(
        n=("pnl_pts", "size"),
        win_rate_pct=("pnl_pts", lambda s: 100.0 * (s > 0).mean()),
        mean_pts=("pnl_pts", "mean"),
        total_pts=("pnl_pts", "sum"),
    )


if __name__ == "__main__":
    start_date = datetime(2010, 1, 1)
    data_dir = Path(r'D:\stock_data\intraday\market\futures')
    df_es = pd.read_parquet(data_dir.joinpath('ES.parquet'))
    
    
    
    # df_nq = pd.read_parquet(data_dir.joinpath('NQ.parquet'))
    # df_rty = pd.read_parquet(data_dir.joinpath('RTY.parquet'))

    # Set time to eastern time without tz
    df_es.set_index("quote_datetime", inplace=True)
    
    # print(profile(df_es, bracket_pts=3.0, group="QE").to_string())
    # validate_ohlc(df_es)
    
    df_es = df_es.loc[df_es.index.normalize() >= start_date]
    df_es = df_es.resample('5min').agg({'open': 'first', 'high': 'max', 'low':'min', 'close': 'last', 'volume': 'sum'})
    # df_nq.set_index("quote_datetime", inplace=True)
    # df_rty.set_index("quote_datetime", inplace=True)


    es_squeeze = st_squeeze_pro(df_es)
    es_squeeze = es_squeeze.dropna()
    #es_squeeze.to_csv(r'C:\_junk\es_squeeze.csv')
    # nq_squeeze = st_squeeze_pro(df_nq)
    # nq_squeeze = nq_squeeze.dropna()
    # rty_squeeze = st_squeeze_pro(df_rty)
    # rty_squeeze = rty_squeeze.dropna()

    es_sig = df_es.merge(es_squeeze, left_index=True, right_index=True, how="inner")
    es_sig['osc_prev'] = es_sig['osc_color'].shift(1)
    signals = (es_sig['osc_prev'] == 'Down') & (es_sig['osc_color'] == 'DownDecreasing')

    trades = backtest_bracket(df_es, es_squeeze, signals)
    print(summarize(trades))
    print("\nby depth bucket:")
    print(by_depth_bucket(trades))




pass