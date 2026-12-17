"""
Simple Opening Range Breakout (ORB) backtest with a volatility filter.

Rules (one trade per day, regular trading hours only):
  1. Opening range (OR) = high/low of the first `or_minutes` after 09:30 ET.
  2. Filter: trade only if OR width / prior-day ATR(14) is inside [min_width, max_width].
     Narrow ranges relative to recent volatility tend to precede cleaner breakouts.
  3. Entry: first 1-min CLOSE above OR high -> long; below OR low -> short.
     Entry fills at that bar's close plus slippage. No new entries after `entry_cutoff`.
  4. Stop: opposite side of the OR (or OR midpoint with --stop mid).
  5. Target: optional, as a multiple of initial risk (R). Default none.
  6. Exit: stop/target if hit, otherwise at `exit_time` close.
     If stop and target fall in the same bar, the stop is assumed first (conservative).

Input: parquet or CSV of 1-minute bars with columns
  timestamp, open, high, low, close   (timestamp in US/Eastern, or UTC with --utc)

Usage:
  python orb_backtest.py --data spy_1min.parquet
  python orb_backtest.py --data spx_1min.parquet --or-minutes 30 --max-width 0.35 --target-r 2
  python orb_backtest.py --demo            # synthetic data, verifies the pipeline runs
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import time

import numpy as np
import polars as pl


@dataclass
class Params:
    or_minutes: int = 15
    min_width: float = 0.0          # OR width / prior ATR14, lower bound
    max_width: float = 0.40         # upper bound (skip wide, already-extended opens)
    entry_cutoff: str = "12:00"
    exit_time: str = "15:55"
    stop: str = "range"             # "range" (opposite side) or "mid"
    target_r: float | None = None   # e.g. 2.0 for a 2R target
    slippage: float = 0.01          # per share/point, each side
    commission: float = 0.005       # per share/point, each side
    atr_len: int = 14
    side: str = "both"              # "both", "long" or "short"
    baseline: bool = False          # control run: enter right after the OR every day


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


# ---------------------------------------------------------------- data
def load_bars(path: str, utc: bool = False) -> pl.DataFrame:
    df = pl.read_parquet(path) if path.endswith(".parquet") else pl.read_csv(path, try_parse_dates=True)
    df = df.rename({c: c.lower() for c in df.columns})
    if "timestamp" not in df.columns:
        for cand in ("quote_datetime", "datetime", "date_time", "time", "ts"):
            if cand in df.columns:
                df = df.rename({cand: "timestamp"})
                print(f"[data] using '{cand}' as the timestamp column")
                break
        else:
            raise ValueError(f"No timestamp column found. Columns: {df.columns}")
    ts = pl.col("timestamp")
    if df.schema["timestamp"] == pl.Utf8:
        df = df.with_columns(ts.str.to_datetime())
    if utc:
        df = df.with_columns(ts.dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York"))
    df = df.with_columns(ts.dt.replace_time_zone(None))  # work in naive ET
    df = (
        df.select("timestamp", "open", "high", "low", "close")
        .filter(ts.dt.time().is_between(time(9, 30), time(15, 59)))
        .sort("timestamp")
        .with_columns(ts.dt.date().alias("date"))
    )

    # --- data hygiene: ThetaData (and others) send OHLC = 0 for minutes with no trades
    px = ["open", "high", "low", "close"]
    bad = (
        pl.any_horizontal([pl.col(c).is_null() | pl.col(c).is_nan() | (pl.col(c) <= 0) for c in px])
        | (pl.col("high") < pl.col("low"))
    )
    n_bad = df.filter(bad).height
    df = df.filter(~bad)
    # bad ticks: any bar whose high/low is >3% from its own close is almost certainly a misprint
    spike = ((pl.col("high") / pl.col("close") - 1).abs() > 0.03) | ((pl.col("low") / pl.col("close") - 1).abs() > 0.03)
    n_spike = df.filter(spike).height
    df = df.filter(~spike)

    per_day = df.group_by("date").agg(
        pl.len().alias("n"), pl.col("timestamp").min().dt.time().alias("first")
    )
    print(f"[data] {df.height:,} bars over {per_day.height:,} days | dropped {n_bad:,} zero/invalid bars, "
          f"{n_spike:,} spike bars")
    print(f"[data] median bars/day: {per_day['n'].median():.0f} (expect ~390) | "
          f"most common first bar: {per_day['first'].mode()[0]} (expect 09:30)")
    if per_day["n"].median() < 300:
        print("[data] WARNING: far fewer than 390 bars/day. Check the timezone (--utc) or missing data.")
    return df


def daily_atr(bars: pl.DataFrame, n: int) -> pl.DataFrame:
    d = (
        bars.group_by("date").agg(
            pl.col("high").max(), pl.col("low").min(), pl.col("close").last()
        ).sort("date")
    )
    prev_close = pl.col("close").shift(1)
    tr = pl.max_horizontal(
        pl.col("high") - pl.col("low"),
        (pl.col("high") - prev_close).abs(),
        (pl.col("low") - prev_close).abs(),
    )
    # shift(1): today's filter only uses ATR known at yesterday's close (no lookahead)
    return d.with_columns(tr.alias("tr")).with_columns(
        pl.col("tr").rolling_mean(n).shift(1).alias("atr_prev")
    ).select("date", "atr_prev")


# ---------------------------------------------------------------- engine
def run(bars: pl.DataFrame, p: Params) -> pl.DataFrame:
    atr = daily_atr(bars, p.atr_len)
    or_end = time(9, 30 + p.or_minutes) if p.or_minutes < 30 else _t(
        f"{9 + (30 + p.or_minutes) // 60}:{(30 + p.or_minutes) % 60:02d}"
    )
    cutoff, exit_t = _t(p.entry_cutoff), _t(p.exit_time)
    cost = p.slippage + p.commission

    trades = []
    for (day,), g in bars.join(atr, on="date", how="left").group_by("date", maintain_order=True):
        atr_prev = g["atr_prev"][0]
        if atr_prev is None or np.isnan(atr_prev):
            continue
        t = g["timestamp"].dt.time().to_list()
        o, h, l, c = (g[k].to_numpy() for k in ("open", "high", "low", "close"))
        in_or = np.array([x < or_end for x in t])
        if in_or.sum() < p.or_minutes * 0.8 or (~in_or).sum() == 0:
            continue  # short/missing session
        or_hi, or_lo = h[in_or].max(), l[in_or].min()
        width = (or_hi - or_lo) / atr_prev
        if not (p.min_width <= width <= p.max_width):
            continue

        # find entry
        entry_i = side = None
        post = np.where(~in_or)[0]
        if p.baseline:
            # control: enter every filtered day at the first bar after the OR, no breakout needed.
            # Same stop, target and exit, so any gap vs. the ORB run is what the breakout adds.
            entry_i, side = int(post[0]), (-1 if p.side == "short" else 1)
            post = []
        for i in post:
            if t[i] > cutoff:
                break
            # with --side long/short, breaks the other way are ignored and the scan continues
            if c[i] > or_hi and p.side in ("both", "long"):
                entry_i, side = i, 1
                break
            if c[i] < or_lo and p.side in ("both", "short"):
                entry_i, side = i, -1
                break
        if entry_i is None:
            continue

        entry = c[entry_i] + side * p.slippage
        stop = (or_lo if side == 1 else or_hi) if p.stop == "range" else (or_hi + or_lo) / 2
        risk = abs(entry - stop)
        if risk <= 0:
            continue
        target = entry + side * p.target_r * risk if p.target_r else None

        exit_px, reason, exit_i = None, "eod", None
        for j in range(entry_i + 1, len(c)):
            if t[j] > exit_t:
                break
            hit_stop = l[j] <= stop if side == 1 else h[j] >= stop
            if hit_stop:
                # gap through stop fills at the open
                exit_px = min(o[j], stop) if side == 1 else max(o[j], stop)
                reason, exit_i = "stop", j
                break
            if target is not None and (h[j] >= target if side == 1 else l[j] <= target):
                exit_px = max(o[j], target) if side == 1 else min(o[j], target)
                reason, exit_i = "target", j
                break
            exit_i = j
        if exit_px is None:
            exit_px = c[exit_i] if exit_i is not None else c[entry_i]
        exit_px -= side * p.slippage

        pnl = side * (exit_px - entry) - 2 * p.commission
        trades.append(dict(
            date=day, side="long" if side == 1 else "short",
            entry_time=g["timestamp"][int(entry_i)], entry=entry, stop=stop,
            exit=exit_px, reason=reason, or_width_atr=width,
            pnl=pnl, r=pnl / risk, risk=risk, ret_bps=pnl / entry * 1e4,
        ))
    return pl.DataFrame(trades) if trades else pl.DataFrame()


# ---------------------------------------------------------------- stats
def summarize(tr: pl.DataFrame) -> dict:
    if tr.is_empty():
        return {"trades": 0}
    r = tr["r"].to_numpy()
    wins, losses = r[r > 0], r[r <= 0]
    eq = np.cumsum(r)
    dd = eq - np.maximum.accumulate(np.concatenate([[0], eq]))[1:]
    pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
    return {
        "trades": len(r),
        "win_rate": round(len(wins) / len(r), 3),
        "avg_win_R": round(wins.mean(), 3) if len(wins) else 0,
        "avg_loss_R": round(losses.mean(), 3) if len(losses) else 0,
        "expectancy_R": round(r.mean(), 3),
        "profit_factor": round(pf, 2),
        "total_R": round(eq[-1], 1),
        "max_drawdown_R": round(dd.min(), 1),
        "worst_trade_R": round(r.min(), 2),
        "avg_bps": round(tr["ret_bps"].mean(), 2),      # per-trade return in basis points, comparable across runs
        "long_exp_R": round(tr.filter(pl.col("side") == "long")["r"].mean() or 0, 3),
        "short_exp_R": round(tr.filter(pl.col("side") == "short")["r"].mean() or 0, 3),
    }


def by_year(tr: pl.DataFrame) -> pl.DataFrame:
    return (
        tr.with_columns(pl.col("date").dt.year().alias("year"))
        .group_by("year").agg(
            pl.len().alias("trades"),
            (pl.col("r") > 0).mean().round(3).alias("win_rate"),
            pl.col("r").mean().round(3).alias("exp_R"),
            pl.col("r").sum().round(1).alias("total_R"),
        ).sort("year")
    )


def plot_equity(tr: pl.DataFrame, path: str = "orb_equity.png") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(tr["date"].to_list(), np.cumsum(tr["r"].to_numpy()), lw=1.2)
    ax.set_title("ORB cumulative R (after costs)")
    ax.set_ylabel("R")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


# ---------------------------------------------------------------- demo data
def synthetic_bars(days: int = 500, seed: int = 7) -> pl.DataFrame:
    """Random-walk minute bars with occasional trend days. Only for testing the code;
    results on this data mean nothing about real markets."""
    rng = np.random.default_rng(seed)
    dates = pl.date_range(pl.date(2023, 1, 2), pl.date(2026, 12, 31), "1d", eager=True)
    dates = dates.filter(dates.dt.weekday() <= 5)[:days]
    rows, px = [], 450.0
    for d in dates:
        vol = rng.uniform(0.0004, 0.0012)
        drift = rng.choice([0, 0, 0, 1, -1]) * vol * 0.15
        px *= 1 + rng.normal(0, 0.004)
        ts0 = np.datetime64(f"{d}T09:30")
        for m in range(390):
            ret = rng.normal(drift, vol)
            o = px
            c = px * (1 + ret)
            hi = max(o, c) * (1 + abs(rng.normal(0, vol / 3)))
            lo = min(o, c) * (1 - abs(rng.normal(0, vol / 3)))
            rows.append(((ts0 + np.timedelta64(m, "m")).astype("datetime64[us]").item(), o, hi, lo, c))
            px = c
    df = pl.DataFrame(rows, schema=["timestamp", "open", "high", "low", "close"], orient="row")
    return df.with_columns(pl.col("timestamp").cast(pl.Datetime("us"))).with_columns(
        pl.col("timestamp").dt.date().alias("date")
    )


def _window(tr: pl.DataFrame, lo, hi) -> pl.DataFrame:
    if tr.is_empty():
        return tr
    if lo:
        tr = tr.filter(pl.col("date") >= lo)
    if hi:
        tr = tr.filter(pl.col("date") <= hi)
    return tr


# ---------------------------------------------------------------- cli
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--utc", action="store_true", help="timestamps are UTC")
    ap.add_argument("--demo", action="store_true", help="run on synthetic bars")
    ap.add_argument("--or-minutes", type=int, default=15)
    ap.add_argument("--min-width", type=float, default=0.0)
    ap.add_argument("--max-width", type=float, default=0.40)
    ap.add_argument("--entry-cutoff", default="12:00")
    ap.add_argument("--exit-time", default="15:55")
    ap.add_argument("--stop", choices=["range", "mid"], default="range")
    ap.add_argument("--target-r", type=float)
    ap.add_argument("--side", choices=["both", "long", "short"], default="both")
    ap.add_argument("--baseline", action="store_true",
                    help="control: buy (or short with --side short) every filtered day right after the OR")
    ap.add_argument("--slippage", type=float, default=0.01)
    ap.add_argument("--commission", type=float, default=0.005)
    ap.add_argument("--sweep", action="store_true", help="grid over OR length and max width")
    ap.add_argument("--start", help="first date to trade, YYYY-MM-DD")
    ap.add_argument("--end", help="last date to trade, YYYY-MM-DD")
    a = ap.parse_args()

    bars = synthetic_bars() if a.demo else load_bars(a.data, a.utc)
    # date filter applied after loading so the ATR warm-up still uses earlier data
    from datetime import date as _d
    lo = _d.fromisoformat(a.start) if a.start else None
    hi = _d.fromisoformat(a.end) if a.end else None
    base = Params(a.or_minutes, a.min_width, a.max_width, a.entry_cutoff, a.exit_time,
                  a.stop, a.target_r, a.slippage, a.commission, side=a.side, baseline=a.baseline)

    if a.sweep:
        rows = []
        for orm in (5, 15, 30):
            for mw in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 10.0):
                p = Params(**{**asdict(base), "or_minutes": orm, "max_width": mw})
                s = summarize(_window(run(bars, p), lo, hi))
                rows.append({"or_min": orm, "max_width": mw, **s})
        with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220):
            print(pl.DataFrame(rows))
        print("\nmax_width 10.0 = no filter. Prefer broad plateaus over the single best cell.")
        return

    tr = _window(run(bars, base), lo, hi)
    if not tr.is_empty():
        odd = tr.filter(pl.col("r") < -2).sort("r")
        if odd.height:
            print(f"[check] {odd.height} trades lost more than 2R (the stop should cap losses near -1R). "
                  f"These are usually bad bars or a timezone mismatch:")
            with pl.Config(tbl_rows=15, tbl_cols=-1, tbl_width_chars=200):
                print(odd.select("date", "side", "entry_time", "entry", "stop", "exit", "reason", "risk", "r").head(15))
    print("Params:", asdict(base))
    for k, v in summarize(tr).items():
        print(f"  {k:>16}: {v}")
    if not tr.is_empty():
        print(by_year(tr))
        tr.write_csv("orb_trades.csv")
        plot_equity(tr)
        print("Wrote orb_trades.csv and orb_equity.png")


if __name__ == "__main__":
    main()