#!/usr/bin/env python3
"""
ES 1-minute Opening Range Breakout (ORB) backtest, hold to close.

Rules (as given)
  1. Opening range (OR) = high/low of the first 15 one-minute bars after the 09:30 ET open (09:30-09:44 bars).
  2. Entry = first 1-min bar that CLOSES outside the OR, traded only in the direction of the 1-hour trend.
  3. Stop  = OR midpoint.
  4. Exit  = profit target at target_r x risk (default 2R); if neither stop nor target is hit, exit at the
             market close (16:00 ET, or 13:00 ET on early-close days). target_r = None holds to the close.

Interpretation choices (all set in the Config class below)
  * "1-hour trend" is not defined by the source. Options (trend):
        ema_close          last COMPLETED 1h bar's close vs 1h EMA(ema_len)                [default]
        ema_cross          1h EMA(ema_len) vs 1h EMA(ema_slow_len) on completed bars
        live_price_vs_ema  signal bar's close vs the last completed 1h EMA (what a live chart shows)
        none               no filter: trade the first breakout either way (baseline)
    (A one-bar EMA slope is not offered: its sign always equals sign(close - EMA), so it is identical
    to ema_close.)
    1h bars are built from ALL sessions on clock hours (like a TradingView ES 1h chart), or from
    RTH only anchored at 09:30 (hourly_session = "rth"). Only 1h bars fully closed by the signal
    bar's close are used, so there is no lookahead.
  * Default: take the first close beyond the OR edge on the TREND side, even if an earlier bar closed
    beyond the other edge. first_break_only = True: only the day's very first close outside the range
    counts; if it is against the trend there is no trade that day.
  * entry_mode = "next_open" (default) fills at the open of the bar after the signal bar;
    signal_close fills at the signal bar's close (optimistic).
  * The stop is the OR midpoint rounded to the first tradeable tick beyond it (long: down, short: up).
    It fills at the stop price, or at the bar's open if the bar opens through it, plus slippage.
    The entry bar is checked for a stop hit in next_open mode (the fill happens at its open).
  * Risk (1R) = entry fill - stop. The target is a limit order at entry +/- target_r * R, rounded to the
    first tick at or beyond it; it fills at the target on touch (no slippage), or at the bar's open if the
    bar opens through it.
  * If one bar touches both stop and target, the stop is assumed hit first (conservative). Those trades
    are labelled exit_reason = "stop_same_bar" so you can see how often it happens.
  * One trade per day, 1 contract, no re-entry after a stop.

Data assumptions
  * Parquet file with columns timestamp, open, high, low, close; timestamps are naive US/Eastern
    clock time. One continuous ES series; additive back-adjusted is best, because an unadjusted
    series jumps at each roll and distorts the 1h EMA for a few sessions afterwards.
  * bar_label says whether a timestamp marks the bar's open (default) or its close. If your bars
    are close-stamped and you leave the default, the opening range is shifted by one minute.
  * Holidays and early closes come from pandas_market_calendars (NYSE) if installed. Without it,
    09:30-16:00 is assumed on every weekday with data, so CME-open / NYSE-closed holidays (MLK,
    Presidents Day, Good Friday...) would be traded. Install: pip install pandas_market_calendars

Usage: edit Config, then run  python es_orb_backtest.py
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

NY = "America/New_York"
ONE_MIN = pd.Timedelta(minutes=1)
TREND_METHODS = ("none", "ema_close", "ema_cross", "live_price_vs_ema")


@dataclass
class Config:
    data_path: str = r"D:\stock_data\futures\ES.parquet"
    out_dir: str = "orb_es_results"
    compare_trends: bool = False        # True: run every trend method side by side (ignores `trend`)

    ts_col: str = "index"           # naive US/Eastern timestamps
    bar_label: str = "open"             # "open": ts = bar start, "close": ts = bar end
    start: str | None = None            # first trade date (YYYY-MM-DD); earlier data still warms up the EMA
    end: str | None = None

    or_minutes: int = 15
    min_or_bars: int = 15               # skip the day if the OR has missing bars

    trend: str = "ema_close"
    ema_len: int = 20
    ema_slow_len: int = 50              # only used by ema_cross
    hourly_session: str = "all"         # "all" = clock-hour bars incl. overnight, "rth" = 09:30-anchored RTH bars

    first_break_only: bool = False
    latest_signal_time: str | None = None   # "HH:MM" ET on the signal bar's open time; None = no cutoff

    entry_mode: str = "next_open"       # "next_open" | "signal_close"
    tick: float = 0.25
    point_value: float = 50.0           # ES = 50, MES = 5
    entry_slip_ticks: float = 1
    stop_slip_ticks: float = 1
    close_slip_ticks: float = 1
    target_r: float | None = 2.0        # profit target in R; None = hold to the close
    commission_per_side: float = 2.50   # USD per contract incl. exchange/NFA fees

    use_calendar: bool = True


# --------------------------------------------------------------------------- data

def load_bars(cfg: Config) -> pd.DataFrame:
    """1-min bars; 'ts' = bar OPEN time, naive Eastern."""
    df = pd.read_parquet(cfg.data_path).rename(columns=str.lower)
    df = df.reset_index()
    df["ts"] = pd.to_datetime(df[cfg.ts_col])
    if cfg.bar_label == "close":
        df["ts"] -= ONE_MIN
    return df[["ts", "open", "high", "low", "close"]].sort_values("ts", kind="stable").reset_index(drop=True)


def get_sessions(bars: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per NYSE trading day: date (naive midnight), open_ts, close_ts (NY)."""
    first, last = bars["ts"].min().normalize(), bars["ts"].max().normalize()
    if cfg.use_calendar:
        try:
            import pandas_market_calendars as mcal
            sch = mcal.get_calendar("NYSE").schedule(start_date=first, end_date=last)
            return pd.DataFrame({
                "date": pd.Series(pd.DatetimeIndex(sch.index).tz_localize(None).normalize()),
                "open_ts": sch["market_open"].dt.tz_convert(NY).dt.tz_localize(None).reset_index(drop=True),
                "close_ts": sch["market_close"].dt.tz_convert(NY).dt.tz_localize(None).reset_index(drop=True),
            })
        except ImportError:
            warnings.warn("pandas_market_calendars is not installed.")
    warnings.warn("No exchange calendar: assuming 09:30-16:00 on every weekday with data. "
                  "Early closes and CME-open/NYSE-closed holidays are NOT handled.")
    days = pd.Series(bars["ts"].dt.normalize().unique())
    s = pd.DataFrame({"date": days[days.dt.dayofweek < 5].reset_index(drop=True)})
    s["open_ts"] = s["date"] + pd.Timedelta(hours=9, minutes=30)
    s["close_ts"] = s["date"] + pd.Timedelta(hours=16)
    return s


def hourly_bars(bars: pd.DataFrame, rth: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """1h OHLC + EMA + trend signs, keyed by the time each 1h bar CLOSES (h_end_ts)."""
    src, offset = (rth, "30min") if cfg.hourly_session == "rth" else (bars, "0min")
    # Naive clock-time bins are safe: DST switches at 2 a.m. Sunday, when ES is closed.
    h = (src.set_index("ts")[["open", "high", "low", "close"]]
         .resample("60min", offset=offset, label="left", closed="left")
         .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
         .dropna(subset=["close"]))
    h = h.add_prefix("h_")
    h["h_end_ts"] = h.index + pd.Timedelta(hours=1)
    h["h_ema"] = h["h_close"].ewm(span=cfg.ema_len, adjust=False, min_periods=cfg.ema_len).mean()
    h["trend_ema_close"] = np.sign(h["h_close"] - h["h_ema"]).fillna(0)
    slow = h["h_close"].ewm(span=cfg.ema_slow_len, adjust=False, min_periods=cfg.ema_slow_len).mean()
    h["trend_ema_cross"] = np.sign(h["h_ema"] - slow).fillna(0)
    return h.reset_index(drop=True)


def prepare(cfg: Config):
    bars = load_bars(cfg)
    sessions = get_sessions(bars, cfg)

    bars["date"] = bars["ts"].dt.normalize()
    tod = bars["ts"] - bars["date"]
    rth = bars[(tod >= pd.Timedelta(hours=9)) & (tod < pd.Timedelta(hours=16, minutes=15))]  # coarse pre-filter
    rth = rth.merge(sessions, on="date", how="inner")
    rth = rth[(rth["ts"] >= rth["open_ts"]) & (rth["ts"] < rth["close_ts"])].sort_values("ts").reset_index(drop=True)
    rth["k"] = rth.groupby("date").cumcount()                      # bar number within the session
    rth["mins"] = (rth["ts"] - rth["open_ts"]) / ONE_MIN           # minutes since the open

    orb = (rth[rth["mins"] < cfg.or_minutes].groupby("date")
           .agg(or_high=("high", "max"), or_low=("low", "min"), or_bars=("high", "size")))
    short_or = orb["or_bars"] < cfg.min_or_bars
    orb = orb[~short_or].copy()
    orb["or_mid"] = (orb["or_high"] + orb["or_low"]) / 2
    orb["or_width"] = orb["or_high"] - orb["or_low"]
    orb = orb.reset_index()
    if cfg.start:
        orb = orb[orb["date"] >= pd.Timestamp(cfg.start)]
    if cfg.end:
        orb = orb[orb["date"] <= pd.Timestamp(cfg.end)]

    win = sessions[(sessions["date"] >= pd.Timestamp(cfg.start or "1900-01-01"))
                   & (sessions["date"] <= pd.Timestamp(cfg.end or "2200-01-01"))]
    last = rth[rth["date"].isin(win["date"])].groupby("date").agg(last_ts=("ts", "max"), close_ts=("close_ts", "first"))
    info = {
        "sessions_in_window": len(win),
        "sessions_without_rth_data": int((~win["date"].isin(rth["date"])).sum()),
        "days_skipped_incomplete_or": int(short_or[short_or.index.isin(win["date"])].sum()),
        "days_data_ends_early": int(((last["close_ts"] - last["last_ts"]) > pd.Timedelta(minutes=6)).sum()),
        "valid_or_days": len(orb),
    }
    h = hourly_bars(bars, rth, cfg)
    return rth, orb, h, info


# --------------------------------------------------------------------------- strategy

def run(cfg: Config, rth: pd.DataFrame, orb: pd.DataFrame, h: pd.DataFrame):
    tk = cfg.tick
    nxt = cfg.entry_mode == "next_open"

    # Post-OR bars of valid days, each tagged with the last 1h bar that had CLOSED by this bar's close.
    post = rth[rth["mins"] >= cfg.or_minutes].merge(orb, on="date", how="inner")
    post["close_ts"] = post["ts"] + ONE_MIN
    post = pd.merge_asof(post.sort_values("close_ts"),
                         h[["h_end_ts", "h_close", "h_ema", "trend_ema_close", "trend_ema_cross"]],
                         left_on="close_ts", right_on="h_end_ts", direction="backward")
    post = post.sort_values(["date", "k"]).reset_index(drop=True)

    post["brk"] = np.select([post["close"] > post["or_high"], post["close"] < post["or_low"]], [1, -1], 0)
    if cfg.trend == "none":
        post["trend"] = post["brk"]
    elif cfg.trend == "live_price_vs_ema":
        post["trend"] = np.sign(post["close"] - post["h_ema"]).fillna(0)
    elif cfg.trend == "ema_cross":
        post["trend"] = post["trend_ema_cross"].fillna(0)
    else:
        post["trend"] = post["trend_ema_close"].fillna(0)

    # Signal bar: first close outside the OR in the trend direction.
    brk = post[post["brk"] != 0]
    if cfg.first_break_only:
        brk = brk.groupby("date").head(1)
    cand = brk[brk["brk"] == brk["trend"]]
    if cfg.latest_signal_time:
        hh, mm = map(int, cfg.latest_signal_time.split(":"))
        cand = cand[cand["ts"].dt.hour * 60 + cand["ts"].dt.minute <= hh * 60 + mm]
    sig = cand.groupby("date").head(1)

    tr = sig[["date", "ts", "k", "close", "brk", "trend", "or_high", "or_low", "or_mid", "or_width", "h_close", "h_ema"]]
    tr = tr.rename(columns={"ts": "signal_ts", "k": "signal_k", "close": "signal_close", "brk": "dir"})
    tr = tr.merge(rth.groupby("date")["k"].max().rename("last_k"), left_on="date", right_index=True)

    # Entry fill
    tr["entry_k"] = tr["signal_k"] + (1 if nxt else 0)
    tr["first_check_k"] = tr["signal_k"] + 1           # first bar that can hit the stop
    tr = tr[tr["first_check_k"] <= tr["last_k"]]       # need at least one bar of exposure
    tr = tr.merge(rth[["date", "k", "ts", "open"]].rename(columns={"k": "entry_k", "ts": "entry_ts", "open": "entry_bar_open"}),
                  on=["date", "entry_k"])
    if nxt:
        raw_entry = tr["entry_bar_open"]
    else:
        raw_entry = tr["signal_close"]
        tr["entry_ts"] = tr["signal_ts"] + ONE_MIN
    tr["entry_price"] = raw_entry + tr["dir"] * cfg.entry_slip_ticks * tk
    tr["stop"] = np.where(tr["dir"] == 1,
                          np.floor(tr["or_mid"] / tk + 1e-9) * tk,
                          np.ceil(tr["or_mid"] / tk - 1e-9) * tk)
    tr["risk_pts"] = tr["dir"] * (tr["entry_price"] - tr["stop"])
    if cfg.target_r:
        raw_tgt = tr["entry_price"] + tr["dir"] * cfg.target_r * tr["risk_pts"]
        tr["target"] = np.where(tr["dir"] == 1, np.ceil(raw_tgt / tk - 1e-9) * tk, np.floor(raw_tgt / tk + 1e-9) * tk)
        tr.loc[tr["risk_pts"] <= 0, "target"] = np.nan   # entry filled through the stop: no target
    else:
        tr["target"] = np.nan

    # Bars in the trade: from first_check_k to the session's last bar.
    held = rth[["date", "k", "ts", "open", "high", "low", "close"]].merge(
        tr[["date", "dir", "stop", "target", "first_check_k"]], on="date")
    held = held[held["k"] >= held["first_check_k"]].sort_values(["date", "k"])
    lng = held["dir"] == 1
    held["stop_hit"] = np.where(lng, held["low"] <= held["stop"], held["high"] >= held["stop"])
    held["tgt_hit"] = np.where(lng, held["high"] >= held["target"], held["low"] <= held["target"])  # NaN target -> False
    held["hit"] = held["stop_hit"] | held["tgt_hit"]

    ends = held.groupby("date").tail(1).set_index("date")
    ex = pd.DataFrame({"exit_k": ends["k"], "exit_ts": ends["ts"] + ONE_MIN,
                       "exit_price": ends["close"] - ends["dir"] * cfg.close_slip_ticks * tk,
                       "exit_reason": "close"})
    hits = held[held["hit"]].groupby("date").head(1).set_index("date")
    if len(hits):
        hl = hits["dir"] == 1
        stop_gap = np.where(hl, hits["open"] <= hits["stop"], hits["open"] >= hits["stop"])
        tgt_gap = np.where(hl, hits["open"] >= hits["target"], hits["open"] <= hits["target"])
        s_hit, t_hit = hits["stop_hit"].to_numpy(), hits["tgt_hit"].to_numpy()
        slip = hits["dir"] * cfg.stop_slip_ticks * tk
        ex.loc[hits.index, "exit_k"] = hits["k"]
        ex.loc[hits.index, "exit_ts"] = hits["ts"]     # filled inside this bar (bar open time)
        ex.loc[hits.index, "exit_price"] = np.select(
            [stop_gap, tgt_gap, s_hit], [hits["open"] - slip, hits["open"], hits["stop"] - slip], hits["target"])
        ex.loc[hits.index, "exit_reason"] = np.select(
            [stop_gap, tgt_gap, s_hit & t_hit, s_hit], ["stop_gap", "target_gap", "stop_same_bar", "stop"], "target")

    # Excursions over bars held (the exit bar is included whole, so MFE on stopped trades is approximate).
    held = held.merge(ex[["exit_k"]], left_on="date", right_index=True)
    ext = held[held["k"] <= held["exit_k"]].groupby("date").agg(max_high=("high", "max"), min_low=("low", "min"))
    tr = tr.merge(ex, left_on="date", right_index=True).merge(ext, left_on="date", right_index=True)

    long = tr["dir"] == 1
    tr["side"] = np.where(long, "long", "short")
    tr["pnl_pts"] = tr["dir"] * (tr["exit_price"] - tr["entry_price"])                 # after slippage
    tr["pnl_usd"] = tr["pnl_pts"] * cfg.point_value - 2 * cfg.commission_per_side      # after commission
    tr["r_multiple"] = np.where(tr["risk_pts"] > 0, tr["pnl_pts"] / tr["risk_pts"].where(tr["risk_pts"] > 0), np.nan)
    tr["mfe_pts"] = np.where(long, tr["max_high"] - tr["entry_price"], tr["entry_price"] - tr["min_low"])
    tr["mae_pts"] = np.where(long, tr["entry_price"] - tr["min_low"], tr["max_high"] - tr["entry_price"])
    tr["minutes_held"] = (tr["exit_ts"] - tr["entry_ts"]) / ONE_MIN

    cols = ["date", "side", "dir", "or_high", "or_low", "or_mid", "or_width", "h_close", "h_ema",
            "signal_ts", "signal_close", "entry_ts", "entry_price", "stop", "target", "risk_pts",
            "exit_ts", "exit_price", "exit_reason", "minutes_held",
            "pnl_pts", "pnl_usd", "r_multiple", "mfe_pts", "mae_pts"]
    tr = tr[cols].sort_values("date").reset_index(drop=True)

    daily = pd.Series(0.0, index=pd.DatetimeIndex(orb["date"]), name="pnl_usd")
    daily.loc[pd.DatetimeIndex(tr["date"])] = tr["pnl_usd"].to_numpy()
    return tr, daily


# --------------------------------------------------------------------------- reporting

def summarize(tr: pd.DataFrame, daily: pd.Series, cfg: Config) -> dict:
    p = tr["pnl_usd"]
    gw, gl = p[p > 0].sum(), -p[p < 0].sum()
    eq = daily.cumsum()
    sd = daily.std()
    return {
        "trend": cfg.trend,
        "days": len(daily),
        "trades": len(tr),
        "trade_pct_of_days": len(tr) / len(daily) if len(daily) else np.nan,
        "win_rate": (p > 0).mean(),
        "avg_win_usd": p[p > 0].mean(),
        "avg_loss_usd": p[p <= 0].mean(),
        "profit_factor": gw / gl if gl > 0 else np.inf,
        "expectancy_usd": p.mean(),
        "expectancy_pts": tr["pnl_pts"].mean(),
        "avg_r": tr["r_multiple"].mean(),
        "stopped_pct": tr["exit_reason"].str.startswith("stop").mean(),
        "target_pct": tr["exit_reason"].str.startswith("target").mean(),
        "total_usd": p.sum(),
        "max_dd_usd": (eq - eq.cummax().clip(lower=0)).min(),
        "sharpe_ann": daily.mean() / sd * np.sqrt(252) if sd > 0 else np.nan,
        "long_trades": int((tr["dir"] == 1).sum()),
        "long_usd": p[tr["dir"] == 1].sum(),
        "short_trades": int((tr["dir"] == -1).sum()),
        "short_usd": p[tr["dir"] == -1].sum(),
    }


def by_year(tr: pd.DataFrame) -> pd.DataFrame:
    yr = tr["date"].dt.year.rename("year")
    out = tr.groupby(yr).agg(trades=("pnl_usd", "size"), pnl_usd=("pnl_usd", "sum"), avg_r=("r_multiple", "mean"))
    out.insert(1, "win_rate", (tr["pnl_usd"] > 0).groupby(yr).mean())
    side = tr.pivot_table(index=yr, columns="side", values="pnl_usd", aggfunc="sum", fill_value=0)
    return out.join(side.add_suffix("_usd")).round(3)


def fmt(d: dict) -> str:
    return "\n".join(f"  {k:<20} {v:,.3f}" if isinstance(v, (float, np.floating)) else f"  {k:<20} {v}"
                     for k, v in d.items())


# --------------------------------------------------------------------------- main

def main():
    cfg = Config()
    compare = cfg.compare_trends
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    rth, orb, h, info = prepare(cfg)
    print("Data check\n" + fmt(info) + "\n")

    rows = []
    for method in (TREND_METHODS if compare else (cfg.trend,)):
        c = replace(cfg, trend=method)
        tr, daily = run(c, rth, orb, h)
        tr.to_csv(out / f"trades_{method}.csv", index=False)
        daily.to_csv(out / f"daily_{method}.csv")
        s = summarize(tr, daily, c)
        rows.append(s)
        if not compare:
            print(f"Summary (trend={method}, target_r={c.target_r}, entry={c.entry_mode}, "
                  f"first_break_only={c.first_break_only})\n" + fmt(s))
            print("\nBy exit reason\n", tr.groupby("exit_reason")["pnl_usd"].agg(["count", "mean", "sum"]).round(2))
            print("\nBy year\n", by_year(tr))
    if compare:
        tbl = pd.DataFrame(rows).set_index("trend").T
        tbl.to_csv(out / "compare_trend_methods.csv")
        with pd.option_context("display.float_format", "{:,.3f}".format, "display.width", 160):
            print(tbl)
    print(f"\nFiles written to {out.resolve()}")


if __name__ == "__main__":
    main()