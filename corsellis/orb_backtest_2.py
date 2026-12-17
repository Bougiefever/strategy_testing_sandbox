"""
Gap-Up ORB backtest on Jack's Live Trading Room tickers (long only).

INPUTS
  bars     : 1-min regular-session bars, one row per ticker per minute.
             Timestamps are bar START times, naive Eastern.
  signals  : one row per posting: ticker, posted_at, removed_at (NaT allowed).
             Pre-filter to strategy == 'ORB' before calling.

Edit COLS below so the right-hand names match your DataFrame columns.

RULES (all switchable in Params)
  Opening range (OR)  : high/low of the first `or_minutes` minutes after 09:30.
  Trade window        : after the OR completes AND after the ticker is posted,
                        before it is removed (and before `last_entry`).
  Entry trigger       : 1-min breakout above OR high.
      'next_open'  - bar CLOSES above OR high (+ filters) -> fill next bar's open.
      'stop'       - resting buy-stop at OR high + tick; filters use the PRIOR
                     bar's close/VWAP so nothing from inside the entry bar is used.
  Filters             : close > 5m 6 & 21 EMA, MACD > signal, (opt) above VWAP,
                        (opt) first-minute RVOL, (opt) green OR, (opt) risk% cap.
  Stop                : low of day so far - buffer (Jack: LOD by $0.01).
  Exit                : stop | EMA6 / EMA21 / MACD-bear rule on bar close (fills
                        next open) | optional R target | end of day.
One trade per ticker per day (first valid trigger).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from datetime import datetime
from pathlib import Path

from collections import Counter

import numpy as np
import pandas as pd

REJECTS: Counter = Counter()


def _rej(reason: str):
    REJECTS[reason] += 1
    return None

# canonical name -> your column name
COLS = dict(
    ticker="symbol", ts="time",
    open="open", high="high", low="low", close="close", volume="volume",
    vwap="VWAP", ema6="ema_5m_21", ema21="ema_5m_6",
    macd="MACD", macd_sig="MACD_Signal",
    rvol="first_minute_rvol_10d", adr="adr_pct",
)


@dataclass(frozen=True)
class Params:
    or_minutes: int = 5
    entry_mode: str = "next_open"        # 'next_open' | 'stop'
    above_emas: bool = True
    macd_pos: bool = True
    above_vwap: bool = False
    green_or: bool = False               # OR close > OR open ("positive initial reaction")
    min_rvol: float | None = None
    max_risk_adr: float | None = None    # require risk% <= this * ADR%
    exit_mode: str = "ema21"             # 'ema6' | 'ema21' | 'macd' | 'eod'
    target_r: float | None = None
    stop_buffer: float = 0.01
    tick: float = 0.01
    slippage: float = 0.01               # $/share, applied on entry and exit
    last_entry: str = "15:00"
    min_risk: float = 0.02               # skip degenerate stops
    min_risk_pct: float = 0.0            # skip stops tighter than this % of entry (unrealistic fills)
    # --- early (pre-OR-complete) entries ---------------------------------
    early_minutes: int | None = None     # earliest entry = 09:30 + this; None -> or_minutes (old behavior)
    strong_candle: bool = False          # require a strong signal bar (next_open mode only)
    min_close_pos: float = 0.70          # (close-low)/(high-low) of signal bar
    min_body_frac: float = 0.60          # green body / bar range
    min_bar_adr_frac: float | None = None  # bar range % must be >= this * ADR%
    relax_early_filters: bool = True     # skip 5m EMA/MACD filters before the first 5m bar completes (09:35)


def canon(bars: pd.DataFrame) -> pd.DataFrame:
    """Rename to canonical columns and add a normalized-date key."""
    b = bars.rename(columns={v: k for k, v in COLS.items() if v in bars.columns}).copy()
    b["ts"] = pd.to_datetime(b["ts"])
    b["d"] = b["ts"].dt.normalize()
    return b


def simulate(day: pd.DataFrame, posted, removed, p: Params) -> dict | None:
    d0 = day["ts"].iloc[0].normalize()
    start = d0 + pd.Timedelta(hours=9, minutes=30)
    end = d0 + pd.Timedelta(hours=15, minutes=59)
    day = day[(day["ts"] >= start) & (day["ts"] <= end)].sort_values("ts").reset_index(drop=True)
    n = len(day)
    if n < 30:
        return _rej('too_few_bars')

    or_end = start + pd.Timedelta(minutes=p.or_minutes)
    or_mask = (day["ts"] < or_end).to_numpy()
    if or_mask.sum() < max(1, int(0.6 * p.or_minutes)):
        return _rej('or_bars_missing')

    early = p.or_minutes if p.early_minutes is None else p.early_minutes
    if early < p.or_minutes and p.green_or:
        raise ValueError("green_or needs the completed OR; set early_minutes=None or green_or=False")
    if p.strong_candle and p.entry_mode != "next_open":
        raise ValueError("strong_candle needs entry_mode='next_open' (a stop fill can't see the bar's close)")

    o, h, l, c = (day[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    vw, e6, e21 = (day[k].to_numpy(float) for k in ("vwap", "ema6", "ema21"))
    mc, ms = day["macd"].to_numpy(float), day["macd_sig"].to_numpy(float)
    rv = day["rvol"].to_numpy(float) if "rvol" in day else np.full(n, np.nan)
    adr = float(day["adr"].iloc[0]) if "adr" in day else np.nan
    tsl = list(day["ts"])

    orh, orl = h[or_mask].max(), l[or_mask].min()
    or_open, or_close = o[or_mask][0], c[or_mask][-1]
    if p.green_or and not or_close > or_open:
        return _rej('or_not_green')

    lod = np.minimum.accumulate(l)
    prev = lambda a: np.r_[np.nan, a[:-1]]
    prev_c, prev_vw, prev_lod = prev(c), prev(vw), prev(lod)
    hh_prev = prev(np.maximum.accumulate(h))      # highest high of all PRIOR bars today
    ma_ready = start + pd.Timedelta(minutes=5)    # first completed 5m bar of the session

    def level(i: int) -> float:
        # inside the OR, break the running high; after it, break the final OR high
        return hh_prev[i] if tsl[i] < or_end else orh

    # ---- trade window --------------------------------------------------
    first_ok = start + pd.Timedelta(minutes=early)
    earliest = first_ok
    if pd.notna(posted):
        lag = pd.Timedelta(minutes=1) if p.entry_mode == "next_open" else pd.Timedelta(0)
        earliest = max(first_ok, posted.ceil("min") - lag)
    latest = pd.Timestamp(f"{d0.date()} {p.last_entry}")
    if pd.notna(removed):
        latest = min(latest, removed)
    cand = np.flatnonzero(((day["ts"] >= earliest) & (day["ts"] < latest)).to_numpy())

    def strong_ok(i: int) -> bool:
        if not p.strong_candle:
            return True
        rng = h[i] - l[i]
        if rng <= 0 or c[i] <= o[i]:
            return False
        if (c[i] - l[i]) / rng < p.min_close_pos or (c[i] - o[i]) / rng < p.min_body_frac:
            return False
        if p.min_bar_adr_frac is not None and not (rng / c[i] * 100 >= p.min_bar_adr_frac * adr):
            return False
        return True

    def filters_ok(i: int, use_prev: bool) -> bool:
        px = prev_c[i] if use_prev else c[i]
        vwp = prev_vw[i] if use_prev else vw[i]
        skip_ma = p.relax_early_filters and tsl[i] < ma_ready
        if p.above_emas and not skip_ma and not (px > e6[i] and px > e21[i]):
            return False
        if p.macd_pos and not skip_ma and not (mc[i] > ms[i]):
            return False
        if p.above_vwap and not (px > vwp):
            return False
        if p.min_rvol is not None and not (rv[i] >= p.min_rvol):
            return False
        return True

    # ---- entry ---------------------------------------------------------
    entry_i = entry_px = stop_lod = None
    for i in cand:
        if p.entry_mode == "next_open":
            if c[i] > level(i) and strong_ok(i) and filters_ok(i, False) and i + 1 < n:
                entry_i, entry_px, stop_lod = i + 1, o[i + 1], lod[i]
                break
        else:
            trig = level(i) + p.tick
            if i >= 1 and h[i] >= trig and filters_ok(i, True):
                entry_i, entry_px, stop_lod = i, max(o[i], trig), prev_lod[i]
                break
    if entry_i is None:
        return _rej('no_trigger_in_window')

    entry_px += p.slippage
    stop = stop_lod - p.stop_buffer
    risk = entry_px - stop
    if risk < p.min_risk:
        return _rej('risk_too_small')
    risk_pct = risk / entry_px * 100
    if risk_pct < p.min_risk_pct:
        return _rej('risk_pct_too_small')
    if p.max_risk_adr is not None and not (risk_pct <= p.max_risk_adr * adr):
        return _rej('risk_over_adr_cap')

    # ---- exit ----------------------------------------------------------
    target = entry_px + p.target_r * risk if p.target_r else None
    exit_i, exit_px, reason = n - 1, c[-1], "eod"
    for k in range(entry_i, n):
        if l[k] <= stop:
            exit_i, reason = k, "stop"
            exit_px = stop if k == entry_i else min(stop, o[k])
            break
        if target is not None and h[k] >= target:
            exit_i, exit_px, reason = k, max(target, o[k]) if k > entry_i else target, "target"
            break
        rule = (
            (p.exit_mode == "ema6" and c[k] < e6[k])
            or (p.exit_mode == "ema21" and c[k] < e21[k])
            or (p.exit_mode == "macd" and mc[k] < ms[k])
        )
        if rule:
            exit_i, reason = (k + 1, "rule") if k + 1 < n else (k, "rule")
            exit_px = o[k + 1] if k + 1 < n else c[k]
            break
    exit_px -= p.slippage

    seg = slice(entry_i, min(exit_i, n - 1) + 1)
    return dict(
        entry_time=tsl[entry_i], exit_time=tsl[exit_i], entry=entry_px, stop=stop,
        exit=exit_px, exit_reason=reason, risk_pct=risk_pct, adr=adr,
        or_range_pct=(orh - orl) / or_open * 100, or_minutes=p.or_minutes,
        R=(exit_px - entry_px) / risk,
        ret_pct=(exit_px / entry_px - 1) * 100,
        mfe_R=(h[seg].max() - entry_px) / risk,
        mae_R=(l[seg].min() - entry_px) / risk,
        hold_min=(tsl[exit_i] - tsl[entry_i]).total_seconds() / 60,
        rvol=rv[entry_i],
    )


def run_backtest(bars: pd.DataFrame, signals: pd.DataFrame, p: Params, _prepared=None) -> pd.DataFrame:
    """Returns one row per trade."""
    groups = _prepared if _prepared is not None else prepare(bars)
    sig = signals.copy()
    sig["posted_at"] = pd.to_datetime(sig["posted_at"])
    sig["removed_at"] = pd.to_datetime(sig.get("removed_at"))
    sig["d"] = sig["posted_at"].dt.normalize()
    sig = sig.sort_values("posted_at")

    out, seen = [], set()
    for r in sig.itertuples():
        key = (r.ticker, r.d)
        if key in seen:
            REJECTS['duplicate_posting_same_day'] += 1
            continue
        if key not in groups:
            REJECTS['no_bars_for_ticker_day'] += 1
            continue
        t = simulate(groups[key], r.posted_at, r.removed_at, p)
        if t:
            seen.add(key)
            out.append(dict(ticker=r.ticker, date=r.d, posted_at=r.posted_at, **t))
    return pd.DataFrame(out)


def prepare(bars: pd.DataFrame) -> dict:
    b = canon(bars)
    return {k: v for k, v in b.groupby(["ticker", "d"])}


def funnel(bars, signals, p: Params) -> pd.Series:
    """Where do postings drop out? Counts every rejection reason for one Params setting."""
    REJECTS.clear()
    t = run_backtest(bars, signals, p)
    res = pd.Series(dict(REJECTS))
    res["postings_total"] = len(signals)
    res["TRADES"] = len(t)
    return res


def summarize(t: pd.DataFrame) -> pd.Series:
    if t.empty:
        return pd.Series(dict(n=0))
    w, lo = t.loc[t.R > 0, "R"], t.loc[t.R <= 0, "R"]
    eq = t.sort_values("entry_time")["R"].cumsum()
    return pd.Series(dict(
        n=len(t), win_rate=(t.R > 0).mean(), avg_R=t.R.mean(), median_R=t.R.median(),
        total_R=t.R.sum(), avg_win_R=w.mean(), avg_loss_R=lo.mean(),
        profit_factor=w.sum() / abs(lo.sum()) if lo.sum() != 0 else np.nan,
        avg_ret_pct=t.ret_pct.mean(), stop_rate=(t.exit_reason == "stop").mean(),
        avg_hold_min=t.hold_min.mean(), avg_risk_pct=t.risk_pct.mean(),
        max_dd_R=(eq - eq.cummax()).min(),
    ))


def sweep(bars, signals, base: Params, **grid) -> pd.DataFrame:
    """e.g. sweep(bars, sigs, Params(), or_minutes=[5,15,30], exit_mode=['ema6','ema21','macd','eod'])"""
    groups = prepare(bars)
    rows = []
    for combo in product(*grid.values()):
        p = replace(base, **dict(zip(grid.keys(), combo)))
        s = summarize(run_backtest(bars, signals, p, _prepared=groups))
        rows.append({**dict(zip(grid.keys(), combo)), **s.to_dict()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data_folder = Path(r'D:\stock_data\corsellis\dates_data')
    files = [x for x in data_folder.iterdir() if x.is_file()]
    date_strings = list(set([x.stem[:10] for x in files]))
    dates = [datetime.strptime(d, '%Y_%m_%d') for d in date_strings]
    dates.sort()
    
    dfs = []
    sig_dfs = []
    for d in date_strings:
        signals_fn = f'{d}_corsellis_tickers.csv'
        sigs = pd.read_csv(data_folder / signals_fn, parse_dates=['date'])
        data_fn = f'{d}_data.csv'
        df = pd.read_csv(data_folder / data_fn, parse_dates=['time'])
        dfs.append(df)
        sig_dfs.append(sigs)
        
    bars = pd.concat(dfs, ignore_index=True)

    
    signals = pd.concat(sig_dfs, ignore_index=True)
    signals['posted_at'] = signals.apply(lambda x:  pd.Timestamp(f'{str(x['date'].date())} {x['first_seen']}'), axis=1)
    signals['removed_at'] = signals.apply(lambda x:  pd.Timestamp(f'{str(x['date'].date())} {x['removed']}'), axis=1)
    signals = signals[signals['section'] == 'ORB']
    trades = run_backtest(bars, signals, Params(or_minutes=1))
    
    print(bars[['ema_5m_6', 'ema_5m_21']].describe().loc[['mean', 'min', 'max']])   # use your real column names
    print("ema6 > ema21 share:", (bars['ema_5m_6'] > bars['ema_5m_21']).mean())
    
        # 0. Sanity: which EMA is the faster one? (6 should be above 21 in an uptrend)


    print(summarize(trades))
    print(sweep(bars, signals, Params(), or_minutes=[5, 15, 30], exit_mode=["ema6", "ema21", "macd", "eod"]))
    # bars = pd.read_parquet("...");  signals = pd.read_csv("...", parse_dates=["posted_at", "removed_at"])
    # signals = signals[signals.strategy == "ORB"]
    # trades = run_backtest(bars, signals, Params(or_minutes=5))
    # print(summarize(trades))
    # print(sweep(bars, signals, Params(), or_minutes=[5, 15, 30], exit_mode=["ema6", "ema21", "macd", "eod"]))
    
    grid = sweep(bars, signals, Params(exit_mode='ema6', min_risk_pct=0.5),
                early_minutes=[None, 1, 2],
                strong_candle=[False, True],
                entry_mode=['next_open'])
    print(grid[['early_minutes','strong_candle','n','win_rate','avg_R','median_R','profit_factor','stop_rate','max_dd_R']])

    # Bucket trades by entry time
    t =run_backtest(bars, signals, Params(early_minutes=1, strong_candle=True, exit_mode='ema6', min_risk_pct=0.5))
    t['bucket'] = pd.cut(t.entry_time.dt.hour*60 + t.entry_time.dt.minute,
                        [570, 575, 585, 600, 960], labels=['<9:35','9:35-9:45','9:45-10:00','later'], right=False)
    print(t.groupby('bucket').R.agg(['count','mean','median']))
