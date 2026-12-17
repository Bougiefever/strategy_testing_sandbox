"""
5-minute ORB with an ATR stop, held to the close -- Zarattini & Aziz (SSRN 4416622), Section 4.
QQQ, 1-minute regular-session bars.

Rules
  Opening candle  1-min bars 09:30-09:34 (bar-start times, New York). All five bars required.
  Direction       sign(close of 09:34 bar - open of 09:30 bar).
  Doji (skip day) "exact": body == 0 (the paper)
                  "atr":   |body| <= k * ATR
                  "range": |body| <= k * (high - low) of the opening candle
  Entry           open of the 09:35 bar.
  Stop            entry -/+ stop_atr_frac * ATR. ATR = 14-day ATR of regular-session daily bars,
                  completed days only (no look-ahead). Checked from the entry bar onward; fills at the
                  stop, or at the bar's open if the bar opens through it.
  Exit            close of the day's last bar if the stop isn't hit (early-close days handled).
  Sizing          shares = floor(min(risk_pct * equity / R, max_leverage * equity / entry)), compounding.
  Costs           commission and adverse slippage, both $/share per side.

Doji days are also simulated as "shadow" trades (never booked) so the filter can be judged:
if skipped days average about the same R as traded days, the filter only cuts trade count.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

NY = "America/New_York"
OR_START, ENTRY_MIN, RTH_END = 570, 575, 960  # minutes after midnight, New York time


@dataclass(frozen=True)
class Config:
    # data
    data_path: str = "QQQ.parquet"
    ts_col: str | None = "timestamp"  # None -> timestamps are the DataFrame index
    data_tz: str = NY                 # timezone of naive timestamps (ignored if already tz-aware)
    bar_stamp: str = "auto"           # "start", "end" or "auto" (detected from each day's first bar)
    # test window -- the ATR warms up on all data before `start`
    start: str = "2016-01-01"
    end: str | None = None
    # strategy
    atr_len: int = 14
    atr_method: str = "rma"           # "rma" (Wilder, same as TradingView ta.atr) or "sma"
    stop_atr_frac: float = 0.1
    doji_method: str = "range"        # "exact", "atr" or "range"
    doji_k: float = 0.05              # 0.10 = 10% of ATR / of the opening candle's range
    # execution and account
    slippage: float = 0.01             # $/share per side, always adverse
    commission: float = 0.0005        # $/share per side
    start_equity: float = 25_000.0
    risk_pct: float = 0.01
    max_leverage: float = 4.0


# ----------------------------------------------------------------------------- data

def load_bars(cfg: Config) -> pd.DataFrame:
    """Regular-session 1-min bars: ts (bar start, NY), date, mod (minute of day), open, high, low, close."""
    raw = pd.read_parquet(cfg.data_path)
    if cfg.ts_col is None:
        raw = raw.reset_index()
        ts_col = raw.columns[0]
    else:
        ts_col = cfg.ts_col
    raw.columns = [str(c).lower() for c in raw.columns]
    ts = pd.to_datetime(raw[str(ts_col).lower()])
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(cfg.data_tz)
    df = raw[["open", "high", "low", "close"]].astype(float)
    df["ts"] = ts.dt.tz_convert(NY)
    df = df.dropna().drop_duplicates("ts").sort_values("ts").reset_index(drop=True)

    # Bad prints: drop bars with a zero/negative price or high < low; widen high/low to contain
    # open/close (some feeds take the open from the auction and high/low from trades).
    bad = (df[["open", "high", "low", "close"]] <= 0).any(axis=1) | (df["high"] < df["low"])
    if bad.any():
        days_hit = sorted(df.loc[bad, "ts"].dt.tz_convert(NY).dt.date.unique())
        print(f"load_bars: dropped {int(bad.sum())} bad bars on {len(days_hit)} days, e.g. {days_hit[:10]}")
        df = df.loc[~bad].reset_index(drop=True)
    df["high"] = df[["high", "open", "close"]].max(axis=1)
    df["low"] = df[["low", "open", "close"]].min(axis=1)

    local = df["ts"].dt.tz_localize(None)
    df["date"] = local.dt.normalize()
    df["mod"] = local.dt.hour * 60 + local.dt.minute

    stamp = cfg.bar_stamp
    if stamp == "auto":
        first_min = df.groupby("date")["mod"].min().mode().iloc[0]
        stamp = {OR_START: "start", OR_START + 1: "end"}.get(int(first_min))
        if stamp is None:
            raise ValueError(f"Most days start at minute {first_min}; expected 570 (09:30) or 571 (09:31).")
    if stamp == "end":  # convert bar-end stamps to bar-start stamps
        df["ts"] -= pd.Timedelta(minutes=1)
        df["mod"] -= 1

    rth = (df["mod"] >= OR_START) & (df["mod"] < RTH_END)
    return df.loc[rth].reset_index(drop=True)


def wilder(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's RMA seeded with the SMA of the first n values (TradingView's ta.rma)."""
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1] = x[:n].mean()
        for i in range(n, len(x)):
            out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def prior_day_atr(bars: pd.DataFrame, cfg: Config) -> pd.Series:
    """ATR of regular-session daily bars, shifted so each day sees only completed prior days."""
    d = bars.groupby("date").agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    pc = d["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    if cfg.atr_method == "rma":
        atr = pd.Series(wilder(tr.to_numpy(), cfg.atr_len), index=d.index)
    else:
        atr = tr.rolling(cfg.atr_len).mean()
    return atr.shift(1)


# ----------------------------------------------------------------------------- signals and outcomes

def build_days(bars: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per day: opening candle, doji/direction, and the trade outcome per share and in R."""
    days = bars.loc[bars["mod"] < ENTRY_MIN].groupby("date").agg(
        or_open=("open", "first"), or_high=("high", "max"), or_low=("low", "min"), or_close=("close", "last"),
        or_first=("mod", "min"), or_last=("mod", "max"), or_n=("mod", "size"))
    entry = bars.loc[bars["mod"] == ENTRY_MIN].groupby("date")["open"].first().rename("entry")
    eod = bars.groupby("date").agg(eod_close=("close", "last"), eod_mod=("mod", "last"))
    days = days.join(entry).join(eod)
    days["atr"] = prior_day_atr(bars, cfg)

    days["body"] = days["or_close"] - days["or_open"]
    days["or_range"] = days["or_high"] - days["or_low"]
    if cfg.doji_method == "exact":
        thr = pd.Series(0.0, index=days.index)
    elif cfg.doji_method == "atr":
        thr = cfg.doji_k * days["atr"]
    elif cfg.doji_method == "range":
        thr = cfg.doji_k * days["or_range"]
    else:
        raise ValueError(f"unknown doji_method {cfg.doji_method!r}")
    days["side"] = np.sign(days["body"]).astype(int)  # direction before the doji filter
    doji = (days["body"].abs() <= thr + 1e-9) | (days["side"] == 0)

    complete = ((days["or_first"] == OR_START) & (days["or_last"] == ENTRY_MIN - 1)
                & (days["or_n"] == 5) & days["entry"].notna())
    days["status"] = np.select([~complete, days["atr"].isna(), doji], ["bad_data", "no_atr", "doji"], "trade")

    # Simulate every tradeable day, including doji days (shadow trades, never booked).
    sim = days.loc[days["status"].isin(["trade", "doji"]) & (days["side"] != 0)].copy()
    sim["stop_dist"] = cfg.stop_atr_frac * sim["atr"]
    sim["stop"] = sim["entry"] - sim["side"] * sim["stop_dist"]

    post = bars.loc[bars["mod"] >= ENTRY_MIN, ["date", "mod", "open", "high", "low"]]
    post = post.merge(sim[["side", "stop"]], left_on="date", right_index=True, how="inner")
    post = post.sort_values(["date", "mod"])
    hit = np.where(post["side"] > 0, post["low"] <= post["stop"], post["high"] >= post["stop"])
    first = post.loc[hit].groupby("date").head(1).set_index("date")
    fill = np.where(first["side"] > 0, np.minimum(first["open"], first["stop"]),
                    np.maximum(first["open"], first["stop"]))

    sim["stop_hit"] = sim.index.isin(first.index)
    sim["exit"] = sim["eod_close"]
    sim.loc[first.index, "exit"] = fill
    sim["exit_mod"] = sim["eod_mod"]
    sim.loc[first.index, "exit_mod"] = first["mod"].to_numpy()

    move = sim["side"] * (sim["exit"] - sim["entry"])
    sim["pnl_ps"] = move - 2 * cfg.slippage - 2 * cfg.commission  # net $/share
    sim["r_gross"] = move / sim["stop_dist"]
    sim["r_net"] = sim["pnl_ps"] / sim["stop_dist"]

    cols = ["stop_dist", "stop", "stop_hit", "exit", "exit_mod", "pnl_ps", "r_gross", "r_net"]
    return days.join(sim[cols])


# ----------------------------------------------------------------------------- account

def run_equity(days: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Compounding equity over the test window. Only 'trade' days are booked."""
    eq = cfg.start_equity
    eq_start, shares, pnl, capped = [], [], [], []
    for r in days.itertuples():
        s, p, c = 0.0, 0.0, False
        if r.status == "trade" and eq > 0:
            risk_sh = cfg.risk_pct * eq / r.stop_dist
            lev_sh = cfg.max_leverage * eq / r.entry
            s = float(np.floor(min(risk_sh, lev_sh)))
            c = lev_sh < risk_sh
            p = s * r.pnl_ps
        eq_start.append(eq)
        shares.append(s)
        pnl.append(p)
        capped.append(c)
        eq += p
    out = days.assign(eq_start=eq_start, shares=shares, pnl=pnl, capped=capped)
    out["equity"] = out["eq_start"] + out["pnl"]
    out["ret"] = out["pnl"] / out["eq_start"]
    return out


def summarize(res: pd.DataFrame, cfg: Config) -> dict:
    if res.empty:
        return {"days": 0}
    t = res.loc[res["status"] == "trade"]
    shadow = res.loc[(res["status"] == "doji") & res["r_net"].notna()]
    curve = pd.concat([pd.Series([cfg.start_equity]), res["equity"].reset_index(drop=True)])
    years = max((res.index[-1] - res.index[0]).days / 365.25, 1e-9)
    total = res["equity"].iloc[-1] / cfg.start_equity - 1
    ret = res["ret"]  # every trading day, 0 when flat
    wins, losses = t.loc[t["r_net"] > 0, "r_net"].sum(), -t.loc[t["r_net"] < 0, "r_net"].sum()
    return {
        "days": len(res),
        "trades": len(t),
        "long share": (t["side"] > 0).mean(),
        "doji skipped": int((res["status"] == "doji").sum()),
        "bad data / no ATR": int(res["status"].isin(["bad_data", "no_atr"]).sum()),
        "win rate": (t["r_net"] > 0).mean(),
        "avg R net": t["r_net"].mean(),
        "avg R gross": t["r_gross"].mean(),
        "profit factor": wins / losses if losses > 0 else np.nan,
        "stopped out": t["stop_hit"].mean(),
        "avg R long": t.loc[t["side"] > 0, "r_net"].mean(),
        "avg R short": t.loc[t["side"] < 0, "r_net"].mean(),
        "doji shadow trades": len(shadow),
        "doji shadow avg R": shadow["r_net"].mean(),
        "leverage-capped": t["capped"].mean(),
        "avg risk % equity": (t["shares"] * t["stop_dist"] / t["eq_start"]).mean(),
        "total return": total,
        "CAGR": (1 + total) ** (1 / years) - 1 if total > -1 else -1.0,
        "ann vol": ret.std() * np.sqrt(252),
        "Sharpe": ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else np.nan,
        "max drawdown": (curve / curve.cummax() - 1).min(),
        "final equity": res["equity"].iloc[-1],
    }


def backtest(bars: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    days = build_days(bars, cfg).loc[cfg.start:cfg.end]
    res = run_equity(days, cfg)
    return res, summarize(res, cfg)


# ----------------------------------------------------------------------------- run

if __name__ == "__main__":
    base = Config(data_path=r"D:\stock_data\futures\NQ_.parquet", ts_col="quote_datetime", start="2016-01-04", doji_k=.1)  # set your file, timestamp column and doji settings here
    bars = load_bars(base)

    # The paper picked 5% ATR / EoD on 2016-01-01..2023-02-17, so that window is in-sample.
    windows = {"IS 2016-2023/02/17": ("2016-01-01", "2023-02-17"), "OOS 2023/02/18-": ("2023-02-18", None)}
    table = {}
    for name, (s, e) in windows.items():
        for slip in (0.0, 0.01, 0.02):
            _, stats = backtest(bars, replace(base, start=s, end=e, slippage=slip))
            table[(name, f"slip {slip * 100:.0f}c")] = stats
    pd.set_option("display.width", 200)
    print(pd.DataFrame(table).to_string(float_format=lambda v: f"{v:,.4f}"))

    log, _ = backtest(bars, base)
    log.to_csv("orb_atr_trade_log.csv")
    print("\nTrade log (all days, incl. skipped and shadow) -> orb_atr_trade_log.csv")