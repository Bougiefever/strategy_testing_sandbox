import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time
import talib
import itertools
from utility import *
from numba import njit
import csv

STOP, TRAIL, EOD = 0, 1, 2
REASONS = np.array(["stop_loss", "trailing_stop", "eod"])

def resample_bars(df1, minutes):
    if (minutes == 1):
        return df1
    out = df1.resample(f"{minutes}min", label="left", closed="left").agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    })
    return out.dropna(subset=["open"])

def add_efficiency_ratio(df, n=20, col="close", by_session=False):
    """
    Kaufman efficiency ratio:
        ER = |close(t) - close(t-n)| / sum(|close(i) - close(i-1)|, i = t-n+1 .. t)
    1 = straight-line move, 0 = all chop. NaN until n bars of history.
    by_session=True: only use bars from the same day (no overnight gap in the window).
    """
    c = df[col]
    abs_diff = c.diff().abs()
    if by_session:
        first_bar = ~df.index.normalize().duplicated()
        abs_diff = abs_diff.mask(first_bar)
    path = abs_diff.rolling(n, min_periods=n).sum()
    net = (c - c.shift(n)).abs()
    er = (net / path).where(path > 0, 0.0)
    df[f"er{n}"] = er.where(path.notna())
    return df

def add_noise_band(df, lookback=14, vm=1.0, bar_label="start",
                   rth_start="09:30", rth_end="16:00", short_session_minutes=60):
    """
    Noise band on a DataFrame that may include overnight bars.
    df: DatetimeIndex in ET, columns open/high/low/close.
    bar_label: "start" if the 09:30 bar is stamped 09:30, "end" if it is stamped 09:35.

    m[slot]  = mean of |close[slot] / O - 1| over the previous `lookback` full cash sessions
    O        = today's cash open (open of the first RTH bar)
    P        = previous cash session close (close of its last RTH bar)
    upper    = max(O, P) * (1 + vm * m)
    lower    = min(O, P) * (1 - vm * m)
    Only RTH bars get values; overnight bars are NaN (noise_signal 0).
    """
    df = df.sort_index().copy()
    t = df.index.time
    s, e = pd.Timestamp(rth_start).time(), pd.Timestamp(rth_end).time()
    rth_mask = (t >= s) & (t < e) if bar_label == "start" else (t > s) & (t <= e)
    rth = df.loc[rth_mask]

    session = rth.index.normalize()
    slot = rth.index.hour * 60 + rth.index.minute

    g = rth.groupby(session)
    O = g["open"].first()
    P = g["close"].last().shift(1)

    # full vs. half-day cash sessions
    last_slot = pd.Series(slot, index=rth.index).groupby(session).max()
    full = last_slot > last_slot.mode().iloc[0] - short_session_minutes

    # |close at slot / O - 1|, one row per session, one column per candle time
    closes = (pd.DataFrame({"s": session, "t": slot, "c": rth["close"].to_numpy()})
              .pivot_table(index="s", columns="t", values="c", aggfunc="last")
              .ffill(axis=1))
    move = closes.div(O, axis=0).sub(1).abs()

    # m = mean over the previous `lookback` full sessions (today excluded)
    m = (move[full.to_numpy()]
         .rolling(lookback, min_periods=lookback).mean().shift(1)
         .reindex(move.index))

    m_bar = m.to_numpy()[m.index.get_indexer(session), m.columns.get_indexer(slot)]
    up_ref = np.fmax(O, P).reindex(session).to_numpy()
    dn_ref = np.fmin(O, P).reindex(session).to_numpy()

    df["m"] = np.nan
    df["noise_upper_band"] = np.nan
    df["noise_lower_band"] = np.nan
    df.loc[rth_mask, "m"] = m_bar
    df.loc[rth_mask, "noise_upper_band"] = up_ref * (1 + vm * m_bar)
    df.loc[rth_mask, "noise_lower_band"] = dn_ref * (1 - vm * m_bar)
    df["noise_signal"] = np.select([df["close"] > df["noise_upper_band"], df["close"] < df["noise_lower_band"]], [1, -1], 0)
    return df

def summarize(trades, risk_pct=0.01):
    """
    Summary stats for one backtest run.
    trades: output of run_backtest (needs columns 'R' and 'exit_time'; R is after costs).
    risk_pct: fraction of the account risked per trade (0.01 = 1%).
    """
    if len(trades) == 0:
        return {"n_trades": 0, "win_rate": np.nan, "profit_factor": np.nan,
                "ev_R": np.nan, "ev_pct": np.nan, "max_dd_R": np.nan, "max_dd_pct": np.nan}

    r = trades.sort_values("exit_time")["R"].to_numpy()

    gross_win = r[r > 0].sum()
    gross_loss = -r[r < 0].sum()
    pf = gross_win / gross_loss if gross_loss > 0 else np.inf

    # drawdown in R: fixed risk per trade, P&L added up
    cum_r = np.cumsum(r)
    peak_r = np.maximum.accumulate(np.r_[0.0, cum_r])[1:]       # start at 0
    max_dd_r = (cum_r - peak_r).min()

    # drawdown in % of account: risk_pct of current equity per trade, compounded
    equity = np.cumprod(1.0 + r * risk_pct)
    peak_eq = np.maximum.accumulate(np.r_[1.0, equity])[1:]     # start at 1.0
    max_dd_pct = (equity / peak_eq - 1.0).min()

    return {
        "n_trades": len(r),
        "win_rate": (r > 0).mean(),
        "profit_factor": pf,
        "ev_R": r.mean(),                  # expected value per trade, in R
        "ev_pct": r.mean() * risk_pct,     # expected value per trade, % of account
        "max_dd_R": max_dd_r,              # negative number, e.g. -21.4
        "max_dd_pct": max_dd_pct,          # negative fraction, e.g. -0.19 = -19%
    }

@njit(cache=True)
def _simulate(open_, high, low, close, atr, day_id, minute,
              long_sig, short_sig, flatten_min, sl_mult, trail_mult):
    """
    One pass over all bars. Signal on bar s -> entry at open of bar s+1 (same day).
    atr must be the SHIFTED atr (value known at each bar's open).
    trail_mult <= 0 turns the trailing stop off.
    """
    n = len(open_)
    cap = n // 2 + 1
    side_a = np.empty(cap, np.int8)
    e_idx = np.empty(cap, np.int64)
    x_idx = np.empty(cap, np.int64)
    e_px = np.empty(cap)
    x_px = np.empty(cap)
    rsn_a = np.empty(cap, np.int8)
    risk_a = np.empty(cap)
    mae_a = np.empty(cap)

    k = 0
    pos = 0                 # +1 long, -1 short, 0 flat
    entry = 0.0
    stop = 0.0              # running stop: starts at init_stop, only tightens
    init_stop = 0.0
    ext = 0.0               # highest high (long) / lowest low (short) since entry
    worst = 0.0             # worst price against the trade so far (for MAE)
    e_bar = -1
    last_exit = -1

    for t in range(1, n):
        # ---- entry: signal on previous bar, flat since before that bar, same day ----
        if pos == 0 and t - 1 > last_exit and day_id[t] == day_id[t - 1] \
                and minute[t] < flatten_min:
            if long_sig[t - 1]:
                pos = 1
            elif short_sig[t - 1]:
                pos = -1
            if pos != 0:
                entry = open_[t]
                init_stop = entry - pos * sl_mult * atr[t]
                stop = init_stop
                ext = entry
                worst = entry
                e_bar = t

        if pos == 0:
            continue

        # ---- safety: entry day ended without a flatten bar -> exit at last close ----
        if day_id[t] != day_id[e_bar]:
            side_a[k] = pos; e_idx[k] = e_bar; x_idx[k] = t - 1
            e_px[k] = entry; x_px[k] = close[t - 1]; rsn_a[k] = EOD
            risk_a[k] = sl_mult * atr[e_bar]
            mae_a[k] = max(0.0, pos * (entry - worst)); k += 1
            pos = 0; last_exit = t - 1
            continue

        # ---- update trail with the PREVIOUS bar only (no peeking at bar t) ----
        if t > e_bar:
            if pos == 1:
                ext = max(ext, high[t - 1])
            else:
                ext = min(ext, low[t - 1])

        # ---- ratchet: the stop only ever tightens ----
        if trail_mult > 0:
            if pos == 1:
                stop = max(stop, ext - trail_mult * atr[t])
            else:
                stop = min(stop, ext + trail_mult * atr[t])
        eff = stop
        is_trail = stop != init_stop

        # ---- exits on bar t ----
        x = np.nan
        r = -1
        if minute[t] >= flatten_min:
            x = open_[t]; r = EOD
        elif (pos == 1 and open_[t] <= eff) or (pos == -1 and open_[t] >= eff):
            x = open_[t]; r = TRAIL if is_trail else STOP       # gapped through
        elif (pos == 1 and low[t] <= eff) or (pos == -1 and high[t] >= eff):
            x = eff; r = TRAIL if is_trail else STOP

        if r >= 0:
            # exit bar: price is known to have reached the exit price, nothing beyond
            worst = min(worst, x) if pos == 1 else max(worst, x)
            side_a[k] = pos; e_idx[k] = e_bar; x_idx[k] = t
            e_px[k] = entry; x_px[k] = x; rsn_a[k] = r
            risk_a[k] = sl_mult * atr[e_bar]
            mae_a[k] = max(0.0, pos * (entry - worst)); k += 1
            pos = 0; last_exit = t
        else:
            # still in the trade: the whole bar counts toward MAE
            worst = min(worst, low[t]) if pos == 1 else max(worst, high[t])

    return (side_a[:k], e_idx[:k], x_idx[:k], e_px[:k], x_px[:k], rsn_a[:k],
            risk_a[:k], mae_a[:k])


def _hhmm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def run_backtest(df, ema_len, atr_len, channel_len, er_th, sl_mult, trail_mult,
                 trade_start="09:40", trade_end="15:00", flatten="15:55",
                 slope_lag=3, cost_pts=0.0, point_value=20.0):
    """
    df: ET DatetimeIndex (bars stamped by start time), columns open/high/low/close,
        er20, noise_upper_band, noise_lower_band, and your already-shifted
        ema_{ema_len}, atr_{atr_len}, bar_high_{channel_len}, bar_low_{channel_len}.
    trade_start/trade_end apply to the SIGNAL bar's timestamp (start <= t < end).
    cost_pts: round-trip slippage + commission in points.  point_value: $ per point.
    """
    ema = df[f"ema_{ema_len}"]
    atr = df[f"atr_{atr_len}"]
    close = df["close"]
    tod = df.index.hour * 60 + df.index.minute

    base = ((tod >= _hhmm(trade_start)) & (tod < _hhmm(trade_end))
            & atr.notna().to_numpy() & (df["er20"] > er_th).to_numpy())
    long_sig = base & ((close > ema) & (ema > ema.shift(slope_lag))
                       & (close > df[f"bar_high_{channel_len}"])
                       & (close > df["noise_upper_band"])).to_numpy()
    short_sig = base & ((close < ema) & (ema < ema.shift(slope_lag))
                        & (close < df[f"bar_low_{channel_len}"])
                        & (close < df["noise_lower_band"])).to_numpy()

    day_id = pd.factorize(df.index.normalize())[0].astype(np.int64)

    side, ei, xi, ep, xp, rsn, risk, mae = _simulate(
        df["open"].to_numpy(np.float64), df["high"].to_numpy(np.float64),
        df["low"].to_numpy(np.float64), close.to_numpy(np.float64),
        atr.to_numpy(np.float64), day_id, np.asarray(tod, dtype=np.int64),
        long_sig, short_sig, _hhmm(flatten), float(sl_mult), float(trail_mult))

    sig = ei - 1                                   # signal bar, for logging
    pts = side * (xp - ep) - cost_pts
    return pd.DataFrame({
        "direction": np.where(side == 1, "long", "short"),
        "entry_time": df.index[ei], "entry_price": ep,
        "exit_time": df.index[xi], "exit_price": xp,
        "exit_reason": REASONS[rsn],
        "risk_pts": risk, "pnl_pts": pts, "R": pts / risk,
        "mae_pts": mae, "mae_R": mae / risk,      # worst open loss during the trade (before costs)
        "pnl_usd": pts * point_value,
        # indicator values from the SIGNAL bar (known when the decision was made)
        "sig_er20": df["er20"].to_numpy()[sig],
        "sig_atr": atr.to_numpy()[sig],
        "sig_ema": ema.to_numpy()[sig],
        "sig_upper": df["noise_upper_band"].to_numpy()[sig],
        "sig_lower": df["noise_lower_band"].to_numpy()[sig],
    })



market_holidays = pd.read_csv(r'D:\stock_data\market_holidays.csv', parse_dates=['date'])
half_days = market_holidays[market_holidays['end_time'].notna()]['date']

symbol = 'ES'
futures_mult = 50
minutes = 5
starting_equity = 50_000
start_date = datetime(2022, 1, 1)
end_date = datetime(2024, 12, 31)

trades_fn = Path(rf'D:\test_data\futures\eff_noise_band\{symbol}_trades_{minutes}min.parquet')
fn_config = rf'D:\test_data\futures\eff_noise_band\{symbol}_configs_{minutes}min.csv'
with open(fn_config, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(['Symbol','Run','EMA Len','Channel Len','Efficiency Ratio','Stop Loss ATR Mult','Trail ATR Mult','PNL','# Trades','Win Rate','Profit Factor','EV R','EV Pct','Max DD R','Max DD Pct'])


data_path = Path(rf'D:\stock_data\futures\{symbol}.parquet')
df_orig = pd.read_parquet(data_path, engine="pyarrow")
if minutes > 1:
    df_orig = resample_bars(df_orig, minutes=minutes)

param_grid = {
    'session_open': [time(9, 30)],
    'session_close':  [time(16, 0)],
    'trade_start': [time(9, 40)],
    'trade_end': [time(15, 0)],
    'flatten_time': [time(15, 55)],
    'ema_len' : [16],
    'atr_len' : [14],
    'channel_len' : [6,8, 10, 12, 16],
    'efficiency_ratio_len' : [20],
    'noise_band_len' : [14],
    'er_th' : [0.1,0.2,0.3,0.4,0.5],
    'sl_atr_mult' : [1.5,2.0,2.5],
    'trail_atr_mult' : [2.0,2.5,3.0,3.5,4.0],
    
}

keys = param_grid.keys()
configs = [dict(zip(keys, values)) for values in itertools.product(*param_grid.values())]
run = 0
for config in configs:
    run = run + 1
    print(f'Symbol: {symbol}')
    print(f'Run: {run}')
    print(f'ema_len: {config['ema_len']}')
    print(f'channel_len: {config['channel_len']}')
    print(f'er_th: {config['er_th']}')
    print(f'sl_atr_mult: {config['sl_atr_mult']}')
    print(f'trail_atr_mult: {config['trail_atr_mult']}')
          
    df = df_orig
    #df = df[~df.index.normalize().isin(pd.DatetimeIndex(half_days).normalize())]
    df[f'ema_{config['ema_len']}'] = talib.EMA(df['close'], timeperiod=config['ema_len'])
    df[f'ema_{config['ema_len']}'] = df[f'ema_{config['ema_len']}'].shift()
    df[f'atr_{config['atr_len']}'] = talib.ATR(df['high'].to_numpy(float), df['low'].to_numpy(float), df['close'].to_numpy(float), timeperiod=config['atr_len'])
    df[f'atr_{config['atr_len']}'] = df[f'atr_{config['atr_len']}'].shift()
    df[f'bar_high_{config['channel_len']}'] = df['high'].rolling(config['channel_len']).max()
    df[f'bar_high_{config['channel_len']}'] = df[f'bar_high_{config['channel_len']}'].shift()
    df[f'bar_low_{config['channel_len']}'] = df['low'].rolling(config['channel_len']).min()
    df[f'bar_low_{config['channel_len']}'] = df[f'bar_low_{config['channel_len']}'].shift()
    df = add_efficiency_ratio(df, n=config['efficiency_ratio_len'], col="close", by_session=True)
    df = add_noise_band(df, lookback=config['noise_band_len'], vm=1.0, bar_label="start", rth_start="09:30", rth_end="16:00")
    if start_date is not None:
        df = df[(df.index >= start_date)]
    if end_date is not None:
        df = df[(df.index <= end_date)]
        
    trades = run_backtest(df, config['ema_len'], config['atr_len'], config['channel_len'], config['er_th'], config['sl_atr_mult'], config['trail_atr_mult'])
    trades['run'] = run
    summary = summarize(trades)
    total_pnl = trades['pnl_usd'].sum()

    row = [symbol,run,config['ema_len'],config['channel_len'],config['er_th'],config['sl_atr_mult'],config['trail_atr_mult'],total_pnl,
                summary['n_trades'],summary['win_rate'],summary['profit_factor'],summary['ev_R'],summary['ev_pct'],summary['max_dd_R'],summary['max_dd_pct']]
    with open(fn_config, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(row)
    
    if trades_fn.exists():
        df_all_trades = pd.read_parquet(trades_fn, engine='pyarrow')
        trades = pd.concat([df_all_trades, trades])
    trades.to_parquet(trades_fn, index=False, engine='pyarrow')

        