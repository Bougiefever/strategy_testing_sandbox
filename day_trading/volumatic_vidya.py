"""
Volumatic Variable Index Dynamic Average [BigBeluga] -- Python port (values only).

Charting elements (pivot liquidity lines, labels, fills, arrows) are omitted.
Everything that produces a number or a state is preserved, including the
quirks of the original Pine implementation (see NOTES at the bottom).

Input DataFrame requires columns: open, high, low, close, volume
(index should be a DatetimeIndex or any monotonic bar index).
"""

import numpy as np
import pandas as pd

from datetime import datetime, timedelta, time
from pathlib import Path



# ---------------------------------------------------------------- helpers ---

def _rma(values: np.ndarray, length: int) -> np.ndarray:
    """Pine ta.rma: seeded with SMA(length), then alpha = 1/length."""
    n = len(values)
    out = np.full(n, np.nan)
    alpha = 1.0 / length
    prev = np.nan
    for i in range(n):
        if np.isnan(prev):
            if i + 1 >= length:
                window = values[i - length + 1: i + 1]
                if not np.isnan(window).any():
                    prev = window.mean()
                    out[i] = prev
        else:
            prev = alpha * values[i] + (1.0 - alpha) * prev
            out[i] = prev
    return out


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Pine ta.tr(handle_na=true): first bar falls back to high - low."""
    prev_close = np.concatenate(([np.nan], close[:-1]))
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    tr[0] = high[0] - low[0]
    return tr


def _atr(high, low, close, length: int) -> np.ndarray:
    return _rma(_true_range(high, low, close), length)


def _vidya(src: np.ndarray, vidya_length: int, vidya_momentum: int,
           smooth_length: int = 15) -> np.ndarray:
    """
    Chande-Momentum-scaled adaptive EMA, then SMA-smoothed.
    Mirrors the recursive Pine form including nz() on the previous value.
    """
    n = len(src)

    momentum = np.concatenate(([np.nan], np.diff(src)))
    pos = np.where(momentum >= 0, momentum, 0.0)
    neg = np.where(momentum >= 0, 0.0, -momentum)
    pos[0] = 0.0
    neg[0] = 0.0

    sum_pos = pd.Series(pos).rolling(vidya_momentum, min_periods=vidya_momentum).sum().to_numpy()
    sum_neg = pd.Series(neg).rolling(vidya_momentum, min_periods=vidya_momentum).sum().to_numpy()

    denom = sum_pos + sum_neg
    with np.errstate(divide="ignore", invalid="ignore"):
        abs_cmo = np.abs(100.0 * (sum_pos - sum_neg) / denom)
    abs_cmo[denom == 0] = np.nan

    alpha = 2.0 / (vidya_length + 1.0)
    raw = np.full(n, np.nan)
    prev = 0.0  # Pine: var float vidya_value = 0.0

    for i in range(n):
        if np.isnan(abs_cmo[i]):
            raw[i] = np.nan
            prev = np.nan
        else:
            k = alpha * abs_cmo[i] / 100.0
            prev_nz = 0.0 if np.isnan(prev) else prev  # Pine nz()
            raw[i] = k * src[i] + (1.0 - k) * prev_nz
            prev = raw[i]

    return pd.Series(raw).rolling(smooth_length, min_periods=smooth_length).mean().to_numpy()


# ------------------------------------------------------------------ main ----

def volumatic_vidya(
    df: pd.DataFrame,
    vidya_length: int = 10,
    vidya_momentum: int = 20,
    band_distance: float = 2.0,
    atr_length: int = 200,
    source_col: str = "close",
) -> pd.DataFrame:
    """
    Returns a DataFrame aligned to df.index with columns:

        vidya            smoothed VIDYA value
        atr              ATR(atr_length), Wilder/RMA smoothed
        upper_band       vidya + atr * band_distance
        lower_band       vidya - atr * band_distance
        is_trend_up      bool trend state (persists between crosses)
        trend_line       the plotted line: lower_band in uptrend,
                         upper_band in downtrend, NaN on the flip bar
        trend_cross_up   True on the bar the trend flips to up
        trend_cross_down True on the bar the trend flips to down
        up_trend_volume  running volume on up-closing bars since last reset
        down_trend_volume running volume on down-closing bars since last reset
        delta_volume_pct (up - down) / ((up + down) / 2) * 100
    """
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    src = df[source_col].to_numpy(dtype=float)

    n = len(df)

    atr = _atr(h, l, c, atr_length)
    vidya = _vidya(src, vidya_length, vidya_momentum)

    upper_band = vidya + atr * band_distance
    lower_band = vidya - atr * band_distance

    is_trend_up = np.zeros(n, dtype=bool)      # Pine: var bool = false
    trend_line = np.full(n, np.nan)
    cross_up = np.zeros(n, dtype=bool)
    cross_down = np.zeros(n, dtype=bool)
    up_vol = np.full(n, np.nan)                # Pine: var float = na
    down_vol = np.full(n, np.nan)

    trend = False
    up_acc = np.nan
    down_acc = np.nan

    for i in range(n):
        prev_trend = trend

        # ta.crossover(source, upper_band) / ta.crossunder(source, lower_band)
        if i > 0:
            if (not np.isnan(upper_band[i]) and not np.isnan(upper_band[i - 1])
                    and src[i - 1] <= upper_band[i - 1] and src[i] > upper_band[i]):
                trend = True
            if (not np.isnan(lower_band[i]) and not np.isnan(lower_band[i - 1])
                    and src[i - 1] >= lower_band[i - 1] and src[i] < lower_band[i]):
                trend = False

        is_trend_up[i] = trend

        # trend line: NaN on the flip bar, otherwise the opposite band
        flipped = (i > 0) and (trend != prev_trend)
        if flipped:
            trend_line[i] = np.nan
        else:
            trend_line[i] = lower_band[i] if trend else upper_band[i]

        # cross flags
        cu = (not prev_trend) and trend
        cd = (not trend) and prev_trend
        cross_up[i] = cu
        cross_down[i] = cd

        # volume accumulation -- reset when either cross flag CHANGES value,
        # which is true both on the flip bar and on the bar after it
        prev_cu = cross_up[i - 1] if i > 0 else False
        prev_cd = cross_down[i - 1] if i > 0 else False
        #reset = (i > 0) and ((cu != prev_cu) or (cd != prev_cd))
        reset = cu or cd  # simpler, but not faithful to the original

        if reset:
            up_acc = 0.0
            down_acc = 0.0
        else:
            up_acc = up_acc + (v[i] if c[i] > o[i] else 0.0)
            down_acc = down_acc + (v[i] if c[i] < o[i] else 0.0)

        up_vol[i] = up_acc
        down_vol[i] = down_acc

    avg = (up_vol + down_vol) / 2.0
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_pct = (up_vol - down_vol) / avg * 100.0
    delta_pct = np.where(avg == 0, 0.0, delta_pct)

    return pd.DataFrame(
        {
            "vidya": vidya,
            "atr": atr,
            "upper_band": upper_band,
            "lower_band": lower_band,
            "is_trend_up": is_trend_up,
            "trend_line": trend_line,
            "trend_cross_up": cross_up,
            "trend_cross_down": cross_down,
            "up_trend_volume": up_vol,
            "down_trend_volume": down_vol,
            "delta_volume_pct": delta_pct,
        },
        index=df.index,
    )


# ----------------------------------------------------------------- NOTES ----
#
# 1. Warmup: ATR(200) needs 200 bars, VIDYA needs vidya_momentum + 15 bars.
#    Both bands are NaN before that, so no trend flips can occur. Drop the
#    first ~215 bars before evaluating signals.
#
# 2. The trend state is sticky: it only changes on a close crossing OUTSIDE
#    a band, and there is no neutral state. `is_trend_up` starts False, so
#    the very first flip to True is the first real signal.
#
# 3. Both cross conditions are evaluated on the same bar in the original,
#    with crossunder second -- so if a bar somehow satisfies both, the
#    result is downtrend. Preserved here.
#
# 4. Volume reset quirk: the Pine uses ta.change() on a boolean cross flag,
#    which fires when the flag turns ON and again when it turns OFF. So the
#    counters are zeroed on the flip bar AND on the bar immediately after,
#    meaning accumulation effectively starts two bars after a flip. This is
#    faithfully reproduced. If you want clean per-trend volume, replace the
#    `reset` condition with `reset = cu or cd`.
#
# 5. Before the first trend flip, up/down volume are NaN (Pine `var float = na`
#    plus na + x = na). Delta volume is therefore NaN until the first flip.
#
# 6. Repainting: the trend line and cross flags are confirmed at bar close,
#    so they are safe to use on closed bars. The original's arrow plots use a
#    [1] offset for display only -- the true signal bar is trend_cross_up /
#    trend_cross_down itself, which is what this returns.

if __name__ == "__main__":
    agg_rows = 5
    start_date = datetime(2026, 6, 30)
    start_time = time(9,30)
    end_time = time(15,55)
    data_folder = Path(r'D:\stock_data\futures')
    fn = 'NQ_1_min_08.csv'
    futures_multiplier = 20
    df = pd.read_csv(data_folder / fn)
    df = df.rename(columns={'Volume':'volume'})
    df = df.groupby(np.arange(len(df)) // agg_rows).agg({'time': 'first', 'open': 'first', 'high': 'max', 'low':'min', 'close': 'last', 'volume': 'sum'})
    df['time'] = pd.to_datetime(df['time'])
    df.set_index("time", inplace=True)
    df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    vidya = volumatic_vidya(df, vidya_length=10, vidya_momentum=20, band_distance=2.0, atr_length=200, source_col="close")
    df = pd.merge(df, vidya, left_index=True, right_index=True, how='inner')
    df = df.dropna()
    df = df[df.index >= start_date]
    
    prev_dt = None
    dt = None
    in_trade = False
    trade_id = 0
    equity = 100_000
    trades = []
    daily_records = []
    for tm, row in df.iterrows():
        if start_time <= tm.time() <= end_time:
            #print(tm, row['vidya'], row['atr'], row['upper_band'], row['lower_band'], row['is_trend_up'], row['trend_line'], row['trend_cross_up'], row['trend_cross_down'], row['up_trend_volume'], row['down_trend_volume'], row['delta_volume_pct'])
            trend = 'UP' if row['is_trend_up'] else 'DOWN'
            delta_vol = row['delta_volume_pct']
            close = row['close']
            open_ = row['open']
            
            dt = tm.date()
            if dt != prev_dt:
                daily_records.append({"date": dt, "close": close, "portfolio_value": equity, "in_trade": in_trade})
                prev_dt = dt
            
            if in_trade:
                current_pnl = (close - trade['entry_px']) *  (1 if trade['direction'] == 'LONG' else -1) * futures_multiplier

                exit_reason = None
                if trade['direction'] == 'LONG' and delta_vol < 25:
                    in_trade = False
                    trade['exit_dt'] = tm
                    trade['exit_px'] = close
                    exit_reason = 'delta_vol < 25'
                    
                elif trade['direction'] == 'SHORT' and delta_vol > -25:
                    in_trade = False
                    trade['exit_dt'] = tm
                    trade['exit_px'] = close
                    exit_reason = 'delta_vol > -25'
                    
                elif tm.time() >= end_time:
                    in_trade = False
                    trade['exit_dt'] = tm
                    trade['exit_px'] = close
                    exit_reason = 'end of day'

                if exit_reason:
                    trade['exit_reason'] = exit_reason
                    trade['pnl'] = current_pnl
                    exit_time = trade['exit_dt']
                    entry_time = trade['entry_dt']
                    hold_time = exit_time - entry_time
                    hold_seconds = hold_time.total_seconds()
                    trade['hold_minutes'] = hold_seconds / 60
                    trade['pnl'] = current_pnl
                    
                    trade['pnl_points'] = abs(trade['entry_px'] -  trade['exit_px']) 
                    if current_pnl < 0:
                        trade['pnl_points'] = -trade['pnl_points']
                    equity += current_pnl
                    trades.append(trade)
                
            if tm.time() >= start_time and tm.time() <= end_time and not in_trade and trend == 'UP' and delta_vol >= 50 and close > open_:
                in_trade = True
                trade_id += 1
                trade = {'id': trade_id, 'entry_dt': tm, 'entry_px': close, 'direction': 'LONG'}
            elif tm.time() >= start_time and tm.time() <= end_time and not in_trade and trend == 'DOWN' and delta_vol <= -50 and close < open_:
                in_trade = True
                trade_id += 1
                trade = {'id': trade_id, 'entry_dt': tm, 'entry_px': close, 'direction': 'SHORT'}
    
    

df_trades = pd.DataFrame(trades)
df_daily = pd.DataFrame(daily_records)
pass