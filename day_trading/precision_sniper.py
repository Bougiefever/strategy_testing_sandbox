"""
Precision Sniper [WillyAlgoTrader] v1.2.4 -> Python

Signals + settings only. No plotting, dashboard, watermark, or alert code.

Pine-faithful notes:
  - ta.ema / ta.rsi / ta.atr / ta.dmi use Pine's seeding conventions
    (EMA seeds with SMA(len); RMA seeds with SMA(len)), reimplemented here.
  - ta.vwap(hlc3) is session-anchored (resets each trading day).
  - HTF bias uses request.security(..., ta.ema(...)[1], lookahead_on), i.e. the
    last CLOSED higher-timeframe bar's EMA -> non-repainting. Reproduced by
    resampling, shifting by 1 HTF bar, then forward-filling onto base bars.
  - barstate.isconfirmed is always true on historical bars, so it's dropped.
  - Trade state (lastDirection, trailing stop, SL/TP flags) is path-dependent
    and coupled to signal suppression, so the driver is a bar-by-bar loop.
    Everything upstream of it (indicators, scores, raw crosses) is vectorized.

Usage:
    cfg = Config()                      # or Config(preset="Conservative", ...)
    res = run(df, cfg, timeframe_minutes=15)
    res.bars      # per-bar DataFrame: scores, grades, signals, trade state
    res.trades    # closed-trade log
    res.stats     # win rate / avg R / profit factor / total R

`df` must be a DatetimeIndex'd DataFrame with columns:
    open, high, low, close, volume   (volume may be all zeros/NaN)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

import numpy as np
import pandas as pd


# ══════════════════════════════════════
# SETTINGS  (mirrors the Pine `input.*` block)
# ══════════════════════════════════════

@dataclass
class Config:
    # ── Main ──
    source: str = "close"          # price source for EMA/RSI calcs
    htf: Optional[str] = None      # pandas offset alias, e.g. "1h", "4h", "1D". None = current TF
    preset: str = "Auto"           # Auto | Conservative | Default | Aggressive |
                                   # Scalping | Swing | Crypto 24/7 | Custom

    # ── Entry engine (used verbatim only when preset == "Custom") ──
    ema_fast_len: int = 9
    ema_slow_len: int = 21
    ema_trend_len: int = 55
    min_score: int = 5
    rsi_len: int = 13

    grade_filter: str = "All"      # All | A+ and A | A+ Only
    hide_c_grade: bool = True

    # ── Risk management ──
    atr_len: int = 14
    sl_mult: float = 1.5
    tp1_mult: float = 1.0
    tp2_mult: float = 2.0
    tp3_mult: float = 3.0
    use_trail: bool = True
    use_structure_sl: bool = True
    swing_lookback: int = 10

    # ── EMA take-profit exit ──
    # Exits the trade when price closes back through the slow EMA, but ONLY once
    # the trade is armed. Without arming this behaves as a very tight stop: at
    # entry, ema_fast ~= ema_slow ~= entry price (the cross just happened), so
    # any small pullback triggers it immediately.
    use_ema_exit: bool = False
    ema_exit_arm: str = "tp1"      # "tp1"  -> arm once TP1 has been touched
                                   # "profit" -> arm once close is beyond entry
                                   # "r"    -> arm once open profit >= ema_exit_arm_r * risk
                                   # "none" -> armed immediately (diagnostic only)
    ema_exit_arm_r: float = 0.5    # used when ema_exit_arm == "r"
    ema_exit_source: str = "ema_slow"   # "ema_slow" or "ema_fast"

    # ── Fixed internals (hardcoded in the Pine source) ──
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    vol_sma_len: int = 20
    vol_mult: float = 1.2          # volume > sma * 1.2
    dmi_len: int = 14
    adx_smoothing: int = 14
    adx_trend_threshold: float = 20.0
    atr_regime_sma_len: int = 42
    rsi_ob: float = 75.0
    rsi_os: float = 25.0
    vwap_session: bool = True      # False = cumulative from first bar


# Preset table: each row overrides ema_fast, ema_slow, ema_trend, rsi, atr, min_score, sl_mult
PRESETS = {
    #                fast slow trend rsi atr score  sl
    "Scalping":     (  5,  13,   34,   8,  10,   4, 0.8),
    "Aggressive":   (  8,  18,   50,  11,  12,   3, 1.2),
    "Default":      (  9,  21,   55,  13,  14,   5, 1.5),
    "Conservative": ( 12,  26,   89,  14,  14,   7, 2.0),
    "Swing":        ( 13,  34,   89,  21,  20,   6, 2.5),
    "Crypto 24/7":  (  9,  21,   55,  14,  20,   5, 2.0),
}


@dataclass
class Effective:
    """Resolved settings after the Auto/preset engine runs."""
    preset: str
    ema_fast: int
    ema_slow: int
    ema_trend: int
    rsi_len: int
    atr_len: int
    min_score: int
    sl_mult: float


def resolve_preset(cfg: Config, timeframe_minutes: float) -> Effective:
    """Auto-preset engine: pick a preset from the timeframe, then apply its overrides."""
    name = cfg.preset
    if name == "Auto":
        if timeframe_minutes <= 5:
            name = "Scalping"
        elif timeframe_minutes <= 60:
            name = "Default"
        elif timeframe_minutes <= 240:
            name = "Aggressive"
        else:
            name = "Swing"

    if name in PRESETS:
        f, s, t, r, a, sc, sl = PRESETS[name]
    else:  # "Custom" or anything unrecognized -> raw inputs
        f, s, t = cfg.ema_fast_len, cfg.ema_slow_len, cfg.ema_trend_len
        r, a = cfg.rsi_len, cfg.atr_len
        sc, sl = cfg.min_score, cfg.sl_mult

    return Effective(name, f, s, t, r, a, sc, sl)


# ══════════════════════════════════════
# PINE-FAITHFUL INDICATOR PRIMITIVES
# ══════════════════════════════════════

def _sma(s: pd.Series, length: int) -> pd.Series:
    return s.rolling(length, min_periods=length).mean()


def _first_valid_window(v: np.ndarray, length: int) -> Optional[int]:
    """Index of the last bar of the first run of `length` consecutive non-NaN values."""
    run = 0
    for i, x in enumerate(v):
        run = run + 1 if not np.isnan(x) else 0
        if run == length:
            return i
    return None


def _pine_ema(s: pd.Series, length: int) -> pd.Series:
    """Pine ta.ema: seeded with SMA(length), then alpha = 2/(length+1)."""
    v = s.to_numpy(dtype=float)
    out = np.full(v.shape, np.nan)
    n = len(v)
    start = _first_valid_window(v, length)
    if start is None:
        return pd.Series(out, index=s.index)
    alpha = 2.0 / (length + 1.0)
    out[start] = v[start - length + 1:start + 1].mean()
    for i in range(start + 1, n):
        out[i] = alpha * v[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=s.index)


def _pine_rma(s: pd.Series, length: int) -> pd.Series:
    """Pine ta.rma (Wilder): seeded with SMA(length), then alpha = 1/length."""
    v = s.to_numpy(dtype=float)
    out = np.full(v.shape, np.nan)
    n = len(v)
    start = _first_valid_window(v, length)
    if start is None:
        return pd.Series(out, index=s.index)
    alpha = 1.0 / length
    out[start] = v[start - length + 1:start + 1].mean()
    for i in range(start + 1, n):
        out[i] = alpha * v[i] + (1.0 - alpha) * out[i - 1]
    return pd.Series(out, index=s.index)


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]   # Pine: first bar TR = h-l
    return tr


def _pine_atr(df: pd.DataFrame, length: int) -> pd.Series:
    return _pine_rma(_true_range(df), length)


def _pine_rsi(s: pd.Series, length: int) -> pd.Series:
    delta = s.diff()
    up = delta.clip(lower=0.0)
    down = (-delta).clip(lower=0.0)
    ru = _pine_rma(up, length)
    rd = _pine_rma(down, length)
    rs = ru / rd.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(rd != 0.0, 100.0)
    rsi = rsi.where(ru != 0.0, 0.0)
    return rsi


def _pine_macd(s: pd.Series, fast: int, slow: int, signal: int):
    macd = _pine_ema(s, fast) - _pine_ema(s, slow)
    sig = _pine_ema(macd, signal)
    return macd, sig, macd - sig


def _pine_dmi(df: pd.DataFrame, di_len: int, adx_len: int):
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    trur = _pine_rma(_true_range(df), di_len)
    plus = 100.0 * _pine_rma(plus_dm, di_len) / trur
    minus = 100.0 * _pine_rma(minus_dm, di_len) / trur
    denom = (plus + minus).replace(0.0, np.nan)
    dx = 100.0 * (plus - minus).abs() / denom
    adx = _pine_rma(dx.fillna(0.0), adx_len)
    return plus, minus, adx


def _session_vwap(df: pd.DataFrame, session_anchored: bool = True) -> pd.Series:
    """Pine ta.vwap(hlc3): cumulative (hlc3*vol)/vol, reset each session."""
    hlc3 = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].fillna(0.0)
    if session_anchored:
        grp = df.index.normalize()
        num = (hlc3 * vol).groupby(grp).cumsum()
        den = vol.groupby(grp).cumsum()
    else:
        num = (hlc3 * vol).cumsum()
        den = vol.cumsum()
    return (num / den.replace(0.0, np.nan))


def _htf_bias(df: pd.DataFrame, src: pd.Series, htf: str,
              fast_len: int, slow_len: int) -> pd.Series:
    """
    Reproduces:
        request.security(tf, ta.ema(src, len)[1], lookahead_on)
    -> value of the EMA on the LAST CLOSED htf bar, known from the moment the
       current htf bar opens. Non-repainting.
    Returns int series: 1 bullish / -1 bearish / 0 neutral.
    """
    agg = src.resample(htf, label="left", closed="left").last().dropna()
    hf = _pine_ema(agg, fast_len).shift(1)
    hs = _pine_ema(agg, slow_len).shift(1)
    # map each base bar onto the HTF bucket it belongs to
    bucket = df.index.floor(htf) if _is_fixed_freq(htf) else \
        pd.Series(df.index, index=df.index).resample(htf, label="left", closed="left").first().reindex(
            df.index, method="ffill")
    hf_b = hf.reindex(bucket).to_numpy()
    hs_b = hs.reindex(bucket).to_numpy()
    bias = np.where(hf_b > hs_b, 1, np.where(hf_b < hs_b, -1, 0))
    bias = np.where(np.isnan(hf_b) | np.isnan(hs_b), np.nan, bias)
    return pd.Series(bias, index=df.index)


def _is_fixed_freq(freq: str) -> bool:
    try:
        pd.tseries.frequencies.to_offset(freq).nanos
        return True
    except (ValueError, AttributeError):
        return False


# ══════════════════════════════════════
# GRADING
# ══════════════════════════════════════

def grade(score: float) -> str:
    if score >= 8.0:
        return "A+"
    if score >= 6.5:
        return "A"
    if score >= 5.0:
        return "B"
    return "C"


def passes_grade_filter(score: float, cfg: Config) -> bool:
    if cfg.grade_filter == "A+ Only":
        ok = score >= 8.0
    elif cfg.grade_filter == "A+ and A":
        ok = score >= 6.5
    else:
        ok = True
    c_ok = (score >= 5.0) if cfg.hide_c_grade else True
    return ok and c_ok


# ══════════════════════════════════════
# INDICATORS + CONFLUENCE SCORING (vectorized)
# ══════════════════════════════════════

def compute_features(df: pd.DataFrame, cfg: Config, eff: Effective) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    src = df[cfg.source].astype(float)

    ema_fast = _pine_ema(src, eff.ema_fast).fillna(df["close"])
    ema_slow = _pine_ema(src, eff.ema_slow).fillna(df["close"])
    ema_trend = _pine_ema(src, eff.ema_trend).fillna(df["close"])

    atr = _pine_atr(df, eff.atr_len).fillna(df["high"] - df["low"])
    rsi = _pine_rsi(src, eff.rsi_len).fillna(50.0)
    macd, macd_sig, macd_hist = _pine_macd(src, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    macd, macd_sig, macd_hist = macd.fillna(0.0), macd_sig.fillna(0.0), macd_hist.fillna(0.0)

    vol = df["volume"].fillna(0.0)
    has_vol = vol > 0
    vol_sma = _sma(vol, cfg.vol_sma_len).fillna(vol)
    vol_above = np.where(has_vol, vol > vol_sma * cfg.vol_mult, True)

    di_plus, di_minus, adx = _pine_dmi(df, cfg.dmi_len, cfg.adx_smoothing)
    di_plus, di_minus, adx = di_plus.fillna(0.0), di_minus.fillna(0.0), adx.fillna(0.0)
    strong_trend = adx > cfg.adx_trend_threshold

    vwap = _session_vwap(df, cfg.vwap_session).fillna(df["close"])

    atr_sma = _sma(atr, cfg.atr_regime_sma_len).fillna(atr)
    vol_ratio = (atr / atr_sma.replace(0.0, np.nan)).fillna(1.0)
    vol_regime = np.where(vol_ratio > 1.3, "High", np.where(vol_ratio < 0.7, "Low", "Normal"))

    if cfg.htf:
        bias = _htf_bias(df, src, cfg.htf, eff.ema_fast, eff.ema_slow)
        fallback = np.where(ema_fast > ema_slow, 1, np.where(ema_fast < ema_slow, -1, 0))
        htf_bias = bias.fillna(pd.Series(fallback, index=df.index)).astype(int)
    else:
        htf_bias = pd.Series(
            np.where(ema_fast > ema_slow, 1, np.where(ema_fast < ema_slow, -1, 0)),
            index=df.index).astype(int)

    # swing levels INCLUDE the current bar (Pine loops i = 1..lookback starting from `low`)
    swing_low = df["low"].rolling(cfg.swing_lookback + 1, min_periods=1).min()
    swing_high = df["high"].rolling(cfg.swing_lookback + 1, min_periods=1).max()

    close = df["close"]

    # ── Confluence scoring (max 10.0) ──
    bull = (
        (ema_fast > ema_slow) * 1.0
        + (close > ema_trend) * 1.0
        + ((rsi > 50) & (rsi < 75)) * 1.0
        + (macd_hist > 0) * 1.0
        + (macd > macd_sig) * 1.0
        + (close > vwap) * 1.0
        + pd.Series(vol_above, index=df.index) * 1.0
        + (strong_trend & (di_plus > di_minus)) * 1.0
        + (htf_bias == 1) * 1.5
        + (close > ema_fast) * 0.5
    )
    bear = (
        (ema_fast < ema_slow) * 1.0
        + (close < ema_trend) * 1.0
        + ((rsi < 50) & (rsi > 25)) * 1.0
        + (macd_hist < 0) * 1.0
        + (macd < macd_sig) * 1.0
        + (close < vwap) * 1.0
        + pd.Series(vol_above, index=df.index) * 1.0
        + (strong_trend & (di_minus > di_plus)) * 1.0
        + (htf_bias == -1) * 1.5
        + (close < ema_fast) * 0.5
    )

    # ── Raw signal conditions (before lastDirection suppression) ──
    bull_cross = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    bear_cross = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

    bull_mom = (close > ema_fast) & (close > ema_slow)
    bear_mom = (close < ema_fast) & (close < ema_slow)

    grade_ok_bull = bull.apply(lambda s: passes_grade_filter(s, cfg))
    grade_ok_bear = bear.apply(lambda s: passes_grade_filter(s, cfg))

    raw_buy = bull_cross & bull_mom & (rsi < cfg.rsi_ob) & (bull >= eff.min_score) & grade_ok_bull
    raw_sell = bear_cross & bear_mom & (rsi > cfg.rsi_os) & (bear >= eff.min_score) & grade_ok_bear

    warmup = max(eff.ema_trend, 50)
    is_warm = pd.Series(np.arange(len(df)) >= warmup, index=df.index)

    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["ema_trend"] = ema_trend
    out["atr"] = atr
    out["rsi"] = rsi
    out["macd"] = macd
    out["macd_signal"] = macd_sig
    out["macd_hist"] = macd_hist
    out["vwap"] = vwap
    out["adx"] = adx
    out["di_plus"] = di_plus
    out["di_minus"] = di_minus
    out["vol_above_avg"] = vol_above
    out["vol_regime"] = vol_regime
    out["htf_bias"] = htf_bias
    out["swing_low"] = swing_low
    out["swing_high"] = swing_high
    out["bull_score"] = bull
    out["bear_score"] = bear
    out["bull_grade"] = bull.map(grade)
    out["bear_grade"] = bear.map(grade)
    out["raw_buy"] = raw_buy & is_warm
    out["raw_sell"] = raw_sell & is_warm
    return out


# ══════════════════════════════════════
# TRADE MANAGEMENT + BACKTEST TRACKER (sequential)
# ══════════════════════════════════════

def _calc_sl(is_long: bool, entry: float, atr_sl: float, atr_val: float,
             swing_low: float, swing_high: float, cfg: Config) -> float:
    atr_stop = entry - atr_sl if is_long else entry + atr_sl
    if not cfg.use_structure_sl:
        return atr_stop
    struct = (swing_low - atr_val * 0.2) if is_long else (swing_high + atr_val * 0.2)
    final = max(atr_stop, struct) if is_long else min(atr_stop, struct)
    min_dist = atr_val * 0.5
    if abs(entry - final) < min_dist:
        final = entry - min_dist if is_long else entry + min_dist
    return final


@dataclass
class Result:
    bars: pd.DataFrame
    trades: pd.DataFrame
    stats: dict
    effective: Effective


def run(df: pd.DataFrame, cfg: Config = Config(), timeframe_minutes: float = 15.0) -> Result:
    df = df.sort_index()
    eff = resolve_preset(cfg, timeframe_minutes)
    f = compute_features(df, cfg, eff)

    n = len(df)
    high = df["high"].to_numpy(float)
    low = df["low"].to_numpy(float)
    close = df["close"].to_numpy(float)
    atr_a = f["atr"].to_numpy(float)
    swlo = f["swing_low"].to_numpy(float)
    swhi = f["swing_high"].to_numpy(float)
    raw_buy = f["raw_buy"].to_numpy(bool)
    raw_sell = f["raw_sell"].to_numpy(bool)
    bull_s = f["bull_score"].to_numpy(float)
    bear_s = f["bear_score"].to_numpy(float)
    open_a = df["open"].to_numpy(float)
    ema_exit_a = f[cfg.ema_exit_source].to_numpy(float)

    # per-bar outputs
    buy = np.zeros(n, bool)
    sell = np.zeros(n, bool)
    o_entry = np.full(n, np.nan)
    o_sl = np.full(n, np.nan)
    o_tp1 = np.full(n, np.nan)
    o_tp2 = np.full(n, np.nan)
    o_tp3 = np.full(n, np.nan)
    o_trail = np.full(n, np.nan)
    o_dir = np.zeros(n, int)
    o_status = np.array(["No Trade"] * n, dtype=object)

    # persistent trade state
    last_direction = 0
    entry_price = np.nan
    entry_time = None
    sl_price = np.nan
    tp1 = tp2 = tp3 = np.nan
    trail = np.nan
    tp1_hit = tp2_hit = tp3_hit = sl_hit = False
    trade_dir = 0
    trade_risk = np.nan
    entry_bar = -1
    sl_hit_prev = False
    entry_idx = -1

    # backtest tracker state (all "prev_" values are as of end of previous bar)
    prev_open = False
    prev_dir = 0
    prev_tp1 = prev_tp2 = prev_tp3 = prev_sl = False
    prev_entry_price = np.nan
    prev_trade_risk = np.nan
    prev_entry_time = None
    prev_entry_bar = -1

    trades = []
    tot = wins = losses = 0
    tot_r = gross_win = gross_loss = 0.0

    for i in range(n):
        # ── 1. signal gating (lastDirection dedupe; buy wins ties) ──
        cb = bool(raw_buy[i]) and last_direction != 1
        cs = bool(raw_sell[i]) and last_direction != -1
        if cb and cs:
            cs = False
        if cb:
            last_direction = 1
        elif cs:
            last_direction = -1

        # exit_price is set and consumed within this one iteration; reset it each
        # bar so a stale value can never leak into the trade log.
        exit_price = np.nan
        exit_reason = ""

        # ── 2. new trade setup ──
        if cb or cs:
            is_long = cb
            entry_price = close[i]
            entry_time = df.index[i]
            trade_dir = 1 if is_long else -1
            risk_dist = atr_a[i] * eff.sl_mult
            sl_price = _calc_sl(is_long, close[i], risk_dist, atr_a[i], swlo[i], swhi[i], cfg)
            trade_risk = abs(close[i] - sl_price)
            sgn = 1.0 if is_long else -1.0
            tp1 = entry_price + sgn * trade_risk * cfg.tp1_mult
            tp2 = entry_price + sgn * trade_risk * cfg.tp2_mult
            tp3 = entry_price + sgn * trade_risk * cfg.tp3_mult
            trail = sl_price
            tp1_hit = tp2_hit = tp3_hit = sl_hit = False
            entry_bar = i
            entry_idx = i

        # ── 3. exit detection (starts the bar AFTER entry) ──
        can_check = (i > entry_bar) and trade_dir != 0 and not sl_hit
        if can_check:
            is_long = trade_dir == 1
            # 3a. TP touches — these only ratchet the trail, they never exit
            if is_long:
                t1, t2, t3 = high[i] >= tp1, high[i] >= tp2, high[i] >= tp3
            else:
                t1, t2, t3 = low[i] <= tp1, low[i] <= tp2, low[i] <= tp3

            stop_level = trail if not np.isnan(trail) else sl_price   # pre-ratchet level
            if t1 and not tp1_hit:
                tp1_hit = True
                if cfg.use_trail:
                    trail = entry_price
            if t2 and not tp2_hit:
                tp2_hit = True
                if cfg.use_trail:
                    trail = tp1
            if t3 and not tp3_hit:
                tp3_hit = True
                if cfg.use_trail:
                    trail = tp2

            # 3b. stop / trail — intrabar, so it is tested first and wins ties.
            #     Fill at the stop level, or at the open if the bar gapped past it.
            breached = (low[i] <= stop_level) if is_long else (high[i] >= stop_level)
            if breached:
                sl_hit = True
                exit_price = min(stop_level, open_a[i]) if is_long else max(stop_level, open_a[i])
                exit_reason = "stop" if stop_level == sl_price else "trail"

            # 3c. EMA take-profit — needs the close, so it can only fire if the
            #     stop did not. Armed per cfg.ema_exit_arm.
            if not sl_hit and cfg.use_ema_exit:
                open_pnl = (close[i] - entry_price) * trade_dir
                if cfg.ema_exit_arm == "tp1":
                    armed = tp1_hit
                elif cfg.ema_exit_arm == "profit":
                    armed = open_pnl > 0
                elif cfg.ema_exit_arm == "r":
                    armed = open_pnl >= cfg.ema_exit_arm_r * trade_risk
                else:
                    armed = True

                crossed = (close[i] < ema_exit_a[i]) if is_long else (close[i] > ema_exit_a[i])
                if armed and crossed:
                    sl_hit = True
                    exit_price = close[i]
                    exit_reason = "ema"

        trade_active = trade_dir != 0 and not sl_hit
        if trade_active and tp3_hit:
            status = "TP3 - Trail"
        elif trade_active and tp2_hit:
            status = "TP2 - Trail"
        elif trade_active and tp1_hit:
            status = "TP1 - Trail"
        elif trade_active:
            status = "Active"
        else:
            status = "No Trade"

        # ── 4. release direction lock when stopped out (rising edge of sl_hit) ──
        if sl_hit and not sl_hit_prev:
            last_direction = 0
        sl_hit_prev = sl_hit

        # ── 5. closed-trade accounting (all R derived from actual fill prices) ──
        closed = False
        if sl_hit and not prev_sl and prev_open:
            closed = True
            # exit_price / exit_reason were set in step 3 on this same bar
        elif ((cb and prev_dir == -1) or (cs and prev_dir == 1)) and prev_open:
            closed = True
            exit_price = close[i]        # reversal fills at the signal bar's close
            exit_reason = "reverse"

        if closed:
            assert not np.isnan(exit_price), f"no exit price recorded at bar {i}"
            points = (exit_price - prev_entry_price) * prev_dir
            closed_r = points / prev_trade_risk if prev_trade_risk else 0.0

            tot += 1
            tot_r += closed_r
            if closed_r > 0:
                wins += 1
                gross_win += closed_r
            elif closed_r < 0:
                losses += 1
                gross_loss += abs(closed_r)
            trades.append({
                "entry_time": prev_entry_time,
                "exit_time": df.index[i],
                "bars_held": i - prev_entry_bar,
                "direction": "long" if prev_dir == 1 else "short",
                "entry_price": prev_entry_price,
                "exit_price": exit_price,
                "risk": prev_trade_risk,
                "points": points,
                "r_multiple": closed_r,
                "exit_reason": exit_reason,
                "tp1": prev_tp1 or tp1_hit,
                "tp2": prev_tp2 or tp2_hit,
                "tp3": prev_tp3 or tp3_hit,
            })

        # ── 6. record bar + roll prev-state forward ──
        buy[i], sell[i] = cb, cs
        o_entry[i] = entry_price
        o_sl[i] = sl_price
        o_tp1[i], o_tp2[i], o_tp3[i] = tp1, tp2, tp3
        o_trail[i] = trail
        o_dir[i] = trade_dir
        o_status[i] = status

        prev_open = trade_active
        prev_dir = trade_dir
        prev_tp1, prev_tp2, prev_tp3, prev_sl = tp1_hit, tp2_hit, tp3_hit, sl_hit
        prev_entry_price = entry_price
        prev_trade_risk = trade_risk
        prev_entry_time = entry_time
        prev_entry_bar = entry_bar

    bars = f.copy()
    bars["buy"] = buy
    bars["sell"] = sell
    bars["signal_grade"] = np.where(buy, bars["bull_grade"],
                                    np.where(sell, bars["bear_grade"], ""))
    bars["signal_score"] = np.where(buy, bull_s, np.where(sell, bear_s, np.nan))
    bars["trade_dir"] = o_dir
    bars["entry"] = o_entry
    bars["sl"] = o_sl
    bars["tp1"] = o_tp1
    bars["tp2"] = o_tp2
    bars["tp3"] = o_tp3
    bars["trail"] = o_trail
    bars["status"] = o_status

    stats = {
        "trades": tot,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": (wins / tot * 100.0) if tot else 0.0,
        "avg_r": (tot_r / tot) if tot else 0.0,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else (np.inf if gross_win > 0 else 0.0),
        "total_r": tot_r,
    }

    return Result(bars=bars, trades=pd.DataFrame(trades), stats=stats, effective=eff)


if __name__ == "__main__":
    import sys
    import os
    import pandas as pd

    # Example usage: python precision_sniper.py data.csv 15
    if len(sys.argv) < 2:
        print("Usage: python precision_sniper.py <data.csv> [timeframe_minutes]")
        sys.exit(1)

    data_file = sys.argv[1]
    timeframe_minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0

    df = pd.read_csv(data_file, parse_dates=['time'])
    df = df.rename(columns={'Volume':'volume'})
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df.set_index("time", inplace=True)
    df.index = df.index.tz_convert("America/New_York").tz_localize(None)
    cfg = Config(preset="Conservative", use_trail=False, use_ema_exit=True, )  # or any other preset
    cfg = Config(preset="Conservative", use_trail=False)  # or any other preset
    result = run(df, cfg, timeframe_minutes)
    
    eff = result.effective

    bars = result.bars
    trades = result.trades
    stats = pd.Series(result.stats)
    config = pd.Series(vars(cfg))
    print("Bars:")
    print(result.bars.tail())
    print("\nTrades:")
    print(result.trades)
    print("\nStats:")
    print(result.stats)
    save_folder = Path(r'D:\test_data\day_trading\sniper\conservative_5min')
    bars.to_csv(save_folder / "bars.csv", index=True)
    trades.to_csv(save_folder / "trades.csv", index=False)
    stats.to_csv(save_folder / "stats.csv", index=True)
    config.to_csv(save_folder / "config.csv", index=True)