"""
Cross-instrument squeeze confluence for ES / NQ / RTY.

Order of operations matters here. Before backtesting a confluence filter, first
measure whether it is SELECTIVE. Equity index futures are highly correlated, so
their squeezes co-occur far more often than chance. If

    P(all three squeezing | ES squeezing)

is high, "all three squeezing" is nearly the same event as "ES squeezing" and
the filter adds condition-count without adding information -- while cutting your
sample size and inviting overfit. `confluence_diagnostics` answers this first.

Second principle: TABULATE, DON'T ENFORCE. `add_confluence_columns` attaches
confluence state to your EXISTING trade table rather than pre-filtering to
confluence-only. That keeps the non-confluence trades as a control, so you can
ask "does confluence help relative to its absence" instead of "does this small
filtered subset look good in isolation" -- which is the question that produces
false positives.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from st_squeeze_pro import st_squeeze_pro
from mtf import resample_ohlc

# Contract specs. A FIXED point bracket means very different things on each --
# see scale_comparison(). Multipliers/ticks are stable; index levels are not,
# so those are computed from your data rather than hardcoded.
SPECS = {
    "ES": {"tick": 0.25, "mult": 50.0},
    "NQ": {"tick": 0.25, "mult": 20.0},
    "RTY": {"tick": 0.10, "mult": 50.0},
}

SQUEEZE_LEVELS = ["high", "mid", "low"]


def build_states(
    bars_by_symbol: dict[str, pd.DataFrame],
    rule: str = "5min",
    rth: tuple[str, str] | None = ("09:30", "16:00"),
) -> pd.DataFrame:
    """
    Compute the squeeze study for each symbol and align on a COMMON index.

    Uses an inner join: a timestamp is kept only if every symbol has a bar there.
    A symbol missing a bar is not evidence about its squeeze state, and filling
    it forward would manufacture confluence that did not exist.
    """
    frames = {}
    for sym, bars in bars_by_symbol.items():
        b = bars.sort_index()
        if rth is not None:
            t = b.index.time
            lo, hi = pd.to_datetime(rth[0]).time(), pd.to_datetime(rth[1]).time()
            b = b[(t >= lo) & (t < hi)]
        agg = resample_ohlc(b, rule)
        res = st_squeeze_pro(agg)
        frames[sym] = pd.DataFrame(
            {
                f"{sym}_state": res["squeeze_state"],
                f"{sym}_in_squeeze": res["in_squeeze"],
                f"{sym}_osc": res["oscillator"],
                f"{sym}_color": res["osc_color"],
            }
        )

    out = pd.concat(frames.values(), axis=1, join="inner")
    return out.dropna(subset=[f"{s}_state" for s in frames])


def confluence_diagnostics(states: pd.DataFrame, symbols=("ES", "NQ", "RTY")) -> pd.DataFrame:
    """
    Is the confluence filter actually selective?

    Reports each symbol's marginal squeeze rate, the joint rate, what the joint
    rate WOULD be if the symbols were independent, and the conditional
    probability of full confluence given each single symbol is squeezing.

    Read `P(all|<sym>)`: near 1.0 means the filter is redundant with that
    symbol's own state.
    """
    cols = [f"{s}_in_squeeze" for s in symbols]
    m = states[cols].astype(bool)

    marg = {s: m[f"{s}_in_squeeze"].mean() for s in symbols}
    joint = m.all(axis=1).mean()
    indep = float(np.prod(list(marg.values())))

    rows = {}
    for s in symbols:
        rows[f"P({s} squeezing)"] = marg[s]
    rows["P(all three)"] = joint
    rows["P(all three) if independent"] = indep
    rows["lift vs independence"] = joint / indep if indep > 0 else np.nan
    for s in symbols:
        sub = m[m[f"{s}_in_squeeze"]]
        rows[f"P(all | {s})"] = sub.all(axis=1).mean() if len(sub) else np.nan
    rows["n_bars"] = len(m)
    return pd.Series(rows).to_frame("value")


def level_confluence(states: pd.DataFrame, symbols=("ES", "NQ", "RTY")) -> pd.DataFrame:
    """Cross-tab of squeeze LEVEL agreement, not just on/off."""
    sub = states[[f"{s}_state" for s in symbols]]
    combo = sub.apply(lambda r: "/".join(str(v) for v in r), axis=1)
    vc = combo.value_counts()
    return pd.DataFrame({"n": vc, "pct": (100.0 * vc / len(sub)).round(2)})


def scale_comparison(
    bars_by_symbol: dict[str, pd.DataFrame], bracket_pts: float = 3.0
) -> pd.DataFrame:
    """
    What a FIXED point bracket means on each instrument.

    A 3-point bracket is not the same trade on ES as on RTY -- different index
    levels, different tick sizes, different dollar values. If you intend to
    trade "either ES or RTY", the bracket has to be scaled or the two legs are
    measuring different things.
    """
    rows = []
    for sym, bars in bars_by_symbol.items():
        spec = SPECS.get(sym, {"tick": np.nan, "mult": np.nan})
        px = bars["close"].mean()
        rng = (bars["high"] - bars["low"]).mean()
        rows.append(
            {
                "symbol": sym,
                "mean_price": round(px, 1),
                "tick": spec["tick"],
                "mult_$per_pt": spec["mult"],
                "bracket_$": bracket_pts * spec["mult"],
                "bracket_ticks": round(bracket_pts / spec["tick"], 1)
                if spec["tick"] else np.nan,
                "bracket_pct_of_px": round(100 * bracket_pts / px, 4),
                "bracket_in_1m_ranges": round(bracket_pts / rng, 1) if rng else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("symbol")


def add_confluence_columns(
    trades: pd.DataFrame,
    states: pd.DataFrame,
    symbols=("ES", "NQ", "RTY"),
    time_col: str = "signal_time",
) -> pd.DataFrame:
    """
    Attach confluence context to an existing trade table. Does NOT filter.

    Adds per-symbol squeeze state at signal time, a count of how many symbols
    were squeezing, and a boolean for full confluence -- so you can bucket
    outcomes by confluence and keep the non-confluence trades as a control.
    """
    out = trades.copy()
    idx = pd.DatetimeIndex(out[time_col])

    for s in symbols:
        out[f"{s}_state_at_signal"] = states[f"{s}_state"].reindex(idx).to_numpy()
        out[f"{s}_sq_at_signal"] = (
            states[f"{s}_in_squeeze"].reindex(idx).to_numpy()
        )

    sq_cols = [f"{s}_sq_at_signal" for s in symbols]
    known = out[sq_cols].notna().all(axis=1)
    out["n_squeezing"] = out[sq_cols].fillna(False).astype(bool).sum(axis=1)
    out["n_squeezing"] = out["n_squeezing"].where(known)
    out["full_confluence"] = out[sq_cols].fillna(False).astype(bool).all(axis=1).where(known)
    return out


def by_confluence(trades: pd.DataFrame, cost_pts: float = 0.10) -> pd.DataFrame:
    """Outcome by how many indices were squeezing. The control is n=0,1,2."""
    if "n_squeezing" not in trades:
        raise ValueError("run add_confluence_columns first")
    t = trades.dropna(subset=["n_squeezing"]).copy()
    t["pnl_net"] = t["pnl_pts"] - cost_pts
    g = t.groupby("n_squeezing").agg(
        n=("pnl_pts", "size"),
        win_rate_pct=("pnl_pts", lambda s: round(100 * (s > 0).mean(), 2)),
        gross_mean=("pnl_pts", "mean"),
        net_mean=("pnl_net", "mean"),
        net_total=("pnl_net", "sum"),
    )
    sd = t["pnl_pts"].std(ddof=1)
    g["t_gross"] = (g["gross_mean"] / (sd / np.sqrt(g["n"]))).round(2)
    return g.round(4)


if __name__ == "__main__":
    rng = np.random.default_rng(9)

    def synth(level, vol, n_days=40):
        frames = []
        for d in pd.bdate_range("2026-01-05", periods=n_days):
            idx = pd.date_range(f"{d.date()} 09:30", periods=390, freq="1min")
            px = level + np.cumsum(rng.normal(0, vol, 390))
            op = px + rng.normal(0, vol * 0.3, 390)
            hi = np.maximum(op, px) + rng.uniform(0, vol * 1.5, 390)
            lo = np.minimum(op, px) - rng.uniform(0, vol * 1.5, 390)
            frames.append(pd.DataFrame(
                {"open": op, "high": hi, "low": lo, "close": px}, index=idx))
        return pd.concat(frames)

    # correlated-ish synthetic indices
    data = {"ES": synth(6000, 1.1), "NQ": synth(22000, 4.5), "RTY": synth(2300, 0.55)}

    states = build_states(data, rule="5min")
    print("confluence diagnostics:")
    print(confluence_diagnostics(states).round(4).to_string())
    print("\nscale comparison of a fixed 3-point bracket:")
    print(scale_comparison(data, 3.0).to_string())