"""
challenge_sim.py

Prop firm challenge simulator for the Bull Continuation trades.

What it does:
  - Reads your backtest trades file and keeps Bull Continuation trades (or all, see FILTER_BULL_CONT).
  - Sizes every trade to a fixed dollar risk: contracts = floor(risk $ / (stop points x $ per point)),
    capped at MAX_CONTRACTS. Trades too wide for even 1 contract are skipped.
  - Charges commission and slippage per contract.
  - Replays your real trading days in random order (blocks of BLOCK_DAYS consecutive days, so
    losing streaks stay together), thousands of times, under the challenge rules.
  - Reports, for each risk level: pass rate, why attempts fail, days to pass, and cost per funded account.

Default rules: Topstep 50K Trading Combine (checked Nov 2026; confirm on topstep.com before relying on them)
  - Profit target $3,000
  - Maximum Loss Limit $2,000, trails the END-OF-DAY balance, stops trailing at the starting balance
  - Daily Loss Limit $1,000 (optional): hitting it ends the day, it does not fail the account
  - Consistency: best day must be under 55% of the target, otherwise the target rises to best day / 0.55
  - Fees: $49 per month, $149 activation when you pass (Standard path)

Simplifications:
  - Balances are checked after each closed trade. Topstep also counts open losses in real time, so a
    winning trade that went deep against you first could breach in real life but not here.
  - A month is 21 trading days for fees.
  - Every weekday between the first and last trade counts as a trading day (holidays included).
"""

import math
import numpy as np
import pandas as pd

# ────────────────────────────────────────────
#  INPUTS
# ────────────────────────────────────────────
TRADES_PATH = "bos_trades_1m.csv"          # from bos_1m_backtest.py (or onepos_NQ_trades_1m.csv)
FILTER_BULL_CONT = True                    # keep only side == Bull and structure == Continuation
START_DATE = "2016-01-01"                  # trades used to build the day pool
END_DATE = None

POINT_VALUE = 2.0                          # $ per point: MNQ 2, NQ 20, MES 5, ES 50
MAX_CONTRACTS = 50                         # Topstep 50K: 50 micros (5 minis)
COMMISSION_PER_CONTRACT = 1.50             # $ round trip per contract (check your plan)
SLIPPAGE_PTS = 0.50                        # points per contract per round trip (1 tick each way on MNQ)

RISK_LEVELS = [100, 150, 200, 300, 400, 500]   # $ risk per trade to compare

# Challenge rules
ACCOUNT_SIZE = 50000.0
PROFIT_TARGET = 3000.0
MAX_LOSS_LIMIT = 2000.0                    # trailing, end of day
MLL_LOCKS_AT_START = True                  # stops trailing once it reaches the starting balance
DAILY_LOSS_LIMIT = 1000.0                  # None to turn off; hitting it ends the day only
CONSISTENCY_PCT = 0.55                     # None to turn off
MONTHLY_FEE = 49.0
ACTIVATION_FEE = 149.0
MAX_DAYS = 252                             # give up after this many trading days ("timeout")

N_SIMS = 5000
BLOCK_DAYS = 5
SEED = 7


# ────────────────────────────────────────────
#  DAY POOL
# ────────────────────────────────────────────
def load_days(path):
    t = pd.read_csv(path, parse_dates=["entry_time"])
    if FILTER_BULL_CONT:
        t = t[((t["side"] == "Bull") & (t["structure"] == "Continuation"))]
    t["date"] = t["entry_time"].dt.normalize()
    if START_DATE:
        t = t[(t["date"] >= pd.Timestamp(START_DATE))]
    if END_DATE:
        t = t[(t["date"] <= pd.Timestamp(END_DATE))]
    t = t.sort_values("entry_time")
    if t.empty:
        raise ValueError("No trades left after filtering.")

    all_days = pd.bdate_range(t["date"].min(), t["date"].max())
    groups = {d: g for d, g in t.groupby("date")}
    days = []
    for d in all_days:
        g = groups.get(d)
        if (g is None):
            days.append((np.empty(0), np.empty(0)))
        else:
            days.append((g["pnl_pts"].to_numpy(dtype=float), g["risk_pts"].to_numpy(dtype=float)))
    return days, t


def dollar_days(days, risk_dollars):
    """Per day: array of $ results for each trade at this risk level (skipped trades removed)."""
    out = []
    skipped = 0
    total = 0
    for pnl_pts, risk_pts in days:
        res = []
        for p, r in zip(pnl_pts, risk_pts):
            total += 1
            n = min(math.floor(risk_dollars / (r * POINT_VALUE)), MAX_CONTRACTS)
            if (n < 1):
                skipped += 1
                continue
            res.append((n * p * POINT_VALUE) - (n * (COMMISSION_PER_CONTRACT + (SLIPPAGE_PTS * POINT_VALUE))))
        out.append(np.array(res))
    return out, (skipped / total if total else 0.0)


# ────────────────────────────────────────────
#  ONE ATTEMPT
# ────────────────────────────────────────────
def run_attempt(day_results, order):
    start = ACCOUNT_SIZE
    balance = start
    mll_level = (start - MAX_LOSS_LIMIT)
    best_day = 0.0
    trades = 0

    for day_num, idx in enumerate(order, start=1):
        day_pnl = 0.0
        for x in day_results[idx]:
            if ((DAILY_LOSS_LIMIT is not None) and (day_pnl <= -DAILY_LOSS_LIMIT)):
                break                                   # day over, account still alive
            balance += x
            day_pnl += x
            trades += 1
            if (balance <= mll_level):
                return "fail_mll", day_num, trades

        # end of day
        best_day = max(best_day, day_pnl)
        target = PROFIT_TARGET
        if (CONSISTENCY_PCT is not None):
            target = max(target, (best_day / CONSISTENCY_PCT))
        if ((balance - start) >= target):
            return "pass", day_num, trades

        new_level = (balance - MAX_LOSS_LIMIT)
        if MLL_LOCKS_AT_START:
            new_level = min(new_level, start)
        mll_level = max(mll_level, new_level)

        if (day_num >= MAX_DAYS):
            return "timeout", day_num, trades

    return "timeout", len(order), trades


def block_order(n_days, rng):
    order = []
    while (len(order) < MAX_DAYS):
        s = rng.integers(0, max(1, (n_days - BLOCK_DAYS + 1)))
        order.extend(range(s, min(s + BLOCK_DAYS, n_days)))
    return order[:MAX_DAYS]


# ────────────────────────────────────────────
#  SWEEP
# ────────────────────────────────────────────
def simulate(days):
    rng = np.random.default_rng(SEED)
    orders = [block_order(len(days), rng) for _ in range(N_SIMS)]     # same orders for every risk level
    rows = []
    for risk in RISK_LEVELS:
        dd, skipped = dollar_days(days, risk)
        res = [run_attempt(dd, o) for o in orders]
        outcome = np.array([r[0] for r in res])
        ndays = np.array([r[1] for r in res])
        ntrades = np.array([r[2] for r in res])
        months = np.ceil(ndays / 21.0)
        cost = ((months * MONTHLY_FEE) + np.where((outcome == "pass"), ACTIVATION_FEE, 0.0))
        passed = (outcome == "pass")
        pass_rate = passed.mean()
        rows.append({
            "risk_$": risk,
            "pass_rate": pass_rate,
            "fail_mll": (outcome == "fail_mll").mean(),
            "timeout": (outcome == "timeout").mean(),
            "days_to_pass_p25": np.percentile(ndays[passed], 25) if passed.any() else np.nan,
            "days_to_pass_median": np.median(ndays[passed]) if passed.any() else np.nan,
            "days_to_pass_p75": np.percentile(ndays[passed], 75) if passed.any() else np.nan,
            "days_to_fail_median": np.median(ndays[(outcome == "fail_mll")]) if (outcome == "fail_mll").any() else np.nan,
            "trades_per_attempt": ntrades.mean(),
            "avg_cost_per_attempt_$": cost.mean(),
            "cost_per_funded_$": (cost.mean() / pass_rate) if (pass_rate > 0) else np.nan,
            "trades_too_wide_%": (skipped * 100),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    days, t = load_days(TRADES_PATH)
    n_trade_days = sum(1 for p, _ in days if len(p))
    print(f"{len(t)} trades on {n_trade_days} of {len(days)} trading days "
          f"({t['entry_time'].min():%Y-%m-%d} to {t['entry_time'].max():%Y-%m-%d})")
    print(f"avg R {(t['pnl_pts'] / t['risk_pts']).mean():.3f}, avg stop {t['risk_pts'].mean():.1f} pts\n")

    table = simulate(days)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))