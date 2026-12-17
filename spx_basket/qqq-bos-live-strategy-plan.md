# Plan: QQQ 0DTE BOS strategy on Schwab (live)

Handoff from the research project. Goal: add this strategy to Annie's existing Schwab trading framework. Use the framework's own structure for bars, orders, positions and logging; this plan only defines what the strategy must do.

## 1. Strategy in one paragraph
On QQQ 1-minute bars, detect SMC_Casper "Minor BoS" events (pp = 5, confirmed swing pivots, shared LockBreak, streak count). CHoCH = first break in a new direction; Continuation = streak 2+. Bull event -> buy the 0DTE call closest to 0.50 delta; bear event -> buy the put. When a CHoCH fires, close every open position on the opposite side. No new entries after 15:30. Close everything at 15:55.

## 2. Code to bring over from the backtest (do not rewrite)
- BOS/CHoCH detection (pivots pp 5, LockBreak, streak). Live signals must come from the same functions as the backtest.
- `chop_features.py`: `rvol_tod`, `flips_60`, `prior_run`.
- Feed them completed bars only, one at a time, in the same order as the backtest.

## 3. Entry rules (version A)
| Event | Take it? | Units |
|---|---|---|
| Continuation, any | Yes | 2 |
| CHoCH, `rvol_tod >= 1.8` and `flips_60 < 9` and `prior_run < 5` | Yes | 4 |
| CHoCH, anything else | Skip | 0 |
| Continuation with `rvol_tod >= 1.8` | Yes | 4 |

- Contracts = units x base size, cap 10. Start: flat 1 contract per signal OR the score at base 1 (decide, see section 10).
- The cutoffs (1.8, 9, 5) are fixed from training. Never recompute them on live data.
- No new entries after 15:30. Decide whether this applies to signal time or fill time (fill time is more realistic).
- Each event gets its own entry; consecutive-minute events each produce a trade.

## 4. Timing vs the backtest
- Backtest: event detected at the close of bar t, entry at the close of bar t+1 (option close price), CHoCH exits at the close of bar t.
- Live: act as soon as bar t is complete (entry is about one minute earlier than the backtest). Log both the fill and the option price at the t+1 close so the difference can be measured.
- Bar completion: a bar is final only when the next minute starts (or the stream marks it complete). Never run detection on a partial bar.
- Check what the backtest used as the QQQ price (option-quote spot vs trade bars). Schwab's bars are trade bars. Compare one live day's events against the backtest code run on the same day's data.

## 5. Contract selection
- Pull the QQQ option chain for today's expiration only (from date = to date = today), with greeks.
- Pick the call (bull) or put (bear) with |delta| closest to 0.50. Tie -> the one with the tighter spread.
- Skip the trade (and log it) if there is no valid quote, bid = 0, or the spread is wider than a set max (decide a value).

## 6. Order handling
- Buy: limit at mid + fill factor toward the ask (backtest used 75). Sell: mid - fill factor toward the bid.
- If not filled after N seconds, reprice; after M seconds, go marketable (decide N and M).
- If an opposite CHoCH fires while an entry order is still working, cancel it.
- Partial fills: track the filled quantity as the position; cancel the rest on timeout.
- Confirm every fill from Schwab before updating the strategy's position state.

## 7. Exits
- CHoCH: close ALL open positions on the opposite side (build the list first, then close each; do not remove items from the list while looping over it - this was the backtest bug).
- 15:55: close every open position. ITM 0DTE QQQ options left open are auto-exercised into shares (100 per contract). Add a final check at about 15:58 that nothing is left open.
- No profit targets, no stops (they tested worse).

## 8. Risk guards (protection against bugs, not part of the edge)
- Daily loss limit: no new entries after the day is down $X (decide).
- Max open contracts and max premium in the market at once (decide).
- Kill switch: one setting that stops new entries and flattens everything.
- At startup and every few minutes: reconcile the strategy's positions with the actual Schwab account positions. Stop new entries and alert on any mismatch.

## 9. Startup / data
- `rvol_tod` needs the same minute's volume over the prior 20 trading days. Load this at startup from Schwab price history (check how many days of 1-minute history Schwab returns; if fewer than 20, use the data store). Use one volume source consistently: live volume and the 20-day average should come from the same feed.
- Pivots and `flips_60` need today's bars from 9:30. On a mid-day restart, rebuild today's bars from price history and replay them through detection (without placing orders) before going live.
- Open positions on restart: load from the Schwab account, assign each to a side.

## 10. Decisions still open
- [ ] Size: flat 1 contract or sizing score at base 1 (1/2/4)
- [ ] Daily loss limit $X, max open contracts, max premium
- [ ] Order timing N / M seconds; max spread to accept
- [ ] 15:30 cutoff on signal time or fill time
- [ ] First day: log-only (no orders) or live right away (Schwab's API has no paper trading)

## 11. Logging (one row per event and per order)
- Event: time, type (CHoCH / continuation), direction, streak, `rvol_tod`, `flips_60`, `prior_run`, taken or skipped and why, units.
- Entry: contract, delta, bid/ask/mid at signal, limit price, fill price, fill time, seconds to fill, option close at t+1 (backtest price).
- Exit: reason (CHoCH / 15:55 / manual / risk), intended price, fill price, P&L incl. $1/contract fees.
- Daily summary: trades, net, max open premium, compare to what the backtest would have done that day.

## 12. Build order
1. Wire bar input and run detection + features in log-only mode; check events against the backtest code on the same day.
2. Contract selection from the chain.
3. Order entry and fill tracking (entries), cancel-on-opposite-CHoCH.
4. Exits: CHoCH close of opposite side, 15:55 flatten, 15:58 check.
5. Risk guards, reconciliation, kill switch.
6. Startup warmup and restart replay.
7. Go live at the chosen size; review logs daily against the backtest.
