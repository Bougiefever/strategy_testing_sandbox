from __future__ import annotations

from datetime import datetime, timedelta
from options_framework.portfolio import OptionPortfolio
from options_framework.spreads.vertical import Vertical
from options_framework.config import settings
from options_framework import OptionPositionType
import pandas as pd
import talib
import numpy as np
from pathlib import Path
import csv

def trade_stats(trades: pd.DataFrame) -> dict:
    # Summary stats
    if trades.empty:
        stats = {"n_trades": 0}
        return trades, stats

    r = trades["pnl"].to_numpy(float)
    wins = r[r > 0]
    losses = r[r < 0]

    gross_profit = wins.sum() if wins.size else 0.0
    gross_loss = -losses.sum() if losses.size else 0.0
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf

    stats = {
        "n_trades": int(len(trades)),
        "win_rate": float((r > 0).mean()),
        "avg_return": float(r.mean()),
        "median_return": float(np.median(r)),
        "profit_factor": float(profit_factor),
        "avg_hold_days": float(trades["holding_period"].mean()),
        "median_hold_days": float(trades["holding_period"].median()),
        "best_trade": float(r.max()),
        "worst_trade": float(r.min()),
    }

    return stats

# for trade analysis
target_dtes = [1, 3, 7, 10, 14, 21]

csv_fn = Path(r'D:\test_data\basic\tnh\trades.csv')
write_headers = False
if not csv_fn.exists():
    write_headers = True
csv_file = open(csv_fn, 'a', newline='')
record_writer = csv.writer(csv_file)
headers = "id,symbol,expiration,short_strike,long_strike,entry_dt,exit_dt,open_premium,open_spot_price,close_spot_price,entry_px,exit_px,"
headers += "pnl,pnl_pct,qty,fees,exit_reason,holding_period,iv_rank,iv_percentile,vol_ma,crsi,days_since_hi,min_pnl,max_pnl,min_pnl_pct,max_pnl_pct,"
headers += "min_pnl_dte,max_pnl_dte,option_vol_20_ma,"
headers += "atm_call_iv,atm_put_iv,atm_iv,is_monthly,open_interest_exp,open_interest_short,open_interest_long,"

dte_headers = ""
for dte in target_dtes:
    dte_headers += f'pnl_pct_dte_{dte},'
headers += dte_headers[:-1] # remove the trailing comma
if write_headers:
    record_writer.writerow(headers.split(','))
    csv_file.flush()

stock_folder = Path(r'D:\stock_data\daily')
stock_calcs_folder = Path(r'D:\stock_data\calcs')
options_folder = Path(r'D:\options_data\daily')

stock_files = list(stock_folder.glob('*.parquet'))
stock_calc_files = list(stock_calcs_folder.glob('*.parquet'))

min_close = 5
vol_ma_min = 1_000_000
max_days_since_high = 20
crsi_open = 15
limit_pct_lower = 0.05
ot = 'put'
short_delta_target = 0.30
long_delta_target = 0.20
dte_target = 30
lo_dte_target = 21
hi_dte_target = 45
pnl_profit_target = 0.50
pnl_loss_limit = -2.0
min_price = -0.25

# only one of these can be used
hold_dte = 10
close_dte = 4

def on_expired(p):
    p.user_defined["exit_reason"] = "expired"
    trade_open_date = p.get_open_datetime().date()
    trade_close_date = p.get_close_datetime().date()
    history = p.get_history()
        
    pnls = [x['pnl'] for x in history]
    min_pnl = min(pnls)
    max_pnl = max(pnls)
    min_h = next(x for x in history if x['pnl'] == min_pnl)
    max_h = next(x for x in history if x['pnl'] == max_pnl)
    min_pnl_dt = min_h['quote_datetime'].date()
    max_pnl_dt = max_h['quote_datetime'].date()
    min_pnl_dte = (min_pnl_dt - trade_open_date).days
    max_pnl_dte = (max_pnl_dt - trade_open_date).days
    
    dte_dates = [((x['quote_datetime'].date() - trade_open_date).days, x['quote_datetime']) for x in history]
    entry_dt = p.get_open_datetime()
    exit_dt = p.get_close_datetime()
    open_premium = p.get_trade_premium()
    open_spot_price =  p.short_option.trade_open_info.spot_price
    close_spot_price =  p.spot_price
    entry_px =  p.get_trade_price()
    exit_px =  p.get_closed_price()
    pnl =  p.get_profit_loss()
    pnl_pct =  p.get_profit_loss_percent()
    qty =  p.long_option.trade_open_info.quantity
    fees =  p.get_fees()
    exit_reason =  p.user_defined['exit_reason']
    holding_period =  (trade_close_date - trade_open_date).days
    iv_rank =  p.user_defined['iv_rank']
    iv_percentile =  p.user_defined['iv_percentile']
    vol_ma =  p.user_defined['vol_ma']
    crsi =  p.user_defined['crsi']
    days_since_hi =  p.user_defined['days_since_hi']
    min_pnl_pct =  min_h['pnl_pct']
    max_pnl_pct =  max_h['pnl_pct']
    option_vol_20_ma =  p.user_defined['option_vol_20_ma']
    atm_call_iv =  p.user_defined['atm_call_iv']
    atm_put_iv =  p.user_defined['atm_put_iv']
    atm_iv =  p.user_defined['atm_iv']
    is_monthly =  p.user_defined['is_monthly']
    open_interest_exp =  p.user_defined['open_interest_exp']
    open_interest_short =  p.user_defined['open_interest_short']
    open_interest_long =  p.user_defined['open_interest_long']
    
    print(f'expired: {p} {p.get_profit_loss():.2f}')

    #"      id,            symbol,   expiration,   short_strike,          long_strike,        entry_dt,   exit_dt, open_premium, open_spot_price, close_spot_price, entry_px, exit_px,"
    data = [p.instance_id, p.symbol, p.expiration, p.short_option.strike, p.long_option.strike, entry_dt, exit_dt, open_premium, open_spot_price, close_spot_price, entry_px, exit_px]
    #        "pnl,pnl_pct, qty, fees, exit_reason, holding_period, iv_rank ,iv_percentile, vol_ma, crsi, days_since_hi, min_pnl, max_pnl, min_pnl_pct, max_pnl_pct"
    data += [pnl, pnl_pct, qty, fees, exit_reason, holding_period, iv_rank, iv_percentile, vol_ma, crsi, days_since_hi, min_pnl, max_pnl, min_pnl_pct, max_pnl_pct]
            #"min_pnl_dte,max_pnl_dte, option_vol_20_ma,"
    data += [min_pnl_dte, max_pnl_dte, option_vol_20_ma]
    # "      atm_call_iv, atm_put_iv, atm_iv, is_monthly, open_interest_exp, open_interest_short, open_interest_long"
    data += [atm_call_iv, atm_put_iv, atm_iv, is_monthly, open_interest_exp, open_interest_short, open_interest_long]
    
    dtes = [x[0] for x in dte_dates]
    # DTE 21/14/10/7/3/1
    for target_dte in target_dtes:
        try:
            dte = next(x for x in dte_dates if x[0] >= target_dte)
            h = next(x for x in history if x['quote_datetime'] == dte[1])
            pnl_pct = h['pnl_pct']
        except StopIteration:
            pnl_pct = None
        data.append(pnl_pct)
        
    record_writer.writerow(data)
    csv_file.flush()
"""
headers = "id,symbol,expiration,short_strike,long_strike,entry_dt,exit_dt,open_premium,open_spot_price,close_spot_price,entry_px,exit_px,"
headers += "pnl,pnl_pct,qty,fees,exit_reason,holding_period,iv_rank,iv_percentile,vol_ma,crsi,days_since_hi,min_pnl,max_pnl,"
headers += "min_pnl_pct_dte,max_pnl_pct_dte,option_vol_20_ma,"
"atm_call_iv,atm_put_iv,atm_iv,is_monthly,open_interest_exp,open_interest_short,open_interest_long"

"""
def on_closed(close_position):
    pass

trades = []
last_ticker = "SRPT"
if last_ticker is not None:
    last_ticker_file = stock_folder / f'{last_ticker}.parquet'
    idx = stock_files.index(last_ticker_file)
    stock_files = stock_files[idx:]

#stock_files = [x for x in stock_files if x.stem == "AAMRQ"]
for stock_file in stock_files:
    ticker = stock_file.stem
    stock_fn = stock_folder.joinpath(f'{ticker}.parquet')
    calc_fn = stock_calcs_folder.joinpath(f'{ticker}_calcs.parquet')
    stats_fn = options_folder.joinpath(ticker, f'{ticker}_optionstats.parquet')
    iv_fn = options_folder.joinpath(ticker, f'{ticker}_iv.parquet')
    if not calc_fn.exists():
        continue
    if not stats_fn.exists():
        continue
    if not iv_fn.exists():
        continue

    df = pd.read_parquet(stock_fn, columns=['symbol', 'quote_datetime', 'open', 'high', 'low', 'close', 'volume', 'close_orig'], engine='pyarrow')
    df_calc = pd.read_parquet(calc_fn, columns=['symbol', 'quote_datetime','days_since_hi', 'crsi'],  engine='pyarrow')
    df_stats = pd.read_parquet(stats_fn, engine='pyarrow')
    df_iv = pd.read_parquet(iv_fn, engine='pyarrow')
    df_iv.set_index('quote_datetime', inplace=True)

    df = df.merge(df_calc, how='inner', on=['symbol','quote_datetime'])
    df = df.merge(df_stats, how='inner', on=['symbol','quote_datetime'])
    df.set_index('quote_datetime', inplace=True)
    df.sort_index(inplace=True)
    
    df = df.dropna()
    if len(df) == 0:
        continue
    
    print(ticker)

    df['vol_ma'] = talib.SMA(df['volume'].to_numpy(float), timeperiod=21)
    
    cond_min_price = df["close_orig"] >= min_close
    cond_min_vol = df["vol_ma"] >= vol_ma_min
    cond_days_since_high = df["days_since_hi"] <= max_days_since_high
    cond_crsi = df["crsi"] < crsi_open
    cond_iv_rank = df['iv_rank'] >= 40
    cond_iv_percentile = df['iv_percentile'] < 90

    df['cond_true'] = cond_min_price & cond_min_vol #& cond_days_since_high & cond_crsi & cond_iv_rank & cond_iv_percentile
    df['cond_true'] = df['cond_true'].fillna(False)
    df['cond_true_shift'] = df['cond_true'].shift(1, fill_value=False)
    df['limit_px'] = df['close'].shift(1) * (1.0 - limit_pct_lower)
    df['price_pass'] = df['low'] <= df['limit_px']
    df['signal'] = df['cond_true_shift'] 

    signals = df['signal'].to_numpy(bool)
    if not any(signals):
        continue
    entry_idx = np.flatnonzero(signals)


    start_date = (df.iloc[entry_idx[0]].name).to_pydatetime()
    end_date = (df.iloc[-1].name).to_pydatetime()

    portfolio = OptionPortfolio(cash=100_000, start_date=start_date, end_date=end_date, check_margin_on_open=False)
    portfolio.bind(position_expired=on_expired)
    portfolio.bind(position_closed=on_closed)

    dt = df.iloc[0].name

    for i in entry_idx:
        df_trade = df.iloc[i:]
        if df_trade.iloc[0].name < dt:
            continue
        for dt, row in df_trade.iterrows():
            dt = row.name.to_pydatetime()
            portfolio.next(dt, ticker)

            if len(portfolio.positions) > 0:
                credit_spread = portfolio.positions[0]
                pnl = credit_spread.get_profit_loss_percent()

            else:
                option_chain = portfolio.option_chains.get(ticker, None)
                if option_chain is None:
                    break;
                expiration_target = dt + timedelta(days=dte_target)
                if len(option_chain.expirations) == 0:
                    print(ticker, 'no expirations available')
                    break

                expiration = min(option_chain.expirations, key=lambda x: abs((x - expiration_target.date()).days))
                days_diff = (expiration - dt.date()).days
                if days_diff < lo_dte_target or days_diff > hi_dte_target:
                    print(ticker, 'no expiration close enough', days_diff)
                    break
                
                if dt in df_iv.index:
                    df_iv_dt = df_iv.loc[dt:dt]
                    i = np.where(df_iv_dt['expiration'] == pd.Timestamp(expiration))
                    if len(i[0]) > 0:
                        loc = i[0][0].item()
                        iv_row = df_iv_dt.iloc[loc]
                        atm_call_iv = iv_row['atm_call_iv']
                        atm_put_iv = iv_row['atm_put_iv']
                        atm_iv = iv_row['atm_iv']
                        open_interest = iv_row['open_interest']
                        is_monthly = iv_row['is_monthly']
                    pass
                

                options = [x for x in option_chain.options.copy() if
                           x['option_type'] == ot and x['expiration'] == expiration]
                if len(options) == 0:
                    print(ticker, 'no options available')
                    break

                deltas = [x['delta'] for x in options]

                short_delta = min(deltas, key=lambda x: abs(x - -(short_delta_target)))
                put_data = next(x for x in options if x['delta'] == short_delta)
                if put_data['bid'] == 0:
                    print(ticker, "bid is zero for short strike")
                    break

                short_strike = put_data['strike']
                long_delta = min(deltas, key=lambda x: abs(x - (long_delta_target)))
                put_data = next(x for x in options if x['delta'] == long_delta)
                long_strike = put_data['strike']

                if short_strike <= long_strike:
                    print(ticker, 'long and short strikes are the same or crossed', short_strike, long_strike)
                    break

                put_credit = Vertical.create(option_chain=option_chain, expiration=expiration, option_type=ot, long_strike=long_strike, short_strike=short_strike, position_type=OptionPositionType.SHORT)
                long = put_credit.long_option
                short = put_credit.short_option
                premium = short.get_open_price() - long.get_open_price()
                if premium <= abs(min_price):
                    print(put_credit.instance_id, 'not enough premium', f'{put_credit.price:.2f}', f'{premium:.2f}')
                    break

                print(f'{dt.date()} {ticker} opening position: {put_credit} {put_credit.price:.2f}')
                portfolio.open_position(put_credit, quantity=1, iv_rank=row['iv_rank'], iv_percentile=row['iv_percentile'], vol_ma=row['vol_ma'], 
                                        crsi=row['crsi'], days_since_hi=row['days_since_hi'], close_price=row['close'], 
                                        open_price=row['open'], high_price=row['high'], low_price=row['low'],
                                        option_vol_20_ma=row['vol_20_ma'], atm_call_iv=atm_call_iv, atm_put_iv=atm_put_iv, atm_iv=atm_iv, open_interest_exp=open_interest, 
                                        is_monthly=is_monthly, open_interest_short=short.open_interest, open_interest_long=long.open_interest)


# open_positions = portfolio.positions.copy()
# for p in open_positions:
#     exit_reason = "end_of_backtest"
#     portfolio.close_position(p, exit_reason=exit_reason)
#     history = p.get_history()
            
#     pnls = [x['pnl'] for x in history]
#     min_pnl = min(pnls)
#     max_pnl = max(pnls)
#     min_h = next(x for x in history if x['pnl'] == min_pnl)
#     max_h = next(x for x in history if x['pnl'] == max_pnl)
#     min_pnl_dt = min_h['quote_datetime']
#     max_pnl_dt = max_h['quote_datetime']
#     min_pnl_dte = (min_pnl_dt.date() - p.get_open_datetime().date()).days
#     max_pnl_dte = (max_pnl_dt.date() - p.get_open_datetime().date()).days
    
#     entry_dt = p.get_open_datetime()
#     exit_dt = p.get_close_datetime()
#     open_premium = p.get_trade_premium()
#     open_spot_price =  p.short_option.trade_open_info.spot_price
#     close_spot_price =  p.spot_price
#     entry_px =  p.get_trade_price()
#     exit_px =  p.get_closed_price()
#     pnl =  p.get_profit_loss()
#     pnl_pct =  p.get_profit_loss_percent()
#     qty =  p.long_option.trade_open_info.quantity
#     fees =  p.get_fees()
#     exit_reason =  p.user_defined['exit_reason']
#     holding_period =  (p.get_close_datetime().date() - p.get_open_datetime().date()).days
#     iv_rank =  p.user_defined['iv_rank']
#     iv_percentile =  p.user_defined['iv_percentile']
#     vol_ma =  p.user_defined['vol_ma']
#     crsi =  p.user_defined['crsi']
#     days_since_hi =  p.user_defined['days_since_hi']
#     min_pnl_pct =  min_h['pnl_pct']
#     max_pnl_pct =  max_h['pnl_pct']
#     min_pnl_dt = min_h['quote_datetime']

#     option_vol_20_ma =  p.user_defined['option_vol_20_ma']
#     atm_call_iv =  p.user_defined['atm_call_iv']
#     atm_put_iv =  p.user_defined['atm_put_iv']
#     atm_iv =  p.user_defined['atm_iv']
#     is_monthly =  p.user_defined['is_monthly']
#     open_interest_exp =  p.user_defined['open_interest_exp']
#     open_interest_short =  p.user_defined['open_interest_short']
#     open_interest_long =  p.user_defined['open_interest_long']
    
#     print(f'expired: {p} {p.get_profit_loss():.2f}')

#     #"      id,            symbol,   expiration,   short_strike,          long_strike,        entry_dt,   exit_dt, open_premium, open_spot_price, close_spot_price, entry_px, exit_px,"
#     data = [p.instance_id, p.symbol, p.expiration, p.short_option.strike, p.long_option.strike, entry_dt, exit_dt, open_premium, open_spot_price, close_spot_price, entry_px, exit_px]
#     #        "pnl,pnl_pct, qty, fees, exit_reason, holding_period, iv_rank ,iv_percentile, vol_ma, crsi, days_since_hi, min_pnl, max_pnl, min_pnl_pct, max_pnl_pct, option_vol_20_ma,"
#     data += [pnl, pnl_pct, qty, fees, exit_reason, holding_period, iv_rank, iv_percentile, vol_ma, crsi, days_since_hi, min_pnl, max_pnl, min_pnl_pct, max_pnl_pct]

#     data += [min_pnl_dte, max_pnl_dte, option_vol_20_ma]
#     # "      atm_call_iv, atm_put_iv, atm_iv, is_monthly, open_interest_exp, open_interest_short, open_interest_long"
#     data += [atm_call_iv, atm_put_iv, atm_iv, is_monthly, open_interest_exp, open_interest_short, open_interest_long]
#     record_writer.writerow(data)

csv_file.flush()
csv_file.close()
    

# closed_positions = portfolio.closed_positions.copy()
# trades = []
# for x in closed_positions:
#     history = x.get_history()
    
#     pnls = [x['pnl'] for x in history]
#     min_pnl = min(pnls)
#     max_pnl = max(pnls)
#     min_h = next(x for x in history if x['pnl'] == min_pnl)
#     max_h = next(x for x in history if x['pnl'] == max_pnl)
#     trade = {
#         'id': x.instance_id,
#         'symbol': x.symbol,
#         'expiration': x.expiration,
#         'short_strike': x.short_option.strike,
#         'long_strike': x.long_option.strike,
#         'entry_dt': x.get_open_datetime(),
#         'exit_dt': x.get_close_datetime(),
#         'open_premium': x.get_trade_premium(),
#         'open_spot_price': x.short_option.trade_open_info.spot_price,
#         'close_spot_price': x.spot_price,
#         'entry_px': x.get_trade_price(),
#         'exit_px': x.get_closed_price(),
#         'pnl': x.get_profit_loss(),
#         'pnl_pct': x.get_profit_loss_percent(),
#         'qty': x.long_option.trade_open_info.quantity,
#         'fees': x.get_fees(),
#         'exit_reason': x.user_defined['exit_reason'],
#         'holding_period': (x.get_close_datetime().date() - x.get_open_datetime().date()).days,
#         'iv_rank': x.user_defined['iv_rank'],
#         'iv_percentile': x.user_defined['iv_percentile'],
#         'vol_ma': x.user_defined['vol_ma'],
#         'crsi': x.user_defined['crsi'],
#         'days_since_hi': x.user_defined['days_since_hi'],
#         'min_pnl': min_h['pnl'],
#         'max_pnl': max_h['pnl'],
#         }
#     trades.append(trade)
        

df_trades = pd.read_csv(r'D:\test_data\basic\tnh\trades.csv')


output = trade_stats(df_trades)
output_s = pd.Series(output)
print(output_s)
#df_trades.to_csv(r'D:\test_data\basic\tnh\trades.csv', index=False)