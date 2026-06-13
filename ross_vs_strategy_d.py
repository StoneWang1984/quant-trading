"""
Ross Cameron HFT策略 vs 策略D 大规模对比回测
针对高波动小盘股场景

Ross策略简化为可回测版本（无Level2盘口数据，用1分钟K线近似）
策略D: 动量突破 + 追踪止盈
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from collections import defaultdict

# ============ 通用参数 ============
EQUITY = 100000.0

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# 加载数据
with open('/tmp/large_backtest_data.pkl', 'rb') as f:
    saved = pickle.load(f)
stock_data = saved["data"]
stock_features = saved["features"]

# ============ 策略D: 动量突破 + 追踪止盈 ============
LOOKBACK_D = 12
STD_D = 2.0
STOP_LOSS_D = 0.02
TRAILING_ACT_D = 0.02
TRAILING_DRAW_D = 0.015
POSITION_SIZE_D = 0.20

def backtest_strategy_d(bar_list, equity):
    """策略D: VWAP动量突破 + 追踪止盈 (5分钟K线)"""
    trades = []
    position = None

    for i in range(LOOKBACK_D, len(bar_list)):
        window = bar_list[i-LOOKBACK_D:i]
        closes = [b.close for b in window]
        highs = [b.high for b in window]
        lows = [b.low for b in window]
        volumes = [b.volume for b in window]

        typical = [(h+l+c)/3 for h,l,c in zip(highs, lows, closes)]
        total_vp = sum(t*v for t,v in zip(typical, volumes))
        total_vol = sum(volumes)
        vwap = total_vp / total_vol if total_vol > 0 else np.mean(closes)
        std = np.std(closes)
        if std == 0: continue
        upper = vwap + STD_D * std
        lower = vwap - STD_D * std

        price = bar_list[i].close
        low_px = bar_list[i].low
        high_px = bar_list[i].high

        if position:
            entry = position['entry_price']
            direction = position['direction']

            if direction == 'LONG':
                position['highest'] = max(position.get('highest', entry), high_px)
                best_pct = (position['highest'] - entry) / entry
            else:
                position['lowest'] = min(position.get('lowest', entry), low_px)
                best_pct = (entry - position['lowest']) / entry

            # 止损
            if direction == 'LONG' and low_px <= entry * (1 - STOP_LOSS_D):
                trades.append({'pnl_pct': -STOP_LOSS_D * 100, 'reason': 'stop_loss',
                               'direction': direction, 'idx': i, 'hold_bars': i - position['entry_idx']})
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + STOP_LOSS_D):
                trades.append({'pnl_pct': -STOP_LOSS_D * 100, 'reason': 'stop_loss',
                               'direction': direction, 'idx': i, 'hold_bars': i - position['entry_idx']})
                position = None; continue

            # 追踪止盈
            if best_pct >= TRAILING_ACT_D:
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= TRAILING_DRAW_D:
                        pnl = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl, 'reason': 'trailing_stop',
                                       'direction': direction, 'idx': i, 'hold_bars': i - position['entry_idx']})
                        position = None; continue
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= TRAILING_DRAW_D:
                        pnl = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl, 'reason': 'trailing_stop',
                                       'direction': direction, 'idx': i, 'hold_bars': i - position['entry_idx']})
                        position = None; continue
            else:
                if position:
                    if direction == 'LONG' and high_px >= entry * (1 + 0.04):
                        trades.append({'pnl_pct': 4.0, 'reason': 'take_profit',
                                       'direction': direction, 'idx': i, 'hold_bars': i - position['entry_idx']})
                        position = None; continue
                    elif direction == 'SHORT' and low_px <= entry * (1 - 0.04):
                        trades.append({'pnl_pct': 4.0, 'reason': 'take_profit',
                                       'direction': direction, 'idx': i, 'hold_bars': i - position['entry_idx']})
                        position = None; continue

        # 入场：动量突破
        if position is None:
            qty = int(equity * POSITION_SIZE_D / price) if price > 0 else 0
            if qty == 0: continue
            if price > upper:
                position = {'entry_price': price, 'direction': 'LONG', 'qty': qty, 'entry_idx': i}
            elif price < lower:
                position = {'entry_price': price, 'direction': 'SHORT', 'qty': qty, 'entry_idx': i}

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl = (price-entry)/entry*100 if direction == 'LONG' else (entry-price)/entry*100
        trades.append({'pnl_pct': pnl, 'reason': 'eod', 'direction': direction,
                       'idx': len(bar_list)-1, 'hold_bars': len(bar_list)-1 - position['entry_idx']})

    return trades


# ============ Ross策略（1分钟K线简化版） ============
# Ross核心逻辑:
# 1. Gap and Go (30%): 开盘跳空>=3% + 延续
# 2. ORB (25%): 开盘5分钟区间突破
# 3. VWAP Scalping (20%): VWAP支撑/阻力
# 4. Red-to-Green (15%): 突破前收盘价
# 止损: 固定$金额（按价格分级）
# 止盈: 2:1 R:R + 分批出场 + 追踪

ROSS_STOP_TIERS = {  # 价格区间: 止损$
    (2, 5): 0.08,
    (5, 10): 0.10,
    (10, 20): 0.15,
    (20, 50): 0.25,
    (50, 100): 0.50,
    (100, 9999): 1.00,
}

def get_ross_stop(price):
    for (lo, hi), stop in ROSS_STOP_TIERS.items():
        if lo <= price < hi:
            return stop
    return 0.10

def backtest_ross(bar_list, equity):
    """Ross Cameron策略 (1分钟K线简化版) — 简化为止损+追踪止盈"""
    trades = []

    # 建立日间数据结构
    daily_bars = defaultdict(list)
    for b in bar_list:
        day = b.timestamp.date()
        daily_bars[day].append(b)

    sorted_days = sorted(daily_bars.keys())

    # 计算每天的prev_close
    day_prev_close = {}
    for day_idx, day in enumerate(sorted_days):
        if day_idx > 0:
            prev_day = sorted_days[day_idx - 1]
            day_prev_close[day] = daily_bars[prev_day][-1].close
        else:
            day_prev_close[day] = daily_bars[day][0].open

    for day_idx, day in enumerate(sorted_days):
        day_bars = daily_bars[day]
        if len(day_bars) < 30:
            continue

        prev_close = day_prev_close[day]
        open_price = day_bars[0].open
        gap_pct = (open_price - prev_close) / prev_close if prev_close > 0 else 0
        has_gap = gap_pct >= 0.02

        # ORB
        orb_bars = day_bars[:5]
        if len(orb_bars) < 5: continue
        orb_high = max(b.high for b in orb_bars)
        orb_low = min(b.low for b in orb_bars)
        orb_range_pct = (orb_high - orb_low) / orb_low if orb_low > 0 else 0

        position = None
        cooldown_until = -1

        for bar_idx, bar in enumerate(day_bars):
            if bar_idx < 5: continue

            price = bar.close
            high_px = bar.high
            low_px = bar.low

            # 15:45后强制平仓
            if bar_idx > 330:
                if position:
                    entry = position['entry_price']
                    direction = position['direction']
                    pnl = (price-entry)/entry*100 if direction == 'LONG' else (entry-price)/entry*100
                    trades.append({'pnl_pct': pnl, 'reason': 'force_close', 'direction': direction,
                                   'hold_bars': bar_idx - position['entry_idx']})
                    position = None
                continue

            # ---- 持仓管理 ----
            if position:
                entry = position['entry_price']
                direction = position['direction']
                stop_dollar = position['stop_dollar']
                hold_time = bar_idx - position['entry_idx']

                # 止损
                if direction == 'LONG' and low_px <= entry - stop_dollar:
                    trades.append({'pnl_pct': -stop_dollar / entry * 100, 'reason': 'stop_loss',
                                   'direction': direction, 'hold_bars': hold_time})
                    position = None; cooldown_until = bar_idx + 1; continue
                elif direction == 'SHORT' and high_px >= entry + stop_dollar:
                    trades.append({'pnl_pct': -stop_dollar / entry * 100, 'reason': 'stop_loss',
                                   'direction': direction, 'hold_bars': hold_time})
                    position = None; cooldown_until = bar_idx + 1; continue

                # 追踪止盈（2:1 R:R后激活）
                tp_dollar = stop_dollar * 2.0
                if direction == 'LONG':
                    position['highest'] = max(position.get('highest', entry), high_px)
                    if position['highest'] >= entry + tp_dollar:
                        # 已达2:1，开始追踪
                        drawback = position['highest'] - price
                        if drawback >= stop_dollar * 0.5:  # 回撤0.5倍止损就平
                            actual_pnl = (price - entry) / entry * 100
                            trades.append({'pnl_pct': actual_pnl, 'reason': 'trailing_stop',
                                           'direction': direction, 'hold_bars': hold_time})
                            position = None; cooldown_until = bar_idx + 1; continue
                    # 时间止损：3分钟未盈利
                    if hold_time >= 3 and price < entry + 0.03:
                        pnl = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl, 'reason': 'time_stop',
                                       'direction': direction, 'hold_bars': hold_time})
                        position = None; cooldown_until = bar_idx + 1; continue
                else:
                    position['lowest'] = min(position.get('lowest', entry), low_px)
                    if position['lowest'] <= entry - tp_dollar:
                        drawback = price - position['lowest']
                        if drawback >= stop_dollar * 0.5:
                            actual_pnl = (entry - price) / entry * 100
                            trades.append({'pnl_pct': actual_pnl, 'reason': 'trailing_stop',
                                           'direction': direction, 'hold_bars': hold_time})
                            position = None; cooldown_until = bar_idx + 1; continue
                    if hold_time >= 3 and price > entry - 0.03:
                        pnl = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl, 'reason': 'time_stop',
                                       'direction': direction, 'hold_bars': hold_time})
                        position = None; cooldown_until = bar_idx + 1; continue

                # 最大持仓5分钟
                if hold_time >= 5:
                    if direction == 'LONG':
                        pnl = (price - entry) / entry * 100
                    else:
                        pnl = (entry - price) / entry * 100
                    trades.append({'pnl_pct': pnl, 'reason': 'max_hold',
                                   'direction': direction, 'hold_bars': hold_time})
                    position = None; cooldown_until = bar_idx + 1; continue

            # ---- 信号评估 ----
            if position is not None: continue
            if bar_idx < cooldown_until: continue

            signal_scores = {}
            signal_dir = {}

            # 1. Gap and Go (30%)
            if has_gap:
                gap_score = min(gap_pct / 0.10, 1.0)
                continuation = (price - open_price) / open_price if open_price > 0 else 0
                cont_score = min(max(continuation, 0) / 0.05, 1.0)
                gap_total = min(gap_score * 0.3 + cont_score * 0.4 + 0.2, 1.0)
                signal_scores['gap'] = gap_total
                signal_dir['gap'] = 'LONG'
            else:
                signal_scores['gap'] = 0
                signal_dir['gap'] = None

            # 2. ORB (25%)
            if price > orb_high:
                breakout_pct = (price - orb_high) / orb_high
                orb_score = min(breakout_pct / 0.01, 1.0)
                if orb_range_pct < 0.02: orb_score *= 1.3
                signal_scores['orb'] = orb_score
                signal_dir['orb'] = 'LONG'
            elif price < orb_low:
                breakout_pct = (orb_low - price) / orb_low
                orb_score = min(breakout_pct / 0.01, 1.0)
                if orb_range_pct < 0.02: orb_score *= 1.3
                signal_scores['orb'] = orb_score
                signal_dir['orb'] = 'SHORT'
            else:
                signal_scores['orb'] = 0
                signal_dir['orb'] = None

            # 3. VWAP Scalping (20%)
            window_20 = day_bars[max(0, bar_idx-20):bar_idx]
            if len(window_20) >= 5:
                w_closes = [b.close for b in window_20]
                w_highs = [b.high for b in window_20]
                w_lows = [b.low for b in window_20]
                w_vols = [b.volume for b in window_20]
                w_typical = [(h+l+c)/3 for h,l,c in zip(w_highs, w_lows, w_closes)]
                w_tvp = sum(t*v for t,v in zip(w_typical, w_vols))
                w_tvl = sum(w_vols)
                day_vwap = w_tvp / w_tvl if w_tvl > 0 else np.mean(w_closes)
                price_vs_vwap = (price - day_vwap) / day_vwap
                if -0.015 <= price_vs_vwap <= 0.015:
                    vwap_score = min(abs(price_vs_vwap) * 40 + 0.3, 0.9)
                    signal_scores['vwap'] = vwap_score
                    signal_dir['vwap'] = 'LONG'
                else:
                    signal_scores['vwap'] = 0
                    signal_dir['vwap'] = None
            else:
                signal_scores['vwap'] = 0
                signal_dir['vwap'] = None

            # 4. Red-to-Green (15%)
            if prev_close > 0 and price > prev_close:
                rtg_pct = (price - prev_close) / prev_close
                if rtg_pct <= 0.005: rtg_score = 0.9
                elif rtg_pct <= 0.01: rtg_score = 0.7
                elif rtg_pct <= 0.02: rtg_score = 0.4
                else: rtg_score = 0
                signal_scores['rtg'] = rtg_score
                signal_dir['rtg'] = 'LONG'
            else:
                signal_scores['rtg'] = 0
                signal_dir['rtg'] = None

            # 综合信号
            raw_strength = (signal_scores.get('gap', 0) * 0.30 +
                           signal_scores.get('orb', 0) * 0.25 +
                           signal_scores.get('vwap', 0) * 0.20 +
                           signal_scores.get('rtg', 0) * 0.15)

            if signal_scores.get('gap', 0) > 0.5: raw_strength *= 1.5
            elif signal_scores.get('gap', 0) > 0.2: raw_strength *= 1.2

            # 时间权重
            if bar_idx < 60: tod_weight = 1.0
            elif bar_idx < 150: tod_weight = 0.7
            elif bar_idx < 270: tod_weight = 0.2
            else: tod_weight = 0.5

            strength = raw_strength * tod_weight

            # 方向
            long_votes = sum(1 for k in ['gap', 'orb', 'vwap', 'rtg']
                           if signal_dir.get(k) == 'LONG' and signal_scores.get(k, 0) > 0.2)
            short_votes = sum(1 for k in ['orb']
                            if signal_dir.get(k) == 'SHORT' and signal_scores.get(k, 0) > 0.2)

            if long_votes > short_votes: trade_direction = 'LONG'
            elif short_votes > long_votes: trade_direction = 'SHORT'
            else: trade_direction = None

            # 信号阈值
            min_strength = 0.2 if has_gap else 0.35

            if strength >= min_strength and trade_direction:
                stop_dollar = get_ross_stop(price)
                tp_dollar = stop_dollar * 2.0

                # 仓位大小
                conviction = 0.10 if has_gap else 0.05
                shares = int(equity * conviction / price) if price > 0 else 0
                if shares == 0: continue

                position = {
                    'entry_price': price,
                    'direction': trade_direction,
                    'qty': shares,
                    'stop_dollar': stop_dollar,
                    'entry_idx': bar_idx,
                    'highest': high_px if trade_direction == 'LONG' else None,
                    'lowest': low_px if trade_direction == 'SHORT' else None,
                }

        # 日终平仓
        if position:
            entry = position['entry_price']
            price = day_bars[-1].close
            direction = position['direction']
            pnl = (price-entry)/entry*100 if direction == 'LONG' else (entry-price)/entry*100
            trades.append({'pnl_pct': pnl, 'reason': 'eod', 'direction': direction,
                           'hold_bars': len(day_bars)-1 - position['entry_idx']})
            position = None

    return trades


# ============ 获取1分钟数据用于Ross ============
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed
from datetime import datetime, timedelta
import os

API_KEY = os.environ.get("ALPACA_API_KEY", "")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
dc = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

# 高波动小盘股列表
HIGH_VOL_STOCKS = [s for s in stock_features if stock_features[s]["category"] == "high_vol"]
# 扩充一些典型的小盘股
EXTRA_SMALL_CAPS = ["SOUN", "RKLB", "IONQ", "QBTS", "ASTS", "MNSO", "RUM"]
ALL_TEST = list(set(HIGH_VOL_STOCKS + EXTRA_SMALL_CAPS))

end = datetime(2026, 6, 12, 23, 59)
start = end - timedelta(days=14)

# 获取1分钟数据
data_1min = {}
print("获取1分钟K线数据...")
for sym in ALL_TEST:
    try:
        req = StockBarsRequest(
            symbol_or_symbols=sym,
            timeframe=TimeFrame(1, TimeFrameUnit.Minute),
            start=start, end=end,
            feed=DataFeed.IEX,
        )
        bars = dc.get_stock_bars(req)
        bar_list = bars.data.get(sym, []) if hasattr(bars, 'data') else bars.get(sym, [])
        if len(bar_list) >= 200:
            data_1min[sym] = bar_list
            print(f"  {sym}: {len(bar_list)}根1分钟K线")
    except Exception as e:
        print(f"  {sym}: 失败 {e}")

# 同时准备5分钟数据用于策略D
data_5min = {}
for sym in data_1min:
    if sym in stock_data:
        data_5min[sym] = stock_data[sym]


# ============ 回测 ============
print(f"\n回测股票: {len(data_1min)}只")
print("=" * 90)

ross_results = {}
d_results = {}

for sym in sorted(data_1min.keys()):
    # Ross策略 (1分钟K线)
    r_trades = backtest_ross(data_1min[sym], EQUITY)
    ross_results[sym] = r_trades

    # 策略D (5分钟K线)
    if sym in data_5min:
        d_trades = backtest_strategy_d(data_5min[sym], EQUITY)
        d_results[sym] = d_trades
    else:
        d_results[sym] = []

    # 打印
    r_pnl = sum(t['pnl_pct'] for t in r_trades)
    d_pnl = sum(t['pnl_pct'] for t in d_results[sym])
    r_wr = len([t for t in r_trades if t['pnl_pct'] > 0]) / len(r_trades) * 100 if r_trades else 0
    d_wr = len([t for t in d_results[sym] if t['pnl_pct'] > 0]) / len(d_results[sym]) * 100 if d_results[sym] else 0
    r_avg_hold = np.mean([t['hold_bars'] for t in r_trades]) if r_trades else 0
    d_avg_hold = np.mean([t['hold_bars'] for t in d_results[sym]]) if d_results[sym] else 0
    winner = "Ross" if r_pnl > d_pnl else "D"

    feat = stock_features.get(sym, {"avg_price": 0, "atr_pct": 0})
    print(f"  {sym:<6} ${feat['avg_price']:>6.1f} ATR{feat['atr_pct']:.2f}% | "
          f"Ross: {len(r_trades):3}笔 WR{r_wr:5.1f}% {r_pnl:+7.2f}% 持仓{r_avg_hold:.0f}min | "
          f"D: {len(d_results[sym]):3}笔 WR{d_wr:5.1f}% {d_pnl:+7.2f}% 持仓{d_avg_hold*5:.0f}min | {winner}")


# ============ 汇总统计 ============
def detailed_stats(name, all_trades):
    if not all_trades:
        return {"name": name, "total": 0, "pnl": 0, "wr": 0, "pf": 0, "avg_hold": 0, "avg_win": 0, "avg_loss": 0}
    total = len(all_trades)
    wins = [t for t in all_trades if t['pnl_pct'] > 0]
    losses = [t for t in all_trades if t['pnl_pct'] <= 0]
    wr = len(wins) / total * 100
    pnl = sum(t['pnl_pct'] for t in all_trades)
    gp = sum(t['pnl_pct'] for t in wins) if wins else 0
    gl = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0
    pf = gp / gl if gl > 0 else 0
    avg_hold = np.mean([t['hold_bars'] for t in all_trades])
    avg_win = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
    avg_loss = np.mean([t['pnl_pct'] for t in losses]) if losses else 0

    reasons = defaultdict(lambda: {"count": 0, "pnl": 0})
    for t in all_trades:
        r = t['reason']
        reasons[r]["count"] += 1
        reasons[r]["pnl"] += t['pnl_pct']

    return {
        "name": name, "total": total, "pnl": pnl, "wr": wr, "pf": pf,
        "avg_hold": avg_hold, "avg_win": avg_win, "avg_loss": avg_loss,
        "reasons": dict(reasons),
    }

all_ross = []
all_d = []
for sym in data_1min:
    all_ross.extend(ross_results[sym])
    if sym in d_results:
        all_d.extend(d_results[sym])

ross_stats = detailed_stats("Ross HFT", all_ross)
d_stats = detailed_stats("策略D", all_d)

print("\n" + "=" * 90)
print("  汇总对比 — 高波动小盘股")
print("=" * 90)
print()
for stats in [ross_stats, d_stats]:
    print(f"  【{stats['name']}】")
    print(f"    总交易: {stats['total']}笔 | 胜率: {stats['wr']:.1f}% | 累计: {stats['pnl']:+.2f}%")
    print(f"    平均赢: {stats['avg_win']:+.2f}% | 平均亏: {stats['avg_loss']:+.2f}% | 盈利因子: {stats['pf']:.2f}")
    print(f"    平均持仓: {stats['avg_hold']:.1f}根K线")
    print(f"    出场分布:")
    if 'reasons' in stats:
        for r, info in sorted(stats['reasons'].items(), key=lambda x: -x[1]['count']):
            print(f"      {r:15}: {info['count']:3}笔 盈亏{info['pnl']:+.2f}%")
    print()


# ============ 图1：逐股对比柱状图 ============
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(22, 12))

syms = sorted(data_1min.keys())
x = np.arange(len(syms))
width = 0.35

r_pnls = [sum(t['pnl_pct'] for t in ross_results[s]) for s in syms]
d_pnls = [sum(t['pnl_pct'] for t in d_results.get(s, [])) for s in syms]

bars1 = ax1.bar(x - width/2, r_pnls, width, color='#9B59B6', alpha=0.85, label='Ross HFT', edgecolor='white')
bars2 = ax1.bar(x + width/2, d_pnls, width, color='#F39C12', alpha=0.85, label='策略D', edgecolor='white')
ax1.axhline(y=0, color='gray', linewidth=0.8)
ax1.set_xticks(x)
ax1.set_xticklabels(syms, fontsize=9, rotation=45, ha='right')
ax1.set_title('逐股累计收益对比 — 高波动小盘股', fontsize=14, fontweight='bold')
ax1.set_ylabel('累计收益 (%)')
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.2, axis='y')

# 胜率对比
r_wrs = [len([t for t in ross_results[s] if t['pnl_pct'] > 0]) / len(ross_results[s]) * 100 if ross_results[s] else 0 for s in syms]
d_wrs = [len([t for t in d_results.get(s, []) if t['pnl_pct'] > 0]) / len(d_results[s]) * 100 if d_results.get(s, []) else 0 for s in syms]

ax2.bar(x - width/2, r_wrs, width, color='#9B59B6', alpha=0.85, label='Ross HFT')
ax2.bar(x + width/2, d_wrs, width, color='#F39C12', alpha=0.85, label='策略D')
ax2.axhline(y=50, color='green', linestyle='--', linewidth=0.8, alpha=0.5)
ax2.set_xticks(x)
ax2.set_xticklabels(syms, fontsize=9, rotation=45, ha='right')
ax2.set_title('逐股胜率对比', fontsize=14, fontweight='bold')
ax2.set_ylabel('胜率 (%)')
ax2.legend(fontsize=12)
ax2.grid(True, alpha=0.2, axis='y')

plt.tight_layout()
fig.savefig('/tmp/ross_vs_d_bars.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/ross_vs_d_bars.png")


# ============ 图2：累计收益曲线 ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 8))

if all_ross:
    cum_r = np.cumsum([t['pnl_pct'] for t in all_ross])
    ax1.plot(range(1, len(cum_r)+1), cum_r, linewidth=2, color='#9B59B6', label=f"Ross ({cum_r[-1]:+.2f}%)", alpha=0.9)
if all_d:
    cum_d = np.cumsum([t['pnl_pct'] for t in all_d])
    ax1.plot(range(1, len(cum_d)+1), cum_d, linewidth=2, color='#F39C12', label=f"策略D ({cum_d[-1]:+.2f}%)", alpha=0.9)
ax1.axhline(y=0, color='gray', linewidth=0.5)
ax1.set_title('累计收益曲线对比', fontsize=14, fontweight='bold')
ax1.set_xlabel('交易序号')
ax1.set_ylabel('累计收益 (%)')
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.2)

# 出场原因饼图
for idx, (name, trades_list, color, ax) in enumerate([
    ("Ross HFT", all_ross, '#9B59B6', ax2),
]):
    pass

# 改为R:R分布对比
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(22, 8))

if all_ross:
    r_pnls_list = [t['pnl_pct'] for t in all_ross]
    ax3.hist(r_pnls_list, bins=50, color='#9B59B6', alpha=0.7, edgecolor='white')
    ax3.axvline(x=0, color='red', linewidth=1)
    ax3.set_title('Ross HFT — 盈亏分布', fontsize=13, fontweight='bold')
    ax3.set_xlabel('单笔盈亏 (%)')
    ax3.set_ylabel('次数')

if all_d:
    d_pnls_list = [t['pnl_pct'] for t in all_d]
    ax4.hist(d_pnls_list, bins=50, color='#F39C12', alpha=0.7, edgecolor='white')
    ax4.axvline(x=0, color='red', linewidth=1)
    ax4.set_title('策略D — 盈亏分布', fontsize=13, fontweight='bold')
    ax4.set_xlabel('单笔盈亏 (%)')
    ax4.set_ylabel('次数')

plt.tight_layout()
fig2.savefig('/tmp/ross_vs_d_distribution.png', dpi=150, bbox_inches='tight')
plt.close(fig2)
print("  已保存: /tmp/ross_vs_d_distribution.png")

# 修正图2
fig, ax = plt.subplots(figsize=(22, 8))
if all_ross:
    cum_r = np.cumsum([t['pnl_pct'] for t in all_ross])
    ax.plot(range(1, len(cum_r)+1), cum_r, linewidth=2, color='#9B59B6', label=f"Ross ({cum_r[-1]:+.2f}%)", alpha=0.9)
if all_d:
    cum_d = np.cumsum([t['pnl_pct'] for t in all_d])
    ax.plot(range(1, len(cum_d)+1), cum_d, linewidth=2, color='#F39C12', label=f"策略D ({cum_d[-1]:+.2f}%)", alpha=0.9)
ax.axhline(y=0, color='gray', linewidth=0.5)
ax.set_title('累计收益曲线 — Ross HFT vs 策略D (高波动小盘股)', fontsize=14, fontweight='bold')
ax.set_xlabel('交易序号')
ax.set_ylabel('累计收益 (%)')
ax.legend(fontsize=12)
ax.grid(True, alpha=0.2)
fig.savefig('/tmp/ross_vs_d_curves.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/ross_vs_d_curves.png")


# ============ 图3：综合对比仪表盘 ============
fig = plt.figure(figsize=(22, 12))
gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

metrics_labels = ['交易次数', '胜率(%)', '累计收益(%)', '盈利因子', '平均赢利(%)', '平均亏损(%)']
ross_vals = [ross_stats['total'], ross_stats['wr'], ross_stats['pnl'], ross_stats['pf'], ross_stats['avg_win'], ross_stats['avg_loss']]
d_vals = [d_stats['total'], d_stats['wr'], d_stats['pnl'], d_stats['pf'], d_stats['avg_win'], d_stats['avg_loss']]

for idx, (label, rv, dv) in enumerate(zip(metrics_labels, ross_vals, d_vals)):
    ax = fig.add_subplot(gs[idx // 3, idx % 3])
    x_bar = np.arange(2)
    vals = [rv, dv]
    colors = ['#9B59B6', '#F39C12']
    bars = ax.bar(x_bar, vals, 0.5, color=colors, alpha=0.85)
    ax.set_xticks(x_bar)
    ax.set_xticklabels(['Ross HFT', '策略D'], fontsize=10)
    ax.set_title(label, fontsize=12, fontweight='bold')
    for bar, val in zip(bars, vals):
        fmt = '.0f' if idx == 0 else '.2f'
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + abs(val)*0.05,
                f'{val:{fmt}}', ha='center', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')

fig.suptitle('Ross HFT vs 策略D — 高波动小盘股综合对比', fontsize=16, fontweight='bold')
fig.savefig('/tmp/ross_vs_d_dashboard.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/ross_vs_d_dashboard.png")


# ============ 图4：按价格区间分析 ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 8))

price_buckets = {"$2-10": [], "$10-30": [], "$30-100": [], "$100+": []}
for sym in data_1min:
    feat = stock_features.get(sym, {"avg_price": 0})
    p = feat["avg_price"]
    if p < 10:
        price_buckets["$2-10"].append(sym)
    elif p < 30:
        price_buckets["$10-30"].append(sym)
    elif p < 100:
        price_buckets["$30-100"].append(sym)
    else:
        price_buckets["$100+"].append(sym)

for bucket, syms in price_buckets.items():
    if not syms:
        continue
    r_p = sum(sum(t['pnl_pct'] for t in ross_results[s]) for s in syms if s in ross_results)
    d_p = sum(sum(t['pnl_pct'] for t in d_results[s]) for s in syms if s in d_results)
    ax1.bar([bucket + "\nRoss", bucket + "\nD"], [r_p, d_p],
            color=['#9B59B6', '#F39C12'], alpha=0.85, width=0.6)

ax1.axhline(y=0, color='gray', linewidth=0.8)
ax1.set_title('按价格区间 — 累计收益', fontsize=13, fontweight='bold')
ax1.set_ylabel('累计收益 (%)')
ax1.grid(True, alpha=0.2, axis='y')

# 按ATR分
atr_buckets = {"ATR<0.3%": [], "ATR 0.3-0.5%": [], "ATR>0.5%": []}
for sym in data_1min:
    feat = stock_features.get(sym, {"atr_pct": 0})
    a = feat["atr_pct"]
    if a < 0.3:
        atr_buckets["ATR<0.3%"].append(sym)
    elif a < 0.5:
        atr_buckets["ATR 0.3-0.5%"].append(sym)
    else:
        atr_buckets["ATR>0.5%"].append(sym)

for bucket, syms in atr_buckets.items():
    if not syms:
        continue
    r_p = sum(sum(t['pnl_pct'] for t in ross_results[s]) for s in syms if s in ross_results)
    d_p = sum(sum(t['pnl_pct'] for t in d_results[s]) for s in syms if s in d_results)
    ax2.bar([bucket + "\nRoss", bucket + "\nD"], [r_p, d_p],
            color=['#9B59B6', '#F39C12'], alpha=0.85, width=0.6)

ax2.axhline(y=0, color='gray', linewidth=0.8)
ax2.set_title('按ATR% — 累计收益', fontsize=13, fontweight='bold')
ax2.set_ylabel('累计收益 (%)')
ax2.grid(True, alpha=0.2, axis='y')

fig.suptitle('按股票特征 — Ross vs 策略D', fontsize=15, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/ross_vs_d_by_features.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/ross_vs_d_by_features.png")

print("\n全部完成！")
