"""
VWAP 均值回归 + 追踪止盈 对比回测
策略A: 均值回归 (原始，固定止盈4%)
策略B: 均值回归 + 追踪止盈 (突破上轨时用追踪止盈代替固定止盈)
"""
import pickle
import numpy as np
from collections import defaultdict

LOOKBACK = 12
STD_MULTIPLIER = 1.5
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04
TRAILING_ACTIVATION = 0.02     # 盈利2%后激活追踪止盈
TRAILING_DRAWBACK = 0.015      # 从最高点回撤1.5%平仓
POSITION_SIZE = 0.20           # 20%仓位
EQUITY = 100000.0

with open('/tmp/vwap_full_data.pkl', 'rb') as f:
    data = pickle.load(f)


def backtest_original(bar_list, equity):
    """策略A: 均值回归 + 固定止盈止损"""
    trades = []
    position = None

    for i in range(LOOKBACK, len(bar_list)):
        window = bar_list[i-LOOKBACK:i]
        closes = [b.close for b in window]
        highs = [b.high for b in window]
        lows = [b.low for b in window]
        volumes = [b.volume for b in window]

        typical = [(h + l + c) / 3 for h, l, c in zip(highs, lows, closes)]
        total_vp = sum(t * v for t, v in zip(typical, volumes))
        total_vol = sum(volumes)
        vwap = total_vp / total_vol if total_vol > 0 else np.mean(closes)
        std = np.std(closes)
        upper = vwap + STD_MULTIPLIER * std
        lower = vwap - STD_MULTIPLIER * std

        price = bar_list[i].close
        low = bar_list[i].low
        high = bar_list[i].high

        if position:
            entry = position['entry_price']
            direction = position['direction']

            # 止损
            if direction == 'LONG' and low <= entry * (1 - STOP_LOSS_PCT):
                pnl_pct = -STOP_LOSS_PCT * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                position = None; continue
            elif direction == 'SHORT' and high >= entry * (1 + STOP_LOSS_PCT):
                pnl_pct = -STOP_LOSS_PCT * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                position = None; continue

            # 固定止盈
            if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                position = None; continue
            elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                position = None; continue

        # 均值回归信号
        if position is None:
            qty = int(equity * POSITION_SIZE / price) if price > 0 else 0
            if qty == 0: continue

            if price > upper:
                position = {'entry_price': price, 'direction': 'SHORT', 'qty': qty}
            elif price < lower:
                position = {'entry_price': price, 'direction': 'LONG', 'qty': qty}

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl, 'reason': 'eod', 'direction': direction})

    return trades


def backtest_trailing(bar_list, equity):
    """策略B: 均值回归 + 追踪止盈"""
    trades = []
    position = None

    for i in range(LOOKBACK, len(bar_list)):
        window = bar_list[i-LOOKBACK:i]
        closes = [b.close for b in window]
        highs = [b.high for b in window]
        lows = [b.low for b in window]
        volumes = [b.volume for b in window]

        typical = [(h + l + c) / 3 for h, l, c in zip(highs, lows, closes)]
        total_vp = sum(t * v for t, v in zip(typical, volumes))
        total_vol = sum(volumes)
        vwap = total_vp / total_vol if total_vol > 0 else np.mean(closes)
        std = np.std(closes)
        upper = vwap + STD_MULTIPLIER * std
        lower = vwap - STD_MULTIPLIER * std

        price = bar_list[i].close
        low = bar_list[i].low
        high = bar_list[i].high

        if position:
            entry = position['entry_price']
            direction = position['direction']

            # 更新最高/最低价
            if direction == 'LONG':
                position['highest'] = max(position.get('highest', entry), high)
                best_pct = (position['highest'] - entry) / entry
            else:
                position['lowest'] = min(position.get('lowest', entry), low)
                best_pct = (entry - position['lowest']) / entry

            # 止损
            if direction == 'LONG' and low <= entry * (1 - STOP_LOSS_PCT):
                trades.append({'pnl_pct': -STOP_LOSS_PCT * 100, 'reason': 'stop_loss', 'direction': direction})
                position = None; continue
            elif direction == 'SHORT' and high >= entry * (1 + STOP_LOSS_PCT):
                trades.append({'pnl_pct': -STOP_LOSS_PCT * 100, 'reason': 'stop_loss', 'direction': direction})
                position = None; continue

            # 追踪止盈逻辑
            if best_pct >= TRAILING_ACTIVATION:
                # 激活追踪：从最高点回撤超过阈值则平仓
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= TRAILING_DRAWBACK:
                        actual_pnl = (price - entry) / entry * 100
                        trades.append({'pnl_pct': actual_pnl, 'reason': 'trailing_stop', 'direction': direction})
                        position = None; continue
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= TRAILING_DRAWBACK:
                        actual_pnl = (entry - price) / entry * 100
                        trades.append({'pnl_pct': actual_pnl, 'reason': 'trailing_stop', 'direction': direction})
                        position = None; continue
            else:
                # 未激活追踪，用固定止盈
                if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue
                elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue

        # 均值回归信号
        if position is None:
            qty = int(equity * POSITION_SIZE / price) if price > 0 else 0
            if qty == 0: continue

            if price > upper:
                position = {'entry_price': price, 'direction': 'SHORT', 'qty': qty}
            elif price < lower:
                position = {'entry_price': price, 'direction': 'LONG', 'qty': qty}

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl, 'reason': 'eod', 'direction': direction})

    return trades


def print_stats(name, trades):
    total = len(trades)
    if total == 0:
        print(f"  【{name}】无交易")
        return
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    wr = len(wins) / total * 100
    pnl = sum(t['pnl_pct'] for t in trades)
    avg_w = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
    avg_l = np.mean([t['pnl_pct'] for t in losses]) if losses else 0
    rr = abs(avg_w / avg_l) if avg_l else float('inf')

    reasons = {}
    reason_pnl = {}
    for t in trades:
        r = t['reason']
        reasons[r] = reasons.get(r, 0) + 1
        reason_pnl[r] = reason_pnl.get(r, 0) + t['pnl_pct']

    print(f"  【{name}】")
    print(f"    交易: {total}笔 | 胜率: {wr:.1f}% | 累计: {pnl:+.2f}%")
    print(f"    平均赢: {avg_w:+.2f}% | 平均亏: {avg_l:+.2f}% | 盈亏比: {rr:.2f}")
    print(f"    出场分布:")
    for r, cnt in sorted(reasons.items(), key=lambda x: -x[1]):
        rpnl = reason_pnl[r]
        print(f"      {r:15}: {cnt:3}笔 盈亏{rpnl:+.2f}%")


# ============ 主回测 ============
all_a = []
all_b = []

print("=" * 78)
print("  VWAP 均值回归: 固定止盈 vs 追踪止盈")
print(f"  参数: {LOOKBACK}根K线 | {STD_MULTIPLIER}x标准差 | 止损{STOP_LOSS_PCT*100}% | 仓位{POSITION_SIZE*100}%")
print(f"  追踪: 盈利{TRAILING_ACTIVATION*100}%激活 | 回撤{TRAILING_DRAWBACK*100}%平仓")
print(f"  回测: 8天 × 20只股票 × 5分钟K线")
print("=" * 78)

for sym, bars in data.items():
    a = backtest_original(bars, EQUITY)
    b = backtest_trailing(bars, EQUITY)
    all_a.extend(a)
    all_b.extend(b)

    a_pnl = sum(t['pnl_pct'] for t in a)
    b_pnl = sum(t['pnl_pct'] for t in b)
    a_wr = len([t for t in a if t['pnl_pct'] > 0]) / len(a) * 100 if a else 0
    b_wr = len([t for t in b if t['pnl_pct'] > 0]) / len(b) * 100 if b else 0

    a_sign = '+' if a_pnl >= 0 else ''
    b_sign = '+' if b_pnl >= 0 else ''
    winner = 'B' if b_pnl > a_pnl else 'A'
    print(f"  {sym:6} | 固定止盈: {len(a):3}笔 胜率{a_wr:5.1f}% {a_sign}{a_pnl:.2f}% "
          f"| 追踪止盈: {len(b):3}笔 胜率{b_wr:5.1f}% {b_sign}{b_pnl:.2f}% [{winner}]")

print()
print("=" * 78)
print("  汇总对比")
print("=" * 78)
print()
print_stats("A: 固定止盈4%", all_a)
print()
print_stats("B: 追踪止盈", all_b)
print()

a_total = sum(t['pnl_pct'] for t in all_a)
b_total = sum(t['pnl_pct'] for t in all_b)
a_wr = len([t for t in all_a if t['pnl_pct'] > 0]) / len(all_a) * 100 if all_a else 0
b_wr = len([t for t in all_b if t['pnl_pct'] > 0]) / len(all_b) * 100 if all_b else 0

winner = "追踪止盈" if b_total > a_total else "固定止盈"
margin = abs(b_total - a_total)

print("=" * 78)
print(f"  结论: {winner} 更优 (领先 {margin:.2f}%)")
print(f"  固定止盈: 累计{a_total:+.2f}% 胜率{a_wr:.1f}%")
print(f"  追踪止盈: 累计{b_total:+.2f}% 胜率{b_wr:.1f}%")
print("=" * 78)
