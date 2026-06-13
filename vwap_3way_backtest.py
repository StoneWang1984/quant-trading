"""
VWAP 三策略统一回测
策略A: 动量突破（上轨买入，下轨卖出）+ 固定止盈4%
策略B: 均值回归（上轨卖出，下轨买入）+ 固定止盈4%
策略C: 均值回归 + 追踪止盈（盈利2%激活，回撤1.5%平仓）
"""
import pickle
import numpy as np
from collections import defaultdict

LOOKBACK = 12
STD_MULTIPLIER = 1.5
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04
TRAILING_ACTIVATION = 0.02
TRAILING_DRAWBACK = 0.015
POSITION_SIZE = 0.20
EQUITY = 100000.0

with open('/tmp/vwap_full_data.pkl', 'rb') as f:
    data = pickle.load(f)


def backtest(bar_list, equity, strategy="momentum"):
    """
    strategy:
      "momentum"  = 动量突破 + 固定止盈止损
      "reversion" = 均值回归 + 固定止盈止损
      "trailing"  = 均值回归 + 追踪止盈
    """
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

            # 更新最高/最低价（追踪止盈用）
            if strategy == "trailing":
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

            # 止盈逻辑
            if strategy == "trailing":
                # 追踪止盈
                if best_pct >= TRAILING_ACTIVATION:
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
            else:
                # 固定止盈
                if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue
                elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue

        # 入场信号
        if position is None:
            qty = int(equity * POSITION_SIZE / price) if price > 0 else 0
            if qty == 0: continue

            if strategy == "momentum":
                if price > upper:
                    position = {'entry_price': price, 'direction': 'LONG', 'qty': qty}
                elif price < lower:
                    position = {'entry_price': price, 'direction': 'SHORT', 'qty': qty}
            else:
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


def calc_metrics(name, trades):
    """计算详细指标"""
    total = len(trades)
    if total == 0:
        return {"name": name, "total": 0}

    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    win_rate = len(wins) / total * 100
    total_pnl = sum(t['pnl_pct'] for t in trades)
    avg_win = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
    avg_loss = np.mean([t['pnl_pct'] for t in losses]) if losses else 0
    rr = abs(avg_win / avg_loss) if avg_loss else float('inf')

    # 出场原因统计
    reasons = {}
    reason_pnl = {}
    for t in trades:
        r = t['reason']
        reasons[r] = reasons.get(r, 0) + 1
        reason_pnl[r] = reason_pnl.get(r, 0) + t['pnl_pct']

    # 方向统计
    longs = [t for t in trades if t['direction'] == 'LONG']
    shorts = [t for t in trades if t['direction'] == 'SHORT']
    long_pnl = sum(t['pnl_pct'] for t in longs)
    short_pnl = sum(t['pnl_pct'] for t in shorts)

    # 连胜/连亏
    max_consec_win = 0
    max_consec_loss = 0
    cur_win = 0
    cur_loss = 0
    for t in trades:
        if t['pnl_pct'] > 0:
            cur_win += 1
            cur_loss = 0
            max_consec_win = max(max_consec_win, cur_win)
        else:
            cur_loss += 1
            cur_win = 0
            max_consec_loss = max(max_consec_loss, cur_loss)

    # 最大单笔赢/亏
    best_trade = max(t['pnl_pct'] for t in trades)
    worst_trade = min(t['pnl_pct'] for t in trades)

    # 盈利因子 (Profit Factor)
    gross_profit = sum(t['pnl_pct'] for t in wins) if wins else 0
    gross_loss = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

    # 累计收益曲线 → 最大回撤
    cum = 0
    peak = 0
    max_drawdown = 0
    for t in trades:
        cum += t['pnl_pct']
        peak = max(peak, cum)
        dd = peak - cum
        max_drawdown = max(max_drawdown, dd)

    # 收益/回撤比
    calmar = total_pnl / max_drawdown if max_drawdown > 0 else float('inf')

    return {
        "name": name, "total": total,
        "wins": len(wins), "losses": len(losses),
        "win_rate": win_rate, "total_pnl": total_pnl,
        "avg_win": avg_win, "avg_loss": avg_loss, "rr": rr,
        "reasons": reasons, "reason_pnl": reason_pnl,
        "long_trades": len(longs), "short_trades": len(shorts),
        "long_pnl": long_pnl, "short_pnl": short_pnl,
        "max_consec_win": max_consec_win, "max_consec_loss": max_consec_loss,
        "best_trade": best_trade, "worst_trade": worst_trade,
        "profit_factor": profit_factor,
        "max_drawdown": max_drawdown,
        "calmar": calmar,
        "gross_profit": gross_profit, "gross_loss": gross_loss,
    }


def print_detailed(m):
    """打印详细指标"""
    if m["total"] == 0:
        print(f"  【{m['name']}】无交易")
        return

    print(f"  【{m['name']}】")
    print(f"  ─────────────────────────────────")
    print(f"  交易统计:")
    print(f"    总交易: {m['total']}笔 | 赢: {m['wins']}笔 | 亏: {m['losses']}笔")
    print(f"    胜率: {m['win_rate']:.1f}%")
    print(f"    多头: {m['long_trades']}笔 盈亏{m['long_pnl']:+.2f}% | 空头: {m['short_trades']}笔 盈亏{m['short_pnl']:+.2f}%")
    print()
    print(f"  盈亏分析:")
    print(f"    累计收益: {m['total_pnl']:+.2f}%")
    print(f"    平均赢利: {m['avg_win']:+.2f}% | 平均亏损: {m['avg_loss']:+.2f}%")
    print(f"    盈亏比: {m['rr']:.2f}")
    print(f"    盈利因子: {m['profit_factor']:.2f}")
    print(f"    总赢利: {m['gross_profit']:+.2f}% | 总亏损: {m['gross_loss']:+.2f}%")
    print()
    print(f"  极值:")
    print(f"    最大单笔赢: {m['best_trade']:+.2f}%")
    print(f"    最大单笔亏: {m['worst_trade']:+.2f}%")
    print(f"    最长连胜: {m['max_consec_win']}笔 | 最长连亏: {m['max_consec_loss']}笔")
    print()
    print(f"  风险指标:")
    print(f"    最大回撤: {m['max_drawdown']:.2f}%")
    print(f"    收益/回撤比: {m['calmar']:.2f}")
    print()
    print(f"  出场分布:")
    for r, cnt in sorted(m['reasons'].items(), key=lambda x: -x[1]):
        rpnl = m['reason_pnl'][r]
        pct = cnt / m['total'] * 100
        print(f"    {r:15}: {cnt:3}笔 ({pct:5.1f}%) 盈亏{rpnl:+.2f}%")


# ============ 主回测 ============
strategies = {
    "A": ("动量突破+固定止盈", "momentum"),
    "B": ("均值回归+固定止盈", "reversion"),
    "C": ("均值回归+追踪止盈", "trailing"),
}

all_trades = {k: [] for k in strategies}
per_symbol = {k: {} for k in strategies}

print("=" * 80)
print("  VWAP 三策略统一回测")
print(f"  参数: {LOOKBACK}根K线 | {STD_MULTIPLIER}x标准差 | 止损{STOP_LOSS_PCT*100}% | 仓位{POSITION_SIZE*100}%")
print(f"  止盈: 固定{TAKE_PROFIT_PCT*100}% | 追踪: 盈利{TRAILING_ACTIVATION*100}%激活 回撤{TRAILING_DRAWBACK*100}%平仓")
print(f"  回测: 8天 × {len(data)}只股票 × 5分钟K线")
print("=" * 80)
print()

# 逐股回测
for sym, bars in data.items():
    results = {}
    for k, (label, strat) in strategies.items():
        t = backtest(bars, EQUITY, strat)
        all_trades[k].extend(t)
        per_symbol[k][sym] = t
        pnl = sum(x['pnl_pct'] for x in t)
        wr = len([x for x in t if x['pnl_pct'] > 0]) / len(t) * 100 if t else 0
        results[k] = (len(t), wr, pnl)

    a, b, c = results["A"], results["B"], results["C"]
    best = max([("A", a[2]), ("B", b[2]), ("C", c[2])], key=lambda x: x[1])[0]
    print(f"  {sym:6} | A动量: {a[0]:3}笔 胜率{a[1]:5.1f}% {a[2]:+7.2f}% "
          f"| B回归: {b[0]:3}笔 胜率{b[1]:5.1f}% {b[2]:+7.2f}% "
          f"| C追踪: {c[0]:3}笔 胜率{c[1]:5.1f}% {c[2]:+7.2f}% [{best}]")

# 详细统计
print()
print("=" * 80)
print("  详细指标对比")
print("=" * 80)

metrics = {}
for k, (label, strat) in strategies.items():
    m = calc_metrics(label, all_trades[k])
    metrics[k] = m
    print()
    print_detailed(m)

# 汇总对比表
print()
print("=" * 80)
print("  汇总对比表")
print("=" * 80)
print()
print(f"  {'指标':<16} {'A:动量突破':>14} {'B:均值回归':>14} {'C:追踪止盈':>14} {'最优':>6}")
print(f"  {'─'*16} {'─'*14} {'─'*14} {'─'*14} {'─'*6}")

rows = [
    ("交易次数", "total", ".0f", True),
    ("胜率(%)", "win_rate", ".1f", True),
    ("累计收益(%)", "total_pnl", "+.2f", True),
    ("平均赢利(%)", "avg_win", "+.2f", True),
    ("平均亏损(%)", "avg_loss", "+.2f", False),
    ("盈亏比", "rr", ".2f", True),
    ("盈利因子", "profit_factor", ".2f", True),
    ("最大回撤(%)", "max_drawdown", ".2f", False),
    ("收益/回撤比", "calmar", ".2f", True),
    ("最长连胜", "max_consec_win", ".0f", True),
    ("最长连亏", "max_consec_loss", ".0f", False),
    ("最大单笔赢(%)", "best_trade", "+.2f", True),
    ("最大单笔亏(%)", "worst_trade", "+.2f", False),
]

for label, key, fmt, higher_better in rows:
    vals = {k: metrics[k][key] for k in "ABC"}
    if higher_better:
        best = max(vals, key=vals.get)
    else:
        best = min(vals, key=vals.get)
    strs = {k: f"{vals[k]:{fmt}}" for k in "ABC"}
    print(f"  {label:<16} {strs['A']:>14} {strs['B']:>14} {strs['C']:>14} {best:>6}")

# 赢的股票数统计
print()
print(f"  {'─'*16} {'─'*14} {'─'*14} {'─'*14} {'─'*6}")
win_counts = {"A": 0, "B": 0, "C": 0}
for sym in data:
    pnels = {k: sum(t['pnl_pct'] for t in per_symbol[k][sym]) for k in "ABC"}
    best_sym = max(pnels, key=pnels.get)
    win_counts[best_sym] += 1

print(f"  {'单股最优次数':<16} {win_counts['A']:>14} {win_counts['B']:>14} {win_counts['C']:>14} {max(win_counts, key=win_counts.get):>6}")

# 逐股胜/负
print()
print("  逐股盈亏对比:")
print(f"  {'股票':<6} {'A动量':>10} {'B回归':>10} {'C追踪':>10} {'最优':>6}")
print(f"  {'─'*6} {'─'*10} {'─'*10} {'─'*10} {'─'*6}")
for sym in sorted(data.keys()):
    pnels = {k: sum(t['pnl_pct'] for t in per_symbol[k][sym]) for k in "ABC"}
    best = max(pnels, key=pnels.get)
    a_s = f"{pnels['A']:+.2f}%"
    b_s = f"{pnels['B']:+.2f}%"
    c_s = f"{pnels['C']:+.2f}%"
    print(f"  {sym:<6} {a_s:>10} {b_s:>10} {c_s:>10} {best:>6}")

# 最终结论
print()
print("=" * 80)
print("  结论")
print("=" * 80)
pnl = {k: metrics[k]["total_pnl"] for k in "ABC"}
wr = {k: metrics[k]["win_rate"] for k in "ABC"}
pf = {k: metrics[k]["profit_factor"] for k in "ABC"}
dd = {k: metrics[k]["max_drawdown"] for k in "ABC"}
cal = {k: metrics[k]["calmar"] for k in "ABC"}

overall_best = max("ABC", key=lambda k: pnl[k])
print(f"""
  综合排名:
    累计收益: A {pnl['A']:+.2f}% | B {pnl['B']:+.2f}% | C {pnl['C']:+.2f}%  → {overall_best}
    胜率:     A {wr['A']:.1f}%   | B {wr['B']:.1f}%   | C {wr['C']:.1f}%    → {max('ABC', key=lambda k: wr[k])}
    盈利因子: A {pf['A']:.2f}    | B {pf['B']:.2f}    | C {pf['C']:.2f}     → {max('ABC', key=lambda k: pf[k])}
    最大回撤: A {dd['A']:.2f}%   | B {dd['B']:.2f}%   | C {dd['C']:.2f}%    → {min('ABC', key=lambda k: dd[k])}
    收益回撤比: A {cal['A']:.2f}  | B {cal['B']:.2f}  | C {cal['C']:.2f}   → {max('ABC', key=lambda k: cal[k])}

  推荐策略: {strategies[overall_best][0]}
""")
print("=" * 80)
