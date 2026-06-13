"""
VWAP 四策略完整 2×2 回测
信号方向 × 止盈方式 = 4种组合
  A: 动量突破 + 固定止盈4%
  B: 均值回归 + 固定止盈4%
  C: 均值回归 + 追踪止盈
  D: 动量突破 + 追踪止盈
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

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

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False


def backtest(bar_list, equity, signal_mode="reversion", exit_mode="fixed"):
    """
    signal_mode: "momentum" = 上轨买/下轨卖, "reversion" = 上轨卖/下轨买
    exit_mode: "fixed" = 固定止盈4%, "trailing" = 追踪止盈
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

            if exit_mode == "trailing":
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

            # 止盈
            if exit_mode == "trailing":
                if best_pct >= TRAILING_ACTIVATION:
                    if direction == 'LONG':
                        drawback = (position['highest'] - price) / position['highest']
                        if drawback >= TRAILING_DRAWBACK:
                            trades.append({'pnl_pct': (price - entry) / entry * 100, 'reason': 'trailing_stop', 'direction': direction})
                            position = None; continue
                    else:
                        drawback = (price - position['lowest']) / position['lowest']
                        if drawback >= TRAILING_DRAWBACK:
                            trades.append({'pnl_pct': (entry - price) / entry * 100, 'reason': 'trailing_stop', 'direction': direction})
                            position = None; continue
                else:
                    if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                        trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                        position = None; continue
                    elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                        trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                        position = None; continue
            else:
                if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue
                elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue

        # 入场
        if position is None:
            qty = int(equity * POSITION_SIZE / price) if price > 0 else 0
            if qty == 0: continue

            if signal_mode == "momentum":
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


STRATEGIES = {
    "A": {"signal": "momentum",  "exit": "fixed",    "name": "A: 动量突破+固定止盈", "color": "#E74C3C"},
    "B": {"signal": "reversion", "exit": "fixed",    "name": "B: 均值回归+固定止盈", "color": "#3498DB"},
    "C": {"signal": "reversion", "exit": "trailing", "name": "C: 均值回归+追踪止盈", "color": "#2ECC71"},
    "D": {"signal": "momentum",  "exit": "trailing", "name": "D: 动量突破+追踪止盈", "color": "#F39C12"},
}

# ============ 回测 ============
all_trades = {k: [] for k in STRATEGIES}
per_symbol = {k: {} for k in STRATEGIES}

print("=" * 90)
print("  VWAP 四策略完整 2×2 回测对比")
print(f"  信号方向: 动量突破 / 均值回归  ×  止盈方式: 固定4% / 追踪止盈(2%激活,1.5%回撤)")
print(f"  数据: {len(data)}只股票 × 8天 × 5分钟K线")
print("=" * 90)
print()

for sym, bars in data.items():
    results = {}
    for k, s in STRATEGIES.items():
        t = backtest(bars, EQUITY, s["signal"], s["exit"])
        all_trades[k].extend(t)
        per_symbol[k][sym] = t
        pnl = sum(x['pnl_pct'] for x in t)
        wr = len([x for x in t if x['pnl_pct'] > 0]) / len(t) * 100 if t else 0
        results[k] = (len(t), wr, pnl)

    a, b, c, d = results["A"], results["B"], results["C"], results["D"]
    best = max([("A", a[2]), ("B", b[2]), ("C", c[2]), ("D", d[2])], key=lambda x: x[1])[0]
    print(f"  {sym:6} | A: {a[0]:3}笔 {a[2]:+7.2f}% | B: {b[0]:3}笔 {b[2]:+7.2f}% "
          f"| C: {c[0]:3}笔 {c[2]:+7.2f}% | D: {d[0]:3}笔 {d[2]:+7.2f}% [{best}]")


def calc_metrics(name, trades):
    total = len(trades)
    if total == 0:
        return {"name": name, "total": 0}
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    total_pnl = sum(t['pnl_pct'] for t in trades)
    cum = 0; peak = 0; max_dd = 0
    for t in trades:
        cum += t['pnl_pct']
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    gp = sum(t['pnl_pct'] for t in wins)
    gl = abs(sum(t['pnl_pct'] for t in losses))
    return {
        "name": name, "total": total,
        "win_rate": len(wins) / total * 100,
        "total_pnl": total_pnl,
        "avg_win": np.mean([t['pnl_pct'] for t in wins]) if wins else 0,
        "avg_loss": np.mean([t['pnl_pct'] for t in losses]) if losses else 0,
        "rr": abs(np.mean([t['pnl_pct'] for t in wins]) / np.mean([t['pnl_pct'] for t in losses]))
              if wins and losses and np.mean([t['pnl_pct'] for t in losses]) != 0 else float('inf'),
        "profit_factor": gp / gl if gl > 0 else float('inf'),
        "max_drawdown": max_dd,
        "calmar": total_pnl / max_dd if max_dd > 0 else float('inf'),
        "best_trade": max(t['pnl_pct'] for t in trades),
        "worst_trade": min(t['pnl_pct'] for t in trades),
    }


metrics = {}
for k, s in STRATEGIES.items():
    metrics[k] = calc_metrics(s["name"], all_trades[k])

# ============ 汇总表 ============
print()
print("=" * 90)
print("  汇总对比表")
print("=" * 90)
print()
header = f"  {'指标':<14}"
for k in "ABCD":
    header += f" {metrics[k]['name'][:6]:>10}"
header += "  最优"
print(header)
print(f"  {'─'*14} {'─'*10} {'─'*10} {'─'*10} {'─'*10}  {'─'*4}")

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
    ("最大单笔赢(%)", "best_trade", "+.2f", True),
    ("最大单笔亏(%)", "worst_trade", "+.2f", False),
]

for label, key, fmt, higher_better in rows:
    vals = {k: metrics[k][key] for k in "ABCD"}
    best = max(vals, key=vals.get) if higher_better else min(vals, key=vals.get)
    line = f"  {label:<14}"
    for k in "ABCD":
        v = vals[k]
        formatted = f"{v:{fmt}}"
        line += f" {formatted:>10}"
    line += f"  {best:>4}"
    print(line)

# 逐股对比
print()
print("  逐股盈亏对比:")
print(f"  {'股票':<6} {'A动量+固定':>12} {'B回归+固定':>12} {'C回归+追踪':>12} {'D动量+追踪':>12}  最优")
print(f"  {'─'*6} {'─'*12} {'─'*12} {'─'*12} {'─'*12}  {'─'*4}")
for sym in sorted(data.keys()):
    pnels = {k: sum(t['pnl_pct'] for t in per_symbol[k][sym]) for k in "ABCD"}
    best = max(pnels, key=pnels.get)
    print(f"  {sym:<6} {pnels['A']:+11.2f}% {pnels['B']:+11.2f}% {pnels['C']:+11.2f}% {pnels['D']:+11.2f}%  {best:>4}")


# ============ 图1：累计收益曲线 ============
fig, ax = plt.subplots(figsize=(20, 8))
for k, s in STRATEGIES.items():
    trades = all_trades[k]
    cum = np.cumsum([t['pnl_pct'] for t in trades])
    ax.plot(range(1, len(cum)+1), cum, linewidth=2.5, color=s["color"],
            label=f'{s["name"]} ({cum[-1]:+.2f}%)', alpha=0.9)
ax.axhline(y=0, color='gray', linewidth=0.8, alpha=0.5)
ax.set_title('四策略累计收益曲线对比', fontsize=16, fontweight='bold')
ax.set_xlabel('交易序号', fontsize=12)
ax.set_ylabel('累计收益 (%)', fontsize=12)
ax.legend(fontsize=12, loc='upper left')
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig('/tmp/vwap_4way_equity.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\n  已保存: /tmp/vwap_4way_equity.png")


# ============ 图2：逐股收益柱状图 ============
fig, ax = plt.subplots(figsize=(20, 8))
symbols = sorted(data.keys())
x = np.arange(len(symbols))
width = 0.2

for i, (k, s) in enumerate(STRATEGIES.items()):
    pnls = [sum(t['pnl_pct'] for t in per_symbol[k][sym]) for sym in symbols]
    ax.bar(x + i * width, pnls, width, color=s["color"], label=s["name"],
           alpha=0.85, edgecolor='white', linewidth=0.5)

ax.axhline(y=0, color='gray', linewidth=0.8)
ax.set_title('逐股累计收益对比（四策略）', fontsize=16, fontweight='bold')
ax.set_xlabel('股票', fontsize=12)
ax.set_ylabel('累计收益 (%)', fontsize=12)
ax.set_xticks(x + 1.5 * width)
ax.set_xticklabels(symbols, fontsize=10)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.2, axis='y')
plt.tight_layout()
fig.savefig('/tmp/vwap_4way_bars.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/vwap_4way_bars.png")


# ============ 图3：综合指标雷达图 + 关键指标柱状图 ============
fig = plt.figure(figsize=(20, 12))
gs = GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.35)

# 雷达图
categories = ['累计收益', '胜率', '盈利因子', '收益回撤比', '盈亏比']
cat_keys = ['total_pnl', 'win_rate', 'profit_factor', 'calmar', 'rr']

# 归一化（每种指标取最大值的比例）
norm_vals = {}
for k in "ABCD":
    norm_vals[k] = []
    for ck in cat_keys:
        raw = metrics[k][ck]
        if ck == 'win_rate':
            norm_vals[k].append(raw / 60)  # 胜率归一到60%为满分
        elif ck == 'total_pnl':
            norm_vals[k].append(max(raw, 0) / 35)  # 35%为满分
        elif ck == 'profit_factor':
            norm_vals[k].append(min(raw, 2) / 2)
        elif ck == 'calmar':
            norm_vals[k].append(min(raw, 1.5) / 1.5)
        elif ck == 'rr':
            norm_vals[k].append(min(raw, 2) / 2)

angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

ax_radar = fig.add_subplot(gs[0, 0:2], polar=True)
for k, s in STRATEGIES.items():
    values = norm_vals[k] + norm_vals[k][:1]
    ax_radar.plot(angles, values, linewidth=2, color=s["color"], label=s["name"][:6], alpha=0.8)
    ax_radar.fill(angles, values, alpha=0.08, color=s["color"])
ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(categories, fontsize=10)
ax_radar.set_title('综合指标雷达图', fontsize=13, fontweight='bold', pad=20)
ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)

# 出场分布
for col, (k, s) in enumerate(STRATEGIES.items()):
    ax = fig.add_subplot(gs[0, 2 + col - 2] if col < 2 else gs[1, col - 2])
    trades = all_trades[k]
    reasons = {}
    for t in trades:
        r_cn = {'stop_loss': '止损', 'take_profit': '固定止盈',
                'trailing_stop': '追踪止盈', 'eod': '收盘平仓'}.get(t['reason'], t['reason'])
        reasons[r_cn] = reasons.get(r_cn, 0) + 1

    labels = list(reasons.keys())
    sizes = list(reasons.values())
    colors_map = {'止损': '#E74C3C', '固定止盈': '#2ECC71', '追踪止盈': '#9B59B6', '收盘平仓': '#95A5A6'}
    pie_colors = [colors_map.get(l, '#BDC3C7') for l in labels]
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=pie_colors,
           startangle=90, textprops={'fontsize': 9})
    ax.set_title(f'{s["name"][:6]}\n出场分布', fontsize=11, fontweight='bold', color=s["color"])

# 关键指标柱状对比
metrics_to_plot = [
    ('胜率 (%)', 'win_rate', '.1f'),
    ('盈利因子', 'profit_factor', '.2f'),
    ('最大回撤 (%)', 'max_drawdown', '.1f'),
    ('收益回撤比', 'calmar', '.2f'),
]

for idx, (title, key, fmt) in enumerate(metrics_to_plot):
    ax = fig.add_subplot(gs[1, idx] if idx < 2 else gs[1, idx])
    vals = [metrics[k][key] for k in "ABCD"]
    colors = [STRATEGIES[k]["color"] for k in "ABCD"]
    x_bar = np.arange(4)
    bars = ax.bar(x_bar, vals, 0.6, color=colors, alpha=0.85, edgecolor='white')
    ax.set_xticks(x_bar)
    ax.set_xticklabels([STRATEGIES[k]["name"][:6] for k in "ABCD"], fontsize=9)
    ax.set_title(title, fontsize=11, fontweight='bold')
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.02,
                f'{val:{fmt}}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')

fig.suptitle('VWAP 四策略 2×2 综合对比', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
fig.savefig('/tmp/vwap_4way_dashboard.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/vwap_4way_dashboard.png")


# ============ 图4：逐股收益曲线（6只代表股） ============
show_stocks = ["NVDA", "HOOD", "MARA", "LCID", "COIN", "AFRM"]
fig, axes = plt.subplots(2, 3, figsize=(22, 12))
axes = axes.flatten()

for idx, sym in enumerate(show_stocks):
    ax = axes[idx]
    for k, s in STRATEGIES.items():
        trades = per_symbol[k][sym]
        if trades:
            cum = np.cumsum([t['pnl_pct'] for t in trades])
            ax.plot(range(1, len(cum)+1), cum, linewidth=1.8, color=s["color"],
                    label=s["name"][:6], alpha=0.9)
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title(f'{sym}', fontsize=13, fontweight='bold')
    ax.set_xlabel('交易序号')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

fig.suptitle('逐股累计收益曲线（四策略）', fontsize=16, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/vwap_4way_per_stock.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/vwap_4way_per_stock.png")


# ============ 图5：6只代表股K线+买卖信号（4策略对比） ============
# 用带记录的回测函数重建信号
def backtest_chart_data(bar_list, signal_mode, exit_mode):
    """回测并返回买卖位置和VWAP带数据"""
    buys = []   # (idx, price)
    sells = []  # (idx, price)
    exits = []  # (idx, price, reason)
    vwap_data = []  # (idx, vwap, upper, lower)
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
        vwap_data.append((i, vwap, upper, lower))

        price = bar_list[i].close
        low_px = bar_list[i].low
        high_px = bar_list[i].high

        if position:
            entry = position['entry_price']
            direction = position['direction']

            if exit_mode == "trailing":
                if direction == 'LONG':
                    position['highest'] = max(position.get('highest', entry), high_px)
                    best_pct = (position['highest'] - entry) / entry
                else:
                    position['lowest'] = min(position.get('lowest', entry), low_px)
                    best_pct = (entry - position['lowest']) / entry

            # 止损
            if direction == 'LONG' and low_px <= entry * (1 - STOP_LOSS_PCT):
                exits.append((i, entry * (1 - STOP_LOSS_PCT), 'stop_loss'))
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + STOP_LOSS_PCT):
                exits.append((i, entry * (1 + STOP_LOSS_PCT), 'stop_loss'))
                position = None; continue

            if exit_mode == "trailing":
                if best_pct >= TRAILING_ACTIVATION:
                    if direction == 'LONG':
                        drawback = (position['highest'] - price) / position['highest']
                        if drawback >= TRAILING_DRAWBACK:
                            exits.append((i, price, 'trailing_stop'))
                            position = None; continue
                    else:
                        drawback = (price - position['lowest']) / position['lowest']
                        if drawback >= TRAILING_DRAWBACK:
                            exits.append((i, price, 'trailing_stop'))
                            position = None; continue
                else:
                    if position:
                        if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                            exits.append((i, entry * (1 + TAKE_PROFIT_PCT), 'take_profit'))
                            position = None; continue
                        elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                            exits.append((i, entry * (1 - TAKE_PROFIT_PCT), 'take_profit'))
                            position = None; continue
            else:
                if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                    exits.append((i, entry * (1 + TAKE_PROFIT_PCT), 'take_profit'))
                    position = None; continue
                elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                    exits.append((i, entry * (1 - TAKE_PROFIT_PCT), 'take_profit'))
                    position = None; continue

        if position is None:
            if signal_mode == "momentum":
                if price > upper:
                    buys.append((i, price)); position = {'entry_price': price, 'direction': 'LONG'}
                elif price < lower:
                    sells.append((i, price)); position = {'entry_price': price, 'direction': 'SHORT'}
            else:
                if price > upper:
                    sells.append((i, price)); position = {'entry_price': price, 'direction': 'SHORT'}
                elif price < lower:
                    buys.append((i, price)); position = {'entry_price': price, 'direction': 'LONG'}

    # 收盘平仓
    if position:
        exits.append((len(bar_list)-1, bar_list[-1].close, 'eod'))

    return buys, sells, exits, vwap_data


for sym in show_stocks:
    bars = data[sym]
    prices = [b.close for b in bars]
    timestamps = [b.timestamp for b in bars]

    fig, axes = plt.subplots(4, 1, figsize=(22, 18), sharex=True)
    fig.suptitle(f'{sym} — 四策略买卖信号对比', fontsize=16, fontweight='bold', y=0.98)

    for row, (k, s) in enumerate(STRATEGIES.items()):
        ax = axes[row]
        trades = per_symbol[k][sym]

        buys, sells, exits, vwap_data = backtest_chart_data(bars, s["signal"], s["exit"])

        # VWAP带
        vwap_idxs = [v[0] for v in vwap_data]
        ts_sub = [timestamps[i] for i in vwap_idxs]
        ax.plot(timestamps, prices, color='#2C3E50', linewidth=0.7, alpha=0.7, label='价格')
        ax.plot(ts_sub, [v[1] for v in vwap_data], color='#3498DB', linewidth=1, alpha=0.7, label='VWAP')
        ax.fill_between(ts_sub, [v[3] for v in vwap_data], [v[2] for v in vwap_data], alpha=0.08, color='#3498DB')
        ax.plot(ts_sub, [v[2] for v in vwap_data], '--', color='#E74C3C', linewidth=0.6, alpha=0.5, label='上轨')
        ax.plot(ts_sub, [v[3] for v in vwap_data], '--', color='#2ECC71', linewidth=0.6, alpha=0.5, label='下轨')

        # 买入标记
        if buys:
            ax.scatter([timestamps[b[0]] for b in buys], [b[1] for b in buys],
                       marker='^', s=120, color='#2ECC71', edgecolors='black',
                       linewidths=0.5, zorder=5, label=f'买入({len(buys)})')
        # 卖出标记
        if sells:
            ax.scatter([timestamps[s[0]] for s in sells], [s[1] for s in sells],
                       marker='v', s=120, color='#E74C3C', edgecolors='black',
                       linewidths=0.5, zorder=5, label=f'卖出({len(sells)})')
        # 出场标记
        exit_colors = {'stop_loss': 'orange', 'take_profit': '#F39C12', 'trailing_stop': '#9B59B6', 'eod': '#95A5A6'}
        exit_markers = {'stop_loss': 'X', 'take_profit': 's', 'trailing_stop': 'D', 'eod': 'o'}
        for e in exits:
            if e[2] != 'eod':
                ax.scatter(timestamps[e[0]], e[1], marker=exit_markers[e[2]], s=60,
                           color=exit_colors[e[2]], edgecolors='black', linewidths=0.5, zorder=6)

        pnl = sum(t['pnl_pct'] for t in trades)
        wr = len([t for t in trades if t['pnl_pct'] > 0]) / len(trades) * 100 if trades else 0
        ax.set_title(f'{s["name"]}  |  {len(trades)}笔  胜率{wr:.0f}%  累计{pnl:+.2f}%',
                     fontsize=11, fontweight='bold', color=s["color"], loc='left', pad=6)
        ax.set_ylabel('价格 ($)')
        ax.legend(loc='upper right', fontsize=7, ncol=5)
        ax.grid(True, alpha=0.2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))

        pnl = sum(t['pnl_pct'] for t in trades)
        wr = len([t for t in trades if t['pnl_pct'] > 0]) / len(trades) * 100 if trades else 0
        ax.set_title(f'{s["name"]}  |  {len(trades)}笔  胜率{wr:.0f}%  累计{pnl:+.2f}%',
                     fontsize=11, fontweight='bold', color=s["color"], loc='left', pad=6)
        ax.set_ylabel('价格 ($)')
        ax.grid(True, alpha=0.2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))

    plt.tight_layout()
    fname = f'/tmp/vwap_4way_{sym}_signals.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  已保存: {fname}")

print("\n全部图表生成完成！")
