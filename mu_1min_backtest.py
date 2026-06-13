"""
MU 1分钟K线 vs 5分钟K线 四策略对比回测
1分钟K线下 LOOKBACK=60（等价于5分钟×12根=1小时窗口）
同时对比不同LOOKBACK对1分钟策略的影响
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04
TRAILING_ACTIVATION = 0.02
TRAILING_DRAWBACK = 0.015
POSITION_SIZE = 0.20
EQUITY = 100000.0

with open('/tmp/mu_1min_data.pkl', 'rb') as f:
    data_1min = pickle.load(f)
with open('/tmp/mu_data.pkl', 'rb') as f:
    data_5min = pickle.load(f)

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False


def backtest(bar_list, equity, lookback, std_mult, signal_mode, exit_mode):
    trades = []
    position = None

    for i in range(lookback, len(bar_list)):
        window = bar_list[i-lookback:i]
        closes = [b.close for b in window]
        highs = [b.high for b in window]
        lows = [b.low for b in window]
        volumes = [b.volume for b in window]

        typical = [(h + l + c) / 3 for h, l, c in zip(highs, lows, closes)]
        total_vp = sum(t * v for t, v in zip(typical, volumes))
        total_vol = sum(volumes)
        vwap = total_vp / total_vol if total_vol > 0 else np.mean(closes)
        std = np.std(closes)
        upper = vwap + std_mult * std
        lower = vwap - std_mult * std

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
                trades.append({'pnl_pct': -STOP_LOSS_PCT * 100, 'reason': 'stop_loss', 'direction': direction})
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + STOP_LOSS_PCT):
                trades.append({'pnl_pct': -STOP_LOSS_PCT * 100, 'reason': 'stop_loss', 'direction': direction})
                position = None; continue

            # 止盈
            if position and exit_mode == "trailing":
                if best_pct >= TRAILING_ACTIVATION:
                    if direction == 'LONG':
                        drawback = (position['highest'] - price) / position['highest']
                        if drawback >= TRAILING_DRAWBACK:
                            trades.append({'pnl_pct': (price-entry)/entry*100, 'reason': 'trailing_stop', 'direction': direction})
                            position = None; continue
                    else:
                        drawback = (price - position['lowest']) / position['lowest']
                        if drawback >= TRAILING_DRAWBACK:
                            trades.append({'pnl_pct': (entry-price)/entry*100, 'reason': 'trailing_stop', 'direction': direction})
                            position = None; continue
                else:
                    if position:
                        if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                            trades.append({'pnl_pct': TAKE_PROFIT_PCT*100, 'reason': 'take_profit', 'direction': direction})
                            position = None; continue
                        elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                            trades.append({'pnl_pct': TAKE_PROFIT_PCT*100, 'reason': 'take_profit', 'direction': direction})
                            position = None; continue
            elif position:
                if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT*100, 'reason': 'take_profit', 'direction': direction})
                    position = None; continue
                elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT*100, 'reason': 'take_profit', 'direction': direction})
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
    "A": {"signal": "momentum",  "exit": "fixed",    "name": "动量突破+固定止盈", "color": "#E74C3C"},
    "B": {"signal": "reversion", "exit": "fixed",    "name": "均值回归+固定止盈", "color": "#3498DB"},
    "C": {"signal": "reversion", "exit": "trailing", "name": "均值回归+追踪止盈", "color": "#2ECC71"},
    "D": {"signal": "momentum",  "exit": "trailing", "name": "动量突破+追踪止盈", "color": "#F39C12"},
}

# ============ 测试配置 ============
configs = [
    {"label": "5分钟K线 | LOOKBACK=12 (1小时)", "bars": data_5min['MU'], "lookback": 12, "std": 1.5},
    {"label": "1分钟K线 | LOOKBACK=60 (1小时)", "bars": data_1min['MU'], "lookback": 60, "std": 1.5},
    {"label": "1分钟K线 | LOOKBACK=30 (30分钟)", "bars": data_1min['MU'], "lookback": 30, "std": 1.5},
    {"label": "1分钟K线 | LOOKBACK=12 (12分钟)", "bars": data_1min['MU'], "lookback": 12, "std": 1.5},
]

# ============ 运行回测 ============
print("=" * 90)
print("  MU 1分钟 vs 5分钟 K线 四策略回测对比")
print(f"  数据: {len(data_1min['MU'])}根1分钟 / {len(data_5min['MU'])}根5分钟 K线")
print("=" * 90)
print()

all_results = {}

for cfg in configs:
    label = cfg["label"]
    all_results[label] = {}
    print(f"  ── {label} ──")

    for k, s in STRATEGIES.items():
        t = backtest(cfg["bars"], EQUITY, cfg["lookback"], cfg["std"], s["signal"], s["exit"])
        all_results[label][k] = t

        total = len(t)
        wins = [x for x in t if x['pnl_pct'] > 0]
        losses = [x for x in t if x['pnl_pct'] <= 0]
        wr = len(wins) / total * 100 if total else 0
        pnl = sum(x['pnl_pct'] for x in t)
        avg_w = np.mean([x['pnl_pct'] for x in wins]) if wins else 0
        avg_l = np.mean([x['pnl_pct'] for x in losses]) if losses else 0

        reasons = {}
        for x in t:
            reasons[x['reason']] = reasons.get(x['reason'], 0) + 1

        print(f"    {s['name']:<20}: {total:3}笔  胜率{wr:5.1f}%  累计{pnl:+7.2f}%  平均赢{avg_w:+.2f}% 平均亏{avg_l:+.2f}%  出场{reasons}")
    print()


# ============ 图1：汇总对比柱状图 ============
fig, axes = plt.subplots(2, 2, figsize=(22, 14))
axes = axes.flatten()

for idx, cfg in enumerate(configs):
    ax = axes[idx]
    label = cfg["label"]
    strat_names = [STRATEGIES[k]["name"][:6] for k in "ABCD"]
    strat_colors = [STRATEGIES[k]["color"] for k in "ABCD"]

    pnls = [sum(t['pnl_pct'] for t in all_results[label][k]) for k in "ABCD"]
    wins_count = [len([t for t in all_results[label][k] if t['pnl_pct'] > 0]) for k in "ABCD"]
    totals = [len(all_results[label][k]) for k in "ABCD"]
    wrs = [w/t*100 if t else 0 for w, t in zip(wins_count, totals)]

    x = np.arange(4)
    bars = ax.bar(x, pnls, 0.6, color=strat_colors, alpha=0.85, edgecolor='white', linewidth=0.5)

    for bar, pnl, wr_val, cnt in zip(bars, pnls, wrs, totals):
        y_pos = bar.get_height() + (0.5 if bar.get_height() >= 0 else -1.5)
        ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{pnl:+.1f}%\n{cnt}笔 胜率{wr_val:.0f}%',
                ha='center', va='bottom' if bar.get_height() >= 0 else 'top',
                fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(strat_names, fontsize=10)
    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_title(label, fontsize=12, fontweight='bold')
    ax.set_ylabel('累计收益 (%)', fontsize=10)
    ax.grid(True, alpha=0.2, axis='y')

fig.suptitle('MU 四策略回测 — 不同K线周期和LOOKBACK对比', fontsize=16, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/mu_timescale_comparison.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_timescale_comparison.png")


# ============ 图2：1分钟 vs 5分钟 累计收益曲线对比 ============
fig, axes = plt.subplots(2, 2, figsize=(22, 14))
axes = axes.flatten()

compare_pairs = [
    ("5分钟 LOOKBACK=12", data_5min['MU'], 12, 1.5),
    ("1分钟 LOOKBACK=60", data_1min['MU'], 60, 1.5),
    ("1分钟 LOOKBACK=30", data_1min['MU'], 30, 1.5),
    ("1分钟 LOOKBACK=12", data_1min['MU'], 12, 1.5),
]

for idx, (title, bars_data, lb, sd) in enumerate(compare_pairs):
    ax = axes[idx]
    for k, s in STRATEGIES.items():
        t = backtest(bars_data, EQUITY, lb, sd, s["signal"], s["exit"])
        if t:
            cum = np.cumsum([x['pnl_pct'] for x in t])
            ax.plot(range(1, len(cum)+1), cum, linewidth=2, color=s["color"],
                    label=f'{s["name"][:6]} ({cum[-1]:+.1f}%)', alpha=0.9)

    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('交易序号')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

fig.suptitle('MU 累计收益曲线 — 不同周期对比', fontsize=16, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/mu_timescale_curves.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_timescale_curves.png")


# ============ 图3：1分钟K线 LOOKBACK=60 详细K线+信号图（策略D） ============
bars_1min = data_1min['MU']
prices = [b.close for b in bars_1min]
timestamps = [b.timestamp for b in bars_1min]

# 只画策略D
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(24, 12))

# K线+信号
ax1.plot(timestamps, prices, color='#2C3E50', linewidth=0.5, alpha=0.7, label='MU 1min')

# VWAP带
LOOKBACK_1MIN = 60
vwap_ts, vwap_v, upper_v, lower_v = [], [], [], []
for i in range(LOOKBACK_1MIN, len(bars_1min), 5):  # 每5根画一个点避免太密
    window = bars_1min[i-LOOKBACK_1MIN:i]
    closes = [b.close for b in window]
    highs = [b.high for b in window]
    lows = [b.low for b in window]
    vols = [b.volume for b in window]
    typical = [(h+l+c)/3 for h,l,c in zip(highs, lows, closes)]
    tvp = sum(t*v for t,v in zip(typical, vols))
    tvl = sum(vols)
    vw = tvp/tvl if tvl > 0 else np.mean(closes)
    st = np.std(closes)
    vwap_ts.append(timestamps[i])
    vwap_v.append(vw)
    upper_v.append(vw + 1.5 * st)
    lower_v.append(vw - 1.5 * st)

ax1.plot(vwap_ts, vwap_v, color='#3498DB', linewidth=1, alpha=0.7, label='VWAP')
ax1.fill_between(vwap_ts, lower_v, upper_v, alpha=0.08, color='#3498DB')
ax1.plot(vwap_ts, upper_v, '--', color='#E74C3C', linewidth=0.5, alpha=0.5)
ax1.plot(vwap_ts, lower_v, '--', color='#2ECC71', linewidth=0.5, alpha=0.5)

# 买卖信号
position = None
buy_ts, buy_px, sell_ts, sell_px = [], [], [], []
exit_marks = []

for i in range(LOOKBACK_1MIN, len(bars_1min)):
    window = bars_1min[i-LOOKBACK_1MIN:i]
    closes = [b.close for b in window]
    highs = [b.high for b in window]
    lows = [b.low for b in window]
    vols = [b.volume for b in window]
    typical = [(h+l+c)/3 for h,l,c in zip(highs, lows, closes)]
    tvp = sum(t*v for t,v in zip(typical, vols))
    tvl = sum(vols)
    vwap = tvp/tvl if tvl > 0 else np.mean(closes)
    std = np.std(closes)
    upper = vwap + 1.5 * std
    lower = vwap - 1.5 * std
    price = bars_1min[i].close
    low_px = bars_1min[i].low
    high_px = bars_1min[i].high

    if position:
        entry = position['entry_price']
        direction = position['direction']
        if direction == 'LONG':
            position['highest'] = max(position.get('highest', entry), high_px)
            best_pct = (position['highest'] - entry) / entry
        else:
            position['lowest'] = min(position.get('lowest', entry), low_px)
            best_pct = (entry - position['lowest']) / entry

        closed = False
        if direction == 'LONG' and low_px <= entry * (1 - STOP_LOSS_PCT):
            exit_marks.append((timestamps[i], entry*(1-STOP_LOSS_PCT), 'stop_loss'))
            position = None; closed = True
        elif direction == 'SHORT' and high_px >= entry * (1 + STOP_LOSS_PCT):
            exit_marks.append((timestamps[i], entry*(1+STOP_LOSS_PCT), 'stop_loss'))
            position = None; closed = True

        if not closed and position:
            if best_pct >= TRAILING_ACTIVATION:
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= TRAILING_DRAWBACK:
                        exit_marks.append((timestamps[i], price, 'trailing_stop'))
                        position = None
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= TRAILING_DRAWBACK:
                        exit_marks.append((timestamps[i], price, 'trailing_stop'))
                        position = None
            else:
                if position:
                    if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                        exit_marks.append((timestamps[i], entry*(1+TAKE_PROFIT_PCT), 'take_profit'))
                        position = None
                    elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                        exit_marks.append((timestamps[i], entry*(1-TAKE_PROFIT_PCT), 'take_profit'))
                        position = None

    if position is None:
        if price > upper:
            buy_ts.append(timestamps[i]); buy_px.append(price)
            position = {'entry_price': price, 'direction': 'LONG'}
        elif price < lower:
            sell_ts.append(timestamps[i]); sell_px.append(price)
            position = {'entry_price': price, 'direction': 'SHORT'}

if buy_ts:
    ax1.scatter(buy_ts, buy_px, marker='^', s=80, color='#2ECC71', edgecolors='black',
               linewidths=0.5, zorder=5, label=f'买入({len(buy_ts)})')
if sell_ts:
    ax1.scatter(sell_ts, sell_px, marker='v', s=80, color='#E74C3C', edgecolors='black',
               linewidths=0.5, zorder=5, label=f'卖出({len(sell_ts)})')

exit_colors = {'stop_loss': '#FF6B35', 'take_profit': '#F5A623', 'trailing_stop': '#9B59B6'}
exit_markers = {'stop_loss': 'X', 'take_profit': 's', 'trailing_stop': 'D'}
for e in exit_marks:
    ax1.scatter(e[0], e[1], marker=exit_markers.get(e[2], 'o'), s=50,
               color=exit_colors.get(e[2], '#95A5A6'), edgecolors='black', linewidths=0.3, zorder=6)

ax1.set_title('MU 1分钟K线 | 策略D: 动量突破+追踪止盈 | LOOKBACK=60', fontsize=14, fontweight='bold', color='#F39C12')
ax1.set_ylabel('价格 ($)')
ax1.legend(loc='upper right', fontsize=8, ncol=5)
ax1.grid(True, alpha=0.2)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))

# 1分钟策略D逐笔盈亏
trades_d_1min = all_results[configs[1]["label"]]["D"]
if trades_d_1min:
    colors_bar = ['#2ECC71' if t['pnl_pct'] > 0 else '#E74C3C' for t in trades_d_1min]
    ax2.bar(range(1, len(trades_d_1min)+1), [t['pnl_pct'] for t in trades_d_1min],
            color=colors_bar, alpha=0.85, edgecolor='white', linewidth=0.3)
    ax2.axhline(y=0, color='gray', linewidth=0.8)
    ax2.set_title('1分钟策略D 逐笔盈亏', fontsize=13, fontweight='bold')
    ax2.set_xlabel('交易序号')
    ax2.set_ylabel('盈亏 (%)')
    ax2.grid(True, alpha=0.2, axis='y')

plt.tight_layout()
fig.savefig('/tmp/mu_1min_strategy_d.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_1min_strategy_d.png")


# ============ 图4：5分钟 vs 1分钟 四策略逐笔对比 ============
fig, axes = plt.subplots(4, 2, figsize=(22, 16), sharey='row')

for col, (cfg_label, cfg) in enumerate([
    (configs[0]["label"], configs[0]),
    (configs[1]["label"], configs[1]),
]):
    for row, (k, s) in enumerate(STRATEGIES.items()):
        ax = axes[row][col]
        t = all_results[cfg_label][k]
        if t:
            cum = np.cumsum([x['pnl_pct'] for x in t])
            ax.plot(range(1, len(cum)+1), cum, linewidth=1.5, color=s["color"], alpha=0.9)
        ax.axhline(y=0, color='gray', linewidth=0.5)
        ax.set_title(f'{s["name"][:6]} | {cfg_label[:20]}', fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.2)

fig.suptitle('MU 5分钟 vs 1分钟 — 四策略收益曲线逐个对比', fontsize=15, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/mu_5min_vs_1min_sidebyside.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_5min_vs_1min_sidebyside.png")

print("\n全部完成！")
