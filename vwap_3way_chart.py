"""
VWAP 三策略可视化回测
生成：逐股K线+信号图 + 累计收益曲线 + 汇总对比图
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec
from datetime import datetime

# ============ 参数 ============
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

# 中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# ============ 回测引擎（带逐笔记录） ============
def backtest_with_records(bar_list, equity, strategy="momentum"):
    trades = []
    position = None
    records = []  # 逐根K线的权益曲线和信号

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

        signal = None
        action = None

        if position:
            entry = position['entry_price']
            direction = position['direction']

            if strategy == "trailing":
                if direction == 'LONG':
                    position['highest'] = max(position.get('highest', entry), high)
                    best_pct = (position['highest'] - entry) / entry
                else:
                    position['lowest'] = min(position.get('lowest', entry), low)
                    best_pct = (entry - position['lowest']) / entry

            # 止损
            if direction == 'LONG' and low <= entry * (1 - STOP_LOSS_PCT):
                trades.append({'pnl_pct': -STOP_LOSS_PCT * 100, 'reason': 'stop_loss',
                               'direction': direction, 'idx': i, 'price': entry * (1 - STOP_LOSS_PCT)})
                action = 'STOP_LOSS'
                position = None
            elif direction == 'SHORT' and high >= entry * (1 + STOP_LOSS_PCT):
                trades.append({'pnl_pct': -STOP_LOSS_PCT * 100, 'reason': 'stop_loss',
                               'direction': direction, 'idx': i, 'price': entry * (1 + STOP_LOSS_PCT)})
                action = 'STOP_LOSS'
                position = None

            # 止盈
            if position and strategy == "trailing":
                if best_pct >= TRAILING_ACTIVATION:
                    if direction == 'LONG':
                        drawback = (position['highest'] - price) / position['highest']
                        if drawback >= TRAILING_DRAWBACK:
                            actual_pnl = (price - entry) / entry * 100
                            trades.append({'pnl_pct': actual_pnl, 'reason': 'trailing_stop',
                                           'direction': direction, 'idx': i, 'price': price})
                            action = 'TRAILING_STOP'
                            position = None
                    else:
                        drawback = (price - position['lowest']) / position['lowest']
                        if drawback >= TRAILING_DRAWBACK:
                            actual_pnl = (entry - price) / entry * 100
                            trades.append({'pnl_pct': actual_pnl, 'reason': 'trailing_stop',
                                           'direction': direction, 'idx': i, 'price': price})
                            action = 'TRAILING_STOP'
                            position = None
                else:
                    if position:
                        if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                            trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit',
                                           'direction': direction, 'idx': i, 'price': entry * (1 + TAKE_PROFIT_PCT)})
                            action = 'TAKE_PROFIT'
                            position = None
                        elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                            trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit',
                                           'direction': direction, 'idx': i, 'price': entry * (1 - TAKE_PROFIT_PCT)})
                            action = 'TAKE_PROFIT'
                            position = None
            elif position:
                if direction == 'LONG' and high >= entry * (1 + TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit',
                                   'direction': direction, 'idx': i, 'price': entry * (1 + TAKE_PROFIT_PCT)})
                    action = 'TAKE_PROFIT'
                    position = None
                elif direction == 'SHORT' and low <= entry * (1 - TAKE_PROFIT_PCT):
                    trades.append({'pnl_pct': TAKE_PROFIT_PCT * 100, 'reason': 'take_profit',
                                   'direction': direction, 'idx': i, 'price': entry * (1 - TAKE_PROFIT_PCT)})
                    action = 'TAKE_PROFIT'
                    position = None

        # 入场信号
        if position is None:
            if price > upper:
                if strategy == "momentum":
                    signal = 'BUY'
                    position = {'entry_price': price, 'direction': 'LONG', 'idx': i}
                else:
                    signal = 'SELL'
                    position = {'entry_price': price, 'direction': 'SHORT', 'idx': i}
            elif price < lower:
                if strategy == "momentum":
                    signal = 'SELL'
                    position = {'entry_price': price, 'direction': 'SHORT', 'idx': i}
                else:
                    signal = 'BUY'
                    position = {'entry_price': price, 'direction': 'LONG', 'idx': i}

        records.append({
            'idx': i,
            'price': price,
            'vwap': vwap,
            'upper': upper,
            'lower': lower,
            'signal': signal,
            'action': action,
            'in_position': position is not None,
            'direction': position['direction'] if position else None,
        })

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl, 'reason': 'eod', 'direction': direction, 'idx': len(bar_list)-1, 'price': price})

    return trades, records


# ============ 绘图 ============
STRATEGY_INFO = {
    "momentum":  {"name": "A: 动量突破", "color": "#FF6B6B", "buy_marker": "^", "sell_marker": "v"},
    "reversion": {"name": "B: 均值回归", "color": "#4ECDC4", "buy_marker": "^", "sell_marker": "v"},
    "trailing":  {"name": "C: 追踪止盈", "color": "#FFD93D", "buy_marker": "^", "sell_marker": "v"},
}

# 选择展示的股票（每策略表现最好的+有代表性的）
show_stocks = ["NVDA", "HOOD", "MARA", "LCID", "COIN", "AFRM"]

# ============ 图1：逐股K线+信号图 ============
for sym in show_stocks:
    bars = data[sym]
    all_results = {}
    for strat in ["momentum", "reversion", "trailing"]:
        trades, records = backtest_with_records(bars, EQUITY, strat)
        all_results[strat] = (trades, records)

    fig, axes = plt.subplots(3, 1, figsize=(20, 14), sharex=True)
    fig.suptitle(f'{sym} — 三策略买卖信号对比', fontsize=16, fontweight='bold', y=0.98)

    prices = [b.close for b in bars]
    timestamps = [b.timestamp for b in bars]

    for row, (strat, info) in enumerate(STRATEGY_INFO.items()):
        ax = axes[row]
        trades, records = all_results[strat]

        # 提取VWAP带
        idxs = [r['idx'] for r in records]
        vwaps = [r['vwap'] for r in records]
        uppers = [r['upper'] for r in records]
        lowers = [r['lower'] for r in records]
        rec_prices = [r['price'] for r in records]

        ts_subset = [timestamps[i] for i in idxs]

        # 价格线
        ax.plot(timestamps, prices, color='#2C3E50', linewidth=0.8, alpha=0.8, label='价格')

        # VWAP带
        ax.plot(ts_subset, vwaps, color='#3498DB', linewidth=1.2, label='VWAP', alpha=0.8)
        ax.fill_between(ts_subset, lowers, uppers, alpha=0.1, color='#3498DB')
        ax.plot(ts_subset, uppers, '--', color='#E74C3C', linewidth=0.8, alpha=0.6, label='上轨')
        ax.plot(ts_subset, lowers, '--', color='#2ECC71', linewidth=0.8, alpha=0.6, label='下轨')

        # 买卖信号
        buy_idx, buy_px, sell_idx, sell_px = [], [], [], []
        for r in records:
            if r['signal'] == 'BUY':
                buy_idx.append(r['idx'])
                buy_px.append(r['price'])
            elif r['signal'] == 'SELL':
                sell_idx.append(r['idx'])
                sell_px.append(r['price'])

        if buy_idx:
            ax.scatter([timestamps[i] for i in buy_idx], buy_px,
                       marker='^', s=120, color='#2ECC71', edgecolors='black',
                       linewidths=0.5, zorder=5, label=f'买入 ({len(buy_idx)})')
        if sell_idx:
            ax.scatter([timestamps[i] for i in sell_idx], sell_px,
                       marker='v', s=120, color='#E74C3C', edgecolors='black',
                       linewidths=0.5, zorder=5, label=f'卖出 ({len(sell_idx)})')

        # 平仓标记
        for t in trades:
            if t['reason'] == 'stop_loss':
                ax.scatter(timestamps[t['idx']], t['price'], marker='X', s=80, color='orange',
                           edgecolors='black', linewidths=0.5, zorder=6)
            elif t['reason'] == 'trailing_stop':
                ax.scatter(timestamps[t['idx']], t['price'], marker='D', s=60, color='#9B59B6',
                           edgecolors='black', linewidths=0.5, zorder=6)
            elif t['reason'] == 'take_profit':
                ax.scatter(timestamps[t['idx']], t['price'], marker='s', s=60, color='#F39C12',
                           edgecolors='black', linewidths=0.5, zorder=6)

        # 持仓背景
        in_pos = False
        start_idx = None
        for r in records:
            if r['in_position'] and not in_pos:
                start_idx = r['idx']
                in_pos = True
            elif not r['in_position'] and in_pos:
                ax.axvspan(timestamps[start_idx], timestamps[r['idx']],
                           alpha=0.08, color=info['color'])
                in_pos = False
        if in_pos:
            ax.axvspan(timestamps[start_idx], timestamps[-1],
                       alpha=0.08, color=info['color'])

        pnl = sum(t['pnl_pct'] for t in trades)
        wins = len([t for t in trades if t['pnl_pct'] > 0])
        total = len(trades)
        wr = wins / total * 100 if total else 0

        ax.set_title(f'{info["name"]}  |  {total}笔  胜率{wr:.0f}%  累计{pnl:+.2f}%',
                     fontsize=12, fontweight='bold', color=info['color'],
                     loc='left', pad=8)
        ax.set_ylabel('价格 ($)', fontsize=10)
        ax.legend(loc='upper right', fontsize=8, ncol=4)
        ax.grid(True, alpha=0.2)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))

    plt.tight_layout()
    fname = f'/tmp/vwap_{sym}_signals.png'
    fig.savefig(fname, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  已保存: {fname}")

# ============ 图2：累计收益曲线对比 ============
fig, axes = plt.subplots(2, 1, figsize=(20, 12))

# 计算每策略的逐笔累计收益
all_trades = {}
for strat in ["momentum", "reversion", "trailing"]:
    trades_all = []
    for sym, bars in data.items():
        t, _ = backtest_with_records(bars, EQUITY, strat)
        for trade in t:
            trade['symbol'] = sym
        trades_all.extend(t)
    # 按时间排序（用idx近似）
    all_trades[strat] = trades_all

# 上图：累计收益曲线
ax1 = axes[0]
for strat, info in STRATEGY_INFO.items():
    trades = all_trades[strat]
    cum_pnl = np.cumsum([t['pnl_pct'] for t in trades])
    ax1.plot(range(1, len(cum_pnl)+1), cum_pnl, linewidth=2, color=info['color'],
             label=f'{info["name"]} ({cum_pnl[-1]:+.2f}%)', alpha=0.9)
    ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)

ax1.set_title('累计收益曲线对比', fontsize=14, fontweight='bold')
ax1.set_xlabel('交易序号', fontsize=11)
ax1.set_ylabel('累计收益 (%)', fontsize=11)
ax1.legend(fontsize=11, loc='upper left')
ax1.grid(True, alpha=0.3)
ax1.fill_between(range(1, len(all_trades["momentum"])+1),
                 np.cumsum([t['pnl_pct'] for t in all_trades["momentum"]]),
                 alpha=0.05, color=STRATEGY_INFO["momentum"]["color"])
ax1.fill_between(range(1, len(all_trades["trailing"])+1),
                 np.cumsum([t['pnl_pct'] for t in all_trades["trailing"]]),
                 alpha=0.08, color=STRATEGY_INFO["trailing"]["color"])

# 下图：逐股收益柱状图
ax2 = axes[1]
symbols = sorted(data.keys())
x = np.arange(len(symbols))
width = 0.25

for i, (strat, info) in enumerate(STRATEGY_INFO.items()):
    pnls = []
    for sym in symbols:
        t, _ = backtest_with_records(data[sym], EQUITY, strat)
        pnls.append(sum(tr['pnl_pct'] for tr in t))
    bars_rect = ax2.bar(x + i * width, pnls, width, color=info['color'],
                        label=info['name'], alpha=0.85, edgecolor='white', linewidth=0.5)

ax2.set_title('逐股累计收益对比', fontsize=14, fontweight='bold')
ax2.set_xlabel('股票', fontsize=11)
ax2.set_ylabel('累计收益 (%)', fontsize=11)
ax2.set_xticks(x + width)
ax2.set_xticklabels(symbols, fontsize=9)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.2, axis='y')
ax2.axhline(y=0, color='gray', linewidth=0.8)

plt.tight_layout()
fname = '/tmp/vwap_equity_curves.png'
fig.savefig(fname, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  已保存: {fname}")

# ============ 图3：出场分布+风险指标雷达 ============
fig = plt.figure(figsize=(20, 10))
gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

# 出场原因分布（3个子图）
for col, (strat, info) in enumerate(STRATEGY_INFO.items()):
    ax = fig.add_subplot(gs[0, col])
    trades = all_trades[strat]
    reasons = {}
    reason_pnl = {}
    for t in trades:
        r = t['reason']
        # 翻译
        r_cn = {'stop_loss': '止损', 'take_profit': '固定止盈',
                'trailing_stop': '追踪止盈', 'eod': '收盘平仓'}.get(r, r)
        reasons[r_cn] = reasons.get(r_cn, 0) + 1
        reason_pnl[r_cn] = reason_pnl.get(r_cn, 0) + t['pnl_pct']

    labels = list(reasons.keys())
    sizes = list(reasons.values())
    colors_map = {'止损': '#E74C3C', '固定止盈': '#2ECC71', '追踪止盈': '#9B59B6', '收盘平仓': '#95A5A6'}
    pie_colors = [colors_map.get(l, '#BDC3C7') for l in labels]

    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%',
                                       colors=pie_colors, startangle=90, textprops={'fontsize': 9})
    for at in autotexts:
        at.set_fontsize(8)
    ax.set_title(f'{info["name"]}\n出场分布', fontsize=11, fontweight='bold', color=info['color'])

# 下排：3个关键指标的柱状对比
metrics_data = {}
for strat in ["momentum", "reversion", "trailing"]:
    trades = all_trades[strat]
    total = len(trades)
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    wr = len(wins) / total * 100 if total else 0
    total_pnl = sum(t['pnl_pct'] for t in trades)
    cum = 0; peak = 0; max_dd = 0
    for t in trades:
        cum += t['pnl_pct']
        peak = max(peak, cum)
        dd = peak - cum
        max_dd = max(max_dd, dd)
    pf = sum(t['pnl_pct'] for t in wins) / abs(sum(t['pnl_pct'] for t in losses)) if losses else 0
    metrics_data[strat] = {'win_rate': wr, 'total_pnl': total_pnl,
                            'max_dd': max_dd, 'profit_factor': pf,
                            'calmar': total_pnl / max_dd if max_dd > 0 else 0}

# 胜率 & 盈利因子
ax4 = fig.add_subplot(gs[1, 0])
strat_names = [STRATEGY_INFO[s]['name'] for s in ["momentum", "reversion", "trailing"]]
strat_colors = [STRATEGY_INFO[s]['color'] for s in ["momentum", "reversion", "trailing"]]
win_rates = [metrics_data[s]['win_rate'] for s in ["momentum", "reversion", "trailing"]]
x_bar = np.arange(3)
bars1 = ax4.bar(x_bar, win_rates, 0.5, color=strat_colors, alpha=0.85, edgecolor='white')
ax4.set_xticks(x_bar)
ax4.set_xticklabels(strat_names, fontsize=9)
ax4.set_ylabel('胜率 (%)', fontsize=10)
ax4.set_title('胜率对比', fontsize=11, fontweight='bold')
for bar, val in zip(bars1, win_rates):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax4.set_ylim(0, max(win_rates) * 1.15)
ax4.grid(True, alpha=0.2, axis='y')

# 最大回撤
ax5 = fig.add_subplot(gs[1, 1])
max_dds = [metrics_data[s]['max_dd'] for s in ["momentum", "reversion", "trailing"]]
bars2 = ax5.bar(x_bar, max_dds, 0.5, color=strat_colors, alpha=0.85, edgecolor='white')
ax5.set_xticks(x_bar)
ax5.set_xticklabels(strat_names, fontsize=9)
ax5.set_ylabel('最大回撤 (%)', fontsize=10)
ax5.set_title('最大回撤对比（越小越好）', fontsize=11, fontweight='bold')
for bar, val in zip(bars2, max_dds):
    ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax5.set_ylim(0, max(max_dds) * 1.15)
ax5.grid(True, alpha=0.2, axis='y')

# 收益/回撤比
ax6 = fig.add_subplot(gs[1, 2])
calmars = [metrics_data[s]['calmar'] for s in ["momentum", "reversion", "trailing"]]
bars3 = ax6.bar(x_bar, calmars, 0.5, color=strat_colors, alpha=0.85, edgecolor='white')
ax6.set_xticks(x_bar)
ax6.set_xticklabels(strat_names, fontsize=9)
ax6.set_ylabel('收益/回撤比', fontsize=10)
ax6.set_title('收益回撤比对比（越大越好）', fontsize=11, fontweight='bold')
for bar, val in zip(bars3, calmars):
    ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax6.axhline(y=1, color='green', linestyle='--', linewidth=1, alpha=0.5, label='基准线1.0')
ax6.legend(fontsize=9)
ax6.grid(True, alpha=0.2, axis='y')

fig.suptitle('VWAP 三策略综合对比', fontsize=16, fontweight='bold', y=1.01)
fname = '/tmp/vwap_3way_comparison.png'
fig.savefig(fname, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  已保存: {fname}")

# ============ 图4：单股详细收益曲线（6只代表股） ============
fig, axes = plt.subplots(2, 3, figsize=(20, 12))
axes = axes.flatten()

for idx, sym in enumerate(show_stocks):
    ax = axes[idx]
    for strat, info in STRATEGY_INFO.items():
        trades, _ = backtest_with_records(data[sym], EQUITY, strat)
        if trades:
            cum = np.cumsum([t['pnl_pct'] for t in trades])
            ax.plot(range(1, len(cum)+1), cum, linewidth=1.8, color=info['color'],
                    label=info['name'], alpha=0.9)
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title(f'{sym}', fontsize=13, fontweight='bold')
    ax.set_xlabel('交易序号')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

fig.suptitle('逐股累计收益曲线', fontsize=16, fontweight='bold')
plt.tight_layout()
fname = '/tmp/vwap_per_stock_curves.png'
fig.savefig(fname, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"  已保存: {fname}")

print("\n全部图表生成完成！")
