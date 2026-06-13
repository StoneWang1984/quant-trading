"""
MU 策略D回测（动量突破 + 追踪止盈）+ 可视化
同时对比四种策略在MU上的表现
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

LOOKBACK = 12
STD_MULTIPLIER = 1.5
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04
TRAILING_ACTIVATION = 0.02
TRAILING_DRAWBACK = 0.015
POSITION_SIZE = 0.20
EQUITY = 100000.0

with open('/tmp/mu_data.pkl', 'rb') as f:
    data = pickle.load(f)

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False


def backtest_with_detail(bar_list, equity, signal_mode="momentum", exit_mode="trailing"):
    """回测并返回详细交易记录和每根K线状态"""
    trades = []
    position = None
    buys = []
    sells = []
    exits = []
    vwap_data = []
    equity_curve = []
    running_equity = equity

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
                pnl_pct = -STOP_LOSS_PCT * 100
                pnl_dollar = position['qty'] * entry * (-STOP_LOSS_PCT)
                running_equity += pnl_dollar
                trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'stop_loss', 'direction': direction, 'idx': i})
                exits.append((i, entry * (1 - STOP_LOSS_PCT), 'stop_loss'))
                position = None
            elif direction == 'SHORT' and high_px >= entry * (1 + STOP_LOSS_PCT):
                pnl_pct = -STOP_LOSS_PCT * 100
                pnl_dollar = position['qty'] * entry * (-STOP_LOSS_PCT)
                running_equity += pnl_dollar
                trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'stop_loss', 'direction': direction, 'idx': i})
                exits.append((i, entry * (1 + STOP_LOSS_PCT), 'stop_loss'))
                position = None

            # 止盈
            if position and exit_mode == "trailing":
                if best_pct >= TRAILING_ACTIVATION:
                    if direction == 'LONG':
                        drawback = (position['highest'] - price) / position['highest']
                        if drawback >= TRAILING_DRAWBACK:
                            actual_pnl = (price - entry) / entry * 100
                            pnl_dollar = position['qty'] * (price - entry)
                            running_equity += pnl_dollar
                            trades.append({'pnl_pct': actual_pnl, 'pnl_dollar': pnl_dollar, 'reason': 'trailing_stop', 'direction': direction, 'idx': i})
                            exits.append((i, price, 'trailing_stop'))
                            position = None
                    else:
                        drawback = (price - position['lowest']) / position['lowest']
                        if drawback >= TRAILING_DRAWBACK:
                            actual_pnl = (entry - price) / entry * 100
                            pnl_dollar = position['qty'] * (entry - price)
                            running_equity += pnl_dollar
                            trades.append({'pnl_pct': actual_pnl, 'pnl_dollar': pnl_dollar, 'reason': 'trailing_stop', 'direction': direction, 'idx': i})
                            exits.append((i, price, 'trailing_stop'))
                            position = None
                else:
                    if position:
                        if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                            pnl_pct = TAKE_PROFIT_PCT * 100
                            pnl_dollar = position['qty'] * entry * TAKE_PROFIT_PCT
                            running_equity += pnl_dollar
                            trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'take_profit', 'direction': direction, 'idx': i})
                            exits.append((i, entry * (1 + TAKE_PROFIT_PCT), 'take_profit'))
                            position = None
                        elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                            pnl_pct = TAKE_PROFIT_PCT * 100
                            pnl_dollar = position['qty'] * entry * TAKE_PROFIT_PCT
                            running_equity += pnl_dollar
                            trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'take_profit', 'direction': direction, 'idx': i})
                            exits.append((i, entry * (1 - TAKE_PROFIT_PCT), 'take_profit'))
                            position = None
            elif position:
                if direction == 'LONG' and high_px >= entry * (1 + TAKE_PROFIT_PCT):
                    pnl_pct = TAKE_PROFIT_PCT * 100
                    pnl_dollar = position['qty'] * entry * TAKE_PROFIT_PCT
                    running_equity += pnl_dollar
                    trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'take_profit', 'direction': direction, 'idx': i})
                    exits.append((i, entry * (1 + TAKE_PROFIT_PCT), 'take_profit'))
                    position = None
                elif direction == 'SHORT' and low_px <= entry * (1 - TAKE_PROFIT_PCT):
                    pnl_pct = TAKE_PROFIT_PCT * 100
                    pnl_dollar = position['qty'] * entry * TAKE_PROFIT_PCT
                    running_equity += pnl_dollar
                    trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'take_profit', 'direction': direction, 'idx': i})
                    exits.append((i, entry * (1 - TAKE_PROFIT_PCT), 'take_profit'))
                    position = None

        # 入场
        if position is None:
            qty = int(equity * POSITION_SIZE / price) if price > 0 else 0
            if qty == 0:
                equity_curve.append(running_equity)
                continue

            if signal_mode == "momentum":
                if price > upper:
                    buys.append((i, price))
                    position = {'entry_price': price, 'direction': 'LONG', 'qty': qty}
                elif price < lower:
                    sells.append((i, price))
                    position = {'entry_price': price, 'direction': 'SHORT', 'qty': qty}
            else:
                if price > upper:
                    sells.append((i, price))
                    position = {'entry_price': price, 'direction': 'SHORT', 'qty': qty}
                elif price < lower:
                    buys.append((i, price))
                    position = {'entry_price': price, 'direction': 'LONG', 'qty': qty}

        equity_curve.append(running_equity)

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        pnl_dollar = position['qty'] * abs(price - entry) * (1 if direction == 'LONG' else -1)
        if direction == 'LONG':
            pnl_dollar = position['qty'] * (price - entry)
        else:
            pnl_dollar = position['qty'] * (entry - price)
        running_equity += pnl_dollar
        trades.append({'pnl_pct': pnl_pct, 'pnl_dollar': pnl_dollar, 'reason': 'eod', 'direction': direction, 'idx': len(bar_list)-1})

    return trades, buys, sells, exits, vwap_data, equity_curve


# ============ 运行四种策略 ============
STRATEGIES = {
    "A": {"signal": "momentum",  "exit": "fixed",    "name": "A: 动量突破+固定止盈", "color": "#E74C3C"},
    "B": {"signal": "reversion", "exit": "fixed",    "name": "B: 均值回归+固定止盈", "color": "#3498DB"},
    "C": {"signal": "reversion", "exit": "trailing", "name": "C: 均值回归+追踪止盈", "color": "#2ECC71"},
    "D": {"signal": "momentum",  "exit": "trailing", "name": "D: 动量突破+追踪止盈", "color": "#F39C12"},
}

bars = data['MU']
prices = [b.close for b in bars]
timestamps = [b.timestamp for b in bars]

results = {}
for k, s in STRATEGIES.items():
    t, buys, sells, exits, vwap_d, eq = backtest_with_detail(bars, EQUITY, s["signal"], s["exit"])
    results[k] = {"trades": t, "buys": buys, "sells": sells, "exits": exits, "vwap": vwap_d, "equity": eq}

# ============ 打印结果 ============
print("=" * 80)
print("  MU (Micron) 四策略回测对比")
print(f"  数据: {len(bars)}根5分钟K线 | {timestamps[0].strftime('%Y-%m-%d')} ~ {timestamps[-1].strftime('%Y-%m-%d')}")
print(f"  参数: {LOOKBACK}根K线 | {STD_MULTIPLIER}x标准差 | 止损{STOP_LOSS_PCT*100}%")
print(f"  止盈: 固定{TAKE_PROFIT_PCT*100}% | 追踪: 盈利{TRAILING_ACTIVATION*100}%激活 回撤{TRAILING_DRAWBACK*100}%平仓")
print("=" * 80)
print()

for k, s in STRATEGIES.items():
    t = results[k]["trades"]
    total = len(t)
    if total == 0:
        print(f"  {s['name']}: 无交易")
        continue
    wins = [x for x in t if x['pnl_pct'] > 0]
    losses = [x for x in t if x['pnl_pct'] <= 0]
    wr = len(wins) / total * 100
    pnl = sum(x['pnl_pct'] for x in t)
    pnl_d = sum(x['pnl_dollar'] for x in t)
    avg_w = np.mean([x['pnl_pct'] for x in wins]) if wins else 0
    avg_l = np.mean([x['pnl_pct'] for x in losses]) if losses else 0
    rr = abs(avg_w / avg_l) if avg_l else float('inf')

    reasons = {}
    for x in t:
        r = x['reason']
        reasons[r] = reasons.get(r, 0) + 1

    print(f"  {s['name']}")
    print(f"    交易: {total}笔 | 胜率: {wr:.1f}% | 累计: {pnl:+.2f}% (${pnl_d:+,.2f})")
    print(f"    平均赢: {avg_w:+.2f}% | 平均亏: {avg_l:+.2f}% | 盈亏比: {rr:.2f}")
    print(f"    出场: {reasons}")
    print()

# ============ 图1：MU 四策略K线+信号对比 ============
fig, axes = plt.subplots(4, 1, figsize=(24, 20), sharex=True)
fig.suptitle('MU (Micron) — 四策略买卖信号对比', fontsize=18, fontweight='bold', y=0.99)

for row, (k, s) in enumerate(STRATEGIES.items()):
    ax = axes[row]
    r = results[k]
    trades = r["trades"]

    # 价格
    ax.plot(timestamps, prices, color='#2C3E50', linewidth=0.8, alpha=0.8, label='价格')

    # VWAP带
    vwap_idxs = [v[0] for v in r["vwap"]]
    ts_sub = [timestamps[i] for i in vwap_idxs]
    ax.plot(ts_sub, [v[1] for v in r["vwap"]], color='#3498DB', linewidth=1.2, alpha=0.8, label='VWAP')
    ax.fill_between(ts_sub, [v[3] for v in r["vwap"]], [v[2] for v in r["vwap"]], alpha=0.1, color='#3498DB')
    ax.plot(ts_sub, [v[2] for v in r["vwap"]], '--', color='#E74C3C', linewidth=0.7, alpha=0.6, label='上轨')
    ax.plot(ts_sub, [v[3] for v in r["vwap"]], '--', color='#2ECC71', linewidth=0.7, alpha=0.6, label='下轨')

    # 买入
    if r["buys"]:
        ax.scatter([timestamps[b[0]] for b in r["buys"]], [b[1] for b in r["buys"]],
                   marker='^', s=150, color='#2ECC71', edgecolors='black', linewidths=0.8,
                   zorder=5, label=f'买入({len(r["buys"])})')
    # 卖出
    if r["sells"]:
        ax.scatter([timestamps[e[0]] for e in r["sells"]], [e[1] for e in r["sells"]],
                   marker='v', s=150, color='#E74C3C', edgecolors='black', linewidths=0.8,
                   zorder=5, label=f'卖出({len(r["sells"])})')
    # 出场
    exit_colors = {'stop_loss': '#FF6B35', 'take_profit': '#F5A623', 'trailing_stop': '#9B59B6', 'eod': '#95A5A6'}
    exit_markers = {'stop_loss': 'X', 'take_profit': 's', 'trailing_stop': 'D', 'eod': 'o'}
    for e in r["exits"]:
        if e[2] != 'eod':
            ax.scatter(timestamps[e[0]], e[1], marker=exit_markers[e[2]], s=80,
                       color=exit_colors[e[2]], edgecolors='black', linewidths=0.5, zorder=6)

    pnl = sum(t['pnl_pct'] for t in trades)
    wr = len([t for t in trades if t['pnl_pct'] > 0]) / len(trades) * 100 if trades else 0
    ax.set_title(f'{s["name"]}  |  {len(trades)}笔  胜率{wr:.0f}%  累计{pnl:+.2f}%',
                 fontsize=13, fontweight='bold', color=s["color"], loc='left', pad=8)
    ax.set_ylabel('价格 ($)', fontsize=11)
    ax.legend(loc='upper right', fontsize=8, ncol=5)
    ax.grid(True, alpha=0.2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))

plt.tight_layout()
fig.savefig('/tmp/mu_4strategy_signals.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_4strategy_signals.png")


# ============ 图2：MU 四策略收益曲线对比 ============
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(22, 12))

# 累计收益
for k, s in STRATEGIES.items():
    trades = results[k]["trades"]
    if trades:
        cum = np.cumsum([t['pnl_pct'] for t in trades])
        ax1.plot(range(1, len(cum)+1), cum, linewidth=2.5, color=s["color"],
                 label=f'{s["name"]} ({cum[-1]:+.2f}%)', alpha=0.9, marker='o', markersize=4)

ax1.axhline(y=0, color='gray', linewidth=0.8, alpha=0.5)
ax1.set_title('MU 累计收益曲线对比', fontsize=14, fontweight='bold')
ax1.set_xlabel('交易序号', fontsize=11)
ax1.set_ylabel('累计收益 (%)', fontsize=11)
ax1.legend(fontsize=11, loc='best')
ax1.grid(True, alpha=0.3)

# 资金曲线
for k, s in STRATEGIES.items():
    eq = results[k]["equity"]
    # 对齐长度
    start_idx = LOOKBACK
    ts_eq = timestamps[start_idx:start_idx+len(eq)]
    if len(ts_eq) == len(eq):
        ax2.plot(ts_eq, eq, linewidth=2, color=s["color"], label=s["name"], alpha=0.9)

ax2.axhline(y=EQUITY, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
ax2.set_title('MU 资金曲线', fontsize=14, fontweight='bold')
ax2.set_xlabel('时间', fontsize=11)
ax2.set_ylabel('权益 ($)', fontsize=11)
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d'))

plt.tight_layout()
fig.savefig('/tmp/mu_equity_curves.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_equity_curves.png")


# ============ 图3：策略D详细交易记录 ============
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(22, 12))

trades_d = results["D"]["trades"]
buys_d = results["D"]["buys"]
sells_d = results["D"]["sells"]
exits_d = results["D"]["exits"]
vwap_d = results["D"]["vwap"]

# K线+信号
ax1.plot(timestamps, prices, color='#2C3E50', linewidth=0.8, alpha=0.8, label='MU价格')
vwap_idxs = [v[0] for v in vwap_d]
ts_sub = [timestamps[i] for i in vwap_idxs]
ax1.plot(ts_sub, [v[1] for v in vwap_d], color='#3498DB', linewidth=1.5, alpha=0.8, label='VWAP')
ax1.fill_between(ts_sub, [v[3] for v in vwap_d], [v[2] for v in vwap_d], alpha=0.1, color='#3498DB')
ax1.plot(ts_sub, [v[2] for v in vwap_d], '--', color='#E74C3C', linewidth=0.8, alpha=0.6, label='上轨')
ax1.plot(ts_sub, [v[3] for v in vwap_d], '--', color='#2ECC71', linewidth=0.8, alpha=0.6, label='下轨')

# 买卖标记（大号更醒目）
if buys_d:
    ax1.scatter([timestamps[b[0]] for b in buys_d], [b[1] for b in buys_d],
               marker='^', s=200, color='#2ECC71', edgecolors='black', linewidths=1,
               zorder=5, label=f'买入({len(buys_d)})')
if sells_d:
    ax1.scatter([timestamps[e[0]] for e in sells_d], [e[1] for e in sells_d],
               marker='v', s=200, color='#E74C3C', edgecolors='black', linewidths=1,
               zorder=5, label=f'卖出({len(sells_d)})')

# 出场标记
for e in exits_d:
    if e[2] != 'eod':
        ec = {'stop_loss': '#FF6B35', 'take_profit': '#F5A623', 'trailing_stop': '#9B59B6'}.get(e[2], '#95A5A6')
        em = {'stop_loss': 'X', 'take_profit': 's', 'trailing_stop': 'D'}.get(e[2], 'o')
        ax1.scatter(timestamps[e[0]], e[1], marker=em, s=100, color=ec,
                   edgecolors='black', linewidths=0.5, zorder=6)

# 持仓区间标注
position = None
for i in range(LOOKBACK, len(bars)):
    window = bars[i-LOOKBACK:i]
    closes_w = [b.close for b in window]
    highs_w = [b.high for b in window]
    lows_w = [b.low for b in window]
    vols_w = [b.volume for b in window]
    typical = [(h + l + c) / 3 for h, l, c in zip(highs_w, lows_w, closes_w)]
    tvp = sum(t * v for t, v in zip(typical, vols_w))
    tvl = sum(vols_w)
    vwap_v = tvp / tvl if tvl > 0 else np.mean(closes_w)
    std_v = np.std(closes_w)
    upper_v = vwap_v + STD_MULTIPLIER * std_v
    lower_v = vwap_v - STD_MULTIPLIER * std_v
    price = bars[i].close

    if position is None:
        if price > upper_v:
            position = {'start': i, 'direction': 'LONG', 'entry': price}
        elif price < lower_v:
            position = {'start': i, 'direction': 'SHORT', 'entry': price}
    else:
        entry = position['entry']
        direction = position['direction']
        closed = False
        if direction == 'LONG' and bars[i].low <= entry * (1 - STOP_LOSS_PCT):
            closed = True
        elif direction == 'SHORT' and bars[i].high >= entry * (1 + STOP_LOSS_PCT):
            closed = True
        elif direction == 'LONG' and bars[i].high >= entry * (1 + TAKE_PROFIT_PCT):
            closed = True
        elif direction == 'SHORT' and bars[i].low <= entry * (1 - TAKE_PROFIT_PCT):
            closed = True
        if closed:
            color = '#2ECC7130' if direction == 'LONG' else '#E74C3C30'
            ax1.axvspan(timestamps[position['start']], timestamps[i], alpha=0.1,
                       color='#2ECC71' if direction == 'LONG' else '#E74C3C')
            position = None

pnl_d = sum(t['pnl_pct'] for t in trades_d)
wr_d = len([t for t in trades_d if t['pnl_pct'] > 0]) / len(trades_d) * 100 if trades_d else 0
ax1.set_title(f'策略D: 动量突破+追踪止盈 | MU | {len(trades_d)}笔  胜率{wr_d:.0f}%  累计{pnl_d:+.2f}%',
             fontsize=14, fontweight='bold', color='#F39C12')
ax1.set_ylabel('价格 ($)', fontsize=11)
ax1.legend(loc='upper right', fontsize=9, ncol=5)
ax1.grid(True, alpha=0.2)
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%m/%d %H:%M'))

# 逐笔盈亏柱状图
if trades_d:
    colors_bar = ['#2ECC71' if t['pnl_pct'] > 0 else '#E74C3C' for t in trades_d]
    bars_rect = ax2.bar(range(1, len(trades_d)+1), [t['pnl_pct'] for t in trades_d],
                        color=colors_bar, alpha=0.85, edgecolor='white', linewidth=0.5)
    # 标注出场原因
    for i, t in enumerate(trades_d):
        label = {'stop_loss': '止损', 'take_profit': '止盈', 'trailing_stop': '追踪', 'eod': '收盘'}.get(t['reason'], '')
        y_pos = t['pnl_pct'] + (0.3 if t['pnl_pct'] >= 0 else -0.5)
        ax2.text(i+1, y_pos, f'{label}', ha='center', va='bottom' if t['pnl_pct'] >= 0 else 'top',
                fontsize=7, fontweight='bold', color='#555555')

    ax2.axhline(y=0, color='gray', linewidth=0.8)
    ax2.set_title('策略D 逐笔盈亏', fontsize=14, fontweight='bold', color='#F39C12')
    ax2.set_xlabel('交易序号', fontsize=11)
    ax2.set_ylabel('盈亏 (%)', fontsize=11)
    ax2.grid(True, alpha=0.2, axis='y')

plt.tight_layout()
fig.savefig('/tmp/mu_strategy_d_detail.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/mu_strategy_d_detail.png")

print("\n全部完成！")
