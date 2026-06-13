"""
大规模四策略回测 — 找到每种策略的最佳场景
多股票 × 多参数 × 多K线周期 → 按股票特征分析最佳策略
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from collections import defaultdict
from datetime import datetime, timedelta

STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04
TRAILING_ACTIVATION = 0.02
TRAILING_DRAWBACK = 0.015
POSITION_SIZE = 0.20
EQUITY = 100000.0

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# ============ 获取数据 ============
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

import os
API_KEY = os.environ.get("ALPACA_API_KEY", "")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")
dc = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

# 股票池：按波动性/市值分类
STOCKS = {
    # 高波动小盘
    "high_vol": ["MARA", "RIOT", "LCID", "RIVN", "NIO", "SOFI", "HOOD", "PLTR", "SNAP", "AFRM", "RBLX", "SIRI", "BABA", "VALE"],
    # 中波动中盘
    "mid_vol": ["COIN", "SHOP", "AMD", "MU", "SNOW", "CRWD", "DDOG", "ZS", "MRVL", "PANW", "MSTR", "RUN"],
    # 大盘蓝筹
    "large_cap": ["NVDA", "TSLA", "META", "AMZN", "GOOG", "UBER", "NFLX", "AAPL", "MSFT", "AVGO"],
    # 低波动价值
    "low_vol": ["JPM", "V", "PG", "KO", "WMT", "XOM", "LLY", "UNH", "COST", "ABBV"],
}

ALL_SYMBOLS = []
for v in STOCKS.values():
    ALL_SYMBOLS.extend(v)
ALL_SYMBOLS = list(set(ALL_SYMBOLS))

print(f"股票池: {len(ALL_SYMBOLS)}只")
print(f"  高波动小盘: {len(STOCKS['high_vol'])}只")
print(f"  中波动中盘: {len(STOCKS['mid_vol'])}只")
print(f"  大盘蓝筹: {len(STOCKS['large_cap'])}只")
print(f"  低波动价值: {len(STOCKS['low_vol'])}只")

# 获取5分钟K线（2周数据）
end = datetime(2026, 6, 12, 23, 59)
start = end - timedelta(days=14)

stock_data = {}
stock_features = {}

print("\n获取数据中...")
for sym in ALL_SYMBOLS:
    try:
        req = StockBarsRequest(
            symbol_or_symbols=sym,
            timeframe=TimeFrame(5, TimeFrameUnit.Minute),
            start=start, end=end,
            feed=DataFeed.IEX,
        )
        bars = dc.get_stock_bars(req)
        bar_list = bars.data.get(sym, []) if hasattr(bars, 'data') else bars.get(sym, [])

        if len(bar_list) < 100:
            print(f"  {sym}: 数据不足({len(bar_list)}根), 跳过")
            continue

        stock_data[sym] = bar_list

        # 计算股票特征
        closes = [b.close for b in bar_list]
        highs = [b.high for b in bar_list]
        lows = [b.low for b in bar_list]
        vols = [b.volume for b in bar_list]

        avg_price = np.mean(closes)
        atr_pct = np.mean([(h-l)/c for h, l, c in zip(highs, lows, closes)]) * 100
        avg_vol = np.mean(vols)

        # 日内趋势强度（收盘价线性回归R²）
        daily_closes = closes[::78]  # 约78根5分钟K线/天
        if len(daily_closes) > 2:
            x = np.arange(len(daily_closes))
            slope, intercept = np.polyfit(x, daily_closes, 1)
            predicted = slope * x + intercept
            ss_res = np.sum((daily_closes - predicted) ** 2)
            ss_tot = np.sum((daily_closes - np.mean(daily_closes)) ** 2)
            trend_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        else:
            trend_r2 = 0

        # 分类
        for cat, syms in STOCKS.items():
            if sym in syms:
                category = cat
                break
        else:
            category = "unknown"

        stock_features[sym] = {
            "avg_price": avg_price,
            "atr_pct": atr_pct,
            "avg_vol": avg_vol,
            "trend_r2": trend_r2,
            "category": category,
            "bars": len(bar_list),
        }

        print(f"  {sym}: {len(bar_list)}根 | ${avg_price:.2f} | ATR%{atr_pct:.2f}% | 趋势R²{trend_r2:.3f} | {category}")
    except Exception as e:
        print(f"  {sym}: 失败 {e}")

print(f"\n成功获取: {len(stock_data)}只股票")

# 保存数据供后续使用
with open('/tmp/large_backtest_data.pkl', 'wb') as f:
    pickle.dump({"data": stock_data, "features": stock_features}, f)


# ============ 回测引擎 ============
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
        if std == 0:
            continue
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

    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl, 'reason': 'eod', 'direction': direction})

    return trades


def calc_metrics(trades):
    if not trades:
        return {"total": 0, "pnl": 0, "wr": 0, "pf": 0, "max_dd": 0, "calmar": 0}
    total = len(trades)
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    wr = len(wins) / total * 100
    pnl = sum(t['pnl_pct'] for t in trades)
    gp = sum(t['pnl_pct'] for t in wins) if wins else 0
    gl = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0
    pf = gp / gl if gl > 0 else 0
    cum = 0; peak = 0; max_dd = 0
    for t in trades:
        cum += t['pnl_pct']
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)
    calmar = pnl / max_dd if max_dd > 0 else 0
    return {"total": total, "pnl": pnl, "wr": wr, "pf": pf, "max_dd": max_dd, "calmar": calmar}


# ============ 参数矩阵 ============
PARAM_GRID = [
    {"lookback": 6,  "std": 1.0, "label": "LB6_S1.0"},
    {"lookback": 6,  "std": 1.5, "label": "LB6_S1.5"},
    {"lookback": 12, "std": 1.0, "label": "LB12_S1.0"},
    {"lookback": 12, "std": 1.5, "label": "LB12_S1.5"},
    {"lookback": 12, "std": 2.0, "label": "LB12_S2.0"},
    {"lookback": 24, "std": 1.5, "label": "LB24_S1.5"},
    {"lookback": 24, "std": 2.0, "label": "LB24_S2.0"},
    {"lookback": 48, "std": 1.5, "label": "LB48_S1.5"},
    {"lookback": 48, "std": 2.0, "label": "LB48_S2.0"},
]

STRATEGIES = {
    "A": {"signal": "momentum",  "exit": "fixed",    "name": "动量+固定止盈"},
    "B": {"signal": "reversion", "exit": "fixed",    "name": "回归+固定止盈"},
    "C": {"signal": "reversion", "exit": "trailing", "name": "回归+追踪止盈"},
    "D": {"signal": "momentum",  "exit": "trailing", "name": "动量+追踪止盈"},
}

STRATEGY_COLORS = {"A": "#E74C3C", "B": "#3498DB", "C": "#2ECC71", "D": "#F39C12"}

# ============ 大规模回测 ============
print("\n" + "=" * 90)
print("  大规模回测开始")
print(f"  {len(stock_data)}只股票 × {len(PARAM_GRID)}种参数 × 4种策略 = {len(stock_data)*len(PARAM_GRID)*4}次回测")
print("=" * 90)

# 结果存储: results[strat_key][sym][param_label] = trades
results = defaultdict(lambda: defaultdict(dict))

total_runs = len(stock_data) * len(PARAM_GRID) * 4
done = 0

for sym, bars in stock_data.items():
    for pg in PARAM_GRID:
        for sk, sv in STRATEGIES.items():
            t = backtest(bars, EQUITY, pg["lookback"], pg["std"], sv["signal"], sv["exit"])
            results[sk][sym][pg["label"]] = t
            done += 1

    if done % (len(PARAM_GRID) * 4 * 5) == 0:
        print(f"  进度: {done}/{total_runs} ({done/total_runs*100:.0f}%)")

print(f"  完成: {done}次回测")


# ============ 分析1：按股票分类找最佳策略 ============
print("\n" + "=" * 90)
print("  分析1：按股票分类找最佳策略（最优参数组合）")
print("=" * 90)

category_best = defaultdict(lambda: defaultdict(list))

for cat_name, cat_syms in STOCKS.items():
    cat_syms_in_data = [s for s in cat_syms if s in stock_data]
    if not cat_syms_in_data:
        continue

    print(f"\n  ── {cat_name} ({len(cat_syms_in_data)}只) ──")

    for sk, sv in STRATEGIES.items():
        # 找该策略在该分类下的最优参数
        best_pnl = -999
        best_param = ""
        best_metrics = None

        for pg in PARAM_GRID:
            all_trades = []
            for sym in cat_syms_in_data:
                all_trades.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_trades)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_param = pg["label"]
                best_metrics = m

        category_best[cat_name][sk] = {
            "param": best_param, "pnl": best_pnl,
            "wr": best_metrics["wr"], "pf": best_metrics["pf"],
            "total": best_metrics["total"],
        }
        print(f"    {sv['name']:<12} 最佳参数={best_param:>10} 累计{best_pnl:+7.2f}% 胜率{best_metrics['wr']:.0f}% 盈利因子{best_metrics['pf']:.2f} ({best_metrics['total']}笔)")

# ============ 分析2：按股票特征找分界线 ============
print("\n" + "=" * 90)
print("  分析2：按股票ATR%找策略分界线（最优参数）")
print("=" * 90)

# 按ATR%分桶
atr_buckets = {
    "ATR<2%": [],
    "ATR 2-3%": [],
    "ATR 3-4%": [],
    "ATR>4%": [],
}

for sym, feat in stock_features.items():
    atr = feat["atr_pct"]
    if atr < 2:
        atr_buckets["ATR<2%"].append(sym)
    elif atr < 3:
        atr_buckets["ATR 2-3%"].append(sym)
    elif atr < 4:
        atr_buckets["ATR 3-4%"].append(sym)
    else:
        atr_buckets["ATR>4%"].append(sym)

for bucket, syms in atr_buckets.items():
    if not syms:
        continue
    print(f"\n  ── {bucket} ({len(syms)}只) ──")

    for sk, sv in STRATEGIES.items():
        best_pnl = -999
        best_param = ""

        for pg in PARAM_GRID:
            all_trades = []
            for sym in syms:
                if sym in stock_data:
                    all_trades.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_trades)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_param = pg["label"]
                best_m = m

        print(f"    {sv['name']:<12} 最佳={best_param:>10} 累计{best_pnl:+7.2f}% 胜率{best_m['wr']:.0f}% PF{best_m['pf']:.2f}")

# ============ 分析3：按趋势强度分 ============
print("\n" + "=" * 90)
print("  分析3：按趋势强度(R²)找策略分界线")
print("=" * 90)

trend_buckets = {
    "趋势弱 R²<0.1": [],
    "趋势中 R²0.1-0.5": [],
    "趋势强 R²>0.5": [],
}

for sym, feat in stock_features.items():
    r2 = feat["trend_r2"]
    if r2 < 0.1:
        trend_buckets["趋势弱 R²<0.1"].append(sym)
    elif r2 < 0.5:
        trend_buckets["趋势中 R²0.1-0.5"].append(sym)
    else:
        trend_buckets["趋势强 R²>0.5"].append(sym)

for bucket, syms in trend_buckets.items():
    if not syms:
        continue
    print(f"\n  ── {bucket} ({len(syms)}只) ──")

    for sk, sv in STRATEGIES.items():
        best_pnl = -999
        best_param = ""

        for pg in PARAM_GRID:
            all_trades = []
            for sym in syms:
                if sym in stock_data:
                    all_trades.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_trades)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_param = pg["label"]
                best_m = m

        print(f"    {sv['name']:<12} 最佳={best_param:>10} 累计{best_pnl:+7.2f}% 胜率{best_m['wr']:.0f}% PF{best_m['pf']:.2f}")


# ============ 分析4：逐股最佳策略+参数 ============
print("\n" + "=" * 90)
print("  分析4：逐股最佳策略和参数")
print("=" * 90)
print(f"\n  {'股票':<6} {'价格':>7} {'ATR%':>6} {'趋势R²':>7} {'分类':<10} {'最佳策略':<12} {'最佳参数':>10} {'收益':>8}")
print(f"  {'─'*6} {'─'*7} {'─'*6} {'─'*7} {'─'*10} {'─'*12} {'─'*10} {'─'*8}")

stock_best = {}
for sym in sorted(stock_data.keys()):
    feat = stock_features[sym]
    best_pnl = -999
    best_sk = ""
    best_pg = ""

    for sk in STRATEGIES:
        for pg in PARAM_GRID:
            t = results[sk][sym][pg["label"]]
            pnl = sum(x['pnl_pct'] for x in t)
            if pnl > best_pnl:
                best_pnl = pnl
                best_sk = sk
                best_pg = pg["label"]

    stock_best[sym] = {"strategy": best_sk, "param": best_pg, "pnl": best_pnl}
    cat = feat["category"]
    cat_cn = {"high_vol": "高波动小盘", "mid_vol": "中波动中盘", "large_cap": "大盘蓝筹", "low_vol": "低波动价值"}.get(cat, cat)
    print(f"  {sym:<6} ${feat['avg_price']:>6.1f} {feat['atr_pct']:>5.2f}% {feat['trend_r2']:>7.3f} {cat_cn:<10} {STRATEGIES[best_sk]['name']:<12} {best_pg:>10} {best_pnl:>+7.2f}%")


# ============ 图1：按分类的四策略对比 ============
fig = plt.figure(figsize=(22, 16))
gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

cat_names_cn = {"high_vol": "高波动小盘", "mid_vol": "中波动中盘", "large_cap": "大盘蓝筹", "low_vol": "低波动价值"}

for idx, (cat, cat_syms) in enumerate(STOCKS.items()):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])
    cat_syms_in = [s for s in cat_syms if s in stock_data]
    if not cat_syms_in:
        continue

    x = np.arange(len(cat_syms_in))
    width = 0.2

    for si, (sk, sv) in enumerate(STRATEGIES.items()):
        # 每只股票用最优参数
        pnls = []
        for sym in cat_syms_in:
            best_p = -999
            for pg in PARAM_GRID:
                t = results[sk][sym][pg["label"]]
                p = sum(x['pnl_pct'] for x in t)
                best_p = max(best_p, p)
            pnls.append(best_p)

        ax.bar(x + si * width, pnls, width, color=STRATEGY_COLORS[sk],
               label=sv["name"], alpha=0.85, edgecolor='white', linewidth=0.3)

    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(cat_syms_in, fontsize=8, rotation=45, ha='right')
    ax.set_title(f'{cat_names_cn.get(cat, cat)}', fontsize=13, fontweight='bold')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2, axis='y')

fig.suptitle('按股票分类 — 四策略最优参数收益对比', fontsize=16, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/large_scale_by_category.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("\n  已保存: /tmp/large_scale_by_category.png")


# ============ 图2：按ATR%的四策略对比 ============
fig, axes = plt.subplots(1, 4, figsize=(22, 6), sharey=True)

for idx, (bucket, syms) in enumerate(atr_buckets.items()):
    ax = axes[idx]
    if not syms:
        continue

    strat_pnls = {}
    for sk, sv in STRATEGIES.items():
        best_pnl = -999
        for pg in PARAM_GRID:
            all_t = []
            for sym in syms:
                if sym in stock_data:
                    all_t.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_t)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_m = m
        strat_pnls[sk] = best_pnl

    bars = ax.bar(range(4), [strat_pnls[k] for k in "ABCD"],
                  color=[STRATEGY_COLORS[k] for k in "ABCD"], alpha=0.85)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["A", "B", "C", "D"], fontsize=11)
    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_title(f'{bucket}\n({len(syms)}只)', fontsize=11, fontweight='bold')
    ax.set_ylabel('累计收益 (%)')
    for bar, val in zip(bars, [strat_pnls[k] for k in "ABCD"]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + (1 if bar.get_height() >= 0 else -2),
                f'{val:+.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')

fig.suptitle('按ATR%分桶 — 四策略最优收益', fontsize=15, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/large_scale_by_atr.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/large_scale_by_atr.png")


# ============ 图3：按趋势强度 + 散点图 ============
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 8))

# 左：按趋势桶
for idx, (bucket, syms) in enumerate(trend_buckets.items()):
    if not syms:
        continue
    strat_pnls = {}
    for sk in STRATEGIES:
        best_pnl = -999
        for pg in PARAM_GRID:
            all_t = []
            for sym in syms:
                if sym in stock_data:
                    all_t.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_t)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
        strat_pnls[sk] = best_pnl

    x_pos = idx * 5 + np.arange(4)
    ax1.bar(x_pos, [strat_pnls[k] for k in "ABCD"],
            color=[STRATEGY_COLORS[k] for k in "ABCD"], alpha=0.85, width=0.8)
    ax1.text(idx * 5 + 1.5, max(strat_pnls.values()) * 0.1, bucket,
             ha='center', fontsize=9, fontweight='bold')

ax1.axhline(y=0, color='gray', linewidth=0.8)
ax1.set_xticks([])
ax1.set_title('按趋势强度 — 四策略对比', fontsize=13, fontweight='bold')
ax1.set_ylabel('累计收益 (%)')
ax1.grid(True, alpha=0.2, axis='y')

# 右：散点图 ATR% vs 最优策略
for sym in stock_data:
    feat = stock_features[sym]
    atr = feat["atr_pct"]
    r2 = feat["trend_r2"]
    best = stock_best[sym]
    sk = best["strategy"]
    ax2.scatter(atr, r2, s=100, color=STRATEGY_COLORS[sk], alpha=0.7, edgecolors='black', linewidths=0.5)
    ax2.annotate(sym, (atr, r2), fontsize=7, ha='center', va='bottom')

# 图例
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=STRATEGY_COLORS[k], label=STRATEGIES[k]["name"]) for k in "ABCD"]
ax2.legend(handles=legend_elements, fontsize=10)
ax2.set_xlabel('ATR% (日内振幅率)', fontsize=11)
ax2.set_ylabel('趋势强度 R²', fontsize=11)
ax2.set_title('股票特征 → 最优策略映射', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.2)

fig.suptitle('策略选择指南 — 按股票特征', fontsize=16, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/large_scale_scatter.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/large_scale_scatter.png")


# ============ 图4：参数热力图（每策略最佳参数分布） ============
fig, axes = plt.subplots(2, 2, figsize=(20, 14))
axes = axes.flatten()

for idx, (sk, sv) in enumerate(STRATEGIES.items()):
    ax = axes[idx]

    # 对每只股票，找到该策略的最优参数
    param_rank = defaultdict(int)
    param_pnl = defaultdict(list)

    for sym in stock_data:
        best_p = -999
        best_pg = ""
        for pg in PARAM_GRID:
            t = results[sk][sym][pg["label"]]
            p = sum(x['pnl_pct'] for x in t)
            if p > best_p:
                best_p = p
                best_pg = pg["label"]
        param_rank[best_pg] += 1
        param_pnl[best_pg].append(best_p)

    labels = [pg["label"] for pg in PARAM_GRID]
    counts = [param_rank.get(l, 0) for l in labels]
    avg_pnls = [np.mean(param_pnl[l]) if param_pnl.get(l) else 0 for l in labels]

    x = np.arange(len(labels))
    bars = ax.bar(x, counts, 0.6, color=STRATEGY_COLORS[sk], alpha=0.85, edgecolor='white')
    for bar, cnt, avg_p in zip(bars, counts, avg_pnls):
        if cnt > 0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                    f'{cnt}只\n{avg_p:+.1f}%', ha='center', va='bottom', fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=45, ha='right')
    ax.set_title(f'{sv["name"]} — 最优参数分布', fontsize=12, fontweight='bold', color=STRATEGY_COLORS[sk])
    ax.set_ylabel('最优次数')
    ax.grid(True, alpha=0.2, axis='y')

fig.suptitle('各策略最优参数分布（每只股票选收益最高的参数）', fontsize=15, fontweight='bold')
plt.tight_layout()
fig.savefig('/tmp/large_scale_params.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/large_scale_params.png")


# ============ 图5：综合结论 ============
fig, ax = plt.subplots(figsize=(22, 12))
ax.axis('off')

# 构建结论表格
table_data = []
headers = ["分类/特征", "最佳策略", "最佳参数", "典型股票"]

for cat, cat_cn in [("high_vol", "高波动小盘"), ("mid_vol", "中波动中盘"), ("large_cap", "大盘蓝筹"), ("low_vol", "低波动价值")]:
    syms = [s for s in STOCKS[cat] if s in stock_data]
    if not syms:
        continue
    # 找该分类的最佳策略
    best_sk = ""
    best_pnl = -999
    best_pg = ""
    for sk in STRATEGIES:
        for pg in PARAM_GRID:
            all_t = []
            for sym in syms:
                all_t.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_t)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_sk = sk
                best_pg = pg["label"]

    table_data.append([cat_cn, STRATEGIES[best_sk]["name"], best_pg, ", ".join(syms[:4])])

for bucket in ["ATR<2%", "ATR 2-3%", "ATR 3-4%", "ATR>4%"]:
    syms = atr_buckets.get(bucket, [])
    if not syms:
        continue
    best_sk = ""
    best_pnl = -999
    best_pg = ""
    for sk in STRATEGIES:
        for pg in PARAM_GRID:
            all_t = []
            for sym in syms:
                if sym in stock_data:
                    all_t.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_t)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_sk = sk
                best_pg = pg["label"]
    table_data.append([f"振幅{bucket}", STRATEGIES[best_sk]["name"], best_pg, ", ".join(syms[:4])])

for bucket in ["趋势弱 R²<0.1", "趋势中 R²0.1-0.5", "趋势强 R²>0.5"]:
    syms = trend_buckets.get(bucket, [])
    if not syms:
        continue
    best_sk = ""
    best_pnl = -999
    best_pg = ""
    for sk in STRATEGIES:
        for pg in PARAM_GRID:
            all_t = []
            for sym in syms:
                if sym in stock_data:
                    all_t.extend(results[sk][sym][pg["label"]])
            m = calc_metrics(all_t)
            if m["pnl"] > best_pnl:
                best_pnl = m["pnl"]
                best_sk = sk
                best_pg = pg["label"]
    table_data.append([bucket, STRATEGIES[best_sk]["name"], best_pg, ", ".join(syms[:4])])

table = ax.table(cellText=table_data, colLabels=headers, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

# 标题行
for j in range(len(headers)):
    table[0, j].set_facecolor('#2C3E50')
    table[0, j].set_text_props(color='white', fontweight='bold')

# 策略列着色
for i in range(1, len(table_data)+1):
    sk_name = table_data[i-1][1]
    for sk, color in STRATEGY_COLORS.items():
        if STRATEGIES[sk]["name"] == sk_name:
            table[i, 1].set_facecolor(color)
            table[i, 1].set_text_props(color='white', fontweight='bold')

ax.set_title('策略选择指南 — 每种场景的最佳策略和参数', fontsize=16, fontweight='bold', pad=20)
fig.savefig('/tmp/large_scale_conclusion.png', dpi=150, bbox_inches='tight')
plt.close(fig)
print("  已保存: /tmp/large_scale_conclusion.png")


print("\n全部完成！")
