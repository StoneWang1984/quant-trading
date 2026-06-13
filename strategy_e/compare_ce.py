"""
策略E vs 策略C 对比回测
策略E: 动量突破 + EMA趋势过滤 + 成交量确认 + ATR调整止损
策略C: 均值回归 + 追踪止盈 + 自适应止损（同策略E止损参数）
同一股票池、同一数据、同一初始资金
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from strategy_e.config import API_KEY, SECRET_KEY, LARGE_CAP_MOMENTUM

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

EQUITY = 100000.0


def load_data():
    try:
        with open('/tmp/strategy_e_data.pkl', 'rb') as f:
            data = pickle.load(f)
        if len(data) >= 15:
            print(f"加载缓存: {len(data)}只股票")
            return data
    except Exception:
        pass

    dc = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)
    end = datetime.now()
    start = end - timedelta(days=28)
    stock_data = {}
    for sym in LARGE_CAP_MOMENTUM:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=sym,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=start, end=end,
                feed=DataFeed.IEX,
            )
            bars = dc.get_stock_bars(req)
            bar_list = list(bars.data.get(sym, [])) if hasattr(bars, 'data') else list(bars.get(sym, []))
            if len(bar_list) >= 200:
                stock_data[sym] = bar_list
        except Exception:
            pass
    return stock_data


def compute_ema_series(closes, period):
    ema = np.zeros(len(closes))
    ema[0] = closes[0]
    k = 2 / (period + 1)
    for i in range(1, len(closes)):
        ema[i] = closes[i] * k + ema[i-1] * (1 - k)
    return ema


def backtest(bar_list, equity, params, compound=True):
    """
    通用回测引擎
    params:
      signal_mode: "momentum" 或 "reversion"
      use_ema: 是否启用EMA趋势过滤
      use_vol: 是否启用成交量确认
      其余止损/止盈参数
    """
    lookback = params["lookback"]
    std_mult = params["std_mult"]
    signal_mode = params["signal_mode"]
    use_ema = params.get("use_ema", False)
    use_vol = params.get("use_vol", False)
    ema_period = params.get("ema_period", 60)
    ema_slope_min = params.get("ema_slope_min", 0.0001)
    min_vol_ratio = params.get("min_volume_ratio", 1.2)
    sl_base = params["sl_base"]
    sl_dev_coeff = params["sl_deviation_coeff"]
    sl_atr_coeff = params.get("sl_atr_coeff", 0.3)
    sl_min = params["sl_min"]
    sl_max = params["sl_max"]
    trail_act = params["trailing_activation"]
    trail_draw = params["trailing_drawback"]
    tp_pct = params["take_profit"]
    pos_size = params["position_size"]

    closes_all = [b.close for b in bar_list]
    ema_series = compute_ema_series(closes_all, ema_period)

    min_start = max(lookback, ema_period + 5)

    trades = []
    position = None
    running_equity = equity

    for i in range(min_start, len(bar_list)):
        window = bar_list[i-lookback:i]
        w_closes = [b.close for b in window]
        w_highs = [b.high for b in window]
        w_lows = [b.low for b in window]
        w_vols = [b.volume for b in window]

        typical = [(h + l + c) / 3 for h, l, c in zip(w_highs, w_lows, w_closes)]
        total_vp = sum(t * v for t, v in zip(typical, w_vols))
        total_vol = sum(w_vols)
        vwap = total_vp / total_vol if total_vol > 0 else np.mean(w_closes)
        std = np.std(w_closes)
        if std == 0:
            continue
        upper = vwap + std_mult * std
        lower = vwap - std_mult * std

        price = bar_list[i].close
        low_px = bar_list[i].low
        high_px = bar_list[i].high
        atr_pct = (bar_list[i].high - bar_list[i].low) / bar_list[i].close if bar_list[i].close > 0 else 0

        # EMA
        ema_val = ema_series[i]
        ema_5ago = ema_series[i - 5] if i >= 5 else ema_val
        ema_slope = (ema_val - ema_5ago) / ema_5ago if ema_5ago > 0 else 0

        # 成交量
        avg_vol = np.mean(w_vols) if w_vols else 1
        vol_ratio = bar_list[i].volume / avg_vol if avg_vol > 0 else 1

        # === 持仓管理 ===
        if position:
            entry = position['entry_price']
            direction = position['direction']

            if direction == 'LONG':
                position['highest'] = max(position.get('highest', entry), high_px)
                best_pct = (position['highest'] - entry) / entry
            else:
                position['lowest'] = min(position.get('lowest', entry), low_px)
                best_pct = (entry - position['lowest']) / entry

            # 自适应止损
            deviation = abs(price - vwap) / vwap if vwap > 0 else 0
            sl_pct = min(max(sl_base + deviation * sl_dev_coeff + atr_pct * sl_atr_coeff, sl_min), sl_max)

            # 止损
            if direction == 'LONG' and low_px <= entry * (1 - sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction,
                               'sl_pct': sl_pct * 100, 'deviation': deviation * 100, 'atr_pct': atr_pct * 100})
                if compound:
                    running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction,
                               'sl_pct': sl_pct * 100, 'deviation': deviation * 100, 'atr_pct': atr_pct * 100})
                if compound:
                    running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; continue

            # 追踪止盈
            if position and best_pct >= trail_act:
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= trail_draw:
                        pnl_pct = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        if compound:
                            running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; continue
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= trail_draw:
                        pnl_pct = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        if compound:
                            running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; continue

            # 固定止盈
            if position:
                if direction == 'LONG' and high_px >= entry * (1 + tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    if compound:
                        running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; continue
                elif direction == 'SHORT' and low_px <= entry * (1 - tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    if compound:
                        running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; continue

        # === 入场 ===
        if position is None:
            breakout = None
            if price > upper:
                breakout = "ABOVE"
            elif price < lower:
                breakout = "BELOW"

            if not breakout:
                continue

            # 信号方向
            if signal_mode == "momentum":
                # 动量: 突破上轨做多, 突破下轨做空
                direction = "LONG" if breakout == "ABOVE" else "SHORT"
            else:
                # 均值回归: 突破上轨做空, 突破下轨做多
                direction = "SHORT" if breakout == "ABOVE" else "LONG"

            # EMA过滤（动量模式：顺势过滤；回归模式：逆势不做过滤更合理，但也可选）
            if use_ema:
                if direction == "LONG" and (price <= ema_val or ema_slope <= ema_slope_min):
                    direction = None
                elif direction == "SHORT" and (price >= ema_val or ema_slope >= -ema_slope_min):
                    direction = None

            # 成交量确认
            if use_vol and direction and vol_ratio < min_vol_ratio:
                direction = None

            if direction:
                cur_equity = running_equity if compound else equity
                qty = int(cur_equity * pos_size / price) if price > 0 else 0
                if qty > 0:
                    position = {'entry_price': price, 'direction': direction, 'qty': qty}

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl_pct, 'reason': 'eod', 'direction': direction})
        if compound:
            running_equity += running_equity * pos_size * pnl_pct / 100

    return trades, running_equity


def calc_metrics(trades):
    if not trades:
        return {"total": 0, "pnl": 0, "wr": 0, "pf": 0, "max_dd": 0, "avg_win": 0, "avg_loss": 0, "reasons": {}}
    total = len(trades)
    wins = [t for t in trades if t['pnl_pct'] > 0]
    losses = [t for t in trades if t['pnl_pct'] <= 0]
    wr = len(wins) / total * 100
    pnl = sum(t['pnl_pct'] for t in trades)
    gp = sum(t['pnl_pct'] for t in wins) if wins else 0
    gl = abs(sum(t['pnl_pct'] for t in losses)) if losses else 0
    pf = gp / gl if gl > 0 else 999
    avg_w = np.mean([t['pnl_pct'] for t in wins]) if wins else 0
    avg_l = np.mean([t['pnl_pct'] for t in losses]) if losses else 0

    cum = 0; peak = 0; max_dd = 0
    for t in trades:
        cum += t['pnl_pct']
        peak = max(peak, cum)
        max_dd = max(max_dd, peak - cum)

    reasons = {}
    for t in trades:
        reasons[t['reason']] = reasons.get(t['reason'], 0) + 1

    return {"total": total, "pnl": pnl, "wr": wr, "pf": pf,
            "max_dd": max_dd, "avg_win": avg_w, "avg_loss": avg_l, "reasons": reasons}


# ============ 对比配置 ============
STRATEGIES = {
    "E-动量+EMA+量": {
        "signal_mode": "momentum",
        "use_ema": True, "use_vol": True,
        "lookback": 36, "std_mult": 1.75, "ema_period": 80,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#F39C12",
    },
    "C-回归+追踪+自适应": {
        "signal_mode": "reversion",
        "use_ema": False, "use_vol": False,
        "lookback": 36, "std_mult": 1.75,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#3498DB",
    },
    "C2-回归+EMA+量": {
        "signal_mode": "reversion",
        "use_ema": True, "use_vol": True,
        "lookback": 36, "std_mult": 1.75, "ema_period": 80,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#2ECC71",
    },
    "D-动量(D参数)": {
        "signal_mode": "momentum",
        "use_ema": False, "use_vol": False,
        "lookback": 12, "std_mult": 2.0,
        "sl_base": 0.015, "sl_deviation_coeff": 0.8, "sl_atr_coeff": 0.0,
        "sl_min": 0.012, "sl_max": 0.030,
        "trailing_activation": 0.025, "trailing_drawback": 0.015,
        "take_profit": 0.04, "position_size": 0.15,
        "color": "#E74C3C",
    },
}


if __name__ == "__main__":
    stock_data = load_data()
    print(f"股票数: {len(stock_data)}\n")

    # ============ 1. 总体对比 ============
    print("=" * 100)
    print("  策略E vs 策略C vs 原策略D — 大盘股回测对比（复利模式）")
    print("=" * 100)

    all_results = {}

    for name, params in STRATEGIES.items():
        all_trades = []
        final_equities = {}
        per_stock = {}

        for sym, bars in stock_data.items():
            trades, final_eq = backtest(bars, EQUITY, params, compound=True)
            all_trades.extend(trades)
            per_stock[sym] = trades
            final_equities[sym] = final_eq

        m = calc_metrics(all_trades)

        # 计算总复利权益
        total_pnl_pct = 0
        for sym, bars in stock_data.items():
            trades, _ = backtest(bars, EQUITY, params, compound=True)
            total_pnl_pct += sum(t['pnl_pct'] for t in trades) * params['position_size']

        avg_final = np.mean(list(final_equities.values()))

        all_results[name] = {
            "trades": all_trades,
            "metrics": m,
            "per_stock": per_stock,
            "final_equities": final_equities,
            "params": params,
        }

        print(f"\n  ── {name} ──")
        print(f"  总交易: {m['total']}笔 | 胜率: {m['wr']:.1f}% | PF: {m['pf']:.2f}")
        print(f"  累计收益: {m['pnl']:+.2f}% | 最大回撤: {m['max_dd']:.2f}%")
        print(f"  平均赢: {m['avg_win']:+.2f}% | 平均亏: {m['avg_loss']:+.2f}%")
        print(f"  出场分布: {m['reasons']}")
        print(f"  平均最终权益: ${avg_final:,.2f}")

    # ============ 2. 逐股对比 ============
    print("\n" + "=" * 100)
    print("  逐股收益对比 (%)")
    print("=" * 100)

    header = f"  {'股票':6s}"
    for name in STRATEGIES:
        header += f" | {name[:12]:12s}"
    print(header)
    print("  " + "-" * (6 + 15 * len(STRATEGIES)))

    for sym in sorted(stock_data.keys()):
        row = f"  {sym:6s}"
        for name in STRATEGIES:
            trades = all_results[name]["per_stock"].get(sym, [])
            pnl = sum(t['pnl_pct'] for t in trades)
            row += f" | {pnl:+7.2f}%    "
        print(row)

    # ============ 3. 多/空分析 ============
    print("\n" + "=" * 100)
    print("  多/空分析")
    print("=" * 100)

    for name in STRATEGIES:
        trades = all_results[name]["trades"]
        long_t = [t for t in trades if t['direction'] == 'LONG']
        short_t = [t for t in trades if t['direction'] == 'SHORT']
        long_pnl = sum(t['pnl_pct'] for t in long_t)
        short_pnl = sum(t['pnl_pct'] for t in short_t)
        print(f"  {name:20s} | 做多: {len(long_t):3}笔 {long_pnl:+7.2f}% | 做空: {len(short_t):3}笔 {short_pnl:+7.2f}%")

    # ============ 4. 可视化 ============
    fig, axes = plt.subplots(2, 2, figsize=(24, 14))

    # 4a. 总体指标对比
    ax = axes[0][0]
    names = list(STRATEGIES.keys())
    pnls = [all_results[n]["metrics"]["pnl"] for n in names]
    colors = [STRATEGIES[n]["color"] for n in names]
    x = np.arange(len(names))
    bars = ax.bar(x, pnls, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, pnl in zip(bars, pnls):
        y_pos = bar.get_height() + (1 if bar.get_height() >= 0 else -2)
        ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{pnl:+.1f}%', ha='center',
                va='bottom' if bar.get_height() >= 0 else 'top',
                fontsize=10, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([n[:10] for n in names], fontsize=9)
    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_title('累计收益对比 (%)', fontsize=12, fontweight='bold')
    ax.set_ylabel('累计收益 (%)')
    ax.grid(True, alpha=0.2, axis='y')

    # 4b. 胜率 & PF
    ax = axes[0][1]
    wrs = [all_results[n]["metrics"]["wr"] for n in names]
    pfs = [all_results[n]["metrics"]["pf"] for n in names]
    x2 = np.arange(len(names))
    width = 0.35
    ax.bar(x2 - width/2, wrs, width, color='#3498DB', alpha=0.85, label='胜率%')
    ax2 = ax.twinx()
    ax2.bar(x2 + width/2, pfs, width, color='#E74C3C', alpha=0.85, label='PF')
    ax.set_xticks(x2)
    ax.set_xticklabels([n[:10] for n in names], fontsize=9)
    ax.set_ylabel('胜率 (%)', color='#3498DB')
    ax2.set_ylabel('PF', color='#E74C3C')
    ax.set_title('胜率 vs PF', fontsize=12, fontweight='bold')
    for i, (wr, pf) in enumerate(zip(wrs, pfs)):
        ax.text(i - width/2, wr + 1, f'{wr:.0f}%', ha='center', fontsize=9, fontweight='bold', color='#3498DB')
        ax2.text(i + width/2, pf + 0.02, f'{pf:.2f}', ha='center', fontsize=9, fontweight='bold', color='#E74C3C')

    # 4c. 逐股收益热力图
    ax = axes[1][0]
    syms = sorted(stock_data.keys())
    data_matrix = []
    for name in names:
        row = []
        for sym in syms:
            trades = all_results[name]["per_stock"].get(sym, [])
            row.append(sum(t['pnl_pct'] for t in trades))
        data_matrix.append(row)
    data_matrix = np.array(data_matrix)

    im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto')
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n[:12] for n in names], fontsize=9)
    ax.set_xticks(range(len(syms)))
    ax.set_xticklabels(syms, fontsize=9, rotation=45, ha='right')
    for i in range(len(names)):
        for j in range(len(syms)):
            val = data_matrix[i, j]
            color = 'white' if abs(val) > 10 else 'black'
            ax.text(j, i, f'{val:+.0f}', ha='center', va='center', fontsize=7, color=color)
    ax.set_title('逐股收益热力图 (%)', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 4d. 盈亏分布
    ax = axes[1][1]
    for name in names:
        trades = all_results[name]["trades"]
        pnls_list = [t['pnl_pct'] for t in trades]
        if pnls_list:
            cum = np.cumsum(pnls_list)
            ax.plot(range(1, len(cum)+1), cum, linewidth=1.5,
                    color=STRATEGIES[name]["color"], label=f'{name[:10]} ({cum[-1]:+.1f}%)', alpha=0.85)
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title('累计收益曲线', fontsize=12, fontweight='bold')
    ax.set_xlabel('交易序号')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    fig.suptitle('策略E(动量) vs 策略C(均值回归) vs 策略D(原版) — 大盘股对比', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/tmp/strategy_e_vs_c.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存: /tmp/strategy_e_vs_c.png")
