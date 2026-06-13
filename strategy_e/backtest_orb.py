"""
ORB（开盘区间突破）策略回测 — 大盘股
逻辑:
  1. 9:30-9:35 取开盘5分钟高低点（Opening Range）
  2. 突破OR高点 → BUY; 跌破OR低点 → SELL
  3. ATR调整止损 + 追踪止盈
  4. 加入成交量确认变体

对比:
  - ORB纯版
  - ORB+成交量确认
  - ORB+VWAP方向确认
  - 策略E（参照）
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from strategy_e.config import API_KEY, SECRET_KEY, LARGE_CAP_MOMENTUM

ET = ZoneInfo("America/New_York")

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


def split_by_day(bar_list):
    """按交易日分割K线"""
    days = defaultdict(list)
    for bar in bar_list:
        ts = bar.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ET)
        day = ts.date()
        days[day].append(bar)
    return dict(days)


def compute_vwap(bars):
    """计算给定K线的VWAP"""
    total_vp = 0
    total_vol = 0
    for b in bars:
        tp = (b.high + b.low + b.close) / 3
        total_vp += tp * b.volume
        total_vol += b.volume
    return total_vp / total_vol if total_vol > 0 else bars[-1].close


def backtest_orb(day_bars_dict, equity, params, compound=True):
    """
    ORB回测
    params:
      or_minutes: 开盘区间K线数（1=5分钟, 2=10分钟, 3=15分钟）
      use_vol: 成交量确认
      use_vwap: VWAP方向确认（做多需price>VWAP, 做空需price<VWAP）
      止损/止盈参数同策略E
    """
    or_bars = params.get("or_bars", 1)  # 开盘区间K线数
    use_vol = params.get("use_vol", False)
    use_vwap = params.get("use_vwap", False)
    sl_base = params["sl_base"]
    sl_dev_coeff = params["sl_deviation_coeff"]
    sl_atr_coeff = params.get("sl_atr_coeff", 0.3)
    sl_min = params["sl_min"]
    sl_max = params["sl_max"]
    trail_act = params["trailing_activation"]
    trail_draw = params["trailing_drawback"]
    tp_pct = params["take_profit"]
    pos_size = params["position_size"]
    min_or_range_pct = params.get("min_or_range_pct", 0.002)  # OR区间至少0.2%
    max_or_range_pct = params.get("max_or_range_pct", 0.03)   # OR区间最大3%

    trades = []
    running_equity = equity

    for day, bars in sorted(day_bars_dict.items()):
        if len(bars) < or_bars + 5:
            continue

        # 开盘区间
        or_high = max(b.high for b in bars[:or_bars])
        or_low = min(b.low for b in bars[:or_bars])
        or_mid = (or_high + or_low) / 2
        or_range_pct = (or_high - or_low) / or_mid if or_mid > 0 else 0

        # 过滤：区间太小（噪音）或太大（已剧烈波动）
        if or_range_pct < min_or_range_pct or or_range_pct > max_or_range_pct:
            continue

        # 日内VWAP（用于方向确认和止损）
        day_vwap = compute_vwap(bars)
        day_avg_vol = np.mean([b.volume for b in bars])

        position = None
        or_breakout = False

        for i in range(or_bars, len(bars)):
            bar = bars[i]
            price = bar.close
            high_px = bar.high
            low_px = bar.low
            atr_pct = (bar.high - bar.low) / bar.close if bar.close > 0 else 0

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
                deviation = abs(price - day_vwap) / day_vwap if day_vwap > 0 else 0
                sl_pct = min(max(sl_base + deviation * sl_dev_coeff + atr_pct * sl_atr_coeff, sl_min), sl_max)

                # 止损
                if direction == 'LONG' and low_px <= entry * (1 - sl_pct):
                    pnl_pct = -sl_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction,
                                   'day': str(day), 'symbol': position.get('symbol', '')})
                    if compound:
                        running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; continue
                elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                    pnl_pct = -sl_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction,
                                   'day': str(day), 'symbol': position.get('symbol', '')})
                    if compound:
                        running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; continue

                # 追踪止盈
                if position and best_pct >= trail_act:
                    if direction == 'LONG':
                        drawback = (position['highest'] - price) / position['highest']
                        if drawback >= trail_draw:
                            pnl_pct = (price - entry) / entry * 100
                            trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction,
                                           'day': str(day), 'symbol': position.get('symbol', '')})
                            if compound:
                                running_equity += running_equity * pos_size * pnl_pct / 100
                            position = None; continue
                    else:
                        drawback = (price - position['lowest']) / position['lowest']
                        if drawback >= trail_draw:
                            pnl_pct = (entry - price) / entry * 100
                            trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction,
                                           'day': str(day), 'symbol': position.get('symbol', '')})
                            if compound:
                                running_equity += running_equity * pos_size * pnl_pct / 100
                            position = None; continue

                # 固定止盈
                if position:
                    if direction == 'LONG' and high_px >= entry * (1 + tp_pct):
                        pnl_pct = tp_pct * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction,
                                       'day': str(day), 'symbol': position.get('symbol', '')})
                        if compound:
                            running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; continue
                    elif direction == 'SHORT' and low_px <= entry * (1 - tp_pct):
                        pnl_pct = tp_pct * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction,
                                       'day': str(day), 'symbol': position.get('symbol', '')})
                        if compound:
                            running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; continue

            # === 入场 ===
            if position is None and not or_breakout:
                breakout = None
                if price > or_high:
                    breakout = "LONG"
                elif price < or_low:
                    breakout = "SHORT"

                if breakout:
                    # 成交量确认
                    if use_vol and bar.volume < day_avg_vol * 1.0:
                        breakout = None

                    # VWAP方向确认
                    if use_vwap and breakout:
                        if breakout == "LONG" and price < day_vwap:
                            breakout = None
                        elif breakout == "SHORT" and price > day_vwap:
                            breakout = None

                    if breakout:
                        cur_equity = running_equity if compound else equity
                        qty = int(cur_equity * pos_size / price) if price > 0 else 0
                        if qty > 0:
                            position = {
                                'entry_price': price, 'direction': breakout,
                                'qty': qty, 'symbol': '', 'or_high': or_high, 'or_low': or_low
                            }
                        or_breakout = True

        # 日终平仓
        if position:
            entry = position['entry_price']
            price = bars[-1].close
            direction = position['direction']
            pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
            trades.append({'pnl_pct': pnl_pct, 'reason': 'eod', 'direction': direction,
                           'day': str(day), 'symbol': position.get('symbol', '')})
            if compound:
                running_equity += running_equity * pos_size * pnl_pct / 100

    return trades, running_equity


def backtest_e_reference(day_bars_dict, equity, compound=True):
    """策略E参照"""
    params = {
        "lookback": 36, "std_mult": 1.75, "ema_period": 80,
        "ema_slope_min": 0.0001, "min_volume_ratio": 1.2,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "use_ema_filter": True, "use_volume_filter": True,
    }

    # 直接用strategy_e.backtest的逻辑（简化版）
    from strategy_e.backtest import backtest as e_backtest
    # 把day_bars_dict的所有bars合并
    all_bars = []
    for day in sorted(day_bars_dict.keys()):
        all_bars.extend(day_bars_dict[day])
    return e_backtest(all_bars, equity, params, compound=compound)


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


STRATEGIES = {
    "ORB-5min": {
        "or_bars": 1, "use_vol": False, "use_vwap": False,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#9B59B6",
    },
    "ORB-15min": {
        "or_bars": 3, "use_vol": False, "use_vwap": False,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#8E44AD",
    },
    "ORB+VWAP": {
        "or_bars": 1, "use_vol": False, "use_vwap": True,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#2980B9",
    },
    "ORB+量+VWAP": {
        "or_bars": 1, "use_vol": True, "use_vwap": True,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#27AE60",
    },
}


if __name__ == "__main__":
    stock_data = load_data()
    print(f"股票数: {len(stock_data)}\n")

    # 按股票逐个回测
    print("=" * 100)
    print("  ORB策略回测 — 大盘股开盘区间突破")
    print("=" * 100)

    all_results = {}
    e_results = {}

    for name, params in STRATEGIES.items():
        all_trades = []
        per_stock = {}

        for sym, bars in stock_data.items():
            day_bars = split_by_day(bars)
            # 给每个trade标记symbol
            trades, final_eq = backtest_orb(day_bars, EQUITY, params, compound=True)
            for t in trades:
                t['symbol'] = sym
            all_trades.extend(trades)
            per_stock[sym] = trades

        m = calc_metrics(all_trades)
        all_results[name] = {"trades": all_trades, "metrics": m, "per_stock": per_stock, "params": params}

        print(f"\n  ── {name} ──")
        print(f"  总交易: {m['total']}笔 | 胜率: {m['wr']:.1f}% | PF: {m['pf']:.2f}")
        print(f"  累计收益: {m['pnl']:+.2f}% | 最大回撤: {m['max_dd']:.2f}%")
        print(f"  平均赢: {m['avg_win']:+.2f}% | 平均亏: {m['avg_loss']:+.2f}%")
        print(f"  出场分布: {m['reasons']}")

    # 策略E参照
    print(f"\n  ── 策略E（参照） ──")
    e_all_trades = []
    e_per_stock = {}
    for sym, bars in stock_data.items():
        trades = backtest_e_reference(split_by_day(bars), EQUITY, compound=True)
        for t in trades:
            t['symbol'] = sym
        e_all_trades.extend(trades)
        e_per_stock[sym] = trades
    m = calc_metrics(e_all_trades)
    e_results = {"trades": e_all_trades, "metrics": m, "per_stock": e_per_stock}
    print(f"  总交易: {m['total']}笔 | 胜率: {m['wr']:.1f}% | PF: {m['pf']:.2f}")
    print(f"  累计收益: {m['pnl']:+.2f}% | 最大回撤: {m['max_dd']:.2f}%")
    print(f"  平均赢: {m['avg_win']:+.2f}% | 平均亏: {m['avg_loss']:+.2f}%")
    print(f"  出场分布: {m['reasons']}")

    # ============ 逐股对比 ============
    print("\n" + "=" * 100)
    print("  逐股收益对比 (%)")
    print("=" * 100)

    all_names = list(STRATEGIES.keys()) + ["策略E"]
    header = f"  {'股票':6s}"
    for name in all_names:
        header += f" | {name[:12]:12s}"
    print(header)
    print("  " + "-" * (6 + 15 * len(all_names)))

    for sym in sorted(stock_data.keys()):
        row = f"  {sym:6s}"
        for name in STRATEGIES.keys():
            trades = all_results[name]["per_stock"].get(sym, [])
            pnl = sum(t['pnl_pct'] for t in trades)
            row += f" | {pnl:+7.2f}%    "
        # 策略E
        trades = e_per_stock.get(sym, [])
        pnl = sum(t['pnl_pct'] for t in trades)
        row += f" | {pnl:+7.2f}%    "
        print(row)

    # ============ 多/空 ============
    print("\n" + "=" * 100)
    print("  多/空分析")
    print("=" * 100)

    for name in STRATEGIES.keys():
        trades = all_results[name]["trades"]
        long_t = [t for t in trades if t['direction'] == 'LONG']
        short_t = [t for t in trades if t['direction'] == 'SHORT']
        long_pnl = sum(t['pnl_pct'] for t in long_t)
        short_pnl = sum(t['pnl_pct'] for t in short_t)
        print(f"  {name:20s} | 做多: {len(long_t):3}笔 {long_pnl:+7.2f}% | 做空: {len(short_t):3}笔 {short_pnl:+7.2f}%")

    trades = e_all_trades
    long_t = [t for t in trades if t['direction'] == 'LONG']
    short_t = [t for t in trades if t['direction'] == 'SHORT']
    print(f"  {'策略E':20s} | 做多: {len(long_t):3}笔 {sum(t['pnl_pct'] for t in long_t):+7.2f}% | 做空: {len(short_t):3}笔 {sum(t['pnl_pct'] for t in short_t):+7.2f}%")

    # ============ OR区间统计 ============
    print("\n" + "=" * 100)
    print("  开盘区间统计（5分钟）")
    print("=" * 100)
    for sym in sorted(stock_data.keys())[:5]:
        day_bars = split_by_day(stock_data[sym])
        ranges = []
        for day, bars in day_bars.items():
            if len(bars) >= 2:
                or_high = max(b.high for b in bars[:1])
                or_low = min(b.low for b in bars[:1])
                or_mid = (or_high + or_low) / 2
                range_pct = (or_high - or_low) / or_mid * 100 if or_mid > 0 else 0
                ranges.append(range_pct)
        if ranges:
            print(f"  {sym}: 平均OR区间 {np.mean(ranges):.2f}% | 中位 {np.median(ranges):.2f}% | "
                  f"最大 {max(ranges):.2f}% | 最小 {min(ranges):.2f}%")

    # ============ 可视化 ============
    fig, axes = plt.subplots(2, 2, figsize=(24, 14))

    # 1. 总体收益对比
    ax = axes[0][0]
    names = list(STRATEGIES.keys()) + ["策略E"]
    pnls = [all_results[n]["metrics"]["pnl"] for n in STRATEGIES.keys()] + [e_results["metrics"]["pnl"]]
    colors = [STRATEGIES[n]["color"] for n in STRATEGIES.keys()] + ["#F39C12"]
    x = np.arange(len(names))
    bars_plot = ax.bar(x, pnls, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, pnl in zip(bars_plot, pnls):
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

    # 2. 胜率 & PF
    ax = axes[0][1]
    wrs = [all_results[n]["metrics"]["wr"] for n in STRATEGIES.keys()] + [e_results["metrics"]["wr"]]
    pfs = [all_results[n]["metrics"]["pf"] for n in STRATEGIES.keys()] + [e_results["metrics"]["pf"]]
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

    # 3. 逐股热力图
    ax = axes[1][0]
    syms = sorted(stock_data.keys())
    data_matrix = []
    for name in names:
        row = []
        for sym in syms:
            if name == "策略E":
                trades = e_per_stock.get(sym, [])
            else:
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
            color = 'white' if abs(val) > 8 else 'black'
            ax.text(j, i, f'{val:+.0f}', ha='center', va='center', fontsize=7, color=color)
    ax.set_title('逐股收益热力图 (%)', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 4. 累计收益曲线
    ax = axes[1][1]
    for name in names:
        if name == "策略E":
            trades = e_all_trades
        else:
            trades = all_results[name]["trades"]
        pnls_list = [t['pnl_pct'] for t in trades]
        if pnls_list:
            cum = np.cumsum(pnls_list)
            color = STRATEGIES[name]["color"] if name in STRATEGIES else "#F39C12"
            ax.plot(range(1, len(cum)+1), cum, linewidth=1.5,
                    color=color, label=f'{name[:10]} ({cum[-1]:+.1f}%)', alpha=0.85)
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title('累计收益曲线', fontsize=12, fontweight='bold')
    ax.set_xlabel('交易序号')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    fig.suptitle('ORB开盘区间突破 vs 策略E — 大盘股对比', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/tmp/orb_vs_e.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存: /tmp/orb_vs_e.png")
