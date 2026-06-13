"""
策略E回测 — 大盘股VWAP动量 + EMA趋势过滤 + ATR调整止损
回测流程:
  1. 基线: 策略D逻辑跑大盘股（无EMA/成交量过滤）
  2. 消融实验: EMA过滤 / 成交量确认 / 两者都加
  3. 参数网格搜索
  4. 复利模式最终回测
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime, timedelta

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from strategy_e.config import API_KEY, SECRET_KEY, LARGE_CAP_MOMENTUM

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

# ============ 默认参数 ============
DEFAULT_PARAMS = {
    "lookback": 24,
    "std_mult": 1.5,
    "ema_period": 60,
    "ema_slope_min": 0.0001,
    "min_volume_ratio": 1.2,
    "sl_base": 0.008,
    "sl_deviation_coeff": 0.5,
    "sl_atr_coeff": 0.3,
    "sl_min": 0.006,
    "sl_max": 0.015,
    "trailing_activation": 0.015,
    "trailing_drawback": 0.008,
    "take_profit": 0.025,
    "position_size": 0.15,
    "use_ema_filter": True,
    "use_volume_filter": True,
}

EQUITY = 100000.0
COMPOUND = True


# ============ 数据获取 ============
def fetch_data(symbols, days=28):
    dc = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)
    end = datetime.now()
    start = end - timedelta(days=days)

    stock_data = {}
    print(f"获取 {len(symbols)} 只股票 {days}天 5分钟K线...")

    for sym in symbols:
        try:
            req = StockBarsRequest(
                symbol_or_symbols=sym,
                timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                start=start, end=end,
                feed=DataFeed.IEX,
            )
            bars = dc.get_stock_bars(req)
            bar_list = list(bars.data.get(sym, [])) if hasattr(bars, 'data') else list(bars.get(sym, []))

            if len(bar_list) < 200:
                print(f"  {sym}: 数据不足({len(bar_list)}根), 跳过")
                continue

            stock_data[sym] = bar_list
            closes = [b.close for b in bar_list]
            atr_pct = np.mean([(b.high - b.low) / b.close for b in bar_list]) * 100
            print(f"  {sym}: {len(bar_list)}根 | ${np.mean(closes):.2f} | ATR%{atr_pct:.2f}%")
        except Exception as e:
            print(f"  {sym}: 失败 {e}")

    with open('/tmp/strategy_e_data.pkl', 'wb') as f:
        pickle.dump(stock_data, f)

    print(f"成功: {len(stock_data)}只, 保存到 /tmp/strategy_e_data.pkl")
    return stock_data


def load_or_fetch(days=28):
    try:
        with open('/tmp/strategy_e_data.pkl', 'rb') as f:
            data = pickle.load(f)
        if len(data) >= 15:
            print(f"加载缓存: {len(data)}只股票")
            return data
    except Exception:
        pass
    return fetch_data(LARGE_CAP_MOMENTUM, days)


# ============ EMA 计算 ============
def compute_ema_series(closes, period):
    ema = np.zeros(len(closes))
    ema[0] = closes[0]
    k = 2 / (period + 1)
    for i in range(1, len(closes)):
        ema[i] = closes[i] * k + ema[i-1] * (1 - k)
    return ema


# ============ 回测引擎 ============
def backtest(bar_list, equity, params, compound=True):
    """
    策略E回测
    params: dict with keys matching DEFAULT_PARAMS
    Returns: list of trade dicts
    """
    lookback = params["lookback"]
    std_mult = params["std_mult"]
    ema_period = params["ema_period"]
    ema_slope_min = params["ema_slope_min"]
    min_vol_ratio = params["min_volume_ratio"]
    sl_base = params["sl_base"]
    sl_dev_coeff = params["sl_deviation_coeff"]
    sl_atr_coeff = params["sl_atr_coeff"]
    sl_min = params["sl_min"]
    sl_max = params["sl_max"]
    trail_act = params["trailing_activation"]
    trail_draw = params["trailing_drawback"]
    tp_pct = params["take_profit"]
    pos_size = params["position_size"]
    use_ema = params["use_ema_filter"]
    use_vol = params["use_volume_filter"]

    closes_all = [b.close for b in bar_list]
    ema_series = compute_ema_series(closes_all, ema_period)

    min_start = max(lookback, ema_period + 5)

    trades = []
    position = None
    running_equity = equity
    cooldown_until = {}  # {symbol_bar_index: bar_index} — not used in single-symbol backtest

    for i in range(min_start, len(bar_list)):
        window = bar_list[i-lookback:i]
        w_closes = [b.close for b in window]
        w_highs = [b.high for b in window]
        w_lows = [b.low for b in window]
        w_vols = [b.volume for b in window]

        # VWAP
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

        # EMA趋势
        ema_val = ema_series[i]
        ema_5ago = ema_series[i - 5]
        ema_slope = (ema_val - ema_5ago) / ema_5ago if ema_5ago > 0 else 0

        # 成交量比率
        avg_vol = np.mean(w_vols) if w_vols else 1
        vol_ratio = bar_list[i].volume / avg_vol if avg_vol > 0 else 1

        # === 持仓管理 ===
        if position:
            entry = position['entry_price']
            direction = position['direction']

            # 追踪止盈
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
                position = None
                continue
            elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction,
                               'sl_pct': sl_pct * 100, 'deviation': deviation * 100, 'atr_pct': atr_pct * 100})
                if compound:
                    running_equity += running_equity * pos_size * pnl_pct / 100
                position = None
                continue

            # 追踪止盈
            if position and best_pct >= trail_act:
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= trail_draw:
                        pnl_pct = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        if compound:
                            running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None
                        continue
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= trail_draw:
                        pnl_pct = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        if compound:
                            running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None
                        continue

            # 固定止盈（追踪未激活时）
            if position:
                if direction == 'LONG' and high_px >= entry * (1 + tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    if compound:
                        running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None
                    continue
                elif direction == 'SHORT' and low_px <= entry * (1 - tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    if compound:
                        running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None
                    continue

        # === 入场 ===
        if position is None:
            # VWAP突破
            breakout = None
            if price > upper:
                breakout = "LONG"
            elif price < lower:
                breakout = "SHORT"

            if not breakout:
                continue

            # EMA趋势过滤
            if use_ema:
                if breakout == "LONG" and (price <= ema_val or ema_slope <= ema_slope_min):
                    breakout = None
                elif breakout == "SHORT" and (price >= ema_val or ema_slope >= -ema_slope_min):
                    breakout = None

            # 成交量确认
            if use_vol and breakout and vol_ratio < min_vol_ratio:
                breakout = None

            if breakout:
                cur_equity = running_equity if compound else equity
                qty = int(cur_equity * pos_size / price) if price > 0 else 0
                if qty > 0:
                    position = {'entry_price': price, 'direction': breakout, 'qty': qty}

    # 收盘平仓
    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl_pct, 'reason': 'eod', 'direction': direction})
        if compound:
            running_equity += running_equity * pos_size * pnl_pct / 100

    return trades


def calc_metrics(trades):
    if not trades:
        return {"total": 0, "pnl": 0, "wr": 0, "pf": 0, "max_dd": 0, "avg_win": 0, "avg_loss": 0}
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

    return {
        "total": total, "pnl": pnl, "wr": wr, "pf": pf,
        "max_dd": max_dd, "avg_win": avg_w, "avg_loss": avg_l,
        "reasons": reasons,
    }


# ============ Phase 1: 基线 vs 消融实验 ============
def run_ablation(stock_data):
    print("\n" + "=" * 90)
    print("  Phase 1: 消融实验 — 三重门控各组件独立贡献")
    print("=" * 90)

    configs = [
        {"label": "基线(D逻辑)", "use_ema_filter": False, "use_volume_filter": False,
         "lookback": 12, "std_mult": 2.0,
         "sl_base": 0.015, "sl_deviation_coeff": 0.8, "sl_atr_coeff": 0.0, "sl_min": 0.012, "sl_max": 0.030,
         "trailing_activation": 0.025, "trailing_drawback": 0.015, "take_profit": 0.04,
         "ema_period": 60, "ema_slope_min": 0.0001, "min_volume_ratio": 1.2, "position_size": 0.15},
        {"label": "仅EMA过滤", "use_ema_filter": True, "use_volume_filter": False,
         "lookback": 24, "std_mult": 1.5,
         "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3, "sl_min": 0.006, "sl_max": 0.015,
         "trailing_activation": 0.015, "trailing_drawback": 0.008, "take_profit": 0.025,
         "ema_period": 60, "ema_slope_min": 0.0001, "min_volume_ratio": 1.2, "position_size": 0.15},
        {"label": "仅成交量确认", "use_ema_filter": False, "use_volume_filter": True,
         "lookback": 24, "std_mult": 1.5,
         "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3, "sl_min": 0.006, "sl_max": 0.015,
         "trailing_activation": 0.015, "trailing_drawback": 0.008, "take_profit": 0.025,
         "ema_period": 60, "ema_slope_min": 0.0001, "min_volume_ratio": 1.2, "position_size": 0.15},
        {"label": "策略E完整", "use_ema_filter": True, "use_volume_filter": True,
         "lookback": 24, "std_mult": 1.5,
         "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3, "sl_min": 0.006, "sl_max": 0.015,
         "trailing_activation": 0.015, "trailing_drawback": 0.008, "take_profit": 0.025,
         "ema_period": 60, "ema_slope_min": 0.0001, "min_volume_ratio": 1.2, "position_size": 0.15},
    ]

    all_results = {}

    for cfg in configs:
        label = cfg["label"]
        params = {k: v for k, v in cfg.items() if k != "label"}
        all_trades = []

        print(f"\n  ── {label} ──")
        for sym, bars in stock_data.items():
            t = backtest(bars, EQUITY, params, compound=True)
            all_trades.extend(t)
            m = calc_metrics(t)
            if m['total'] > 0:
                print(f"    {sym:6s}: {m['total']:3}笔 胜率{m['wr']:5.1f}% 累计{m['pnl']:+7.2f}% PF{m['pf']:.2f}")

        m = calc_metrics(all_trades)
        all_results[label] = {"trades": all_trades, "metrics": m, "config": cfg}
        print(f"    合计: {m['total']}笔 胜率{m['wr']:.1f}% 累计{m['pnl']:+.2f}% PF{m['pf']:.2f} "
              f"最大回撤{m['max_dd']:.2f}% 平均赢{m['avg_win']:+.2f}% 平均亏{m['avg_loss']:+.2f}%")

    return all_results


# ============ Phase 2: 参数网格搜索 ============
def run_param_grid(stock_data):
    print("\n" + "=" * 90)
    print("  Phase 2: 参数网格搜索")
    print("=" * 90)

    grid = [
        {"lookback": lb, "std_mult": sd, "ema_period": ep,
         "sl_dev_coeff": dc, "trailing_activation": ta, "trailing_drawback": td}
        for lb in [18, 24, 36]
        for sd in [1.25, 1.5, 1.75]
        for ep in [50, 60, 80]
        for dc in [0.4, 0.5, 0.6]
        for ta in [0.012, 0.015, 0.018]
        for td in [0.006, 0.008, 0.010]
    ]

    print(f"  参数组合: {len(grid)} 种")
    print(f"  股票: {len(stock_data)} 只")

    best_pf = 0
    best_params = None
    best_result = None
    top_results = []

    for idx, g in enumerate(grid):
        params = {
            "lookback": g["lookback"],
            "std_mult": g["std_mult"],
            "ema_period": g["ema_period"],
            "ema_slope_min": 0.0001,
            "min_volume_ratio": 1.2,
            "sl_base": 0.008,
            "sl_deviation_coeff": g["sl_dev_coeff"],
            "sl_atr_coeff": 0.3,
            "sl_min": 0.006,
            "sl_max": 0.015,
            "trailing_activation": g["trailing_activation"],
            "trailing_drawback": g["trailing_drawback"],
            "take_profit": 0.025,
            "position_size": 0.15,
            "use_ema_filter": True,
            "use_volume_filter": True,
        }

        all_trades = []
        for bars in stock_data.values():
            t = backtest(bars, EQUITY, params, compound=True)
            all_trades.extend(t)

        m = calc_metrics(all_trades)
        if m['total'] < 10:
            continue

        top_results.append({"params": g, "metrics": m})

        if m['pf'] > best_pf and m['total'] >= 20:
            best_pf = m['pf']
            best_params = g
            best_result = m

        if (idx + 1) % 200 == 0:
            print(f"  进度: {idx+1}/{len(grid)} | 当前最佳 PF={best_pf:.2f}")

    top_results.sort(key=lambda x: x["metrics"]["pf"], reverse=True)

    print(f"\n  Top 10 参数组合:")
    for i, r in enumerate(top_results[:10]):
        p = r["params"]
        m = r["metrics"]
        print(f"  {i+1}. LB={p['lookback']} STD={p['std_mult']} EMA={p['ema_period']} "
              f"DevC={p['sl_dev_coeff']} TrAct={p['trailing_activation']} TrDraw={p['trailing_drawback']} | "
              f"{m['total']}笔 PF={m['pf']:.2f} 累计{m['pnl']:+.2f}% WR={m['wr']:.1f}% DD={m['max_dd']:.2f}%")

    return top_results


# ============ Phase 3: 复利详细回测 ============
def run_final_backtest(stock_data, params=None):
    if params is None:
        params = DEFAULT_PARAMS.copy()

    print("\n" + "=" * 90)
    print("  Phase 3: 策略E 复利回测详细报告")
    print("=" * 90)

    # 按股票逐个回测，追踪总权益
    running_equity = EQUITY
    all_trades = []
    per_stock = {}
    equity_curve = [running_equity]
    max_equity = running_equity
    max_dd = 0

    for sym, bars in stock_data.items():
        # 单股票复利回测
        trades = backtest(bars, running_equity, params, compound=True)
        per_stock[sym] = trades
        all_trades.extend(trades)

        # 更新权益
        stock_pnl = sum(t['pnl_pct'] for t in trades) * params["position_size"]
        running_equity *= (1 + stock_pnl / 100)
        max_equity = max(max_equity, running_equity)
        dd = (max_equity - running_equity) / max_equity * 100
        max_dd = max(max_dd, dd)

    m = calc_metrics(all_trades)

    print(f"\n  初始权益: ${EQUITY:,.0f}")
    print(f"  最终权益: ${running_equity:,.2f}")
    print(f"  总收益: {(running_equity/EQUITY - 1)*100:+.2f}%")
    print(f"  最大回撤: {max_dd:.2f}%")
    print(f"  总交易: {m['total']}笔")
    print(f"  胜率: {m['wr']:.1f}%")
    print(f"  PF: {m['pf']:.2f}")
    print(f"  平均赢: {m['avg_win']:+.2f}%")
    print(f"  平均亏: {m['avg_loss']:+.2f}%")
    print(f"  出场分布: {m['reasons']}")

    print(f"\n  逐股明细:")
    stock_pnls = {}
    for sym, trades in per_stock.items():
        sm = calc_metrics(trades)
        stock_pnls[sym] = sm['pnl']
        if sm['total'] > 0:
            print(f"    {sym:6s}: {sm['total']:3}笔 胜率{sm['wr']:5.1f}% 累计{sm['pnl']:+7.2f}% "
                  f"PF{sm['pf']:.2f} 出场{sm['reasons']}")

    # 多/空分析
    long_trades = [t for t in all_trades if t['direction'] == 'LONG']
    short_trades = [t for t in all_trades if t['direction'] == 'SHORT']
    long_pnl = sum(t['pnl_pct'] for t in long_trades)
    short_pnl = sum(t['pnl_pct'] for t in short_trades)
    print(f"\n  做多: {len(long_trades)}笔 累计{long_pnl:+.2f}%")
    print(f"  做空: {len(short_trades)}笔 累计{short_pnl:+.2f}%")

    return {
        "all_trades": all_trades,
        "per_stock": per_stock,
        "final_equity": running_equity,
        "max_dd": max_dd,
        "metrics": m,
        "stock_pnls": stock_pnls,
    }


# ============ 可视化 ============
def plot_results(ablation_results, grid_results, final_results, stock_data):
    fig = plt.figure(figsize=(26, 28))
    gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

    # 1. 消融实验对比
    ax1 = fig.add_subplot(gs[0, 0])
    labels = list(ablation_results.keys())
    pnls = [ablation_results[l]["metrics"]["pnl"] for l in labels]
    pfs = [ablation_results[l]["metrics"]["pf"] for l in labels]
    colors = ['#95A5A6', '#3498DB', '#2ECC71', '#F39C12']
    x = np.arange(len(labels))
    bars = ax1.bar(x, pnls, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, pnl, pf_val in zip(bars, pnls, pfs):
        y_pos = bar.get_height() + (1 if bar.get_height() >= 0 else -2)
        ax1.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{pnl:+.1f}%\nPF{pf_val:.2f}',
                ha='center', va='bottom' if bar.get_height() >= 0 else 'top',
                fontsize=9, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([l[:8] for l in labels], fontsize=9)
    ax1.axhline(y=0, color='gray', linewidth=0.8)
    ax1.set_title('消融实验 — 三重门控组件贡献', fontsize=12, fontweight='bold')
    ax1.set_ylabel('累计收益 (%)')
    ax1.grid(True, alpha=0.2, axis='y')

    # 2. 消融实验各组件胜率/PF
    ax2 = fig.add_subplot(gs[0, 1])
    wrs = [ablation_results[l]["metrics"]["wr"] for l in labels]
    totals = [ablation_results[l]["metrics"]["total"] for l in labels]
    bars = ax2.bar(x, wrs, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, wr, cnt in zip(bars, wrs, totals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{wr:.0f}%\n{cnt}笔', ha='center', fontsize=9, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([l[:8] for l in labels], fontsize=9)
    ax2.set_title('消融实验 — 胜率与交易次数', fontsize=12, fontweight='bold')
    ax2.set_ylabel('胜率 (%)')
    ax2.grid(True, alpha=0.2, axis='y')

    # 3. 参数网格 Top 10
    ax3 = fig.add_subplot(gs[1, :])
    top10 = grid_results[:10]
    if top10:
        param_labels = [f"LB{r['params']['lookback']}_S{r['params']['std_mult']}_E{r['params']['ema_period']}"
                       for r in top10]
        grid_pnls = [r["metrics"]["pnl"] for r in top10]
        grid_pfs = [r["metrics"]["pf"] for r in top10]
        x2 = np.arange(len(top10))
        bars = ax3.bar(x2, grid_pnls, 0.6, color='#3498DB', alpha=0.85, edgecolor='white')
        for bar, pnl, pf_val in zip(bars, grid_pnls, grid_pfs):
            y_pos = bar.get_height() + (1 if bar.get_height() >= 0 else -2)
            ax3.text(bar.get_x() + bar.get_width()/2, y_pos,
                    f'{pnl:+.1f}%\nPF{pf_val:.2f}',
                    ha='center', va='bottom' if bar.get_height() >= 0 else 'top',
                    fontsize=8, fontweight='bold')
        ax3.set_xticks(x2)
        ax3.set_xticklabels(param_labels, fontsize=8, rotation=30, ha='right')
        ax3.axhline(y=0, color='gray', linewidth=0.8)
        ax3.set_title('参数网格 Top 10 — 累计收益与PF', fontsize=12, fontweight='bold')
        ax3.set_ylabel('累计收益 (%)')
        ax3.grid(True, alpha=0.2, axis='y')

    # 4. 逐股收益
    ax4 = fig.add_subplot(gs[2, :])
    stock_pnls = final_results["stock_pnls"]
    sorted_stocks = sorted(stock_pnls.items(), key=lambda x: x[1], reverse=True)
    sym_names = [s[0] for s in sorted_stocks]
    sym_pnls = [s[1] for s in sorted_stocks]
    bar_colors = ['#2ECC71' if p > 0 else '#E74C3C' for p in sym_pnls]
    bars = ax4.bar(range(len(sym_names)), sym_pnls, 0.7, color=bar_colors, alpha=0.85, edgecolor='white')
    for bar, pnl in zip(bars, sym_pnls):
        y_pos = bar.get_height() + (0.5 if bar.get_height() >= 0 else -1)
        ax4.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{pnl:+.1f}%', ha='center',
                va='bottom' if bar.get_height() >= 0 else 'top',
                fontsize=9, fontweight='bold')
    ax4.set_xticks(range(len(sym_names)))
    ax4.set_xticklabels(sym_names, fontsize=10)
    ax4.axhline(y=0, color='gray', linewidth=0.8)
    ax4.set_title('策略E 逐股收益', fontsize=12, fontweight='bold')
    ax4.set_ylabel('累计收益 (%)')
    ax4.grid(True, alpha=0.2, axis='y')

    # 5. 盈亏分布
    ax5 = fig.add_subplot(gs[3, 0])
    all_trades = final_results["all_trades"]
    pnls_list = [t['pnl_pct'] for t in all_trades]
    win_pnls = [p for p in pnls_list if p > 0]
    loss_pnls = [p for p in pnls_list if p <= 0]
    ax5.hist(win_pnls, bins=30, color='#2ECC71', alpha=0.7, label=f'赢 {len(win_pnls)}笔')
    ax5.hist(loss_pnls, bins=30, color='#E74C3C', alpha=0.7, label=f'亏 {len(loss_pnls)}笔')
    ax5.axvline(x=0, color='gray', linewidth=1)
    ax5.set_title('盈亏分布', fontsize=12, fontweight='bold')
    ax5.set_xlabel('单笔盈亏 (%)')
    ax5.legend()
    ax5.grid(True, alpha=0.2)

    # 6. 出场原因分布
    ax6 = fig.add_subplot(gs[3, 1])
    reasons = final_results["metrics"]["reasons"]
    if reasons:
        r_labels = list(reasons.keys())
        r_vals = list(reasons.values())
        r_colors = {'stop_loss': '#E74C3C', 'trailing_stop': '#9B59B6',
                    'take_profit': '#2ECC71', 'eod': '#F39C12'}
        bar_c = [r_colors.get(r, '#95A5A6') for r in r_labels]
        ax6.bar(r_labels, r_vals, color=bar_c, alpha=0.85, edgecolor='white')
        for i, (l, v) in enumerate(zip(r_labels, r_vals)):
            ax6.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
        ax6.set_title('出场原因分布', fontsize=12, fontweight='bold')
        ax6.set_ylabel('次数')
        ax6.grid(True, alpha=0.2, axis='y')

    fig.suptitle('策略E — 大盘股VWAP动量 + EMA趋势过滤 回测报告', fontsize=16, fontweight='bold')
    plt.savefig('/tmp/strategy_e_backtest.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存: /tmp/strategy_e_backtest.png")


# ============ 主流程 ============
if __name__ == "__main__":
    stock_data = load_or_fetch(days=28)

    if not stock_data:
        print("无数据，退出")
        exit(1)

    # Phase 1: 消融实验
    ablation_results = run_ablation(stock_data)

    # Phase 2: 参数网格
    grid_results = run_param_grid(stock_data)

    # 用最优参数做最终回测
    if grid_results:
        best = grid_results[0]["params"]
        final_params = {
            "lookback": best["lookback"],
            "std_mult": best["std_mult"],
            "ema_period": best["ema_period"],
            "ema_slope_min": 0.0001,
            "min_volume_ratio": 1.2,
            "sl_base": 0.008,
            "sl_deviation_coeff": best["sl_dev_coeff"],
            "sl_atr_coeff": 0.3,
            "sl_min": 0.006,
            "sl_max": 0.015,
            "trailing_activation": best["trailing_activation"],
            "trailing_drawback": best["trailing_drawback"],
            "take_profit": 0.025,
            "position_size": 0.15,
            "use_ema_filter": True,
            "use_volume_filter": True,
        }
    else:
        final_params = DEFAULT_PARAMS.copy()

    # Phase 3: 复利详细回测
    final_results = run_final_backtest(stock_data, final_params)

    # 可视化
    plot_results(ablation_results, grid_results, final_results, stock_data)

    print("\n策略E回测完成！")
