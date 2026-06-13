"""
A-F 全策略对比回测 — 大盘股
  A: 动量突破 + 固定止盈
  B: 均值回归 + 固定止盈
  C: 均值回归 + 追踪止盈 + 自适应止损
  D: 动量突破 + 追踪止盈 + 自适应止损（原版D参数）
  E: 动量突破 + EMA过滤 + 成交量确认 + ATR止损
  F: 动量突破 + EMA过滤 + 成交量确认 + ORB方向确认 + ATR止损
"""
import pickle
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from strategy_e.config import API_KEY, SECRET_KEY

ET = ZoneInfo("America/New_York")
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'Heiti TC', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

EQUITY = 100000.0

# ============ 扩展股票池（50只）============
EXPANDED_STOCKS = [
    # 大盘动量（20只）
    "NVDA", "AMD", "AVGO", "MU", "MRVL",
    "META", "GOOG", "AMZN", "SHOP",
    "TSLA", "COIN", "PANW", "CRWD",
    "CRM", "DDOG", "SNOW", "UBER", "NFLX", "AAPL", "MSFT",
    # 科技大盘
    "GOOGL", "INTC", "QCOM", "TXN", "ARM",
    # SaaS/云
    "NOW", "ADBE", "INTU", "WDAY", "VEEV",
    # 金融科技
    "SQ", "HOOD", "PYPL",
    # 消费/出行
    "ABNB", "BKNG", "RIVN",
    # 能源/工业
    "CEG", "VST", "GE",
    # 医药/生物
    "LLY", "MRK", "VRTX",
    # 零售/价值
    "COST", "WMT", "HD",
    # 小盘高波动
    "MARA", "RIOT", "PLTR", "SOFI",
]

STOCK_CATEGORIES = {
    "大盘动量": ["NVDA", "AMD", "AVGO", "MU", "MRVL", "META", "GOOG", "AMZN", "SHOP", "TSLA", "COIN", "PANW", "CRWD", "CRM", "DDOG", "SNOW", "UBER", "NFLX", "AAPL", "MSFT"],
    "科技大盘": ["GOOGL", "INTC", "QCOM", "TXN", "ARM"],
    "SaaS/云": ["NOW", "ADBE", "INTU", "WDAY", "VEEV"],
    "金融科技": ["SQ", "HOOD", "PYPL"],
    "消费/出行": ["ABNB", "BKNG", "RIVN"],
    "能源/工业": ["CEG", "VST", "GE"],
    "医药/生物": ["LLY", "MRK", "VRTX"],
    "零售/价值": ["COST", "WMT", "HD"],
    "小盘高波动": ["MARA", "RIOT", "PLTR", "SOFI"],
}


def load_data():
    cache_path = '/tmp/strategy_f_data_180d_50.pkl'
    try:
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        if len(data) >= 30:
            print(f"加载缓存: {len(data)}只股票")
            return data
    except Exception:
        pass
    dc = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)
    end = datetime.now()
    start = end - timedelta(days=180)
    stock_data = {}
    total = len(EXPANDED_STOCKS)
    for idx, sym in enumerate(EXPANDED_STOCKS, 1):
        for attempt in range(2):
            try:
                req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame(5, TimeFrameUnit.Minute),
                                       start=start, end=end, feed=DataFeed.IEX)
                bars = dc.get_stock_bars(req)
                bar_list = list(bars.data.get(sym, [])) if hasattr(bars, 'data') else list(bars.get(sym, []))
                if len(bar_list) >= 200:
                    stock_data[sym] = bar_list
                    if idx % 10 == 0 or idx == total:
                        print(f"  加载进度: {idx}/{total} | 成功: {len(stock_data)}只")
                break
            except Exception:
                if attempt == 0:
                    time.sleep(1)
                else:
                    pass
        time.sleep(0.5)
    with open(cache_path, 'wb') as f:
        pickle.dump(stock_data, f)
    print(f"数据已缓存: {cache_path}")
    return stock_data


def compute_ema_series(closes, period):
    ema = np.zeros(len(closes))
    ema[0] = closes[0]
    k = 2 / (period + 1)
    for i in range(1, len(closes)):
        ema[i] = closes[i] * k + ema[i-1] * (1 - k)
    return ema


def split_by_day(bar_list):
    days = defaultdict(list)
    for bar in bar_list:
        ts = bar.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ET)
        days[ts.date()].append(bar)
    return dict(days)


def get_daily_orb(day_bars, or_bars=1):
    """获取当日ORB突破方向"""
    if len(day_bars) < or_bars + 2:
        return None
    or_high = max(b.high for b in day_bars[:or_bars])
    or_low = min(b.low for b in day_bars[:or_bars])
    or_mid = (or_high + or_low) / 2
    if or_mid <= 0:
        return None
    or_range_pct = (or_high - or_low) / or_mid
    if or_range_pct < 0.002 or or_range_pct > 0.03:
        return None
    # 找突破方向
    for b in day_bars[or_bars:or_bars+5]:
        if b.close > or_high:
            return "LONG"
        elif b.close < or_low:
            return "SHORT"
    return None


def calc_orb_map(stock_data):
    """预计算每只股票每天的ORB方向"""
    orb_map = {}  # {symbol: {date: "LONG"/"SHORT"}}
    for sym, bars in stock_data.items():
        day_bars = split_by_day(bars)
        orb_map[sym] = {}
        for day, dbars in day_bars.items():
            direction = get_daily_orb(dbars)
            if direction:
                orb_map[sym][day] = direction
    return orb_map


def backtest(bar_list, equity, params, compound=True, orb_daily=None):
    """通用回测引擎，支持A-F所有策略"""
    signal_mode = params["signal_mode"]       # "momentum" or "reversion"
    exit_mode = params["exit_mode"]           # "fixed" or "trailing"
    use_ema = params.get("use_ema", False)
    use_vol = params.get("use_vol", False)
    use_orb = params.get("use_orb", False)
    lookback = params["lookback"]
    std_mult = params["std_mult"]
    ema_period = params.get("ema_period", 60)
    ema_slope_min = params.get("ema_slope_min", 0.0001)
    min_vol_ratio = params.get("min_volume_ratio", 1.2)
    sl_base = params["sl_base"]
    sl_dev_coeff = params["sl_deviation_coeff"]
    sl_atr_coeff = params.get("sl_atr_coeff", 0.0)
    sl_min = params["sl_min"]
    sl_max = params["sl_max"]
    trail_act = params["trailing_activation"]
    trail_draw = params["trailing_drawback"]
    tp_pct = params["take_profit"]
    pos_size = params["position_size"]

    closes_all = [b.close for b in bar_list]
    ema_series = compute_ema_series(closes_all, ema_period) if use_ema else None
    min_start = max(lookback, ema_period + 5) if use_ema else lookback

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
        if use_ema:
            ema_val = ema_series[i]
            ema_5ago = ema_series[i - 5] if i >= 5 else ema_val
            ema_slope = (ema_val - ema_5ago) / ema_5ago if ema_5ago > 0 else 0
        else:
            ema_val = 0
            ema_slope = 0

        # 成交量
        avg_vol = np.mean(w_vols) if w_vols else 1
        vol_ratio = bar_list[i].volume / avg_vol if avg_vol > 0 else 1

        # ORB方向
        orb_dir = None
        if use_orb and orb_daily:
            ts = bar_list[i].timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=ET)
            orb_dir = orb_daily.get(ts.date())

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

            deviation = abs(price - vwap) / vwap if vwap > 0 else 0
            sl_pct = min(max(sl_base + deviation * sl_dev_coeff + atr_pct * sl_atr_coeff, sl_min), sl_max)

            # 止损
            if direction == 'LONG' and low_px <= entry * (1 - sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                if compound:
                    running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                if compound:
                    running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; continue

            # 追踪止盈
            if exit_mode == "trailing" and position and best_pct >= trail_act:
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
                direction = "LONG" if breakout == "ABOVE" else "SHORT"
            else:
                direction = "SHORT" if breakout == "ABOVE" else "LONG"

            # EMA过滤
            if use_ema:
                if direction == "LONG" and (price <= ema_val or ema_slope <= ema_slope_min):
                    direction = None
                elif direction == "SHORT" and (price >= ema_val or ema_slope >= -ema_slope_min):
                    direction = None

            # 成交量确认
            if use_vol and direction and vol_ratio < min_vol_ratio:
                direction = None

            # ORB方向确认
            if use_orb and direction and orb_dir and direction != orb_dir:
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

    return trades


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


# ============ A-F 策略参数 ============
STRATEGIES = {
    "A-动量+固定止盈": {
        "signal_mode": "momentum", "exit_mode": "fixed",
        "use_ema": False, "use_vol": False, "use_orb": False,
        "lookback": 12, "std_mult": 1.5,
        "sl_base": 0.02, "sl_deviation_coeff": 0.0, "sl_atr_coeff": 0.0,
        "sl_min": 0.02, "sl_max": 0.02,
        "trailing_activation": 0.02, "trailing_drawback": 0.015,
        "take_profit": 0.04, "position_size": 0.15,
        "color": "#E74C3C",
        "desc": "最简单：VWAP 1.5σ突破+固定2%止损+4%止盈",
    },
    "B-回归+固定止盈": {
        "signal_mode": "reversion", "exit_mode": "fixed",
        "use_ema": False, "use_vol": False, "use_orb": False,
        "lookback": 12, "std_mult": 1.5,
        "sl_base": 0.02, "sl_deviation_coeff": 0.0, "sl_atr_coeff": 0.0,
        "sl_min": 0.02, "sl_max": 0.02,
        "trailing_activation": 0.02, "trailing_drawback": 0.015,
        "take_profit": 0.04, "position_size": 0.15,
        "color": "#3498DB",
        "desc": "均值回归+固定2%止损+4%止盈",
    },
    "C-回归+追踪+自适应": {
        "signal_mode": "reversion", "exit_mode": "trailing",
        "use_ema": False, "use_vol": False, "use_orb": False,
        "lookback": 36, "std_mult": 1.75,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#2ECC71",
        "desc": "均值回归+ATR自适应止损+1.5%追踪止盈",
    },
    "D-动量+追踪(原版)": {
        "signal_mode": "momentum", "exit_mode": "trailing",
        "use_ema": False, "use_vol": False, "use_orb": False,
        "lookback": 12, "std_mult": 2.0,
        "sl_base": 0.015, "sl_deviation_coeff": 0.8, "sl_atr_coeff": 0.0,
        "sl_min": 0.012, "sl_max": 0.030,
        "trailing_activation": 0.025, "trailing_drawback": 0.015,
        "take_profit": 0.04, "position_size": 0.15,
        "color": "#F39C12",
        "desc": "原策略D参数: 2σ+偏离自适应止损+2.5%追踪",
    },
    "E-动量+EMA+量": {
        "signal_mode": "momentum", "exit_mode": "trailing",
        "use_ema": True, "use_vol": True, "use_orb": False,
        "lookback": 36, "std_mult": 1.75, "ema_period": 80,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#9B59B6",
        "desc": "1.75σ+EMA80趋势+成交量1.2x+ATR止损",
    },
    "F-动量+EMA+量+ORB": {
        "signal_mode": "momentum", "exit_mode": "trailing",
        "use_ema": True, "use_vol": True, "use_orb": True,
        "lookback": 36, "std_mult": 1.75, "ema_period": 80,
        "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
        "sl_min": 0.006, "sl_max": 0.015,
        "trailing_activation": 0.015, "trailing_drawback": 0.006,
        "take_profit": 0.025, "position_size": 0.15,
        "color": "#E91E63",
        "desc": "策略E + 开盘区间突破方向确认",
    },
}


if __name__ == "__main__":
    stock_data = load_data()
    print(f"股票数: {len(stock_data)}\n")

    # 预计算ORB
    print("计算ORB方向...")
    orb_maps = calc_orb_map(stock_data)
    total_orb_days = sum(len(v) for v in orb_maps.values())
    print(f"ORB有效日: {total_orb_days}天\n")

    print("=" * 110)
    print("  A-F 全策略对比回测 — 扩展50股（180天复利模式）")
    print("=" * 110)

    all_results = {}

    for name, params in STRATEGIES.items():
        all_trades = []
        per_stock = {}

        for sym, bars in stock_data.items():
            orb_daily = orb_maps.get(sym, {}) if params["use_orb"] else None
            trades = backtest(bars, EQUITY, params, compound=True, orb_daily=orb_daily)
            for t in trades:
                t['symbol'] = sym
            all_trades.extend(trades)
            per_stock[sym] = trades

        m = calc_metrics(all_trades)
        all_results[name] = {"trades": all_trades, "metrics": m, "per_stock": per_stock, "params": params}

        print(f"\n  ── {name} ──")
        print(f"  {params.get('desc', '')}")
        print(f"  总交易: {m['total']:4}笔 | 胜率: {m['wr']:5.1f}% | PF: {m['pf']:.2f} | 累计: {m['pnl']:+8.2f}% | 回撤: {m['max_dd']:5.2f}%")
        print(f"  平均赢: {m['avg_win']:+.2f}% | 平均亏: {m['avg_loss']:+.2f}% | 出场: {m['reasons']}")

    # ============ 排名表 ============
    print("\n" + "=" * 110)
    print("  综合排名")
    print("=" * 110)

    sorted_by_pnl = sorted(all_results.items(), key=lambda x: x[1]["metrics"]["pnl"], reverse=True)
    sorted_by_pf = sorted(all_results.items(), key=lambda x: x[1]["metrics"]["pf"], reverse=True)
    sorted_by_wr = sorted(all_results.items(), key=lambda x: x[1]["metrics"]["wr"], reverse=True)
    sorted_by_dd = sorted(all_results.items(), key=lambda x: x[1]["metrics"]["max_dd"])

    print(f"\n  收益排名: {' > '.join([n[:8] for n, _ in sorted_by_pnl])}")
    print(f"  PF排名:   {' > '.join([n[:8] for n, _ in sorted_by_pf])}")
    print(f"  胜率排名: {' > '.join([n[:8] for n, _ in sorted_by_wr])}")
    print(f"  回撤排名: {' < '.join([n[:8] for n, _ in sorted_by_dd])}")

    # ============ 逐股对比 ============
    print("\n" + "=" * 110)
    print("  逐股收益对比 (%)")
    print("=" * 110)

    names = list(STRATEGIES.keys())
    header = f"  {'股票':6s}"
    for n in names:
        header += f" | {n.split('-')[0]:6s}"
    print(header)
    print("  " + "-" * (6 + 9 * len(names)))

    for sym in sorted(stock_data.keys()):
        row = f"  {sym:6s}"
        for name in names:
            trades = all_results[name]["per_stock"].get(sym, [])
            pnl = sum(t['pnl_pct'] for t in trades)
            row += f" | {pnl:+6.1f}%"
        print(row)

    # ============ 多/空 ============
    print("\n" + "=" * 110)
    print("  多/空分析")
    print("=" * 110)
    for name in names:
        trades = all_results[name]["trades"]
        long_t = [t for t in trades if t['direction'] == 'LONG']
        short_t = [t for t in trades if t['direction'] == 'SHORT']
        long_pnl = sum(t['pnl_pct'] for t in long_t)
        short_pnl = sum(t['pnl_pct'] for t in short_t)
        print(f"  {name:22s} | 做多: {len(long_t):4}笔 {long_pnl:+7.2f}% | 做空: {len(short_t):4}笔 {short_pnl:+7.2f}%")

    # ============ F vs E 差异 ============
    print("\n" + "=" * 110)
    print("  F vs E 差异分析（ORB过滤掉了什么）")
    print("=" * 110)
    e_trades = all_results["E-动量+EMA+量"]["per_stock"]
    f_trades = all_results["F-动量+EMA+量+ORB"]["per_stock"]

    e_total = sum(len(t) for t in e_trades.values())
    f_total = sum(len(t) for t in f_trades.values())
    e_pnl = sum(sum(t['pnl_pct'] for t in trades) for trades in e_trades.values())
    f_pnl = sum(sum(t['pnl_pct'] for t in trades) for trades in f_trades.values())

    filtered_count = e_total - f_total
    filtered_pnl = e_pnl - f_pnl

    print(f"  E交易数: {e_total} | F交易数: {f_total} | 过滤掉: {filtered_count}笔")
    print(f"  E累计: {e_pnl:+.2f}% | F累计: {f_pnl:+.2f}% | 净提升: {f_pnl - e_pnl:+.2f}%")
    print(f"  过滤掉的交易平均贡献: {filtered_pnl / filtered_count:+.2f}%/笔" if filtered_count > 0 else "  无差异")

    # ============ 分类分析 ============
    print("\n" + "=" * 110)
    print("  按股票类别分组收益 (%)")
    print("=" * 110)

    cat_header = f"  {'类别':10s}"
    for n in names:
        cat_header += f" | {n.split('-')[0]:6s}"
    print(cat_header)
    print("  " + "-" * (10 + 9 * len(names)))

    for cat_name, cat_syms in STOCK_CATEGORIES.items():
        row = f"  {cat_name:10s}"
        for name in names:
            cat_pnl = 0
            for sym in cat_syms:
                trades = all_results[name]["per_stock"].get(sym, [])
                cat_pnl += sum(t['pnl_pct'] for t in trades)
            row += f" | {cat_pnl:+6.1f}%"
        print(row)

    # ============ 可视化 ============
    fig = plt.figure(figsize=(28, 20))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

    # 1. 收益对比
    ax1 = fig.add_subplot(gs[0, 0])
    pnls = [all_results[n]["metrics"]["pnl"] for n in names]
    colors = [STRATEGIES[n]["color"] for n in names]
    x = np.arange(len(names))
    bars = ax1.bar(x, pnls, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, pnl in zip(bars, pnls):
        y_pos = bar.get_height() + (2 if bar.get_height() >= 0 else -4)
        ax1.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{pnl:+.0f}%', ha='center',
                va='bottom' if bar.get_height() >= 0 else 'top',
                fontsize=9, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.split('-')[0] for n in names], fontsize=10)
    ax1.axhline(y=0, color='gray', linewidth=0.8)
    ax1.set_title('累计收益对比 (%)', fontsize=13, fontweight='bold')
    ax1.set_ylabel('累计收益 (%)')
    ax1.grid(True, alpha=0.2, axis='y')

    # 2. PF
    ax2 = fig.add_subplot(gs[0, 1])
    pfs = [all_results[n]["metrics"]["pf"] for n in names]
    bars = ax2.bar(x, pfs, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, pf in zip(bars, pfs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{pf:.2f}', ha='center', fontsize=9, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels([n.split('-')[0] for n in names], fontsize=10)
    ax2.axhline(y=1.0, color='red', linewidth=0.8, linestyle='--', alpha=0.5)
    ax2.set_title('Profit Factor', fontsize=13, fontweight='bold')
    ax2.set_ylabel('PF')
    ax2.grid(True, alpha=0.2, axis='y')

    # 3. 胜率 vs 回撤
    ax3 = fig.add_subplot(gs[1, 0])
    wrs = [all_results[n]["metrics"]["wr"] for n in names]
    dds = [all_results[n]["metrics"]["max_dd"] for n in names]
    for i, name in enumerate(names):
        ax3.scatter(wrs[i], dds[i], s=200, color=colors[i], edgecolors='black', linewidths=1, zorder=5)
        ax3.annotate(name.split('-')[0], (wrs[i], dds[i]), fontsize=9, fontweight='bold',
                     xytext=(5, 5), textcoords='offset points')
    ax3.set_xlabel('胜率 (%)')
    ax3.set_ylabel('最大回撤 (%)')
    ax3.set_title('胜率 vs 最大回撤（左上角最优）', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.2)

    # 4. 热力图
    ax4 = fig.add_subplot(gs[1, 1])
    syms = sorted(stock_data.keys())
    data_matrix = []
    for name in names:
        row = []
        for sym in syms:
            trades = all_results[name]["per_stock"].get(sym, [])
            row.append(sum(t['pnl_pct'] for t in trades))
        data_matrix.append(row)
    data_matrix = np.array(data_matrix)

    im = ax4.imshow(data_matrix, cmap='RdYlGn', aspect='auto')
    ax4.set_yticks(range(len(names)))
    ax4.set_yticklabels([n.split('-')[0] for n in names], fontsize=9)
    ax4.set_xticks(range(len(syms)))
    ax4.set_xticklabels(syms, fontsize=8, rotation=45, ha='right')
    for i in range(len(names)):
        for j in range(len(syms)):
            val = data_matrix[i, j]
            color = 'white' if abs(val) > 10 else 'black'
            ax4.text(j, i, f'{val:+.0f}', ha='center', va='center', fontsize=6, color=color)
    ax4.set_title('逐股收益热力图 (%)', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax4, shrink=0.7)

    # 5. 累计收益曲线
    ax5 = fig.add_subplot(gs[2, :])
    for name in names:
        trades = all_results[name]["trades"]
        pnls_list = [t['pnl_pct'] for t in trades]
        if pnls_list:
            cum = np.cumsum(pnls_list)
            ax5.plot(range(1, len(cum)+1), cum, linewidth=2,
                    color=STRATEGIES[name]["color"],
                    label=f'{name.split("-")[0]} ({cum[-1]:+.0f}%)', alpha=0.85)
    ax5.axhline(y=0, color='gray', linewidth=0.5)
    ax5.set_title('A-F 累计收益曲线', fontsize=13, fontweight='bold')
    ax5.set_xlabel('交易序号')
    ax5.set_ylabel('累计收益 (%)')
    ax5.legend(fontsize=9, ncol=3)
    ax5.grid(True, alpha=0.2)

    fig.suptitle('A-F 全策略对比 — 扩展50股180天回测', fontsize=16, fontweight='bold')
    plt.savefig('/tmp/abcdef_compare.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存: /tmp/abcdef_compare.png")
