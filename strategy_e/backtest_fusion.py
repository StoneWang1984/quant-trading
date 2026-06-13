"""
策略E + ORB 融合回测
融合方式:
  1. E独立（基线）
  2. ORB独立（基线）
  3. E+ORB方向确认: E信号需与当日ORB突破方向一致
  4. E+ORB增强: E信号独立交易, ORB信号独立交易, 方向一致时加倍仓位
  5. ORB入场+E管理: 用ORB信号入场, 用E的VWAP+EMA+追踪止盈管理持仓
"""
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from strategy_e.config import API_KEY, SECRET_KEY, LARGE_CAP_MOMENTUM
from strategy_e.backtest import load_or_fetch, compute_ema_series, calc_metrics

ET = ZoneInfo("America/New_York")
EQUITY = 100000.0

# 策略E最优参数
E_PARAMS = {
    "lookback": 36, "std_mult": 1.75, "ema_period": 80,
    "ema_slope_min": 0.0001, "min_volume_ratio": 1.2,
    "sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
    "sl_min": 0.006, "sl_max": 0.015,
    "trailing_activation": 0.015, "trailing_drawback": 0.006,
    "take_profit": 0.025, "position_size": 0.15,
    "use_ema_filter": True, "use_volume_filter": True,
}

# ORB止损/止盈参数（同E）
ORB_SL = {"sl_base": 0.008, "sl_deviation_coeff": 0.5, "sl_atr_coeff": 0.3,
           "sl_min": 0.006, "sl_max": 0.015,
           "trailing_activation": 0.015, "trailing_drawback": 0.006,
           "take_profit": 0.025}


def split_by_day(bar_list):
    days = defaultdict(list)
    for bar in bar_list:
        ts = bar.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ET)
        days[ts.date()].append(bar)
    return dict(days)


def get_orb_direction(day_bars):
    """获取当日ORB突破方向, 返回 'LONG'/'SHORT'/None"""
    if len(day_bars) < 6:
        return None
    or_high = max(b.high for b in day_bars[:1])
    or_low = min(b.low for b in day_bars[:1])
    or_mid = (or_high + or_low) / 2
    if or_mid <= 0:
        return None
    or_range_pct = (or_high - or_low) / or_mid
    if or_range_pct < 0.002 or or_range_pct > 0.03:
        return None
    return {"or_high": or_high, "or_low": or_low, "or_mid": or_mid, "or_range_pct": or_range_pct}


def backtest_e_only(bar_list, equity, params=E_PARAMS):
    """策略E独立回测"""
    from strategy_e.backtest import backtest
    return backtest(bar_list, equity, params, compound=True)


def backtest_orb_only(day_bars_dict, equity):
    """ORB独立回测"""
    trades = []
    running_equity = equity
    pos_size = 0.15

    for day, bars in sorted(day_bars_dict.items()):
        orb = get_orb_direction(bars)
        if not orb:
            continue

        position = None
        for i in range(1, len(bars)):
            bar = bars[i]
            price = bar.close
            high_px = bar.high
            low_px = bar.low
            atr_pct = (bar.high - bar.low) / bar.close if bar.close > 0 else 0

            if position is None:
                direction = None
                if price > orb["or_high"]:
                    direction = "LONG"
                elif price < orb["or_low"]:
                    direction = "SHORT"

                if direction:
                    qty = int(running_equity * pos_size / price) if price > 0 else 0
                    if qty > 0:
                        position = {"entry_price": price, "direction": direction, "qty": qty,
                                    "highest": high_px if direction == "LONG" else None,
                                    "lowest": low_px if direction == "SHORT" else None}
                    # ORB只取第一个突破
                    if position:
                        break

        if not position:
            continue

        # 持仓管理（从下一个bar开始）
        entry_idx = i
        for j in range(entry_idx + 1, len(bars)):
            bar = bars[j]
            price = bar.close
            high_px = bar.high
            low_px = bar.low
            atr_pct = (bar.high - bar.low) / bar.close if bar.close > 0 else 0

            entry = position["entry_price"]
            direction = position["direction"]

            if direction == 'LONG':
                position["highest"] = max(position.get("highest", entry), high_px)
                best_pct = (position["highest"] - entry) / entry
            else:
                position["lowest"] = min(position.get("lowest", entry), low_px)
                best_pct = (entry - position["lowest"]) / entry

            # 止损
            vwap_approx = sum((b.high + b.low + b.close) / 3 * b.volume for b in bars[:j+1]) / \
                          sum(b.volume for b in bars[:j+1]) if sum(b.volume for b in bars[:j+1]) > 0 else price
            deviation = abs(price - vwap_approx) / vwap_approx if vwap_approx > 0 else 0
            sl_pct = min(max(0.008 + deviation * 0.5 + atr_pct * 0.3, 0.006), 0.015)

            if direction == 'LONG' and low_px <= entry * (1 - sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; break
            elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; break

            # 追踪止盈
            if position and best_pct >= 0.015:
                if direction == 'LONG':
                    drawback = (position["highest"] - price) / position["highest"]
                    if drawback >= 0.006:
                        pnl_pct = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; break
                else:
                    drawback = (price - position["lowest"]) / position["lowest"]
                    if drawback >= 0.006:
                        pnl_pct = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; break

            # 固定止盈
            if position:
                if direction == 'LONG' and high_px >= entry * (1 + 0.025):
                    pnl_pct = 2.5
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; break
                elif direction == 'SHORT' and low_px <= entry * (1 - 0.025):
                    pnl_pct = 2.5
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; break

        # 日终平仓
        if position:
            entry = position["entry_price"]
            price = bars[-1].close
            direction = position["direction"]
            pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
            trades.append({'pnl_pct': pnl_pct, 'reason': 'eod', 'direction': direction})
            running_equity += running_equity * pos_size * pnl_pct / 100

    return trades


def backtest_e_orb_confirm(bar_list, equity):
    """
    融合1: E+ORB方向确认
    E的VWAP信号需与当日ORB突破方向一致才交易
    如果ORB没突破（横盘日），E信号照常交易
    """
    day_bars = split_by_day(bar_list)
    params = E_PARAMS.copy()

    lookback = params["lookback"]
    std_mult = params["std_mult"]
    ema_period = params["ema_period"]
    ema_slope_min = params["ema_slope_min"]
    min_vol_ratio = params["min_volume_ratio"]
    pos_size = params["position_size"]
    sl_base = params["sl_base"]
    sl_dev_coeff = params["sl_deviation_coeff"]
    sl_atr_coeff = params["sl_atr_coeff"]
    sl_min = params["sl_min"]
    sl_max = params["sl_max"]
    trail_act = params["trailing_activation"]
    trail_draw = params["trailing_drawback"]
    tp_pct = params["take_profit"]

    closes_all = [b.close for b in bar_list]
    ema_series = compute_ema_series(closes_all, ema_period)
    min_start = max(lookback, ema_period + 5)

    # 计算每日ORB方向
    daily_orb = {}
    for day, bars in day_bars.items():
        orb = get_orb_direction(bars)
        if orb:
            # 找到突破方向
            for b in bars[1:6]:
                if b.close > orb["or_high"]:
                    daily_orb[day] = "LONG"; break
                elif b.close < orb["or_low"]:
                    daily_orb[day] = "SHORT"; break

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

        ema_val = ema_series[i]
        ema_5ago = ema_series[i - 5] if i >= 5 else ema_val
        ema_slope = (ema_val - ema_5ago) / ema_5ago if ema_5ago > 0 else 0
        avg_vol = np.mean(w_vols) if w_vols else 1
        vol_ratio = bar_list[i].volume / avg_vol if avg_vol > 0 else 1

        # 当前日期
        ts = bar_list[i].timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ET)
        current_day = ts.date()
        orb_dir = daily_orb.get(current_day)

        # === 持仓管理（同E） ===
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

            if direction == 'LONG' and low_px <= entry * (1 - sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction})
                running_equity += running_equity * pos_size * pnl_pct / 100
                position = None; continue

            if position and best_pct >= trail_act:
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= trail_draw:
                        pnl_pct = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; continue
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= trail_draw:
                        pnl_pct = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction})
                        running_equity += running_equity * pos_size * pnl_pct / 100
                        position = None; continue

            if position:
                if direction == 'LONG' and high_px >= entry * (1 + tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; continue
                elif direction == 'SHORT' and low_px <= entry * (1 - tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction})
                    running_equity += running_equity * pos_size * pnl_pct / 100
                    position = None; continue

        # === 入场（E信号 + ORB方向确认） ===
        if position is None:
            breakout = None
            if price > upper:
                breakout = "LONG"
            elif price < lower:
                breakout = "SHORT"

            # EMA过滤
            if breakout == "LONG" and (price <= ema_val or ema_slope <= ema_slope_min):
                breakout = None
            elif breakout == "SHORT" and (price >= ema_val or ema_slope >= -ema_slope_min):
                breakout = None

            # 成交量确认
            if breakout and vol_ratio < min_vol_ratio:
                breakout = None

            # ORB方向确认：如果有ORB方向，E信号必须同向
            if breakout and orb_dir:
                if breakout != orb_dir:
                    breakout = None

            if breakout:
                qty = int(running_equity * pos_size / price) if price > 0 else 0
                if qty > 0:
                    position = {'entry_price': price, 'direction': breakout, 'qty': qty}

    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl_pct, 'reason': 'eod', 'direction': direction})
        running_equity += running_equity * pos_size * pnl_pct / 100

    return trades


def backtest_e_orb_boost(bar_list, equity):
    """
    融合2: E+ORB增强仓位
    E信号和ORB独立交易, 方向一致时仓位加倍(30% vs 15%)
    """
    day_bars = split_by_day(bar_list)
    params = E_PARAMS.copy()

    lookback = params["lookback"]
    std_mult = params["std_mult"]
    ema_period = params["ema_period"]
    ema_slope_min = params["ema_slope_min"]
    min_vol_ratio = params["min_volume_ratio"]
    base_pos_size = params["position_size"]
    sl_base = params["sl_base"]
    sl_dev_coeff = params["sl_deviation_coeff"]
    sl_atr_coeff = params["sl_atr_coeff"]
    sl_min = params["sl_min"]
    sl_max = params["sl_max"]
    trail_act = params["trailing_activation"]
    trail_draw = params["trailing_drawback"]
    tp_pct = params["take_profit"]

    closes_all = [b.close for b in bar_list]
    ema_series = compute_ema_series(closes_all, ema_period)
    min_start = max(lookback, ema_period + 5)

    daily_orb = {}
    for day, bars in day_bars.items():
        orb = get_orb_direction(bars)
        if orb:
            for b in bars[1:6]:
                if b.close > orb["or_high"]:
                    daily_orb[day] = "LONG"; break
                elif b.close < orb["or_low"]:
                    daily_orb[day] = "SHORT"; break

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

        ema_val = ema_series[i]
        ema_5ago = ema_series[i - 5] if i >= 5 else ema_val
        ema_slope = (ema_val - ema_5ago) / ema_5ago if ema_5ago > 0 else 0
        avg_vol = np.mean(w_vols) if w_vols else 1
        vol_ratio = bar_list[i].volume / avg_vol if avg_vol > 0 else 1

        ts = bar_list[i].timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ET)
        current_day = ts.date()
        orb_dir = daily_orb.get(current_day)

        if position:
            entry = position['entry_price']
            direction = position['direction']
            cur_pos_size = position.get('pos_size', base_pos_size)

            if direction == 'LONG':
                position['highest'] = max(position.get('highest', entry), high_px)
                best_pct = (position['highest'] - entry) / entry
            else:
                position['lowest'] = min(position.get('lowest', entry), low_px)
                best_pct = (entry - position['lowest']) / entry

            deviation = abs(price - vwap) / vwap if vwap > 0 else 0
            sl_pct = min(max(sl_base + deviation * sl_dev_coeff + atr_pct * sl_atr_coeff, sl_min), sl_max)

            if direction == 'LONG' and low_px <= entry * (1 - sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction, 'boosted': position.get('boosted', False)})
                running_equity += running_equity * cur_pos_size * pnl_pct / 100
                position = None; continue
            elif direction == 'SHORT' and high_px >= entry * (1 + sl_pct):
                pnl_pct = -sl_pct * 100
                trades.append({'pnl_pct': pnl_pct, 'reason': 'stop_loss', 'direction': direction, 'boosted': position.get('boosted', False)})
                running_equity += running_equity * cur_pos_size * pnl_pct / 100
                position = None; continue

            if position and best_pct >= trail_act:
                if direction == 'LONG':
                    drawback = (position['highest'] - price) / position['highest']
                    if drawback >= trail_draw:
                        pnl_pct = (price - entry) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction, 'boosted': position.get('boosted', False)})
                        running_equity += running_equity * cur_pos_size * pnl_pct / 100
                        position = None; continue
                else:
                    drawback = (price - position['lowest']) / position['lowest']
                    if drawback >= trail_draw:
                        pnl_pct = (entry - price) / entry * 100
                        trades.append({'pnl_pct': pnl_pct, 'reason': 'trailing_stop', 'direction': direction, 'boosted': position.get('boosted', False)})
                        running_equity += running_equity * cur_pos_size * pnl_pct / 100
                        position = None; continue

            if position:
                if direction == 'LONG' and high_px >= entry * (1 + tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction, 'boosted': position.get('boosted', False)})
                    running_equity += running_equity * cur_pos_size * pnl_pct / 100
                    position = None; continue
                elif direction == 'SHORT' and low_px <= entry * (1 - tp_pct):
                    pnl_pct = tp_pct * 100
                    trades.append({'pnl_pct': pnl_pct, 'reason': 'take_profit', 'direction': direction, 'boosted': position.get('boosted', False)})
                    running_equity += running_equity * cur_pos_size * pnl_pct / 100
                    position = None; continue

        if position is None:
            breakout = None
            if price > upper:
                breakout = "LONG"
            elif price < lower:
                breakout = "SHORT"

            if breakout == "LONG" and (price <= ema_val or ema_slope <= ema_slope_min):
                breakout = None
            elif breakout == "SHORT" and (price >= ema_val or ema_slope >= -ema_slope_min):
                breakout = None

            if breakout and vol_ratio < min_vol_ratio:
                breakout = None

            if breakout:
                # ORB方向一致 → 加倍仓位
                boosted = (orb_dir == breakout)
                pos_size = base_pos_size * 2 if boosted else base_pos_size
                qty = int(running_equity * pos_size / price) if price > 0 else 0
                if qty > 0:
                    position = {'entry_price': price, 'direction': breakout, 'qty': qty,
                                'boosted': boosted, 'pos_size': pos_size}

    if position:
        entry = position['entry_price']
        price = bar_list[-1].close
        direction = position['direction']
        cur_pos_size = position.get('pos_size', base_pos_size)
        pnl_pct = (price - entry) / entry * 100 if direction == 'LONG' else (entry - price) / entry * 100
        trades.append({'pnl_pct': pnl_pct, 'reason': 'eod', 'direction': direction, 'boosted': position.get('boosted', False)})
        running_equity += running_equity * cur_pos_size * pnl_pct / 100

    return trades


if __name__ == "__main__":
    stock_data = load_or_fetch(days=28)
    print(f"股票数: {len(stock_data)}\n")

    print("=" * 100)
    print("  策略E + ORB 融合回测")
    print("=" * 100)

    strategies = {
        "E独立": lambda bars, eq: backtest_e_only(bars, eq),
        "ORB独立": lambda bars, eq: backtest_orb_only(split_by_day(bars), eq),
        "E+ORB确认": lambda bars, eq: backtest_e_orb_confirm(bars, eq),
        "E+ORB加倍": lambda bars, eq: backtest_e_orb_boost(bars, eq),
    }

    all_results = {}

    for name, func in strategies.items():
        all_trades = []
        per_stock = {}

        for sym, bars in stock_data.items():
            trades = func(bars, EQUITY)
            for t in trades:
                t['symbol'] = sym
            all_trades.extend(trades)
            per_stock[sym] = trades

        m = calc_metrics(all_trades)

        # 加倍仓位交易的统计
        boosted = [t for t in all_trades if t.get('boosted')]
        boosted_pnl = sum(t['pnl_pct'] for t in boosted) if boosted else 0

        all_results[name] = {"trades": all_trades, "metrics": m, "per_stock": per_stock}

        print(f"\n  ── {name} ──")
        print(f"  总交易: {m['total']}笔 | 胜率: {m['wr']:.1f}% | PF: {m['pf']:.2f}")
        print(f"  累计收益: {m['pnl']:+.2f}% | 最大回撤: {m['max_dd']:.2f}%")
        print(f"  平均赢: {m['avg_win']:+.2f}% | 平均亏: {m['avg_loss']:+.2f}%")
        print(f"  出场分布: {m['reasons']}")
        if boosted:
            print(f"  加倍仓位: {len(boosted)}笔 累计{boosted_pnl:+.2f}%")

    # 逐股对比
    print("\n" + "=" * 100)
    print("  逐股收益对比 (%)")
    print("=" * 100)

    names = list(strategies.keys())
    header = f"  {'股票':6s}"
    for name in names:
        header += f" | {name[:12]:12s}"
    print(header)
    print("  " + "-" * (6 + 15 * len(names)))

    for sym in sorted(stock_data.keys()):
        row = f"  {sym:6s}"
        for name in names:
            trades = all_results[name]["per_stock"].get(sym, [])
            pnl = sum(t['pnl_pct'] for t in trades)
            row += f" | {pnl:+7.2f}%    "
        print(row)

    # 多/空
    print("\n" + "=" * 100)
    print("  多/空分析")
    print("=" * 100)
    for name in names:
        trades = all_results[name]["trades"]
        long_t = [t for t in trades if t['direction'] == 'LONG']
        short_t = [t for t in trades if t['direction'] == 'SHORT']
        long_pnl = sum(t['pnl_pct'] for t in long_t)
        short_pnl = sum(t['pnl_pct'] for t in short_t)
        print(f"  {name:16s} | 做多: {len(long_t):3}笔 {long_pnl:+7.2f}% | 做空: {len(short_t):3}笔 {short_pnl:+7.2f}%")

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(24, 14))
    colors_map = {"E独立": "#F39C12", "ORB独立": "#9B59B6", "E+ORB确认": "#3498DB", "E+ORB加倍": "#2ECC71"}

    # 1. 收益对比
    ax = axes[0][0]
    pnls = [all_results[n]["metrics"]["pnl"] for n in names]
    colors = [colors_map[n] for n in names]
    x = np.arange(len(names))
    bars_plot = ax.bar(x, pnls, 0.6, color=colors, alpha=0.85, edgecolor='white')
    for bar, pnl in zip(bars_plot, pnls):
        y_pos = bar.get_height() + (1 if bar.get_height() >= 0 else -2)
        ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{pnl:+.1f}%', ha='center',
                va='bottom' if bar.get_height() >= 0 else 'top',
                fontsize=10, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.axhline(y=0, color='gray', linewidth=0.8)
    ax.set_title('累计收益对比 (%)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.2, axis='y')

    # 2. PF & 胜率
    ax = axes[0][1]
    pfs = [all_results[n]["metrics"]["pf"] for n in names]
    wrs = [all_results[n]["metrics"]["wr"] for n in names]
    ax.bar(x - 0.2, wrs, 0.35, color='#3498DB', alpha=0.85, label='胜率%')
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, pfs, 0.35, color='#E74C3C', alpha=0.85, label='PF')
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel('胜率 (%)', color='#3498DB')
    ax2.set_ylabel('PF', color='#E74C3C')
    ax.set_title('胜率 vs PF', fontsize=12, fontweight='bold')
    for i, (wr, pf) in enumerate(zip(wrs, pfs)):
        ax.text(i - 0.2, wr + 1, f'{wr:.0f}%', ha='center', fontsize=9, fontweight='bold', color='#3498DB')
        ax2.text(i + 0.2, pf + 0.02, f'{pf:.2f}', ha='center', fontsize=9, fontweight='bold', color='#E74C3C')

    # 3. 热力图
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
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xticks(range(len(syms)))
    ax.set_xticklabels(syms, fontsize=9, rotation=45, ha='right')
    for i in range(len(names)):
        for j in range(len(syms)):
            val = data_matrix[i, j]
            color = 'white' if abs(val) > 8 else 'black'
            ax.text(j, i, f'{val:+.0f}', ha='center', va='center', fontsize=7, color=color)
    ax.set_title('逐股收益热力图 (%)', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax, shrink=0.8)

    # 4. 累计曲线
    ax = axes[1][1]
    for name in names:
        trades = all_results[name]["trades"]
        pnls_list = [t['pnl_pct'] for t in trades]
        if pnls_list:
            cum = np.cumsum(pnls_list)
            ax.plot(range(1, len(cum)+1), cum, linewidth=1.5,
                    color=colors_map[name], label=f'{name} ({cum[-1]:+.1f}%)', alpha=0.85)
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title('累计收益曲线', fontsize=12, fontweight='bold')
    ax.set_xlabel('交易序号')
    ax.set_ylabel('累计收益 (%)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    fig.suptitle('策略E + ORB 融合回测对比', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('/tmp/e_orb_fusion.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n图表已保存: /tmp/e_orb_fusion.png")
