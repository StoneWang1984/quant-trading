"""
VWAP 策略对比回测: 动量突破 vs 均值回归
使用 yfinance 5分钟K线数据
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# 策略参数（与 trading_engine.py 一致）
BAR_MINUTES = 5
LOOKBACK = 12
STD_MULTIPLIER = 1.5
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04

UNIVERSE = ["MARA", "INTC", "COIN", "AMZN", "UBER", "TSLA", "NVDA", "AMD", "META", "GOOG"]
DAYS = 5

def calc_vwap_signal(closes, highs, lows, volumes):
    """计算 VWAP 和上下轨"""
    typical = [(h + l + c) / 3 for h, l, c in zip(highs, lows, closes)]
    total_vp = sum(t * v for t, v in zip(typical, volumes))
    total_vol = sum(volumes)
    vwap = total_vp / total_vol if total_vol > 0 else np.mean(closes)
    std = np.std(closes)
    upper = vwap + STD_MULTIPLIER * std
    lower = vwap - STD_MULTIPLIER * std
    return vwap, upper, lower


def backtest_strategy(df, strategy="momentum"):
    """
    回测单个股票
    strategy: "momentum" = 上轨买入，"reversion" = 上轨卖出
    """
    trades = []
    position = None  # {"entry_price", "entry_idx", "direction"}

    for i in range(LOOKBACK, len(df)):
        window = df.iloc[i-LOOKBACK:i]
        closes = window["Close"].values
        highs = window["High"].values
        lows = window["Low"].values
        volumes = window["Volume"].values

        vwap, upper, lower = calc_vwap_signal(closes, highs, lows, volumes)
        price = df.iloc[i]["Close"]
        low = df.iloc[i]["Low"]
        high = df.iloc[i]["High"]

        # 检查现有持仓
        if position:
            entry = position["entry_price"]
            direction = position["direction"]
            pnl_pct = (price - entry) / entry if direction == "LONG" else (entry - price) / entry

            # 止损
            if direction == "LONG" and low <= entry * (1 - STOP_LOSS_PCT):
                exit_price = entry * (1 - STOP_LOSS_PCT)
                pnl = (exit_price - entry) / entry
                trades.append({"pnl_pct": pnl * 100, "reason": "stop_loss", "direction": direction})
                position = None
                continue
            elif direction == "SHORT" and high >= entry * (1 + STOP_LOSS_PCT):
                exit_price = entry * (1 + STOP_LOSS_PCT)
                pnl = (entry - exit_price) / entry
                trades.append({"pnl_pct": pnl * 100, "reason": "stop_loss", "direction": direction})
                position = None
                continue

            # 止盈
            if direction == "LONG" and high >= entry * (1 + TAKE_PROFIT_PCT):
                exit_price = entry * (1 + TAKE_PROFIT_PCT)
                pnl = (exit_price - entry) / entry
                trades.append({"pnl_pct": pnl * 100, "reason": "take_profit", "direction": direction})
                position = None
                continue
            elif direction == "SHORT" and low <= entry * (1 - TAKE_PROFIT_PCT):
                exit_price = entry * (1 - TAKE_PROFIT_PCT)
                pnl = (entry - exit_price) / entry
                trades.append({"pnl_pct": pnl * 100, "reason": "take_profit", "direction": direction})
                position = None
                continue

        # 生成信号
        if position is None:
            if strategy == "momentum":
                # 动量突破：上轨买入，下轨卖出
                if price > upper:
                    position = {"entry_price": price, "direction": "LONG"}
                elif price < lower:
                    position = {"entry_price": price, "direction": "SHORT"}
            else:
                # 均值回归：上轨卖出，下轨买入
                if price > upper:
                    position = {"entry_price": price, "direction": "SHORT"}
                elif price < lower:
                    position = {"entry_price": price, "direction": "LONG"}

    # 收盘未平仓
    if position:
        entry = position["entry_price"]
        price = df.iloc[-1]["Close"]
        direction = position["direction"]
        pnl = (price - entry) / entry if direction == "LONG" else (entry - price) / entry
        trades.append({"pnl_pct": pnl * 100, "reason": "eod", "direction": direction})

    return trades


def run_comparison():
    print("=" * 70)
    print("  VWAP 策略对比回测")
    print(f"  参数: {LOOKBACK}根K线 | {STD_MULTIPLIER}x标准差 | 止损{STOP_LOSS_PCT*100}% | 止盈{TAKE_PROFIT_PCT*100}%")
    print(f"  回测天数: {DAYS}天 | 股票: {len(UNIVERSE)}只")
    print("=" * 70)

    all_momentum = []
    all_reversion = []

    for sym in UNIVERSE:
        try:
            ticker = yf.Ticker(sym)
            period = f"{DAYS + 3}d"
            hist = ticker.history(period=period, interval="5m", prepost=False)
            if len(hist) < 100:
                print(f"  {sym}: 数据不足，跳过")
                continue
        except Exception as e:
            print(f"  {sym}: 获取失败 {e}")
            continue

        m_trades = backtest_strategy(hist, "momentum")
        r_trades = backtest_strategy(hist, "reversion")

        m_pnl = sum(t["pnl_pct"] for t in m_trades)
        r_pnl = sum(t["pnl_pct"] for t in r_trades)

        m_wins = len([t for t in m_trades if t["pnl_pct"] > 0])
        r_wins = len([t for t in r_trades if t["pnl_pct"] > 0])

        all_momentum.extend(m_trades)
        all_reversion.extend(r_trades)

        print(f"  {sym:6} | 动量: {len(m_trades):3}笔 胜率{m_wins/len(m_trades)*100 if m_trades else 0:.0f}% 累计{m_pnl:+.2f}% "
              f"| 回归: {len(r_trades):3}笔 胜率{r_wins/len(r_trades)*100 if r_trades else 0:.0f}% 累计{r_pnl:+.2f}%")

    # 汇总
    print("\n" + "=" * 70)
    print("  汇总对比")
    print("=" * 70)

    for name, trades in [("动量突破", all_momentum), ("均值回归", all_reversion)]:
        if not trades:
            print(f"  {name}: 无交易")
            continue

        total = len(trades)
        wins = [t for t in trades if t["pnl_pct"] > 0]
        losses = [t for t in trades if t["pnl_pct"] <= 0]
        win_rate = len(wins) / total * 100
        total_pnl = sum(t["pnl_pct"] for t in trades)
        avg_win = np.mean([t["pnl_pct"] for t in wins]) if wins else 0
        avg_loss = np.mean([t["pnl_pct"] for t in losses]) if losses else 0
        pnl_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

        # 出场原因统计
        reasons = {}
        for t in trades:
            r = t["reason"]
            reasons[r] = reasons.get(r, 0) + 1

        print(f"\n  【{name}】")
        print(f"  交易次数: {total}")
        print(f"  胜率: {win_rate:.1f}%")
        print(f"  累计收益: {total_pnl:+.2f}%")
        print(f"  平均赢利: {avg_win:+.2f}%")
        print(f"  平均亏损: {avg_loss:+.2f}%")
        print(f"  盈亏比: {pnl_ratio:.2f}")
        print(f"  出场: {dict(reasons)}")

    # 最终结论
    m_total = sum(t["pnl_pct"] for t in all_momentum)
    r_total = sum(t["pnl_pct"] for t in all_reversion)
    m_wr = len([t for t in all_momentum if t["pnl_pct"] > 0]) / len(all_momentum) * 100 if all_momentum else 0
    r_wr = len([t for t in all_reversion if t["pnl_pct"] > 0]) / len(all_reversion) * 100 if all_reversion else 0

    print("\n" + "=" * 70)
    winner = "均值回归" if r_total > m_total else "动量突破"
    print(f"  结论: {winner} 更优")
    print(f"  动量突破: 累计{m_total:+.2f}% 胜率{m_wr:.1f}%")
    print(f"  均值回归: 累计{r_total:+.2f}% 胜率{r_wr:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    run_comparison()
