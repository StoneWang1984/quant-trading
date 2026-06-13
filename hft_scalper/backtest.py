"""
Ross Cameron 策略历史回测 (yfinance 版本)
使用 yfinance 获取完整分钟K线，模拟完整交易日:
1. 选股 (低流通量 + 跳空 + 催化)
2. 信号生成 (Gap and Go / ORB / VWAP Scalp / Red-to-Green)
3. 固定$止损 + 2:1 R:R + 分批出场
4. 时间止损 (2分钟)
"""

import os
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)

import yfinance as yf
import pandas as pd

from hft_scalper.config import (
    API_KEY, SECRET_KEY, PRICE_MIN, PRICE_MAX,
    MIN_RELATIVE_VOLUME, MIN_INTRADAY_RANGE_PCT, MIN_GAP_PCT,
    OPENING_RANGE_MINUTES,
    STOP_LOSS_CENTS_TIER1, STOP_LOSS_CENTS_TIER2, STOP_LOSS_CENTS_TIER3,
    STOP_LOSS_TIER1_MAX, STOP_LOSS_TIER2_MAX,
    MIN_REWARD_RISK_RATIO,
    TIME_STOP_SECONDS, TIME_STOP_BREAKEVEN_TOLERANCE_CENTS,
    EXIT_FIRST_HALF_RR, EXIT_SECOND_QUARTER_TRAILING_CENTS,
    EXIT_RUNNER_TRAILING_CENTS, EXIT_RUNNER_MAX_HOLD_SECONDS,
    POSITION_SIZE_PCT_NORMAL, POSITION_SIZE_PCT_HIGH_CONV,
    WEIGHT_GAP_AND_GO, WEIGHT_ORB, WEIGHT_VWAP_SCALP, WEIGHT_RED_TO_GREEN,
    SIGNAL_MIN_STRENGTH, TOD_WEIGHT_OPENING, TOD_WEIGHT_MIDDAY_MORNING,
    TOD_WEIGHT_LUNCH, TOD_WEIGHT_AFTERNOON,
)
from hft_scalper.screener import KNOWN_FLOAT

ET = ZoneInfo("America/New_York")


def calc_stop_loss_cents(price: float) -> float:
    if price <= STOP_LOSS_TIER1_MAX:
        return STOP_LOSS_CENTS_TIER1   # $0.08
    elif price <= STOP_LOSS_TIER2_MAX:
        return STOP_LOSS_CENTS_TIER2   # $0.10
    else:
        return STOP_LOSS_CENTS_TIER3   # $0.15


def get_tod_weight(hour: int, minute: int) -> float:
    t = hour * 60 + minute
    if 570 <= t < 630:   return TOD_WEIGHT_OPENING
    elif 630 <= t < 720: return TOD_WEIGHT_MIDDAY_MORNING
    elif 720 <= t < 840: return TOD_WEIGHT_LUNCH
    elif 840 <= t < 930: return TOD_WEIGHT_AFTERNOON
    else: return 0.1


# 回测用的股票池 — 包含更广泛的有数据股票
BACKTEST_UNIVERSE = [
    # 低流通量
    "SOUN", "RKLB", "ASTS", "LUNR", "IONQ", "QBTS", "BBAI", "LASE",
    "RUM", "TRKA", "XERS", "AGBA", "MIRA",
    # 中等流通量高波动
    "SOFI", "RIVN", "LCID", "PLTR", "HOOD", "COIN", "SNAP",
    "MARA", "RIOT", "UPST", "SHOP", "NIO", "AFRM", "RBLX",
    "NVAX", "DNA", "PATH", "IBRX", "QS", "OPEN",
    "MULN", "NKLA", "FSR", "CHPT", "EVGO", "LAZR",
    # 高波动大盘
    "TSLA", "NVDA", "AMD",
]


class BacktestPosition:
    def __init__(self, symbol, entry_price, qty, stop_loss, take_profit, risk_cents, strategy, entry_time):
        self.symbol = symbol
        self.entry_price = entry_price
        self.qty = qty
        self.original_qty = qty
        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.risk_cents = risk_cents
        self.strategy = strategy
        self.entry_time = entry_time
        self.highest_price = entry_price
        self.exit_phase = "full"
        self.closed = False


class BacktestEngine:
    def __init__(self, equity=100000.0):
        self.equity = equity
        self.starting_equity = equity
        self.positions: list[BacktestPosition] = []
        self.closed_trades: list[dict] = []
        self.cooldowns: dict[str, datetime] = {}

    def run(self, days: int = 1):
        print(f"\n{'='*70}")
        print(f"  Ross Cameron 策略回测 (yfinance)")
        print(f"  初始权益: ${self.starting_equity:,.2f}")
        print(f"{'='*70}")

        # 加载数据
        print(f"\n[1] 加载 {len(BACKTEST_UNIVERSE)} 只股票的分钟数据...")
        all_data = self._load_data(days)

        if not all_data:
            print("无法获取数据")
            return

        # 按交易日处理
        trade_dates = sorted(set(
            t.date() for df in all_data.values() for t in df.index
        ))

        for date in trade_dates:
            print(f"\n{'='*70}")
            print(f"  交易日: {date.strftime('%Y-%m-%d')} ({date.strftime('%A')})")
            print(f"{'='*70}")
            self._simulate_day(date, all_data)

        # 汇总报告
        self._report()

    def _load_data(self, days: int) -> dict[str, pd.DataFrame]:
        all_data = {}
        failed = []

        for sym in BACKTEST_UNIVERSE:
            try:
                ticker = yf.Ticker(sym)
                period = f"{days + 3}d"  # 多取几天确保有前日数据
                hist = ticker.history(period=period, interval="1m", prepost=False)
                if len(hist) > 50:
                    all_data[sym] = hist
                    # 获取日期范围
                    dates = hist.index.date
                    print(f"  {sym:6} {len(hist):5d} bars, "
                          f"{min(dates).strftime('%m/%d')}-{max(dates).strftime('%m/%d')}")
                else:
                    failed.append(sym)
            except Exception as e:
                failed.append(sym)

        if failed:
            print(f"  无数据: {', '.join(failed[:10])}")
        print(f"  成功: {len(all_data)}/{len(BACKTEST_UNIVERSE)}")

        return all_data

    def _simulate_day(self, date, all_data: dict[str, pd.DataFrame]):
        """模拟单个交易日"""
        # 提取当天的数据和前日收盘价
        day_data = {}
        prev_closes = {}

        for sym, df in all_data.items():
            day_mask = df.index.date == date
            day_df = df[day_mask]
            if len(day_df) < 60:  # 至少1小时数据
                continue

            # 前日收盘
            prev_mask = df.index.date < date
            prev_df = df[prev_mask]
            if len(prev_df) > 0:
                prev_closes[sym] = prev_df.iloc[-1]['Close']
            else:
                # 用当天开盘前推算
                prev_closes[sym] = day_df.iloc[0]['Open']

            day_data[sym] = day_df

        if not day_data:
            print("  无当天数据")
            return

        # 选股
        print(f"\n[2] 选股...")
        candidates = self._screen(day_data, prev_closes)
        if not candidates:
            print("  无符合条件股票")
            return

        for c in candidates:
            gap_str = f"gap={c['gap_pct']*100:+.1f}%" if c['gap_pct'] != 0 else "no gap"
            print(f"  {c['symbol']:6} ${c['price']:6.2f} float={c['float_m']}M "
                  f"{gap_str} range={c['range_pct']:.1f}% rel_vol={c['rel_vol']:.1f}x "
                  f"score={c['score']:.3f}")

        selected = {c["symbol"]: c for c in candidates}
        selected_syms = [c["symbol"] for c in candidates]

        # 计算开盘区间 (9:30-9:35 ET)
        opening_ranges = {}
        for sym in selected_syms:
            df = day_data[sym]
            orb_bars = df.between_time("09:30", f"09:{30+OPENING_RANGE_MINUTES-1:02d}")
            if len(orb_bars) > 0:
                opening_ranges[sym] = {
                    "high": orb_bars["High"].max(),
                    "low": orb_bars["Low"].min(),
                }

        # 逐分钟模拟
        print(f"\n[3] 逐分钟模拟...")
        signals_count = 0

        # 获取时间轴 (9:30 - 15:45 ET)
        sample_df = list(day_data.values())[0]
        trading_times = sample_df.between_time("09:30", "15:44").index

        for timestamp in trading_times:
            tod_weight = get_tod_weight(timestamp.hour, timestamp.minute)

            # 处理持仓
            self._process_positions(day_data, timestamp)

            # 不在收盘前15分钟开新仓
            if timestamp.hour >= 15 and timestamp.minute >= 45:
                continue

            # 评估信号
            if tod_weight >= 0.2:
                active_positions = [p for p in self.positions if not p.closed]
                if len(active_positions) >= 5:
                    continue

                for sym in selected_syms:
                    if sym in self.cooldowns and timestamp < self.cooldowns[sym]:
                        continue

                    df = day_data[sym]
                    if timestamp not in df.index:
                        continue

                    row = df.loc[timestamp]
                    signal = self._evaluate_signal(
                        sym, row, timestamp, tod_weight,
                        prev_closes.get(sym, 0),
                        opening_ranges.get(sym),
                        df, timestamp,
                        selected[sym].get("range_pct", 0),
                    )

                    if signal:
                        self._open_position(signal)
                        self.cooldowns[sym] = timestamp + timedelta(minutes=3)
                        signals_count += 1

        # 收盘强制平仓
        for pos in self.positions:
            if not pos.closed and pos.symbol in day_data:
                df = day_data[pos.symbol]
                last_price = df.iloc[-1]["Close"]
                hold = (df.index[-1] - pos.entry_time).total_seconds()
                self._close_position(pos, last_price, "eod_close", hold)

        print(f"  信号: {signals_count}, 交易: {len(self.closed_trades)}")

    def _screen(self, day_data, prev_closes) -> list[dict]:
        """日内选股"""
        candidates = []

        for sym, df in day_data.items():
            if len(df) < 60:
                continue

            open_price = df.iloc[0]["Open"]
            last_price = df.iloc[-1]["Close"]
            high = df["High"].max()
            low = df["Low"].min()
            total_vol = df["Volume"].sum()

            if last_price < PRICE_MIN or last_price > PRICE_MAX:
                continue

            range_pct = (high - low) / last_price * 100
            if range_pct < MIN_INTRADAY_RANGE_PCT:
                continue

            prev_close = prev_closes.get(sym, 0)
            gap_pct = (open_price - prev_close) / prev_close if prev_close > 0 else 0

            # 简化相对成交量: 当日每分钟均量 vs 总量比例
            # 用实际成交量估算（简化）
            avg_vol_per_min = total_vol / len(df)
            rel_vol = min(avg_vol_per_min / 5000, 5.0)  # 简化估算

            float_m = KNOWN_FLOAT.get(sym, 0)
            float_score = self._score_float(float_m)
            gap_score = self._score_gap(gap_pct)

            score = (
                float_score * 0.35 +
                gap_score * 0.25 +
                min(rel_vol, 3.0) / 3.0 * 0.20 +
                min(range_pct / 10, 1.0) * 0.10 +
                min(abs(gap_pct) * 5, 1.0) * 0.10
            )

            # 降低门槛以获得更多候选
            if score < 0.2:
                continue

            candidates.append({
                "symbol": sym,
                "price": round(last_price, 2),
                "float_m": float_m,
                "gap_pct": round(gap_pct, 4),
                "range_pct": round(range_pct, 2),
                "rel_vol": round(rel_vol, 2),
                "score": round(score, 4),
                "prev_close": prev_close,
            })

        candidates.sort(key=lambda x: x["score"], reverse=True)
        return candidates[:15]

    def _score_float(self, float_m):
        if float_m <= 0: return 0.3
        if float_m <= 2: return 1.0
        if float_m <= 5: return 0.9
        if float_m <= 10: return 0.7
        if float_m <= 20: return 0.5
        return 0.1

    def _score_gap(self, gap_pct):
        if gap_pct <= 0: return 0.0
        if gap_pct >= 0.10: return 1.0
        if gap_pct >= 0.05: return 0.8
        if gap_pct >= 0.03: return 0.6
        return gap_pct / 0.03 * 0.4

    def _evaluate_signal(self, sym, row, timestamp, tod_weight, prev_close, orb, df, current_time, day_range_pct=0):
        """评估信号"""
        price = row["Close"]
        if price <= 0:
            return None

        # Gap and Go
        gap_score = 0.0
        gap_dir = "NEUTRAL"
        gap_pct = 0
        if prev_close > 0:
            open_price = df.iloc[0]["Open"]
            gap_pct = (open_price - prev_close) / prev_close
            # 只在开盘1小时内触发 gap 信号
            market_minutes = (timestamp.hour - 9) * 60 + timestamp.minute - 30
            if 0 <= market_minutes <= 60 and gap_pct >= MIN_GAP_PCT:
                gap_score = min(gap_pct / 0.10, 1.0) * 0.3
                continuation = (price - prev_close) / prev_close
                cont_score = min(continuation / 0.05, 1.0) * 0.4
                gap_score = min(gap_score + cont_score, 1.0)
                gap_dir = "LONG"

        # ORB — 开盘区间突破（Ross 独立策略，不依赖 gap）
        orb_score = 0.0
        orb_dir = "NEUTRAL"
        if orb and timestamp.hour == 9 and timestamp.minute >= 35:
            if price > orb["high"]:
                breakout_dollars = price - orb["high"]
                breakout = (price - orb["high"]) / orb["high"]
                if breakout_dollars >= 0.05:  # 最低$0.05绝对突破
                    orb_score = min(breakout / 0.01, 1.0)  # 1%突破=满分
                    orb_dir = "LONG"
            elif price < orb["low"]:
                breakdown_dollars = orb["low"] - price
                breakdown = (orb["low"] - price) / orb["low"]
                if breakdown_dollars >= 0.05:  # 最低$0.05绝对突破
                    orb_score = min(breakdown / 0.01, 1.0)
                    orb_dir = "SHORT"
        elif orb and timestamp.hour >= 10 and timestamp.hour <= 12:
            if price > orb["high"]:
                breakout_dollars = price - orb["high"]
                breakout = (price - orb["high"]) / orb["high"]
                if breakout_dollars >= 0.05:
                    orb_score = min(breakout / 0.015, 0.9)  # 1.5%突破
                    orb_dir = "LONG"
            elif price < orb["low"]:
                breakdown_dollars = orb["low"] - price
                breakdown = (orb["low"] - price) / orb["low"]
                if breakdown_dollars >= 0.05:
                    orb_score = min(breakdown / 0.015, 0.9)
                    orb_dir = "SHORT"

        # VWAP Scalp — Ross 风格: 价格回踩 VWAP 后反弹
        vwap_score = 0.0
        vwap_dir = "NEUTRAL"
        lookback = df.loc[:current_time].tail(20)
        if len(lookback) >= 5:
            total_vp = ((lookback["High"] + lookback["Low"] + lookback["Close"]) / 3 * lookback["Volume"]).sum()
            total_vol = lookback["Volume"].sum()
            vwap = total_vp / total_vol if total_vol > 0 else price
            price_vs_vwap = (price - vwap) / vwap if vwap > 0 else 0
            # 价格在 VWAP 上方附近 → 支撑确认做多
            if 0 <= price_vs_vwap <= 0.015:
                vwap_score = min(price_vs_vwap * 40 + 0.3, 0.9)
                vwap_dir = "LONG"
            # 价格刚从下方穿过 VWAP → VWAP bounce
            elif -0.015 <= price_vs_vwap < 0:
                vwap_score = min(abs(price_vs_vwap) * 40 + 0.3, 0.9)
                vwap_dir = "LONG"

        # Red-to-Green
        rtg_score = 0.0
        rtg_dir = "NEUTRAL"
        if prev_close > 0 and price > prev_close:
            breakout_pct = (price - prev_close) / prev_close
            if breakout_pct <= 0.02:
                rtg_score = 0.9 if breakout_pct <= 0.005 else (0.7 if breakout_pct <= 0.01 else 0.4)
                rtg_dir = "LONG"

        # 加权
        raw_strength = (
            gap_score * WEIGHT_GAP_AND_GO +
            orb_score * WEIGHT_ORB +
            vwap_score * WEIGHT_VWAP_SCALP +
            rtg_score * WEIGHT_RED_TO_GREEN
        )

        # Gap boost: 大跳空本身就是强信号，Ross Cameron 风格
        if gap_pct >= 0.05:
            raw_strength *= 1.5
        elif gap_pct >= 0.03:
            raw_strength *= 1.2

        # Red-to-Green 对已跳空股票: 价格远超前日收盘也算确认
        if rtg_score == 0 and prev_close > 0 and price > prev_close and gap_pct >= MIN_GAP_PCT:
            raw_strength += 0.15  # 跳空 + 在前日收盘上方 = 顺趋势确认

        strength = raw_strength * tod_weight

        # 动态阈值: 有跳空降低要求
        threshold = SIGNAL_MIN_STRENGTH * 0.6 if gap_pct >= MIN_GAP_PCT else SIGNAL_MIN_STRENGTH
        if strength < threshold:
            return None

        # 方向
        dirs = {"LONG": 0, "SHORT": 0}
        for score, direction in [(gap_score, gap_dir), (orb_score, orb_dir),
                                  (vwap_score, vwap_dir), (rtg_score, rtg_dir)]:
            if score > 0.2:
                dirs[direction] = dirs.get(direction, 0) + score

        direction = "LONG" if dirs.get("LONG", 0) >= dirs.get("SHORT", 0) else "SHORT"
        if direction == "NEUTRAL":
            return None

        # 止损止盈
        risk_cents = calc_stop_loss_cents(price)

        # 高波动无催化过滤: 日内振幅>8%且无跳空催化 → 跳过
        if day_range_pct > 8 and gap_pct < MIN_GAP_PCT:
            return None
        if direction == "LONG":
            stop_loss = round(price - risk_cents, 4)
            take_profit = round(price + risk_cents * MIN_REWARD_RISK_RATIO, 4)
        else:
            stop_loss = round(price + risk_cents, 4)
            take_profit = round(price - risk_cents * MIN_REWARD_RISK_RATIO, 4)

        # 仓位
        is_high_conv = gap_pct >= MIN_GAP_PCT and rtg_score > 0.3
        pos_pct = POSITION_SIZE_PCT_HIGH_CONV if is_high_conv else POSITION_SIZE_PCT_NORMAL
        qty = int(self.equity * pos_pct / price)
        if qty < 1:
            return None

        # 策略名
        strategy_scores = {
            "gap_and_go": gap_score,
            "orb": orb_score,
            "vwap_scalp": vwap_score,
            "red_to_green": rtg_score,
        }
        strategy = max(strategy_scores, key=strategy_scores.get)

        return {
            "symbol": sym,
            "direction": direction,
            "strength": strength,
            "strategy": strategy,
            "entry_price": price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "risk_cents": risk_cents,
            "qty": qty,
            "is_high_conv": is_high_conv,
            "entry_time": timestamp,
        }

    def _open_position(self, signal: dict):
        pos = BacktestPosition(
            symbol=signal["symbol"],
            entry_price=signal["entry_price"],
            qty=signal["qty"],
            stop_loss=signal["stop_loss"],
            take_profit=signal["take_profit"],
            risk_cents=signal["risk_cents"],
            strategy=signal["strategy"],
            entry_time=signal["entry_time"],
        )
        self.positions.append(pos)

    def _process_positions(self, day_data, current_time):
        for pos in self.positions:
            if pos.closed:
                continue
            if pos.symbol not in day_data:
                continue

            df = day_data[pos.symbol]
            if current_time not in df.index:
                continue

            row = df.loc[current_time]
            price = row["Close"]
            bar_low = row["Low"]
            bar_high = row["High"]
            hold_seconds = (current_time - pos.entry_time).total_seconds()

            if price > pos.highest_price:
                pos.highest_price = price
            if bar_high > pos.highest_price:
                pos.highest_price = bar_high

            # 止损 — 使用 bar Low 检查（1分钟内可能击穿止损）
            if bar_low <= pos.stop_loss:
                self._close_position(pos, pos.stop_loss, "stop_loss", hold_seconds)
                continue

            # 时间止损
            if hold_seconds > TIME_STOP_SECONDS:
                profit_dollars = price - pos.entry_price
                if profit_dollars < TIME_STOP_BREAKEVEN_TOLERANCE_CENTS:
                    self._close_position(pos, price, "time_stop", hold_seconds)
                    continue

            # 首次止盈 (1/2) — 使用 bar High 检查
            if pos.exit_phase == "full":
                first_target = pos.entry_price + pos.risk_cents * EXIT_FIRST_HALF_RR
                if bar_high >= first_target:
                    half_qty = pos.original_qty // 2
                    if half_qty > 0:
                        pos.qty -= half_qty
                        pos.exit_phase = "half"
                        pos.stop_loss = pos.entry_price + 0.01
                        self._record_partial(pos, first_target, half_qty, "take_profit_half", hold_seconds)

            # Trailing (1/4) — 使用 bar High 更新追踪
            elif pos.exit_phase == "half":
                if pos.highest_price > pos.take_profit:
                    pullback = pos.highest_price - price
                    quarter_qty = pos.original_qty // 4
                    if pullback >= EXIT_SECOND_QUARTER_TRAILING_CENTS and quarter_qty > 0:
                        pos.qty -= quarter_qty
                        pos.exit_phase = "quarter"
                        self._record_partial(pos, price, quarter_qty, "trailing", hold_seconds)

            # Runner
            elif pos.exit_phase == "quarter":
                if pos.highest_price > pos.take_profit * 1.05:
                    pullback = pos.highest_price - price
                    if pullback >= EXIT_RUNNER_TRAILING_CENTS:
                        self._close_position(pos, price, "runner_trailing", hold_seconds)
                        continue
                if hold_seconds > EXIT_RUNNER_MAX_HOLD_SECONDS:
                    self._close_position(pos, price, "runner_timeout", hold_seconds)
                    continue

            # 强制满额止盈
            if price >= pos.take_profit * 1.5:
                self._close_position(pos, price, "take_profit_full", hold_seconds)

    def _close_position(self, pos, exit_price, reason, hold_seconds):
        pnl = (exit_price - pos.entry_price) * pos.qty
        pnl_pct = (exit_price - pos.entry_price) / pos.entry_price * 100
        self.equity += pnl
        pos.closed = True
        self.closed_trades.append({
            "symbol": pos.symbol,
            "strategy": pos.strategy,
            "entry_price": pos.entry_price,
            "exit_price": round(exit_price, 4),
            "qty": pos.qty,
            "original_qty": pos.original_qty,
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl_pct, 2),
            "exit_reason": reason,
            "hold_seconds": round(hold_seconds, 0),
            "risk_cents": pos.risk_cents,
        })

    def _record_partial(self, pos, exit_price, qty, reason, hold_seconds):
        pnl = (exit_price - pos.entry_price) * qty
        self.equity += pnl
        self.closed_trades.append({
            "symbol": pos.symbol,
            "strategy": pos.strategy,
            "entry_price": pos.entry_price,
            "exit_price": round(exit_price, 4),
            "qty": qty,
            "original_qty": pos.original_qty,
            "pnl": round(pnl, 2),
            "pnl_pct": round((exit_price - pos.entry_price) / pos.entry_price * 100, 2),
            "exit_reason": reason,
            "hold_seconds": round(hold_seconds, 0),
            "risk_cents": pos.risk_cents,
        })

    def _report(self):
        print(f"\n\n{'='*70}")
        print(f"  回测总结")
        print(f"{'='*70}")

        if not self.closed_trades:
            print("无交易记录")
            return

        # 合并同一开仓的多次出场
        # 用 entry_price + symbol + entry_time 来分组
        from collections import defaultdict
        trade_groups = defaultdict(list)
        for t in self.closed_trades:
            key = f"{t['symbol']}_{t['entry_price']}_{t['strategy']}"
            trade_groups[key].append(t)

        # 计算合并后的统计
        merged_trades = []
        for key, parts in trade_groups.items():
            total_pnl = sum(p["pnl"] for p in parts)
            total_qty = sum(p["qty"] for p in parts)
            merged_trades.append({
                "symbol": parts[0]["symbol"],
                "strategy": parts[0]["strategy"],
                "entry_price": parts[0]["entry_price"],
                "exit_price": parts[-1]["exit_price"],
                "pnl": total_pnl,
                "pnl_pct": total_pnl / (parts[0]["entry_price"] * total_qty) * 100 if total_qty > 0 else 0,
                "exit_reasons": " + ".join(set(p["exit_reason"] for p in parts)),
                "hold_seconds": parts[-1]["hold_seconds"],
                "parts": len(parts),
            })

        total_pnl = sum(t["pnl"] for t in self.closed_trades)
        merged_pnl = sum(t["pnl"] for t in merged_trades)
        wins = [t for t in merged_trades if t["pnl"] > 0]
        losses = [t for t in merged_trades if t["pnl"] <= 0]
        win_rate = len(wins) / len(merged_trades) * 100 if merged_trades else 0

        print(f"\n合并交易次数: {len(merged_trades)} (部分平仓合计)")
        print(f"胜/负: {len(wins)}/{len(losses)}")
        print(f"胜率: {win_rate:.1f}%")
        print(f"总盈亏: ${merged_pnl:+,.2f}")
        print(f"平均盈亏: ${merged_pnl/len(merged_trades):+.2f}" if merged_trades else "")
        print(f"起始权益: ${self.starting_equity:,.2f}")
        print(f"结束权益: ${self.equity:,.2f}")
        print(f"收益率: {(self.equity - self.starting_equity)/self.starting_equity*100:+.2f}%")

        if wins:
            print(f"平均赢利: ${sum(t['pnl'] for t in wins)/len(wins):+.2f}")
        if losses:
            avg_loss_val = sum(t['pnl'] for t in losses) / len(losses)
            print(f"平均亏损: ${avg_loss_val:+.2f}")
            if wins:
                avg_win = sum(t["pnl"] for t in wins) / len(wins)
                avg_loss = abs(sum(t["pnl"] for t in losses) / len(losses))
                print(f"盈亏比: {avg_win/avg_loss:.2f}" if avg_loss > 0 else "")

        # 出场原因
        print(f"\n--- 出场原因 ---")
        reasons = defaultdict(list)
        for t in self.closed_trades:
            reasons[t["exit_reason"]].append(t)
        for reason, trades in sorted(reasons.items()):
            rpnl = sum(t["pnl"] for t in trades)
            rwins = [t for t in trades if t["pnl"] > 0]
            print(f"  {reason:20s}: {len(trades):3d} 笔, 胜率 {len(rwins)/len(trades)*100:.0f}%, 盈亏 ${rpnl:+.2f}")

        # 策略分项
        print(f"\n--- 策略分项 ---")
        strategies = defaultdict(list)
        for t in merged_trades:
            strategies[t["strategy"]].append(t)
        for strategy, trades in sorted(strategies.items(), key=lambda x: sum(t["pnl"] for t in x[1]), reverse=True):
            rpnl = sum(t["pnl"] for t in trades)
            rwins = [t for t in trades if t["pnl"] > 0]
            rwr = len(rwins) / len(trades) * 100 if trades else 0
            print(f"  {strategy:20s}: {len(trades):3d} 笔, 胜率 {rwr:.0f}%, 盈亏 ${rpnl:+.2f}")

        # 个股
        print(f"\n--- 个股 ---")
        sym_trades = defaultdict(list)
        for t in merged_trades:
            sym_trades[t["symbol"]].append(t)
        for sym, trades in sorted(sym_trades.items(), key=lambda x: sum(t["pnl"] for t in x[1]), reverse=True):
            rpnl = sum(t["pnl"] for t in trades)
            print(f"  {sym:8s}: {len(trades):3d} 笔, 盈亏 ${rpnl:+.2f}")

        # 交易明细
        print(f"\n--- 交易明细 ---")
        print(f"{'#':>3} {'股票':6} {'策略':14} {'入场':8} {'出场':8} {'盈亏':9} {'%':7} {'出场':22} {'秒':>5}")
        print("-" * 95)
        for i, t in enumerate(merged_trades[:30]):
            print(f"{i+1:3d} {t['symbol']:6} {t['strategy']:14} "
                  f"${t['entry_price']:6.2f} ${t['exit_price']:6.2f} "
                  f"${t['pnl']:+8.2f} {t['pnl_pct']:+6.2f}% "
                  f"{t['exit_reasons']:22} {t['hold_seconds']:5.0f}")

        if len(merged_trades) > 30:
            print(f"... 共 {len(merged_trades)} 笔")

        # 累计盈亏
        print(f"\n--- 累计盈亏曲线 ---")
        cum = 0
        for i, t in enumerate(merged_trades):
            cum += t["pnl"]
            if (i+1) % 5 == 0 or i == len(merged_trades)-1:
                print(f"  第 {i+1:3d} 笔: 累计 ${cum:+,.2f} (权益 ${self.starting_equity + cum:,.2f})")

        print(f"\n{'='*70}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--equity", type=float, default=100000.0, help="初始权益")
    parser.add_argument("--days", type=int, default=5, help="回测天数")
    args = parser.parse_args()

    engine = BacktestEngine(equity=args.equity)
    engine.run(days=args.days)
