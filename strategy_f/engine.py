"""
策略F交易引擎 — 大盘股VWAP动量 + EMA趋势过滤 + ORB方向确认 + ATR调整止损

四重门控信号:
  1. VWAP带突破（价格 > VWAP + 1.75σ → BUY / 价格 < VWAP - 1.75σ → SELL）
  2. EMA趋势过滤（做多需 price > EMA 且 slope > 0 / 做空需 price < EMA 且 slope < 0）
  3. 成交量确认（当前K线成交量 >= 1.2x均值）
  4. ORB方向确认（信号方向需与当日开盘区间突破方向一致）

止损: SL = 0.8% + |price-VWAP|/VWAP × 0.5 + ATR% × 0.3, 范围 [0.6%, 1.5%]
追踪止盈: 盈利1.5%激活，从峰值回撤0.6%平仓
"""

import json
import time
import logging
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from strategy_f.config import (
    API_KEY, SECRET_KEY, STATUS_FILE,
    BAR_MINUTES, LOOKBACK, STD_MULTIPLIER,
    EMA_PERIOD, EMA_SLOPE_MIN, EMA_SLOPE_LOOKBACK,
    MIN_VOLUME_RATIO,
    ORB_BARS, ORB_MIN_RANGE_PCT, ORB_MAX_RANGE_PCT, ORB_CONFIRM_WINDOW,
    TRAILING_ACTIVATION, TRAILING_DRAWBACK, TAKE_PROFIT,
    SCAN_INTERVAL, SIGNAL_CHECK_INTERVAL,
    SL_BASE, SL_DEVIATION_COEFF, SL_ATR_COEFF, SL_MIN, SL_MAX,
    MAX_DAILY_LOSS, MAX_POSITIONS, CONSECUTIVE_LOSS_LIMIT,
    REENTRY_COOLDOWN_BARS,
)
from strategy_f.screener import screen_stocks
from strategy_f.risk_manager import StrategyFRiskManager, calc_adaptive_stop_loss

ET = ZoneInfo("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("strategy_f.log"),
    ],
)
log = logging.getLogger("StrategyF.Engine")


class StrategyFEngine:
    def __init__(self):
        self.trading_client = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
        self.data_client = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)
        self.risk_mgr = StrategyFRiskManager(self.trading_client)

        self.watchlist = []
        self.last_candidates = []
        self.signals = []
        self.trade_log = []
        self.tracked_positions = {}
        self.running = False

        self.vwap_cache = {}
        self.ema_cache = {}
        self.orb_cache = {}       # {symbol: "LONG"/"SHORT"/None}
        self.cooldown_bars = {}
        self.bar_counter = {}

        log.info("策略F引擎初始化完成")

    def _get_bars(self, symbol, minutes=5, limit=120):
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(minutes, TimeFrameUnit.Minute),
                limit=limit,
                feed=DataFeed.IEX,
            )
            bars = self.data_client.get_stock_bars(request)
            if hasattr(bars, 'data'):
                return bars.data.get(symbol, [])
            return bars[symbol] if symbol in bars else []
        except Exception as e:
            log.warning(f"获取 {symbol} K线失败: {e}")
            return []

    @staticmethod
    def _compute_ema(closes, period):
        if len(closes) < period:
            return None
        k = 2 / (period + 1)
        ema = closes[0]
        for c in closes[1:]:
            ema = c * k + ema * (1 - k)
        return ema

    def _calc_orb_direction(self, bars):
        """计算当日ORB突破方向"""
        if len(bars) < ORB_BARS + 2:
            return None

        or_high = max(b.high for b in bars[:ORB_BARS])
        or_low = min(b.low for b in bars[:ORB_BARS])
        or_mid = (or_high + or_low) / 2

        if or_mid <= 0:
            return None

        or_range_pct = (or_high - or_low) / or_mid
        if or_range_pct < ORB_MIN_RANGE_PCT or or_range_pct > ORB_MAX_RANGE_PCT:
            return None

        for b in bars[ORB_BARS:ORB_BARS + ORB_CONFIRM_WINDOW]:
            if b.close > or_high:
                return "LONG"
            elif b.close < or_low:
                return "SHORT"

        return None

    def _get_daily_bars(self, symbol):
        """获取当日K线用于ORB计算"""
        bars = self._get_bars(symbol, BAR_MINUTES, 100)
        if not bars:
            return []

        today = datetime.now(ET).date()
        day_bars = []
        for bar in bars:
            ts = bar.timestamp
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=ET)
            if ts.date() == today:
                day_bars.append(bar)

        return day_bars

    def _calc_signal(self, symbol):
        """计算四重门控信号"""
        min_bars_needed = max(LOOKBACK, EMA_PERIOD + EMA_SLOPE_LOOKBACK) + 5
        bars = self._get_bars(symbol, BAR_MINUTES, min_bars_needed)
        if len(bars) < LOOKBACK + 10:
            return None

        # VWAP计算
        window = bars[-LOOKBACK:]
        closes_w = []
        total_vp = 0
        total_vol = 0

        for bar in window:
            tp = (bar.high + bar.low + bar.close) / 3
            total_vp += tp * bar.volume
            total_vol += bar.volume
            closes_w.append(bar.close)

        vwap = total_vp / total_vol if total_vol > 0 else sum(closes_w) / len(closes_w)
        std = (sum((c - vwap) ** 2 for c in closes_w) / len(closes_w)) ** 0.5
        price = closes_w[-1]
        upper = vwap + STD_MULTIPLIER * std
        lower = vwap - STD_MULTIPLIER * std

        self.vwap_cache[symbol] = vwap

        # EMA计算
        all_closes = [b.close for b in bars]
        effective_ema_period = min(EMA_PERIOD, len(all_closes) - 1)
        if effective_ema_period < 10:
            ema_val = vwap
            ema_slope = 0
        else:
            ema_val = self._compute_ema(all_closes, effective_ema_period)
            if ema_val is None:
                ema_val = vwap
                ema_slope = 0
            else:
                slope_lookback = min(EMA_SLOPE_LOOKBACK, len(all_closes) - 1)
                if slope_lookback > 0:
                    ema_ago = self._compute_ema(all_closes[:-slope_lookback], min(effective_ema_period, len(all_closes) - slope_lookback))
                    ema_slope = (ema_val - ema_ago) / ema_ago if ema_ago and ema_ago > 0 else 0
                else:
                    ema_slope = 0
        self.ema_cache[symbol] = ema_val

        # 成交量比率
        avg_vol = sum(b.volume for b in window) / len(window) if window else 1
        current_vol = bars[-1].volume
        vol_ratio = current_vol / avg_vol if avg_vol > 0 else 1

        # ATR%
        current_bar = bars[-1]
        atr_pct = (current_bar.high - current_bar.low) / current_bar.close if current_bar.close > 0 else 0

        # ORB方向
        day_bars = self._get_daily_bars(symbol)
        orb_dir = self._calc_orb_direction(day_bars)
        self.orb_cache[symbol] = orb_dir

        # === 四重门控 ===
        signal = "HOLD"
        # 门控1: VWAP突破
        if price > upper:
            breakout = "BUY"
        elif price < lower:
            breakout = "SELL"
        else:
            breakout = None

        if breakout:
            # 门控2: EMA趋势过滤
            if breakout == "BUY":
                if price <= ema_val or ema_slope <= EMA_SLOPE_MIN:
                    breakout = None
            elif breakout == "SELL":
                if price >= ema_val or ema_slope >= -EMA_SLOPE_MIN:
                    breakout = None

        if breakout:
            # 门控3: 成交量确认
            if vol_ratio < MIN_VOLUME_RATIO:
                breakout = None

        if breakout:
            # 门控4: ORB方向确认
            if orb_dir and breakout != orb_dir:
                log.debug(f"ORB过滤: {symbol} 信号={breakout} ORB={orb_dir}, 不一致则过滤")
                breakout = None

        # 重入冷却
        if breakout and self.cooldown_bars.get(symbol, 0) > 0:
            breakout = None

        if breakout == "BUY":
            signal = "BUY"
        elif breakout == "SELL":
            signal = "SELL"

        deviation_pct = abs(price - vwap) / vwap * 100 if vwap > 0 else 0
        current_sl = calc_adaptive_stop_loss(price, vwap, atr_pct) * 100

        trend_confirmed = (price > ema_val and ema_slope > 0) or (price < ema_val and ema_slope < 0)

        return {
            "symbol": symbol,
            "price": round(price, 2),
            "vwap": round(vwap, 2),
            "upper": round(upper, 2),
            "lower": round(lower, 2),
            "signal": signal,
            "ema_value": round(ema_val, 2),
            "ema_slope": round(ema_slope, 6),
            "volume_ratio": round(vol_ratio, 2),
            "trend_confirmed": trend_confirmed,
            "orb_direction": orb_dir or "-",
            "deviation_pct": round(deviation_pct, 2),
            "current_sl_pct": round(current_sl, 2),
            "atr_pct": round(atr_pct * 100, 2),
            "time": datetime.now(ET).isoformat(),
        }

    def _has_position(self, symbol):
        try:
            self.trading_client.get_open_position(symbol)
            return True
        except Exception:
            return False

    def _place_order(self, symbol, side, qty):
        try:
            order = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
            result = self.trading_client.submit_order(order)
            action = "买入" if side == OrderSide.BUY else "卖出"
            record = {
                "time": datetime.now(ET).isoformat(),
                "symbol": symbol,
                "action": action,
                "qty": qty,
                "side": side.value,
                "order_id": str(result.id),
                "status": result.status,
            }
            self.trade_log.append(record)
            log.info(f"{action} {symbol} x{qty} | 订单ID: {result.id}")
            return result
        except Exception as e:
            log.error(f"下单失败 {symbol} {side}: {e}")
            return None

    def _check_trailing_stop(self):
        to_close = []
        positions = self.trading_client.get_all_positions()

        for pos in positions:
            symbol = pos.symbol
            entry = float(pos.avg_entry_price)
            current = float(pos.current_price)
            side = pos.side
            qty = int(float(pos.qty))

            if side == "long":
                if symbol not in self.tracked_positions:
                    self.tracked_positions[symbol] = {
                        "entry": entry, "direction": "LONG", "highest": current
                    }
                tracked = self.tracked_positions[symbol]
                tracked["highest"] = max(tracked["highest"], current)
                best_pct = (tracked["highest"] - entry) / entry

                if best_pct >= TRAILING_ACTIVATION:
                    drawback = (tracked["highest"] - current) / tracked["highest"]
                    if drawback >= TRAILING_DRAWBACK:
                        pnl_pct = (current - entry) / entry * 100
                        to_close.append((symbol, qty, "long", pnl_pct))
                        log.info(f"追踪止盈触发: {symbol} LONG 最高{tracked['highest']:.2f} "
                                 f"现价{current:.2f} 回撤{drawback*100:.2f}% 盈利{pnl_pct:.2f}%")
                else:
                    if current >= entry * (1 + TAKE_PROFIT):
                        to_close.append((symbol, qty, "long", TAKE_PROFIT * 100))
                        log.info(f"固定止盈触发: {symbol} LONG +{TAKE_PROFIT*100:.1f}%")
            else:  # short
                if symbol not in self.tracked_positions:
                    self.tracked_positions[symbol] = {
                        "entry": entry, "direction": "SHORT", "lowest": current
                    }
                tracked = self.tracked_positions[symbol]
                tracked["lowest"] = min(tracked["lowest"], current)
                best_pct = (entry - tracked["lowest"]) / entry

                if best_pct >= TRAILING_ACTIVATION:
                    drawback = (current - tracked["lowest"]) / tracked["lowest"]
                    if drawback >= TRAILING_DRAWBACK:
                        pnl_pct = (entry - current) / entry * 100
                        to_close.append((symbol, qty, "short", pnl_pct))
                        log.info(f"追踪止盈触发: {symbol} SHORT 最低{tracked['lowest']:.2f} "
                                 f"现价{current:.2f} 回撤{drawback*100:.2f}% 盈利{pnl_pct:.2f}%")
                else:
                    if current <= entry * (1 - TAKE_PROFIT):
                        to_close.append((symbol, qty, "short", TAKE_PROFIT * 100))
                        log.info(f"固定止盈触发: {symbol} SHORT +{TAKE_PROFIT*100:.1f}%")

        for symbol, qty, side, pnl_pct in to_close:
            try:
                close_side = OrderSide.SELL if side == "long" else OrderSide.BUY
                self._place_order(symbol, close_side, qty)
                self.risk_mgr.record_trade_result(pnl_pct)
                self.cooldown_bars[symbol] = REENTRY_COOLDOWN_BARS
            except Exception as e:
                log.error(f"追踪止盈平仓失败 {symbol}: {e}")
            finally:
                self.tracked_positions.pop(symbol, None)

        current_symbols = {p.symbol for p in positions}
        stale = [s for s in self.tracked_positions if s not in current_symbols]
        for s in stale:
            del self.tracked_positions[s]

        return to_close

    def _check_adaptive_stop(self):
        positions = self.trading_client.get_all_positions()
        positions_info = []

        for pos in positions:
            symbol = pos.symbol
            vwap = self.vwap_cache.get(symbol, float(pos.current_price))
            current = float(pos.current_price)
            entry = float(pos.avg_entry_price)
            atr_pct = 0
            bars = self._get_bars(symbol, BAR_MINUTES, 2)
            if bars:
                last_bar = bars[-1] if bars else None
                if last_bar and last_bar.close > 0:
                    atr_pct = (last_bar.high - last_bar.low) / last_bar.close

            positions_info.append({
                "symbol": symbol,
                "entry": entry,
                "current": current,
                "vwap": vwap,
                "side": pos.side,
                "qty": int(float(pos.qty)),
                "atr_pct": atr_pct,
                "high": float(pos.current_price) * 1.005,
                "low": float(pos.current_price) * 0.995,
            })

        stop_list = self.risk_mgr.check_adaptive_stop_loss(positions_info)
        if stop_list:
            triggers = [(s['symbol'], s['loss_pct'], s['sl_pct']) for s in stop_list]
            log.warning(f"自适应止损触发: {triggers}")
            results = self.risk_mgr.execute_stop_loss(stop_list)
            for r in results:
                if r["status"] == "stopped":
                    self.tracked_positions.pop(r["symbol"], None)
                    self.cooldown_bars[r["symbol"]] = REENTRY_COOLDOWN_BARS
            return results
        return []

    def scan_and_select(self):
        log.info("开始选股扫描...")
        self.last_candidates = screen_stocks(
            data_client=self.data_client,
            trading_client=self.trading_client,
            top_n=10,
        )
        self.watchlist = [c["symbol"] for c in self.last_candidates]
        log.info(f"监控列表: {self.watchlist}")
        return self.last_candidates

    def check_signals(self):
        self.signals = []
        for symbol in self.watchlist:
            sig = self._calc_signal(symbol)
            if sig:
                self.signals.append(sig)
                if sig["signal"] != "HOLD":
                    log.info(f"  {symbol}: 价格={sig['price']} VWAP={sig['vwap']} "
                             f"EMA={sig['ema_value']} 斜率={sig['ema_slope']:.4f} "
                             f"量比={sig['volume_ratio']:.1f}x ORB={sig['orb_direction']} "
                             f"→ {sig['signal']}")
        for sym in list(self.cooldown_bars.keys()):
            if self.cooldown_bars[sym] > 0:
                self.cooldown_bars[sym] -= 1
            else:
                del self.cooldown_bars[sym]
        return self.signals

    def execute_signals(self):
        if not self.risk_mgr.check_daily_loss_limit():
            log.warning("日亏损限制触发，停止交易！")
            return
        if not self.risk_mgr.check_consecutive_loss_pause():
            return

        # 1. 自适应止损
        self._check_adaptive_stop()

        # 2. 追踪止盈
        self._check_trailing_stop()

        # 3. 收盘前不开新仓
        if self.risk_mgr.is_no_new_position_time():
            log.debug("收盘前，不开新仓")
            return

        # 4. 处理信号
        buy_signals = [s for s in self.signals if s["signal"] == "BUY"]
        sell_signals = [s for s in self.signals if s["signal"] == "SELL"]

        # 先执行卖出
        for sig in sell_signals:
            symbol = sig["symbol"]
            if self._has_position(symbol):
                try:
                    pos = self.trading_client.get_open_position(symbol)
                    if pos.side == "long":
                        qty = int(float(pos.qty))
                        if qty > 0:
                            self._place_order(symbol, OrderSide.SELL, qty)
                            self.tracked_positions.pop(symbol, None)
                except Exception:
                    pass

        # 执行买入
        if buy_signals:
            new_buys = [s for s in buy_signals if not self._has_position(s["symbol"])]
            if not new_buys:
                return

            if not self.risk_mgr.check_position_limit():
                log.info("持仓数已达上限，跳过买入")
                return

            account = self.trading_client.get_account()
            equity = float(account.equity)

            candidates = []
            for sig in new_buys:
                score = 1.0
                for c in self.last_candidates:
                    if c["symbol"] == sig["symbol"]:
                        score = c["score"]
                        break
                candidates.append({
                    "symbol": sig["symbol"],
                    "price": sig["price"],
                    "score": score,
                })

            allocations = self.risk_mgr.calc_allocations(candidates, equity)

            for a in allocations:
                orb_info = self.orb_cache.get(a['symbol'], '-')
                log.info(f"  买入 {a['symbol']}: {a['qty']}股 × ${a['price']:.2f} = "
                         f"${a['alloc_value']:,.2f} (权重{a['weight']*100:.1f}%) ORB={orb_info}")
                self._place_order(a["symbol"], OrderSide.BUY, a["qty"])

    def check_time_rules(self):
        if self.risk_mgr.is_force_close_time():
            positions = self.trading_client.get_all_positions()
            if positions:
                log.warning("收盘前10分钟，强制平仓！")
                self.risk_mgr.force_close_all()
                self.tracked_positions.clear()

        now_et = datetime.now(ET)
        if now_et.hour == 0 and now_et.minute < 5:
            self.risk_mgr.reset_daily()

    def get_status(self):
        account = self.trading_client.get_account()
        risk_status = self.risk_mgr.get_status()

        positions_data = []
        for p in self.trading_client.get_all_positions():
            symbol = p.symbol
            entry = float(p.avg_entry_price)
            current = float(p.current_price)
            vwap = self.vwap_cache.get(symbol, current)
            atr_pct = 0
            bars = self._get_bars(symbol, BAR_MINUTES, 2)
            if bars and bars[-1].close > 0:
                atr_pct = (bars[-1].high - bars[-1].low) / bars[-1].close
            sl_pct = calc_adaptive_stop_loss(current, vwap, atr_pct) * 100

            tracked = self.tracked_positions.get(symbol, {})
            positions_data.append({
                "symbol": symbol,
                "qty": int(float(p.qty)),
                "side": p.side,
                "entry": entry,
                "current": current,
                "pnl": float(p.unrealized_pl),
                "pnl_pct": float(p.unrealized_plpc) * 100,
                "current_sl_pct": round(sl_pct, 2),
                "deviation_pct": round(abs(current - vwap) / vwap * 100, 2) if vwap > 0 else 0,
                "trailing_active": bool(tracked),
                "trailing_peak": tracked.get("highest") or tracked.get("lowest"),
                "ema_value": self.ema_cache.get(symbol),
                "orb_direction": self.orb_cache.get(symbol, "-"),
                "atr_pct": round(atr_pct * 100, 2),
            })

        return {
            "running": self.running,
            "strategy": "strategy_f_momentum_orb",
            "timestamp": datetime.now(ET).isoformat(),
            "watchlist": self.watchlist,
            "signals": [{
                "symbol": s["symbol"],
                "signal": s["signal"],
                "price": s["price"],
                "vwap": s["vwap"],
                "ema_value": s.get("ema_value"),
                "ema_slope": s.get("ema_slope"),
                "volume_ratio": s.get("volume_ratio"),
                "trend_confirmed": s.get("trend_confirmed", False),
                "orb_direction": s.get("orb_direction", "-"),
                "current_sl_pct": s.get("current_sl_pct", 0),
                "deviation_pct": s.get("deviation_pct", 0),
                "atr_pct": s.get("atr_pct", 0),
            } for s in self.signals[-10:]],
            "trade_log": self.trade_log[-20:],
            "risk": risk_status,
            "account": {
                "equity": float(account.equity),
                "cash": float(account.cash),
                "portfolio_value": float(account.portfolio_value),
                "buying_power": float(account.buying_power),
            },
            "positions": positions_data,
            "tracked_positions": {sym: {
                "entry": t.get("entry"),
                "direction": t.get("direction"),
                "highest": t.get("highest"),
                "lowest": t.get("lowest"),
            } for sym, t in self.tracked_positions.items()},
        }

    def save_status(self):
        try:
            status = self.get_status()
            with open(STATUS_FILE, "w") as f:
                json.dump(status, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            log.error(f"状态保存失败: {e}")

    def run(self):
        self.running = True
        log.info("=" * 60)
        log.info("策略F引擎启动 — 大盘股VWAP动量 + EMA + ORB方向确认")
        log.info(f"信号: VWAP {STD_MULTIPLIER}σ突破 + EMA{EMA_PERIOD}趋势 + 量比>{MIN_VOLUME_RATIO} + ORB确认")
        log.info(f"止损: {SL_BASE*100:.1f}%+偏离×{SL_DEVIATION_COEFF}+ATR×{SL_ATR_COEFF} 范围[{SL_MIN*100:.1f}%-{SL_MAX*100:.1f}%]")
        log.info(f"追踪: 盈利{TRAILING_ACTIVATION*100:.1f}%激活, 回撤{TRAILING_DRAWBACK*100:.1f}%平仓")
        log.info(f"ORB: 前{ORB_BARS}根K线区间, 窗口{ORB_CONFIRM_WINDOW}, 范围{ORB_MIN_RANGE_PCT*100:.1f}%-{ORB_MAX_RANGE_PCT*100:.0f}%")
        log.info(f"风控: 日亏{MAX_DAILY_LOSS*100:.0f}% | 最多{MAX_POSITIONS}只 | 连续{CONSECUTIVE_LOSS_LIMIT}笔亏损暂停")
        log.info("=" * 60)

        self.scan_and_select()
        last_scan_time = time.time()

        try:
            while self.running:
                if time.time() - last_scan_time >= SCAN_INTERVAL:
                    self.scan_and_select()
                    last_scan_time = time.time()

                self.check_signals()
                self.execute_signals()
                self.check_time_rules()
                self.save_status()

                time.sleep(SIGNAL_CHECK_INTERVAL)

        except KeyboardInterrupt:
            log.info("收到停止信号，平掉所有持仓...")
            self.risk_mgr.force_close_all()
            self.tracked_positions.clear()
            self.running = False
            self.save_status()
            log.info("策略F引擎已停止")

    def stop(self):
        self.running = False
