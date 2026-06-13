"""
策略D交易引擎 — VWAP动量突破 + 偏离度自适应止损 + 2.5%追踪止盈

信号方向: 动量突破（与均值回归相反）
  - 价格 > VWAP + 2σ → BUY（做多，追涨）
  - 价格 < VWAP - 2σ → SELL（做空，追跌）

止损: SL = 1.5% + |price - VWAP|/VWAP × 0.8, 范围 [1.2%, 3.0%]
追踪止盈: 盈利2.5%激活，从峰值回撤1.5%平仓
"""

import json
import time
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from strategy_d.config import (
    API_KEY, SECRET_KEY, STATUS_FILE,
    BAR_MINUTES, LOOKBACK, STD_MULTIPLIER,
    TRAILING_ACTIVATION, TRAILING_DRAWBACK, TAKE_PROFIT,
    SCAN_INTERVAL, SIGNAL_CHECK_INTERVAL,
    SL_BASE, SL_DEVIATION_COEFF, SL_MIN, SL_MAX,
    MAX_DAILY_LOSS, MAX_POSITIONS, CONSECUTIVE_LOSS_LIMIT,
)
from strategy_d.screener import screen_stocks
from strategy_d.risk_manager import StrategyDRiskManager, calc_adaptive_stop_loss

ET = ZoneInfo("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("strategy_d.log"),
    ],
)
log = logging.getLogger("StrategyD.Engine")


class StrategyDEngine:
    def __init__(self):
        self.trading_client = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
        self.data_client = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)
        self.risk_mgr = StrategyDRiskManager(self.trading_client)

        self.watchlist = []
        self.last_candidates = []
        self.signals = []
        self.trade_log = []
        self.tracked_positions = {}  # {symbol: {entry, direction, highest/lowest}}
        self.running = False

        # 缓存每个symbol的VWAP信息
        self.vwap_cache = {}

        log.info("策略D引擎初始化完成")

    def _get_bars(self, symbol, minutes=5, limit=12):
        """获取K线数据（IEX数据源）"""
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

    def _calc_signal(self, symbol):
        """计算VWAP动量突破信号"""
        bars = self._get_bars(symbol, BAR_MINUTES, LOOKBACK)
        if len(bars) < 3:
            return None

        closes = []
        total_vp = 0
        total_vol = 0

        for bar in bars:
            tp = (bar.high + bar.low + bar.close) / 3
            total_vp += tp * bar.volume
            total_vol += bar.volume
            closes.append(bar.close)

        vwap = total_vp / total_vol if total_vol > 0 else sum(closes) / len(closes)
        std = (sum((c - vwap) ** 2 for c in closes) / len(closes)) ** 0.5
        price = closes[-1]
        upper = vwap + STD_MULTIPLIER * std
        lower = vwap - STD_MULTIPLIER * std

        # 缓存VWAP用于自适应止损
        self.vwap_cache[symbol] = vwap

        # 动量突破信号（与均值回归相反）
        signal = "HOLD"
        if price > upper:
            signal = "BUY"    # 突破上轨 → 做多
        elif price < lower:
            signal = "SELL"   # 突破下轨 → 做空

        deviation_pct = abs(price - vwap) / vwap * 100 if vwap > 0 else 0
        current_sl = calc_adaptive_stop_loss(price, vwap) * 100

        return {
            "symbol": symbol,
            "price": round(price, 2),
            "vwap": round(vwap, 2),
            "upper": round(upper, 2),
            "lower": round(lower, 2),
            "signal": signal,
            "deviation_pct": round(deviation_pct, 2),
            "current_sl_pct": round(current_sl, 2),
            "time": datetime.now(ET).isoformat(),
        }

    def _has_position(self, symbol):
        try:
            self.trading_client.get_open_position(symbol)
            return True
        except Exception:
            return False

    def _place_order(self, symbol, side, qty):
        """下单"""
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
        """追踪止盈检查：盈利2.5%激活，从峰值回撤1.5%平仓"""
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
                    # 未激活追踪时，4%固定止盈
                    if current >= entry * (1 + TAKE_PROFIT):
                        to_close.append((symbol, qty, "long", TAKE_PROFIT * 100))
                        log.info(f"固定止盈触发: {symbol} LONG +{TAKE_PROFIT*100:.0f}%")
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
                        log.info(f"固定止盈触发: {symbol} SHORT +{TAKE_PROFIT*100:.0f}%")

        # 执行平仓
        for symbol, qty, side, pnl_pct in to_close:
            try:
                close_side = OrderSide.SELL if side == "long" else OrderSide.BUY
                self._place_order(symbol, close_side, qty)
                self.risk_mgr.record_trade_result(pnl_pct)
            except Exception as e:
                log.error(f"追踪止盈平仓失败 {symbol}: {e}")
            finally:
                self.tracked_positions.pop(symbol, None)

        # 清理已不在持仓中的追踪记录
        current_symbols = {p.symbol for p in positions}
        stale = [s for s in self.tracked_positions if s not in current_symbols]
        for s in stale:
            del self.tracked_positions[s]

        return to_close

    def _check_adaptive_stop(self):
        """自适应止损检查"""
        positions = self.trading_client.get_all_positions()
        positions_info = []

        for pos in positions:
            symbol = pos.symbol
            vwap = self.vwap_cache.get(symbol, float(pos.current_price))
            positions_info.append({
                "symbol": symbol,
                "entry": float(pos.avg_entry_price),
                "current": float(pos.current_price),
                "vwap": vwap,
                "side": pos.side,
                "qty": int(float(pos.qty)),
            })

        stop_list = self.risk_mgr.check_adaptive_stop_loss(positions_info)
        if stop_list:
            triggers = [(s['symbol'], s['loss_pct'], s['sl_pct']) for s in stop_list]
            log.warning(f"自适应止损触发: {triggers}")
            results = self.risk_mgr.execute_stop_loss(stop_list)
            for r in results:
                if r["status"] == "stopped":
                    self.tracked_positions.pop(r["symbol"], None)
            return results
        return []

    def scan_and_select(self):
        """选股扫描"""
        log.info("开始选股扫描...")
        self.last_candidates = screen_stocks(
            data_client=self.data_client,
            trading_client=self.trading_client,
            top_n=8,
        )
        self.watchlist = [c["symbol"] for c in self.last_candidates]
        log.info(f"监控列表: {self.watchlist}")
        return self.last_candidates

    def check_signals(self):
        """检查所有监控股票的信号"""
        self.signals = []
        for symbol in self.watchlist:
            sig = self._calc_signal(symbol)
            if sig:
                self.signals.append(sig)
                if sig["signal"] != "HOLD":
                    log.info(f"  {symbol}: 价格={sig['price']} VWAP={sig['vwap']} "
                             f"上轨={sig['upper']} 下轨={sig['lower']} "
                             f"偏离={sig['deviation_pct']:.2f}% 止损={sig['current_sl_pct']:.2f}% "
                             f"→ {sig['signal']}")
        return self.signals

    def execute_signals(self):
        """根据信号执行交易"""
        # 风控检查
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

        # 先执行卖出（做空信号）
        for sig in sell_signals:
            symbol = sig["symbol"]
            # 如果持有该股多头，先平仓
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

        # 执行买入（做多信号）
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
                log.info(f"  买入 {a['symbol']}: {a['qty']}股 × ${a['price']:.2f} = "
                         f"${a['alloc_value']:,.2f} (权重{a['weight']*100:.1f}%)")
                self._place_order(a["symbol"], OrderSide.BUY, a["qty"])

    def check_time_rules(self):
        """检查时段规则"""
        # 收盘前强制平仓
        if self.risk_mgr.is_force_close_time():
            positions = self.trading_client.get_all_positions()
            if positions:
                log.warning("收盘前5分钟，强制平仓！")
                self.risk_mgr.force_close_all()
                self.tracked_positions.clear()

        # 日度重置检查（美东午夜）
        now_et = datetime.now(ET)
        if now_et.hour == 0 and now_et.minute < 5:
            self.risk_mgr.reset_daily()

    def get_status(self):
        """获取引擎状态"""
        account = self.trading_client.get_account()
        risk_status = self.risk_mgr.get_status()

        positions_data = []
        for p in self.trading_client.get_all_positions():
            symbol = p.symbol
            entry = float(p.avg_entry_price)
            current = float(p.current_price)
            vwap = self.vwap_cache.get(symbol, current)
            sl_pct = calc_adaptive_stop_loss(current, vwap) * 100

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
            })

        return {
            "running": self.running,
            "strategy": "strategy_d_vwap_momentum",
            "timestamp": datetime.now(ET).isoformat(),
            "watchlist": self.watchlist,
            "signals": [{
                "symbol": s["symbol"],
                "signal": s["signal"],
                "price": s["price"],
                "vwap": s["vwap"],
                "current_sl_pct": s.get("current_sl_pct", 0),
                "deviation_pct": s.get("deviation_pct", 0),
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
        """保存状态到文件"""
        try:
            status = self.get_status()
            with open(STATUS_FILE, "w") as f:
                json.dump(status, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            log.error(f"状态保存失败: {e}")

    def run(self):
        """主循环"""
        self.running = True
        log.info("=" * 60)
        log.info("策略D引擎启动 — VWAP动量突破 + 自适应止损")
        log.info(f"策略: 动量突破 | K线: {BAR_MINUTES}min | 标准差: {STD_MULTIPLIER}x")
        log.info(f"止损: {SL_BASE*100:.1f}%+偏离×{SL_DEVIATION_COEFF} 范围[{SL_MIN*100:.1f}%-{SL_MAX*100:.1f}%]")
        log.info(f"追踪: 盈利{TRAILING_ACTIVATION*100:.1f}%激活, 回撤{TRAILING_DRAWBACK*100:.1f}%平仓")
        log.info(f"风控: 日亏{MAX_DAILY_LOSS*100:.0f}% | 最多{MAX_POSITIONS}只 | 连续{CONSECUTIVE_LOSS_LIMIT}笔亏损暂停")
        log.info("=" * 60)

        # 初始选股
        self.scan_and_select()

        last_scan_time = time.time()

        try:
            while self.running:
                # 定期重新选股
                if time.time() - last_scan_time >= SCAN_INTERVAL:
                    self.scan_and_select()
                    last_scan_time = time.time()

                # 检查信号并执行
                self.check_signals()
                self.execute_signals()

                # 时段规则
                self.check_time_rules()

                # 保存状态
                self.save_status()

                time.sleep(SIGNAL_CHECK_INTERVAL)

        except KeyboardInterrupt:
            log.info("收到停止信号，平掉所有持仓...")
            self.risk_mgr.force_close_all()
            self.tracked_positions.clear()
            self.running = False
            self.save_status()
            log.info("策略D引擎已停止")

    def stop(self):
        self.running = False
