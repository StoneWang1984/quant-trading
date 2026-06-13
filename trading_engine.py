"""
自动交易引擎
整合：自动选股 → VWAP动量策略 → 风控止损 → 自动下单

运行方式：
  python trading_engine.py

日志输出到终端，同时保存到 trades.log
"""

import json
import time
import logging
import threading
from datetime import datetime
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from config import API_KEY, SECRET_KEY
from stock_screener import screen_stocks
from risk_manager import RiskManager

# ============ 策略参数 ============
BAR_MINUTES = 5
LOOKBACK = 12
STD_MULTIPLIER = 1.5
TRAILING_ACTIVATION = 0.02    # 盈利2%后激活追踪止盈
TRAILING_DRAWBACK = 0.015     # 从最高点回撤1.5%平仓
SCAN_INTERVAL = 300           # 选股扫描间隔（秒），5分钟
SIGNAL_CHECK_INTERVAL = 60    # 信号检查间隔（秒），1分钟
# ================================

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("trades.log"),
    ],
)
log = logging.getLogger("TradingEngine")


class TradingEngine:
    def __init__(self):
        self.trading_client = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
        self.data_client = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)
        self.risk_mgr = RiskManager(self.trading_client)

        self.watchlist = []       # 当前监控的股票
        self.last_candidates = [] # 最近一次选股结果
        self.signals = []         # 当前信号列表
        self.trade_log = []       # 交易记录
        self.tracked_positions = {}  # 追踪止盈状态 {symbol: {entry, direction, highest/lowest}}
        self.running = False

        log.info("交易引擎初始化完成")

    def _get_bars(self, symbol, minutes=5, limit=12):
        """获取K线数据"""
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(minutes, TimeFrameUnit.Minute),
                limit=limit,
            )
            bars = self.data_client.get_stock_bars(request)
            # 兼容新版 alpaca-py BarSet
            if hasattr(bars, 'data'):
                return bars.data.get(symbol, [])
            return bars[symbol] if symbol in bars else []
        except Exception as e:
            log.warning(f"获取 {symbol} K线失败: {e}")
            return []

    def _calc_signal(self, symbol):
        """计算VWAP均值回归信号"""
        bars = self._get_bars(symbol, BAR_MINUTES, LOOKBACK)
        if len(bars) < 3:
            return None

        total_vp = 0
        total_vol = 0
        closes = []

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

        signal = "HOLD"
        if price > upper:
            signal = "SELL"   # 均值回归：超买卖出
        elif price < lower:
            signal = "BUY"    # 均值回归：超卖买入

        return {
            "symbol": symbol,
            "price": round(price, 2),
            "vwap": round(vwap, 2),
            "upper": round(upper, 2),
            "lower": round(lower, 2),
            "signal": signal,
            "time": datetime.now().isoformat(),
        }

    def _has_position(self, symbol):
        """是否持有该股票"""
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
                "time": datetime.now().isoformat(),
                "symbol": symbol,
                "action": action,
                "qty": qty,
                "side": side.value,
                "order_id": result.id,
                "status": result.status,
            }
            self.trade_log.append(record)
            log.info(f"{action} {symbol} x{qty} | 订单ID: {result.id}")
            return result
        except Exception as e:
            log.error(f"下单失败 {symbol} {side}: {e}")
            return None

    def _check_trailing_stop(self):
        """检查追踪止盈：盈利达阈值后，从最高点回撤超过阈值则平仓"""
        to_close = []
        positions = self.trading_client.get_all_positions()

        for pos in positions:
            symbol = pos.symbol
            entry = float(pos.avg_entry_price)
            current = float(pos.current_price)
            side = pos.side  # "long" or "short"
            qty = int(float(pos.qty))

            if side == "long":
                if symbol not in self.tracked_positions:
                    self.tracked_positions[symbol] = {"entry": entry, "direction": "LONG", "highest": current}
                tracked = self.tracked_positions[symbol]
                tracked["highest"] = max(tracked["highest"], current)
                best_pct = (tracked["highest"] - entry) / entry

                if best_pct >= TRAILING_ACTIVATION:
                    drawback = (tracked["highest"] - current) / tracked["highest"]
                    if drawback >= TRAILING_DRAWBACK:
                        to_close.append(symbol)
                        log.info(f"追踪止盈触发: {symbol} LONG 最高{tracked['highest']:.2f} "
                                 f"现价{current:.2f} 回撤{drawback*100:.2f}% 盈利{(current-entry)/entry*100:.2f}%")
            else:
                if symbol not in self.tracked_positions:
                    self.tracked_positions[symbol] = {"entry": entry, "direction": "SHORT", "lowest": current}
                tracked = self.tracked_positions[symbol]
                tracked["lowest"] = min(tracked["lowest"], current)
                best_pct = (entry - tracked["lowest"]) / entry

                if best_pct >= TRAILING_ACTIVATION:
                    drawback = (current - tracked["lowest"]) / tracked["lowest"]
                    if drawback >= TRAILING_DRAWBACK:
                        to_close.append(symbol)
                        log.info(f"追踪止盈触发: {symbol} SHORT 最低{tracked['lowest']:.2f} "
                                 f"现价{current:.2f} 回撤{drawback*100:.2f}% 盈利{(entry-current)/entry*100:.2f}%")

        # 执行追踪止盈平仓
        for symbol in to_close:
            try:
                pos = self.trading_client.get_open_position(symbol)
                qty = int(float(pos.qty))
                if qty > 0:
                    side = OrderSide.SELL if pos.side == "long" else OrderSide.BUY
                    self._place_order(symbol, side, qty)
                    log.info(f"追踪止盈平仓: {symbol} x{qty}")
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

    def scan_and_select(self):
        """选股扫描"""
        log.info("开始选股扫描...")
        self.last_candidates = screen_stocks(
            data_client=self.data_client,
            trading_client=self.trading_client,
            top_n=5,
        )
        self.watchlist = [c["symbol"] for c in self.last_candidates]
        log.info(f"选股完成，监控列表: {self.watchlist}")
        return self.last_candidates

    def check_signals(self):
        """检查所有监控股票的信号"""
        self.signals = []
        for symbol in self.watchlist:
            sig = self._calc_signal(symbol)
            if sig:
                self.signals.append(sig)
                log.info(f"  {symbol}: 价格={sig['price']} VWAP={sig['vwap']} "
                         f"上轨={sig['upper']} 下轨={sig['lower']} → {sig['signal']}")
        return self.signals

    def execute_signals(self):
        """根据信号和风控执行交易 — 全仓分配"""
        # 先检查风控
        if not self.risk_mgr.check_daily_loss_limit():
            log.warning("已触发单日最大亏损限制，停止交易！")
            return

        # 检查追踪止盈（优先于固定止损）
        trailing_closes = self._check_trailing_stop()

        # 检查止损
        stop_list = self.risk_mgr.check_stop_loss()
        if stop_list:
            log.warning(f"触发止损: {stop_list}")
            self.risk_mgr.execute_stop_loss(stop_list)

        # 收集买入信号和卖出信号
        buy_signals = [s for s in self.signals if s["signal"] == "BUY"]
        sell_signals = [s for s in self.signals if s["signal"] == "SELL"]

        # 先执行卖出（释放资金）
        for sig in sell_signals:
            symbol = sig["symbol"]
            if self._has_position(symbol):
                try:
                    pos = self.trading_client.get_open_position(symbol)
                    qty = int(float(pos.qty))
                    if qty > 0:
                        self._place_order(symbol, OrderSide.SELL, qty)
                except Exception:
                    pass

        # 全仓买入：把所有可用资金按评分加权分配
        if buy_signals:
            # 只买还没持仓的
            new_buys = [s for s in buy_signals if not self._has_position(s["symbol"])]
            if not new_buys:
                return

            if not self.risk_mgr.check_position_limit():
                log.info("持仓数已达上限，跳过买入")
                return

            # 用选股评分构建 candidates
            candidates = []
            for sig in new_buys:
                # 从 last_candidates 找评分
                score = 1.0
                if hasattr(self, 'last_candidates'):
                    for c in self.last_candidates:
                        if c["symbol"] == sig["symbol"]:
                            score = c["score"]
                            break
                candidates.append({
                    "symbol": sig["symbol"],
                    "price": sig["price"],
                    "score": score,
                })

            allocations = self.risk_mgr.calc_allocations(candidates)
            total_alloc = sum(a["alloc_value"] for a in allocations)

            log.info(f"全仓分配: 总计 ${total_alloc:,.2f}")
            for a in allocations:
                log.info(f"  {a['symbol']}: {a['qty']}股 x ${a['price']:.2f} = ${a['alloc_value']:,.2f} (权重{a['weight']*100:.1f}%)")
                self._place_order(a["symbol"], OrderSide.BUY, a["qty"])

    def get_status(self):
        """获取引擎状态（供仪表盘读取）"""
        account = self.trading_client.get_account()
        risk_status = self.risk_mgr.get_status()

        return {
            "running": self.running,
            "watchlist": self.watchlist,
            "signals": self.signals,
            "trade_log": self.trade_log[-20:],  # 最近20笔
            "risk": risk_status,
            "account": {
                "equity": float(account.equity),
                "cash": float(account.cash),
                "portfolio_value": float(account.portfolio_value),
                "buying_power": float(account.buying_power),
            },
            "positions": [
                {
                    "symbol": p.symbol,
                    "qty": int(float(p.qty)),
                    "side": p.side,
                    "entry": float(p.avg_entry_price),
                    "current": float(p.current_price),
                    "pnl": float(p.unrealized_pl),
                    "pnl_pct": float(p.unrealized_plpc) * 100,
                }
                for p in self.trading_client.get_all_positions()
            ],
        }

    def save_status(self):
        """保存状态到文件（供仪表盘读取）"""
        status = self.get_status()
        with open("engine_status.json", "w") as f:
            json.dump(status, f, indent=2, ensure_ascii=False)

    def run(self):
        """主循环"""
        self.running = True
        log.info("=" * 50)
        log.info("交易引擎启动")
        log.info(f"策略: VWAP均值回归 | K线: {BAR_MINUTES}min | 标准差: {STD_MULTIPLIER}x")
        log.info(f"风控: 止损2% | 追踪止盈(盈利{TRAILING_ACTIVATION*100}%激活,回撤{TRAILING_DRAWBACK*100}%平仓) | 日亏5% | 全仓分配")
        log.info("=" * 50)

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

                # 保存状态
                self.save_status()

                time.sleep(SIGNAL_CHECK_INTERVAL)

        except KeyboardInterrupt:
            log.info("收到停止信号，平掉所有持仓...")
            results = self.risk_mgr.force_close_all()
            log.info(f"平仓结果: {results}")
            self.running = False
            log.info("交易引擎已停止")

    def stop(self):
        self.running = False


# 全局引擎实例（供仪表盘使用）
_engine_instance = None


def get_engine() -> TradingEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = TradingEngine()
    return _engine_instance


def start_engine_in_thread():
    """在后台线程启动引擎"""
    engine = get_engine()
    t = threading.Thread(target=engine.run, daemon=True)
    t.start()
    return engine


if __name__ == "__main__":
    engine = TradingEngine()
    engine.run()
