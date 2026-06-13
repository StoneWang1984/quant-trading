"""
Ross Cameron 风格 HFT 剥头皮引擎
核心: 开盘1小时黄金时段 + Gap and Go + 分批出场 + 时间止损
asyncio 异步架构，并发运行数据流、信号评估、风控监控
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.trading.stream import TradingStream
from alpaca.trading.enums import QueryOrderStatus

from hft_scalper.config import (
    API_KEY, SECRET_KEY, STATUS_FILE,
    SIGNAL_EVALUATION_INTERVAL, SCAN_INTERVAL_SECONDS,
    OPENING_RANGE_MINUTES,
)
from hft_scalper.data_manager import DataManager
from hft_scalper.screener import ScalperScreener
from hft_scalper.signal_engine import SignalEngine
from hft_scalper.order_manager import OrderManager
from hft_scalper.risk_manager import ScalperRiskManager
from hft_scalper.models import TradeRecord

ET = ZoneInfo("America/New_York")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "scalper.log")),
    ],
)
log = logging.getLogger("HFT.Engine")


class ScalperEngine:
    def __init__(self):
        self.trading_client = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
        self.data_client = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

        self.data_manager = DataManager()
        self.screener = ScalperScreener(self.trading_client, self.data_client)
        self.signal_engine = SignalEngine(self.data_manager, screener=self.screener)
        self.order_manager = OrderManager(self.trading_client)
        self.risk_manager = ScalperRiskManager(self.trading_client)

        self.watchlist: list[str] = []
        self.candidates: list[dict] = []
        self.running = False

        self._trading_stream = None

    async def run(self):
        """启动引擎主循环"""
        self.running = True
        now_et = datetime.now(ET)
        log.info("=" * 60)
        log.info("Ross Cameron 风格 HFT 剥头皮引擎启动")
        log.info(f"美东时间: {now_et.strftime('%Y-%m-%d %H:%M:%S')}")
        log.info("策略: Gap and Go + ORB + VWAP Scalp + Red-to-Green")
        log.info("止盈: 2:1 R:R 分批出场 | 止损: $0.05-$0.10 固定")
        log.info("时段: 9:30-10:30 黄金 | 12:00-14:00 降权")
        log.info("=" * 60)

        # 初始选股
        self.candidates = self.screener.scan()
        self.watchlist = [c["symbol"] for c in self.candidates]

        # 传递前日收盘价到信号引擎
        for c in self.candidates:
            prev_close = self.screener.get_previous_close(c["symbol"])
            if prev_close > 0:
                self.signal_engine.set_previous_close(c["symbol"], prev_close)

        # 加载历史K线 + 订阅实时数据
        for sym in self.watchlist:
            self.data_manager.load_historical_bars(sym)
        self.data_manager.subscribe_symbols(self.watchlist)

        # 启动交易流
        self._trading_stream = TradingStream(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
        self._trading_stream.subscribe_trade_updates(self._on_trade_update)

        # 并发运行所有任务
        try:
            await asyncio.gather(
                self._data_stream_task(),
                self._trading_stream_task(),
                self._signal_loop(),
                self._scaled_exit_loop(),
                self._risk_monitor_loop(),
                self._screener_loop(),
                self._status_save_loop(),
                self._position_sync_loop(),
                self._opening_range_tracker(),
                self._daily_reset_check(),
            )
        except KeyboardInterrupt:
            log.info("收到停止信号")
        finally:
            await self.shutdown()

    async def _data_stream_task(self):
        """运行数据 WebSocket"""
        await self.data_manager.start()

    async def _trading_stream_task(self):
        """运行交易 WebSocket"""
        if self._trading_stream:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._trading_stream.run)

    async def _on_trade_update(self, update):
        """交易更新回调"""
        if update.event in ["fill", "partial_fill"]:
            order_id = str(update.order.id)
            symbol = update.order.symbol
            fill_price = float(update.order.filled_avg_price or update.price)
            qty = int(update.order.filled_qty or update.order.qty)
            side = update.order.side.value

            self.order_manager.on_fill(order_id, symbol, fill_price, qty, side)

            # 设置冷却
            self.signal_engine.set_cooldown(symbol)

            # 记录交易到风控（仅完全平仓时）
            if symbol not in self.order_manager.get_open_positions():
                trade_log = self.order_manager.get_trade_log(1)
                if trade_log:
                    t = trade_log[0]
                    from hft_scalper.models import StrategyType
                    record = TradeRecord(
                        trade_id=t["trade_id"],
                        symbol=t["symbol"],
                        side=t["side"],
                        entry_price=t["entry_price"],
                        exit_price=t["exit_price"],
                        qty=t["qty"],
                        pnl=t["pnl"],
                        pnl_pct=t["pnl_pct"],
                        strategy=StrategyType(t.get("strategy", "gap_and_go")),
                        exit_reason=t.get("exit_reason", ""),
                    )
                    self.risk_manager.record_trade(record)

        elif update.event in ["canceled", "expired", "rejected"]:
            log.info(f"订单 {update.order.id} {update.event}")

    async def _signal_loop(self):
        """每秒评估信号 — Ross 风格: 只在有效时段交易"""
        while self.running:
            try:
                # 时段检查
                if self.risk_manager.is_no_new_position_time():
                    await asyncio.sleep(SIGNAL_EVALUATION_INTERVAL)
                    continue

                account = self.trading_client.get_account()
                equity = float(account.equity)

                for symbol in self.watchlist:
                    signal = self.signal_engine.evaluate(symbol, equity)
                    if signal:
                        can, reason = self.risk_manager.can_trade(
                            signal_strength=signal.strength,
                            is_high_conviction=signal.is_high_conviction,
                        )
                        if can:
                            await self.order_manager.submit_signal(signal)
                        else:
                            log.debug(f"信号被风控拦截: {symbol} {reason}")

            except Exception as e:
                log.error(f"信号评估异常: {e}")

            await asyncio.sleep(SIGNAL_EVALUATION_INTERVAL)

    async def _scaled_exit_loop(self):
        """每秒检查分批出场 — Ross 核心机制"""
        while self.running:
            try:
                positions = self.order_manager.get_open_positions()
                for symbol, pos in list(positions.items()):
                    proxy = self.data_manager.get_orderbook_proxy(symbol)
                    if not proxy:
                        continue

                    current_price = proxy.mid_price
                    if current_price <= 0:
                        continue

                    # 检查分批出场条件
                    actions = self.order_manager.check_scaled_exits(symbol, current_price)
                    if actions:
                        await self.order_manager.execute_exit_actions(actions)

            except Exception as e:
                log.error(f"分批出场检查异常: {e}")

            await asyncio.sleep(1)

    async def _risk_monitor_loop(self):
        """每2秒检查风控"""
        while self.running:
            try:
                # 日亏损停机
                can, reason = self.risk_manager.can_trade()
                if not can and "日亏损" in reason:
                    log.warning(f"风控停机: {reason}")
                    await self.order_manager.close_all_positions()

                # 收盘强制平仓
                if self.risk_manager.is_force_close_time():
                    positions = self.order_manager.get_open_positions()
                    if positions:
                        log.warning("收盘强制平仓")
                        await self.order_manager.close_all_positions()

            except Exception as e:
                log.error(f"风控检查异常: {e}")
            await asyncio.sleep(2)

    async def _screener_loop(self):
        """每5分钟重新选股"""
        while self.running:
            await asyncio.sleep(SCAN_INTERVAL_SECONDS)
            try:
                new_candidates = self.screener.scan()
                new_symbols = [c["symbol"] for c in new_candidates]

                added = set(new_symbols) - set(self.watchlist)
                removed = set(self.watchlist) - set(new_symbols)

                # 先更新 watchlist 和 candidates（即使后续订阅失败也不影响信号）
                self.watchlist = new_symbols
                self.candidates = new_candidates

                if added:
                    for sym in added:
                        try:
                            self.data_manager.load_historical_bars(sym)
                            prev_close = self.screener.get_previous_close(sym)
                            if prev_close > 0:
                                self.signal_engine.set_previous_close(sym, prev_close)
                        except Exception as e:
                            log.warning(f"加载 {sym} 历史数据失败: {e}")
                    try:
                        self.data_manager.subscribe_symbols(list(added))
                        log.info(f"新增监控: {added}")
                    except Exception as e:
                        log.warning(f"订阅新股票数据失败: {e}")

                if removed:
                    try:
                        self.data_manager.unsubscribe_symbols(list(removed))
                        log.info(f"移除监控: {removed}")
                    except Exception as e:
                        log.warning(f"取消订阅失败: {e}")

            except Exception as e:
                log.error(f"选股异常: {e}", exc_info=True)

    async def _opening_range_tracker(self):
        """追踪开盘区间 — 在开盘5分钟标记完成"""
        while self.running:
            try:
                now_et = datetime.now(ET)
                market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
                range_end = now_et.replace(
                    hour=9, minute=30 + OPENING_RANGE_MINUTES, second=0, microsecond=0
                )

                # 开盘5分钟后，标记所有监控股的区间完成
                if now_et >= range_end:
                    for sym in self.watchlist:
                        orb = self.data_manager.get_opening_range(sym)
                        if orb and not orb.is_complete:
                            orb.is_complete = True
                            if orb.midpoint > 0:
                                orb.range_pct = (orb.high - orb.low) / orb.midpoint * 100
                            # 同步到信号引擎
                            self.signal_engine.update_opening_range(
                                sym, orb.high, orb.low, True
                            )

                    # 只在开盘5-6分钟执行一次
                    await asyncio.sleep(60)
                    continue

            except Exception as e:
                log.error(f"开盘区间追踪异常: {e}")

            await asyncio.sleep(5)

    async def _daily_reset_check(self):
        """每日重置检查 — 美东午夜重置"""
        while self.running:
            try:
                now_et = datetime.now(ET)
                if now_et.hour == 0 and now_et.minute < 5:
                    self.risk_manager.reset_daily()
                    log.info("日度重置完成")
                    await asyncio.sleep(300)  # 等5分钟避免重复
            except Exception as e:
                log.error(f"日度重置异常: {e}")
            await asyncio.sleep(60)

    async def _status_save_loop(self):
        """每5秒保存状态"""
        while self.running:
            try:
                self.save_status()
            except Exception as e:
                log.error(f"状态保存异常: {e}")
            await asyncio.sleep(5)

    async def _position_sync_loop(self):
        """每10秒同步持仓状态"""
        while self.running:
            try:
                positions = self.trading_client.get_all_positions()
                for pos in positions:
                    sym = pos.symbol
                    if sym in self.order_manager.get_open_positions():
                        local_pos = self.order_manager.get_open_positions()[sym]
                        local_pos.unrealized_pnl = float(pos.unrealized_pl)
                        local_pos.unrealized_pnl_pct = float(pos.unrealized_plpc) * 100
            except Exception as e:
                log.error(f"持仓同步异常: {e}")
            await asyncio.sleep(10)

    def save_status(self):
        """保存状态到 JSON"""
        try:
            account = self.trading_client.get_account()
        except Exception:
            account = None

        try:
            risk_status = self.risk_manager.get_status()
        except Exception:
            risk_status = {}

        # 安全序列化 candidates — 只保留可序列化字段
        safe_candidates = []
        for c in self.candidates[:10]:
            try:
                safe_candidates.append({
                    k: v for k, v in c.items()
                    if isinstance(v, (str, int, float, bool, list, dict, type(None)))
                })
            except Exception:
                pass

        status = {
            "running": self.running,
            "strategy": "ross_cameron_scalper",
            "timestamp": datetime.now(ET).isoformat(),
            "watchlist": self.watchlist,
            "candidates": safe_candidates,
            "open_positions": {},
            "trade_log": self.order_manager.get_trade_log(20),
            "stats": self.order_manager.get_stats(),
            "risk": risk_status,
            "account": {},
            "opening_ranges": {},
        }

        try:
            status["open_positions"] = {
                sym: pos.to_dict() for sym, pos in self.order_manager.get_open_positions().items()
            }
        except Exception:
            pass

        try:
            if account:
                status["account"] = {
                    "equity": float(account.equity),
                    "cash": float(account.cash),
                    "portfolio_value": float(account.portfolio_value),
                    "buying_power": float(account.buying_power),
                }
        except Exception:
            pass

        try:
            status["opening_ranges"] = {
                sym: orb.to_dict() for sym, orb in self.data_manager._opening_ranges.items()
            }
        except Exception:
            pass

        with open(STATUS_FILE, "w") as f:
            json.dump(status, f, indent=2, ensure_ascii=False, default=str)

    async def shutdown(self):
        """关闭引擎"""
        log.info("正在关闭引擎...")
        self.running = False

        await self.order_manager.cancel_pending_orders()
        await self.order_manager.close_all_positions()
        await self.data_manager.stop()

        self.save_status()
        log.info("HFT 引擎已关闭")
