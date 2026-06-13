"""
Ross Cameron 风格订单管理
核心:
- 固定 $ 止损 ($0.05-$0.10)
- 2:1 R:R 止盈
- 分批出场: 1/2 @ 2:1 R:R, 1/4 trailing, 1/4 runner
- 时间止损: 2分钟不获利自动平仓
- 不用 Bracket 单 — 手动管理止盈止损
"""

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    MarketOrderRequest, LimitOrderRequest,
)
from alpaca.trading.enums import OrderSide, TimeInForce

from hft_scalper.models import (
    Signal, ScalperPosition, TradeRecord, ExitPhase, StrategyType,
)
from hft_scalper.config import (
    LIMIT_ORDER_OFFSET_CENTS, DEFAULT_TIF,
    EXIT_FIRST_HALF_RR, EXIT_SECOND_QUARTER_TRAILING_CENTS,
    EXIT_RUNNER_TRAILING_CENTS, EXIT_RUNNER_MAX_HOLD_SECONDS,
    TIME_STOP_SECONDS, TIME_STOP_BREAKEVEN_TOLERANCE_CENTS,
)

log = logging.getLogger("HFT.OrderManager")


class OrderManager:
    def __init__(self, trading_client: TradingClient):
        self.client = trading_client
        self._positions: dict[str, ScalperPosition] = {}
        self._trade_log: list[TradeRecord] = []
        self._pending_orders: dict[str, Signal] = {}

    async def submit_signal(self, signal: Signal) -> Optional[str]:
        """根据信号下单 — IOC 限价单（不使用 bracket）"""
        side = OrderSide.BUY if signal.direction == "LONG" else OrderSide.SELL

        try:
            order_id = self._submit_entry_order(signal, side)
            if order_id:
                self._pending_orders[order_id] = signal
                log.info(f"下单: {signal.symbol} {signal.direction} "
                         f"x{signal.position_size} @ ${signal.entry_price:.2f} "
                         f"R:R={signal.reward_risk_ratio:.1f} "
                         f"策略={signal.strategy.value} ID={order_id}")
                return order_id
        except Exception as e:
            log.error(f"下单失败 {signal.symbol}: {e}")
            return None

    def _submit_entry_order(self, signal: Signal, side: OrderSide) -> Optional[str]:
        """提交入场限价单 (IOC)"""
        tif = TimeInForce.IOC if DEFAULT_TIF == "ioc" else TimeInForce.DAY

        order = LimitOrderRequest(
            symbol=signal.symbol,
            qty=signal.position_size,
            side=side,
            limit_price=signal.entry_price,
            time_in_force=tif,
        )

        result = self.client.submit_order(order)
        return str(result.id)

    def on_fill(self, order_id: str, symbol: str, fill_price: float, qty: int, side: str):
        """成交回调 — 建立持仓"""
        signal = self._pending_orders.pop(order_id, None)

        if side == "buy":
            position = ScalperPosition(
                symbol=symbol,
                qty=qty,
                original_qty=qty,
                entry_price=fill_price,
                stop_loss_price=signal.stop_loss if signal else fill_price - 0.10,
                take_profit_price=signal.take_profit if signal else fill_price + 0.20,
                order_id=order_id,
                direction="LONG",
                strategy=signal.strategy if signal else StrategyType.GAP_AND_GO,
                risk_cents=signal.risk_cents if signal else 0.10,
                highest_price=fill_price,
                lowest_price=fill_price,
            )
            self._positions[symbol] = position
            log.info(f"成交: 买入 {symbol} x{qty} @ ${fill_price:.2f} "
                     f"止损=${position.stop_loss_price:.2f} 止盈=${position.take_profit_price:.2f}")

        elif side == "sell":
            # 判断是分批出场还是全部平仓
            if symbol in self._positions:
                pos = self._positions[symbol]
                pnl = (fill_price - pos.entry_price) * qty
                pnl_pct = (fill_price - pos.entry_price) / pos.entry_price * 100
                duration = (datetime.now() - pos.entry_time).total_seconds()

                # 确定出场原因
                exit_reason = self._determine_exit_reason(pos, fill_price)

                pos.qty -= qty

                if pos.qty <= 0:
                    # 全部平仓
                    pos.qty = 0
                    del self._positions[symbol]
                    log.info(f"全部平仓: {symbol} x{qty} @ ${fill_price:.2f} "
                             f"盈亏=${pnl:.2f} ({pnl_pct:+.2f}%) "
                             f"耗时{duration:.0f}秒 原因={exit_reason}")
                else:
                    # 部分平仓
                    if pos.qty <= pos.original_qty // 4:
                        pos.exit_phase = ExitPhase.QUARTER
                    elif pos.qty <= pos.original_qty // 2:
                        pos.exit_phase = ExitPhase.HALF
                    log.info(f"部分平仓: {symbol} x{qty} @ ${fill_price:.2f} "
                             f"剩余{pos.qty}股 阶段={pos.exit_phase.value} "
                             f"盈亏=${pnl:.2f} 原因={exit_reason}")

                # 记录交易
                trade = TradeRecord(
                    trade_id=str(uuid.uuid4())[:8],
                    symbol=symbol,
                    side="BUY",
                    entry_price=pos.entry_price,
                    exit_price=fill_price,
                    qty=qty,
                    pnl=round(pnl, 2),
                    pnl_pct=round(pnl_pct, 2),
                    entry_time=pos.entry_time,
                    exit_time=datetime.now(),
                    duration_seconds=duration,
                    signal_strength=signal.strength if signal else 0,
                    strategy=pos.strategy,
                    exit_reason=exit_reason,
                )
                self._trade_log.append(trade)

    def _determine_exit_reason(self, pos: ScalperPosition, exit_price: float) -> str:
        """判断出场原因"""
        if pos.direction == "LONG":
            if exit_price <= pos.stop_loss_price + 0.01:
                return "stop_loss"
            if exit_price >= pos.take_profit_price - 0.01:
                if pos.exit_phase == ExitPhase.FULL:
                    return "take_profit_half"
                return "take_profit"
            # Trailing stop
            if pos.highest_price > pos.take_profit_price:
                pullback = pos.highest_price - exit_price
                if pullback >= EXIT_SECOND_QUARTER_TRAILING_CENTS:
                    return "trailing"
                if pullback >= EXIT_RUNNER_TRAILING_CENTS:
                    return "runner_trailing"
            # 时间止损
            if pos.hold_seconds > TIME_STOP_SECONDS:
                return "time_stop"
        return "manual"

    def check_scaled_exits(self, symbol: str, current_price: float) -> list[dict]:
        """
        检查分批出场条件 — 每次信号循环调用
        返回需要执行的出场操作列表
        """
        actions = []
        pos = self._positions.get(symbol)
        if not pos or pos.direction != "LONG":
            return actions

        pos.update_price_track(current_price)

        # 1. 止损检查
        if current_price <= pos.stop_loss_price:
            actions.append({
                "symbol": symbol,
                "action": "close_all",
                "reason": "stop_loss",
                "qty": pos.qty,
                "price": current_price,
            })
            return actions

        # 2. 时间止损: 持仓超过2分钟且未盈利
        if pos.hold_seconds > TIME_STOP_SECONDS:
            profit_dollars = current_price - pos.entry_price
            if profit_dollars < TIME_STOP_BREAKEVEN_TOLERANCE_CENTS:
                actions.append({
                    "symbol": symbol,
                    "action": "close_all",
                    "reason": "time_stop",
                    "qty": pos.qty,
                    "price": current_price,
                })
                return actions

        # 3. 分批出场逻辑
        if pos.exit_phase == ExitPhase.FULL:
            # 全仓位 — 检查首次止盈 (2:1 R:R)
            first_target = pos.entry_price + pos.risk_cents * EXIT_FIRST_HALF_RR
            if current_price >= first_target:
                half_qty = pos.original_qty // 2
                if half_qty > 0:
                    actions.append({
                        "symbol": symbol,
                        "action": "sell",
                        "reason": "take_profit_half",
                        "qty": half_qty,
                        "price": current_price,
                    })
                    # 移动止损到保本
                    pos.stop_loss_price = pos.entry_price + 0.01
                    pos.exit_phase = ExitPhase.HALF
                    log.info(f"{symbol}: 1/2仓位止盈 @ ${current_price:.2f}, 止损移至保本")

        elif pos.exit_phase == ExitPhase.HALF:
            # 剩1/2仓位 — 1/4 trailing, 1/4 runner
            if pos.highest_price > pos.take_profit_price:
                pullback = pos.highest_price - current_price

                # 1/4 trailing 出场
                quarter_qty = pos.original_qty // 4
                if pullback >= EXIT_SECOND_QUARTER_TRAILING_CENTS and quarter_qty > 0:
                    actions.append({
                        "symbol": symbol,
                        "action": "sell",
                        "reason": "trailing",
                        "qty": quarter_qty,
                        "price": current_price,
                    })
                    pos.exit_phase = ExitPhase.QUARTER
                    log.info(f"{symbol}: 1/4仓位trailing止盈 @ ${current_price:.2f}")

        elif pos.exit_phase == ExitPhase.QUARTER:
            # 剩1/4 runner — 更宽的 trailing 或时间止损
            if pos.highest_price > pos.take_profit_price * 1.05:
                pullback = pos.highest_price - current_price
                if pullback >= EXIT_RUNNER_TRAILING_CENTS:
                    actions.append({
                        "symbol": symbol,
                        "action": "close_all",
                        "reason": "runner_trailing",
                        "qty": pos.qty,
                        "price": current_price,
                    })

            # Runner 最长持仓时间
            if pos.hold_seconds > EXIT_RUNNER_MAX_HOLD_SECONDS:
                actions.append({
                    "symbol": symbol,
                    "action": "close_all",
                    "reason": "runner_timeout",
                    "qty": pos.qty,
                    "price": current_price,
                })

        return actions

    async def execute_exit_actions(self, actions: list[dict]):
        """执行出场操作"""
        for action in actions:
            symbol = action["symbol"]
            qty = action["qty"]
            try:
                order = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                )
                result = self.client.submit_order(order)
                log.info(f"出场下单: {symbol} x{qty} 原因={action['reason']} ID={result.id}")
            except Exception as e:
                log.error(f"出场下单失败 {symbol}: {e}")

    async def close_position(self, symbol: str) -> Optional[str]:
        """手动平仓"""
        if symbol in self._positions:
            try:
                result = self.client.close_position(symbol)
                log.info(f"手动平仓 {symbol}")
                return str(result.id)
            except Exception:
                try:
                    pos = self._positions[symbol]
                    order = MarketOrderRequest(
                        symbol=symbol,
                        qty=pos.qty,
                        side=OrderSide.SELL,
                        time_in_force=TimeInForce.DAY,
                    )
                    result = self.client.submit_order(order)
                    return str(result.id)
                except Exception as e2:
                    log.error(f"平仓失败 {symbol}: {e2}")
                    return None
        return None

    async def close_all_positions(self) -> list:
        """平掉所有持仓"""
        results = []
        symbols = list(self._positions.keys())
        for sym in symbols:
            order_id = await self.close_position(sym)
            results.append({"symbol": sym, "order_id": order_id})
        return results

    async def cancel_pending_orders(self):
        """取消所有挂单"""
        try:
            orders = self.client.get_orders()
            for o in orders:
                if o.status in ["new", "pending_new", "accepted", "partially_filled"]:
                    try:
                        self.client.cancel_order_by_id(o.id)
                    except Exception:
                        pass
        except Exception as e:
            log.error(f"取消挂单失败: {e}")

    def get_open_positions(self) -> dict[str, ScalperPosition]:
        return self._positions

    def get_trade_log(self, limit: int = 20) -> list[dict]:
        return [t.to_dict() for t in self._trade_log[-limit:]]

    def get_stats(self) -> dict:
        if not self._trade_log:
            return {
                "trades_today": 0, "wins": 0, "losses": 0,
                "win_rate": 0.0, "total_pnl": 0.0,
                "avg_trade_pnl": 0.0, "avg_duration_sec": 0.0,
                "avg_rr": 0.0,
            }

        wins = [t for t in self._trade_log if t.pnl > 0]
        losses = [t for t in self._trade_log if t.pnl <= 0]
        total_pnl = sum(t.pnl for t in self._trade_log)
        avg_pnl = total_pnl / len(self._trade_log)
        avg_dur = sum(t.duration_seconds for t in self._trade_log) / len(self._trade_log)

        # 按策略统计
        strategy_stats = {}
        for t in self._trade_log:
            st = t.strategy.value
            if st not in strategy_stats:
                strategy_stats[st] = {"count": 0, "pnl": 0.0, "wins": 0}
            strategy_stats[st]["count"] += 1
            strategy_stats[st]["pnl"] += t.pnl
            if t.pnl > 0:
                strategy_stats[st]["wins"] += 1

        return {
            "trades_today": len(self._trade_log),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(self._trade_log), 3),
            "total_pnl": round(total_pnl, 2),
            "avg_trade_pnl": round(avg_pnl, 2),
            "avg_duration_sec": round(avg_dur, 1),
            "strategy_breakdown": strategy_stats,
        }
