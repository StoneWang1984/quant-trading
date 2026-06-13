"""
策略D风控模块
核心: 偏离度自适应止损 + 日亏损3%停机 + 收盘规则 + 连续亏损暂停
"""

import time
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

from strategy_d.config import (
    SL_BASE, SL_DEVIATION_COEFF, SL_MIN, SL_MAX,
    MAX_DAILY_LOSS, MAX_POSITIONS,
    CONSECUTIVE_LOSS_LIMIT, CONSECUTIVE_LOSS_PAUSE,
    NO_NEW_POSITIONS_BEFORE_CLOSE, FORCE_CLOSE_BEFORE_CLOSE,
)

ET = ZoneInfo("America/New_York")
log = logging.getLogger("StrategyD.Risk")


def calc_adaptive_stop_loss(current_price: float, vwap: float) -> float:
    """根据当前价格偏离VWAP的程度动态计算止损百分比"""
    deviation = abs(current_price - vwap) / vwap if vwap > 0 else 0.02
    sl_pct = min(max(SL_BASE + deviation * SL_DEVIATION_COEFF, SL_MIN), SL_MAX)
    return sl_pct


class StrategyDRiskManager:
    def __init__(self, trading_client: TradingClient):
        self.client = trading_client
        self.daily_start_equity = self._get_equity()
        self.stopped = False
        self.consecutive_losses = 0
        self.pause_until = 0  # timestamp
        self.trade_count_today = 0

    def _get_equity(self) -> float:
        account = self.client.get_account()
        return float(account.equity)

    def _get_cash(self) -> float:
        account = self.client.get_account()
        return float(account.cash)

    def check_daily_loss_limit(self) -> bool:
        """检查是否触发日最大亏损"""
        if self.stopped:
            return False
        current = self._get_equity()
        loss_pct = (current - self.daily_start_equity) / self.daily_start_equity
        if loss_pct <= -MAX_DAILY_LOSS:
            self.stopped = True
            log.warning(f"触发日亏损限制: {loss_pct*100:.2f}% <= -{MAX_DAILY_LOSS*100:.0f}%")
            return False
        return True

    def check_position_limit(self) -> bool:
        positions = self.client.get_all_positions()
        return len(positions) < MAX_POSITIONS

    def check_consecutive_loss_pause(self) -> bool:
        """连续亏损暂停检查"""
        if self.consecutive_losses >= CONSECUTIVE_LOSS_LIMIT:
            if time.time() < self.pause_until:
                remaining = int(self.pause_until - time.time())
                log.debug(f"连续{CONSECUTIVE_LOSS_LIMIT}笔亏损暂停中，剩余{remaining}秒")
                return False
            else:
                self.consecutive_losses = 0
        return True

    def record_trade_result(self, pnl_pct: float):
        """记录交易结果用于连续亏损追踪"""
        self.trade_count_today += 1
        if pnl_pct < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= CONSECUTIVE_LOSS_LIMIT:
                self.pause_until = time.time() + CONSECUTIVE_LOSS_PAUSE
                log.warning(f"连续{CONSECUTIVE_LOSS_LIMIT}笔亏损，暂停{CONSECUTIVE_LOSS_PAUSE}秒")
        else:
            self.consecutive_losses = 0

    def check_adaptive_stop_loss(self, positions_info: list[dict]) -> list[dict]:
        """
        自适应止损检查
        positions_info: [{"symbol", "entry", "current", "vwap", "side", "qty"}]
        """
        to_stop = []
        for info in positions_info:
            entry = info["entry"]
            current = info["current"]
            vwap = info["vwap"]
            symbol = info["symbol"]

            sl_pct = calc_adaptive_stop_loss(current, vwap)

            if info["side"] == "long":
                loss_pct = (entry - current) / entry
            else:
                loss_pct = (current - entry) / entry

            if loss_pct >= sl_pct:
                to_stop.append({
                    "symbol": symbol,
                    "side": info["side"],
                    "qty": info["qty"],
                    "entry": entry,
                    "current": current,
                    "loss_pct": round(loss_pct * 100, 2),
                    "sl_pct": round(sl_pct * 100, 2),
                })
                log.info(f"自适应止损触发: {symbol} loss={loss_pct*100:.2f}% >= sl={sl_pct*100:.2f}% "
                         f"(偏离VWAP {abs(current-vwap)/vwap*100:.2f}%)")

        return to_stop

    def execute_stop_loss(self, stop_list: list[dict]) -> list:
        """执行止损单"""
        results = []
        for item in stop_list:
            try:
                side = OrderSide.SELL if item["side"] == "long" else OrderSide.BUY
                order = MarketOrderRequest(
                    symbol=item["symbol"],
                    qty=item["qty"],
                    side=side,
                    time_in_force=TimeInForce.DAY,
                )
                self.client.submit_order(order)
                results.append({"symbol": item["symbol"], "status": "stopped",
                                "loss_pct": item["loss_pct"], "sl_pct": item["sl_pct"]})
                self.record_trade_result(-item["loss_pct"])
            except Exception as e:
                results.append({"symbol": item["symbol"], "status": "error", "error": str(e)})
        return results

    def is_no_new_position_time(self) -> bool:
        """收盘前不开新仓"""
        now_et = datetime.now(ET)
        close_cutoff = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
        cutoff = close_cutoff.replace(minute=NO_NEW_POSITIONS_BEFORE_CLOSE)
        return now_et >= cutoff

    def is_force_close_time(self) -> bool:
        """收盘前强制平仓"""
        now_et = datetime.now(ET)
        close_time = now_et.replace(hour=16, minute=0, second=0, microsecond=0)
        cutoff = close_time.replace(minute=FORCE_CLOSE_BEFORE_CLOSE)
        return now_et >= cutoff

    def force_close_all(self) -> list:
        """强制平掉所有持仓"""
        results = []
        positions = self.client.get_all_positions()
        for pos in positions:
            try:
                self.client.close_position(pos.symbol)
                results.append({"symbol": pos.symbol, "status": "closed"})
            except Exception as e:
                results.append({"symbol": pos.symbol, "status": "error", "error": str(e)})
        return results

    def calc_allocations(self, candidates: list[dict], equity: float) -> list[dict]:
        """
        按评分加权分配资金，每笔不超过 POSITION_SIZE_PCT
        """
        from strategy_d.config import POSITION_SIZE_PCT

        if not candidates:
            return []

        cash = self._get_cash()
        total_score = sum(c["score"] for c in candidates if c["score"] > 0)
        if total_score <= 0:
            return []

        allocations = []
        remaining = cash

        for i, c in enumerate(candidates):
            if c["score"] <= 0:
                continue
            weight = c["score"] / total_score
            alloc_value = min(cash * weight, equity * POSITION_SIZE_PCT)
            if i == len(candidates) - 1:
                alloc_value = min(remaining, equity * POSITION_SIZE_PCT)

            qty = int(alloc_value / c["price"])
            actual = qty * c["price"]

            if qty > 0:
                allocations.append({
                    "symbol": c["symbol"],
                    "qty": qty,
                    "alloc_value": actual,
                    "weight": round(weight, 4),
                    "price": c["price"],
                })
                remaining -= actual

        return allocations

    def reset_daily(self):
        """日度重置"""
        self.daily_start_equity = self._get_equity()
        self.stopped = False
        self.consecutive_losses = 0
        self.trade_count_today = 0
        log.info("风控日度重置完成")

    def get_status(self) -> dict:
        current = self._get_equity()
        daily_pnl = current - self.daily_start_equity
        daily_pnl_pct = daily_pnl / self.daily_start_equity * 100 if self.daily_start_equity > 0 else 0

        return {
            "daily_start_equity": round(self.daily_start_equity, 2),
            "current_equity": round(current, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "stopped": self.stopped,
            "consecutive_losses": self.consecutive_losses,
            "trade_count_today": self.trade_count_today,
            "max_positions": MAX_POSITIONS,
            "current_positions": len(self.client.get_all_positions()),
            "adaptive_sl": f"{SL_BASE*100:.1f}%+偏离×{SL_DEVIATION_COEFF} 范围[{SL_MIN*100:.1f}%-{SL_MAX*100:.1f}%]",
        }
