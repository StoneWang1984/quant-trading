"""
风控止损模块
规则：
  1. 单笔止损 2%（买入后跌破买入价 2% 自动卖出）
  2. 单日最大亏损 5%（达到后当日停止所有交易）
  3. 全仓投入，按评分加权分配资金，不留剩余
  4. 最多同时持有 5 只股票
  5. 日内强制平仓（不持仓过夜）
"""

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce


# ============ 风控参数 ============
MAX_LOSS_PER_TRADE = 0.02       # 单笔止损 2%
MAX_DAILY_LOSS = 0.05           # 单日最大亏损 5%
MAX_POSITIONS = 5               # 最多同时持有数
# ================================


class RiskManager:
    def __init__(self, trading_client: TradingClient):
        self.client = trading_client
        self.daily_start_equity = self._get_equity()
        self.stopped = False

    def _get_equity(self) -> float:
        account = self.client.get_account()
        return float(account.equity)

    def _get_cash(self) -> float:
        account = self.client.get_account()
        return float(account.cash)

    def check_daily_loss_limit(self) -> bool:
        """检查是否触发单日最大亏损"""
        if self.stopped:
            return False
        current_equity = self._get_equity()
        daily_loss_pct = (current_equity - self.daily_start_equity) / self.daily_start_equity
        if daily_loss_pct <= -MAX_DAILY_LOSS:
            self.stopped = True
            return False
        return True

    def check_position_limit(self) -> bool:
        """检查是否超过最大持仓数"""
        positions = self.client.get_all_positions()
        return len(positions) < MAX_POSITIONS

    def calc_allocations(self, candidates: list[dict]) -> list[dict]:
        """
        全仓分配：按评分加权，把所有可用资金分配完，不留剩余

        candidates: [{"symbol": "AAPL", "price": 180.5, "score": 0.85}, ...]
        返回: [{"symbol": "AAPL", "qty": 110, "alloc_value": 19855.0, "weight": 0.25}, ...]
        """
        if not candidates:
            return []

        cash = self._get_cash()
        # 减去已有持仓的占用
        positions = self.client.get_all_positions()
        used_margin = sum(float(p.market_value) for p in positions)
        available = cash  # paper trading 用 cash 即可

        total_score = sum(c["score"] for c in candidates)
        if total_score <= 0:
            return []

        remaining = available
        allocations = []

        for i, c in enumerate(candidates):
            symbol = c["symbol"]
            price = c["price"]
            weight = c["score"] / total_score

            # 最后一只要吃掉所有剩余资金，确保不留零头
            if i == len(candidates) - 1:
                alloc_value = remaining
            else:
                alloc_value = available * weight

            qty = int(alloc_value / price)
            actual_value = qty * price

            if qty > 0:
                allocations.append({
                    "symbol": symbol,
                    "qty": qty,
                    "alloc_value": actual_value,
                    "weight": round(weight, 4),
                    "price": price,
                })
                remaining -= actual_value

        return allocations

    def check_stop_loss(self) -> list[dict]:
        """检查所有持仓是否触发止损"""
        to_stop = []
        positions = self.client.get_all_positions()

        for pos in positions:
            entry_price = float(pos.avg_entry_price)
            current_price = float(pos.current_price)

            if pos.side == "long":
                loss_pct = (entry_price - current_price) / entry_price
                if loss_pct >= MAX_LOSS_PER_TRADE:
                    to_stop.append({
                        "symbol": pos.symbol,
                        "side": "long",
                        "qty": int(float(pos.qty)),
                        "entry": entry_price,
                        "current": current_price,
                        "loss_pct": round(loss_pct * 100, 2),
                    })

        return to_stop

    def execute_stop_loss(self, stop_list: list[dict]) -> list:
        """执行止损单"""
        results = []
        for item in stop_list:
            try:
                order = MarketOrderRequest(
                    symbol=item["symbol"],
                    qty=item["qty"],
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                )
                self.client.submit_order(order)
                results.append({
                    "symbol": item["symbol"],
                    "status": "stopped",
                    "loss_pct": item["loss_pct"],
                })
            except Exception as e:
                results.append({
                    "symbol": item["symbol"],
                    "status": "error",
                    "error": str(e),
                })
        return results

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

    def get_status(self) -> dict:
        """获取风控状态概览"""
        current_equity = self._get_equity()
        daily_pnl = current_equity - self.daily_start_equity
        daily_pnl_pct = daily_pnl / self.daily_start_equity * 100 if self.daily_start_equity > 0 else 0

        return {
            "daily_start_equity": round(self.daily_start_equity, 2),
            "current_equity": round(current_equity, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "stopped": self.stopped,
            "max_positions": MAX_POSITIONS,
            "current_positions": len(self.client.get_all_positions()),
            "stop_loss_pct": MAX_LOSS_PER_TRADE * 100,
            "daily_loss_limit_pct": MAX_DAILY_LOSS * 100,
        }
