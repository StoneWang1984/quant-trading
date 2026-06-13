"""
Ross Cameron 风格风控模块
- 日最大亏损 3% → 停机
- 每日最大 200 笔交易
- 最多 5 只同时持仓
- 连续3笔亏损暂停5分钟
- 时段限制: 开盘1小时重点，午餐时段降权
- 收盘前控制
"""

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient

from hft_scalper.config import (
    MAX_DAILY_LOSS_PCT, MAX_TRADES_PER_DAY,
    MAX_OPEN_POSITIONS, CONSECUTIVE_LOSS_LIMIT,
    CONSECUTIVE_LOSS_PAUSE_SECONDS,
    POSITION_SIZE_PCT_NORMAL, POSITION_SIZE_PCT_HIGH_CONV,
)
from hft_scalper.models import TradeRecord

log = logging.getLogger("HFT.RiskManager")

ET = ZoneInfo("America/New_York")


def _et_now() -> datetime:
    return datetime.now(ET)


def _market_minutes() -> int:
    """返回距开盘的分钟数（9:30 ET = 0）"""
    now = _et_now()
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    return (now - market_open).total_seconds() / 60


class ScalperRiskManager:
    def __init__(self, trading_client: TradingClient):
        self.client = trading_client
        self.daily_start_equity = self._get_equity()
        self.trades_today = 0
        self.consecutive_losses = 0
        self.pause_until: datetime = datetime.min
        self.stopped = False
        self.stopped_reason: str = ""

    def _get_equity(self) -> float:
        account = self.client.get_account()
        return float(account.equity)

    def can_trade(self, signal_strength: float = 0.0, is_high_conviction: bool = False) -> tuple[bool, str]:
        """检查是否允许交易"""
        if self.stopped:
            return False, f"已停止: {self.stopped_reason}"

        # 日亏损限制
        current_equity = self._get_equity()
        daily_loss_pct = (current_equity - self.daily_start_equity) / self.daily_start_equity
        if daily_loss_pct <= -MAX_DAILY_LOSS_PCT:
            self.stopped = True
            self.stopped_reason = f"日亏损 {daily_loss_pct*100:.2f}% 超限"
            return False, self.stopped_reason

        # 交易次数限制
        if self.trades_today >= MAX_TRADES_PER_DAY:
            return False, f"今日已达 {MAX_TRADES_PER_DAY} 笔上限"

        # 持仓数限制
        positions = self.client.get_all_positions()
        if len(positions) >= MAX_OPEN_POSITIONS:
            return False, f"持仓数已达 {MAX_OPEN_POSITIONS} 上限"

        # 连续亏损暂停
        if datetime.now() < self.pause_until:
            remaining = (self.pause_until - datetime.now()).seconds
            return False, f"连续亏损暂停中，剩余 {remaining}秒"

        # 时段控制
        market_min = _market_minutes()
        now_et = _et_now()

        # 收盘前15分钟不开新仓
        close_time = now_et.replace(hour=15, minute=45, second=0, microsecond=0)
        if now_et >= close_time:
            return False, "收盘前不开新仓"

        # 开盘前不能交易
        if market_min < 0:
            return False, "未开盘"

        return True, "OK"

    def is_force_close_time(self) -> bool:
        """是否到强制平仓时间 (15:55 ET)"""
        now_et = _et_now()
        close_time = now_et.replace(hour=15, minute=55, second=0, microsecond=0)
        return now_et >= close_time

    def is_no_new_position_time(self) -> bool:
        """是否到不开新仓时间"""
        now_et = _et_now()
        no_new_time = now_et.replace(hour=15, minute=45, second=0, microsecond=0)
        return now_et >= no_new_time

    def get_position_size_pct(self, is_high_conviction: bool = False) -> float:
        """根据确信度返回仓位比例"""
        return POSITION_SIZE_PCT_HIGH_CONV if is_high_conviction else POSITION_SIZE_PCT_NORMAL

    def record_trade(self, trade: TradeRecord):
        """记录交易结果"""
        self.trades_today += 1
        if trade.pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= CONSECUTIVE_LOSS_LIMIT:
                self.pause_until = datetime.now() + timedelta(seconds=CONSECUTIVE_LOSS_PAUSE_SECONDS)
                log.warning(f"连续 {CONSECUTIVE_LOSS_LIMIT} 笔亏损，暂停 {CONSECUTIVE_LOSS_PAUSE_SECONDS}秒")
                self.consecutive_losses = 0
        else:
            self.consecutive_losses = 0

    def reset_daily(self):
        """每日重置"""
        self.daily_start_equity = self._get_equity()
        self.trades_today = 0
        self.consecutive_losses = 0
        self.stopped = False
        self.stopped_reason = ""
        log.info(f"日度重置，起始权益: ${self.daily_start_equity:,.2f}")

    def get_status(self) -> dict:
        current_equity = self._get_equity()
        daily_pnl = current_equity - self.daily_start_equity
        daily_pnl_pct = daily_pnl / self.daily_start_equity * 100 if self.daily_start_equity > 0 else 0

        now_et = _et_now()
        market_min = _market_minutes()

        # 时段描述
        if market_min < 0:
            tod_desc = "盘前"
        elif market_min < 60:
            tod_desc = "黄金时段"
        elif market_min < 150:
            tod_desc = "上午"
        elif market_min < 270:
            tod_desc = "午餐(低活跃)"
        elif market_min < 360:
            tod_desc = "下午"
        else:
            tod_desc = "尾盘"

        return {
            "daily_start_equity": round(self.daily_start_equity, 2),
            "current_equity": round(current_equity, 2),
            "daily_pnl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "trades_today": self.trades_today,
            "consecutive_losses": self.consecutive_losses,
            "stopped": self.stopped,
            "stopped_reason": self.stopped_reason,
            "paused_until": self.pause_until.isoformat() if self.pause_until > datetime.now() else None,
            "tod_desc": tod_desc,
            "et_time": now_et.strftime("%H:%M ET"),
        }
