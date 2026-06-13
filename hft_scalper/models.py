"""
HFT 剥头皮策略数据模型 — Ross Cameron 风格
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from enum import Enum


class StrategyType(str, Enum):
    GAP_AND_GO = "gap_and_go"
    ORB = "orb"                  # Opening Range Breakout
    VWAP_SCALP = "vwap_scalp"
    RED_TO_GREEN = "red_to_green"
    VWAP_FADE = "vwap_fade"     # 做空策略（预留）


class ExitPhase(str, Enum):
    FULL = "full"                # 完整仓位
    HALF = "half"                # 已出 1/2
    QUARTER = "quarter"          # 已出 3/4，剩 1/4 runner
    DONE = "done"                # 全部出完


@dataclass
class OrderBookProxy:
    """Level 2 盘口替代模型"""
    symbol: str
    bid_price: float = 0.0
    ask_price: float = 0.0
    bid_size: float = 0.0
    ask_size: float = 0.0
    spread: float = 0.0
    spread_pct: float = 0.0
    mid_price: float = 0.0
    imbalance: float = 0.0
    imbalance_signal: str = "NEUTRAL"
    timestamp: Optional[datetime] = None

    def update(self, bid_price, ask_price, bid_size, ask_size, timestamp=None):
        self.bid_price = bid_price
        self.ask_price = ask_price
        self.bid_size = bid_size
        self.ask_size = ask_size
        self.spread = ask_price - bid_price
        self.mid_price = (bid_price + ask_price) / 2 if bid_price and ask_price else 0
        self.spread_pct = self.spread / self.mid_price if self.mid_price > 0 else 0
        self.imbalance = (bid_size - ask_size) / (bid_size + ask_size) if (bid_size + ask_size) > 0 else 0
        if self.imbalance > 0.3:
            self.imbalance_signal = "BULLISH"
        elif self.imbalance < -0.3:
            self.imbalance_signal = "BEARISH"
        else:
            self.imbalance_signal = "NEUTRAL"
        self.timestamp = timestamp


@dataclass
class VolumeProfile:
    """成交量画像"""
    total_volume: float = 0.0
    trade_count: int = 0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    large_prints: list = field(default_factory=list)
    volume_ratio: float = 1.0
    tape_momentum: float = 0.0


@dataclass
class GapInfo:
    """盘前跳空信息"""
    symbol: str
    previous_close: float = 0.0
    premarket_last: float = 0.0
    gap_pct: float = 0.0
    gap_direction: str = "FLAT"    # UP / DOWN / FLAT
    has_catalyst: bool = False
    float_shares: int = 0
    timestamp: Optional[datetime] = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "previous_close": self.previous_close,
            "premarket_last": self.premarket_last,
            "gap_pct": round(self.gap_pct, 4),
            "gap_direction": self.gap_direction,
            "has_catalyst": self.has_catalyst,
            "float_shares": self.float_shares,
        }


@dataclass
class OpeningRange:
    """开盘区间"""
    symbol: str
    high: float = 0.0
    low: float = 0.0
    range_pct: float = 0.0
    midpoint: float = 0.0
    is_complete: bool = False      # 开盘5分钟结束
    timestamp: Optional[datetime] = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "high": self.high,
            "low": self.low,
            "range_pct": round(self.range_pct, 4),
            "midpoint": self.midpoint,
            "is_complete": self.is_complete,
        }


@dataclass
class Signal:
    """交易信号"""
    symbol: str
    timestamp: datetime
    direction: str                          # "LONG" / "SHORT"
    strength: float                         # 0.0 - 1.0
    strategy: StrategyType = StrategyType.GAP_AND_GO
    components: dict = field(default_factory=dict)
    entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    risk_cents: float = 0.0                # 固定风险金额 ($)
    reward_cents: float = 0.0              # 预期收益金额 ($)
    reward_risk_ratio: float = 0.0         # R:R 比
    position_size: int = 0
    is_high_conviction: bool = False        # 高确信度（Gap+催化+低float）
    gap_info: Optional[GapInfo] = None
    opening_range: Optional[OpeningRange] = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "direction": self.direction,
            "strategy": self.strategy.value,
            "strength": round(self.strength, 4),
            "components": {k: round(v, 4) if isinstance(v, float) else v for k, v in self.components.items()},
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss,
            "take_profit": self.take_profit,
            "risk_cents": self.risk_cents,
            "reward_cents": self.reward_cents,
            "reward_risk_ratio": round(self.reward_risk_ratio, 2),
            "position_size": self.position_size,
            "is_high_conviction": self.is_high_conviction,
        }


@dataclass
class ScalperPosition:
    """持仓 — 支持分批出场"""
    symbol: str
    qty: int
    original_qty: int                       # 初始仓位
    entry_price: float
    stop_loss_price: float
    take_profit_price: float                # 首次止盈价（2:1 R:R）
    order_id: str = ""
    entry_time: datetime = field(default_factory=datetime.now)
    direction: str = "LONG"
    unrealized_pnl: float = 0.0
    unrealized_pnl_pct: float = 0.0
    exit_phase: ExitPhase = ExitPhase.FULL  # 分批出场阶段
    strategy: StrategyType = StrategyType.GAP_AND_GO
    risk_cents: float = 0.0
    highest_price: float = 0.0             # 追踪最高价（用于 trailing stop）
    lowest_price: float = float('inf')     # 追踪最低价

    @property
    def current_qty(self) -> int:
        return self.qty

    @property
    def hold_seconds(self) -> float:
        return (datetime.now() - self.entry_time).total_seconds()

    def update_price_track(self, current_price: float):
        """更新价格追踪"""
        if current_price > self.highest_price:
            self.highest_price = current_price
        if current_price < self.lowest_price:
            self.lowest_price = current_price

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "qty": self.qty,
            "original_qty": self.original_qty,
            "direction": self.direction,
            "strategy": self.strategy.value,
            "entry_price": self.entry_price,
            "stop_loss": self.stop_loss_price,
            "take_profit": self.take_profit_price,
            "unrealized_pnl": round(self.unrealized_pnl, 2),
            "unrealized_pnl_pct": round(self.unrealized_pnl_pct, 2),
            "entry_time": self.entry_time.isoformat(),
            "exit_phase": self.exit_phase.value,
            "hold_seconds": round(self.hold_seconds, 1),
            "highest_price": round(self.highest_price, 4),
            "risk_cents": self.risk_cents,
        }


@dataclass
class TradeRecord:
    """交易记录"""
    trade_id: str
    symbol: str
    side: str
    entry_price: float
    exit_price: float = 0.0
    qty: int = 0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    entry_time: datetime = field(default_factory=datetime.now)
    exit_time: Optional[datetime] = None
    duration_seconds: float = 0.0
    signal_strength: float = 0.0
    strategy: StrategyType = StrategyType.GAP_AND_GO
    exit_reason: str = ""                   # take_profit / stop_loss / time_stop / trailing / runner

    def to_dict(self) -> dict:
        return {
            "trade_id": self.trade_id,
            "symbol": self.symbol,
            "side": self.side,
            "qty": self.qty,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "pnl": round(self.pnl, 2),
            "pnl_pct": round(self.pnl_pct, 2),
            "duration_seconds": round(self.duration_seconds, 1),
            "signal_strength": round(self.signal_strength, 4),
            "strategy": self.strategy.value,
            "exit_reason": self.exit_reason,
            "entry_time": self.entry_time.isoformat() if self.entry_time else "",
            "exit_time": self.exit_time.isoformat() if self.exit_time else "",
        }
