"""
WebSocket 实时数据层 — Ross Cameron 风格
通过 Alpaca StockDataStream 接收实时报价、成交、K线
支持盘前数据、开盘区间追踪
"""

import asyncio
import logging
from collections import deque
from datetime import datetime, timedelta
from typing import Callable, Optional

from alpaca.data.live.stock import StockDataStream
from alpaca.data.models import Quote, Trade, Bar
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

from hft_scalper.config import (
    API_KEY, SECRET_KEY,
    QUOTE_BUFFER_SIZE, TRADE_BUFFER_SIZE, BAR_BUFFER_SIZE,
    LARGE_PRINT_MULTIPLIER, TAPE_WINDOW_SECONDS,
    OPENING_RANGE_MINUTES,
)
from hft_scalper.models import OrderBookProxy, VolumeProfile, OpeningRange

log = logging.getLogger("HFT.DataManager")


class DataManager:
    def __init__(self):
        self.stock_stream = StockDataStream(
            api_key=API_KEY, secret_key=SECRET_KEY, feed=DataFeed.IEX
        )
        self.rest_client = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

        # 每只股票的数据缓存
        self._quotes: dict[str, deque] = {}
        self._trades: dict[str, deque] = {}
        self._bars: dict[str, deque] = {}
        self._latest_quote: dict[str, Quote] = {}
        self._orderbook_proxies: dict[str, OrderBookProxy] = {}

        # 开盘区间追踪
        self._opening_ranges: dict[str, OpeningRange] = {}
        self._opening_range_complete: set[str] = set()

        self._subscribed_symbols: set[str] = set()
        self._running = False

    def _init_buffers(self, symbol: str):
        if symbol not in self._quotes:
            self._quotes[symbol] = deque(maxlen=QUOTE_BUFFER_SIZE)
        if symbol not in self._trades:
            self._trades[symbol] = deque(maxlen=TRADE_BUFFER_SIZE)
        if symbol not in self._bars:
            self._bars[symbol] = deque(maxlen=BAR_BUFFER_SIZE)
        if symbol not in self._orderbook_proxies:
            self._orderbook_proxies[symbol] = OrderBookProxy(symbol=symbol)

    # ============ WebSocket 回调 ============

    async def _on_quote(self, quote: Quote):
        """收到报价更新"""
        sym = quote.symbol
        self._init_buffers(sym)
        self._quotes[sym].append(quote)
        self._latest_quote[sym] = quote

        proxy = self._orderbook_proxies[sym]
        proxy.update(
            bid_price=quote.bid_price,
            ask_price=quote.ask_price,
            bid_size=quote.bid_size,
            ask_size=quote.ask_size,
            timestamp=quote.timestamp,
        )

        # 更新开盘区间（开盘5分钟内）
        self._update_opening_range_from_quote(sym, quote)

    async def _on_trade(self, trade: Trade):
        """收到成交通知"""
        sym = trade.symbol
        self._init_buffers(sym)
        self._trades[sym].append(trade)

    async def _on_bar(self, bar: Bar):
        """收到1分钟K线"""
        sym = bar.symbol
        self._init_buffers(sym)
        self._bars[sym].append(bar)

        # K线完成后更新开盘区间
        self._update_opening_range_from_bar(sym, bar)

    # ============ 开盘区间追踪 ============

    def _update_opening_range_from_quote(self, symbol: str, quote: Quote):
        """用报价更新开盘区间"""
        from zoneinfo import ZoneInfo
        ET = ZoneInfo("America/New_York")
        now_et = datetime.now(ET)
        market_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)
        market_open_end = now_et.replace(
            hour=9, minute=30 + OPENING_RANGE_MINUTES, second=0, microsecond=0
        )

        if now_et < market_open or now_et > market_open_end:
            return

        if symbol in self._opening_range_complete:
            return

        orb = self._opening_ranges.get(symbol)
        if not orb:
            orb = OpeningRange(symbol=symbol, timestamp=datetime.now())

        price = quote.ask_price or quote.bid_price or 0
        if price <= 0:
            return

        if orb.high <= 0:
            orb.high = price
            orb.low = price
        else:
            orb.high = max(orb.high, price)
            orb.low = min(orb.low, price)

        self._opening_ranges[symbol] = orb

    def _update_opening_range_from_bar(self, symbol: str, bar: Bar):
        """用K线更新开盘区间"""
        from zoneinfo import ZoneInfo
        ET = ZoneInfo("America/New_York")
        now_et = datetime.now(ET)
        market_open_end = now_et.replace(
            hour=9, minute=30 + OPENING_RANGE_MINUTES, second=0, microsecond=0
        )

        if now_et <= market_open_end:
            return

        # 开盘5分钟已过，标记区间完成
        if symbol not in self._opening_range_complete:
            orb = self._opening_ranges.get(symbol)
            if orb:
                orb.is_complete = True
                if orb.midpoint > 0:
                    orb.range_pct = (orb.high - orb.low) / orb.midpoint * 100
            self._opening_range_complete.add(symbol)

    def get_opening_range(self, symbol: str) -> Optional[OpeningRange]:
        return self._opening_ranges.get(symbol)

    def is_opening_range_complete(self, symbol: str) -> bool:
        return symbol in self._opening_range_complete

    # ============ 订阅管理 ============

    def subscribe_symbols(self, symbols: list[str]):
        """订阅一批股票的实时数据"""
        for sym in symbols:
            if sym not in self._subscribed_symbols:
                self._init_buffers(sym)
                self.stock_stream.subscribe_quotes(self._on_quote, sym)
                self.stock_stream.subscribe_trades(self._on_trade, sym)
                self.stock_stream.subscribe_bars(self._on_bar, sym)
                self._subscribed_symbols.add(sym)
                log.info(f"订阅 {sym} 的实时数据")

    def unsubscribe_symbols(self, symbols: list[str]):
        """取消订阅"""
        for sym in symbols:
            if sym in self._subscribed_symbols:
                self.stock_stream.unsubscribe_quotes(self._on_quote, sym)
                self.stock_stream.unsubscribe_trades(self._on_trade, sym)
                self.stock_stream.unsubscribe_bars(self._on_bar, sym)
                self._subscribed_symbols.discard(sym)
                log.info(f"取消订阅 {sym}")

    # ============ 数据查询接口 ============

    def get_latest_quote(self, symbol: str) -> Optional[Quote]:
        return self._latest_quote.get(symbol)

    def get_orderbook_proxy(self, symbol: str) -> Optional[OrderBookProxy]:
        return self._orderbook_proxies.get(symbol)

    def get_recent_bars(self, symbol: str, count: int = 20) -> list[Bar]:
        bars = self._bars.get(symbol, deque())
        return list(bars)[-count:]

    def get_volume_profile(self, symbol: str, window_seconds: int = TAPE_WINDOW_SECONDS) -> VolumeProfile:
        """计算成交量画像"""
        profile = VolumeProfile()
        trades = self._trades.get(symbol, deque())
        if not trades:
            return profile

        now = datetime.now(tz=trades[-1].timestamp.tzinfo if trades else None)
        cutoff = now - timedelta(seconds=window_seconds)

        proxy = self._orderbook_proxies.get(symbol)
        mid_price = proxy.mid_price if proxy else 0

        recent_trades = [t for t in trades if t.timestamp >= cutoff]
        if not recent_trades:
            return profile

        avg_size = sum(t.size for t in recent_trades) / len(recent_trades)

        for t in recent_trades:
            profile.total_volume += t.size
            profile.trade_count += 1

            if mid_price > 0:
                if t.price >= proxy.ask_price:
                    profile.buy_volume += t.size
                elif t.price <= proxy.bid_price:
                    profile.sell_volume += t.size
                else:
                    if t.price > mid_price:
                        profile.buy_volume += t.size
                    else:
                        profile.sell_volume += t.size

            if t.size > avg_size * LARGE_PRINT_MULTIPLIER:
                profile.large_prints.append({
                    "price": t.price,
                    "size": t.size,
                    "timestamp": t.timestamp.isoformat(),
                })

        total_dir = profile.buy_volume + profile.sell_volume
        if total_dir > 0:
            profile.tape_momentum = (profile.buy_volume - profile.sell_volume) / total_dir

        return profile

    def get_trade_flow(self, symbol: str, seconds: int = TAPE_WINDOW_SECONDS) -> dict:
        """获取交易流统计"""
        trades = self._trades.get(symbol, deque())
        if not trades:
            return {"trade_count": 0, "avg_size": 0, "large_prints": 0}

        now = datetime.now(tz=trades[-1].timestamp.tzinfo)
        cutoff = now - timedelta(seconds=seconds)
        recent = [t for t in trades if t.timestamp >= cutoff]

        if not recent:
            return {"trade_count": 0, "avg_size": 0, "large_prints": 0}

        avg_size = sum(t.size for t in recent) / len(recent)
        large = sum(1 for t in recent if t.size > avg_size * LARGE_PRINT_MULTIPLIER)

        return {
            "trade_count": len(recent),
            "avg_size": round(avg_size, 1),
            "large_prints": large,
            "total_volume": sum(t.size for t in recent),
        }

    def load_historical_bars(self, symbol: str, limit: int = BAR_BUFFER_SIZE):
        """用 REST API 加载历史K线"""
        try:
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(1, TimeFrameUnit.Minute),
                limit=limit,
            )
            bars = self.rest_client.get_stock_bars(req)
            self._init_buffers(symbol)
            if symbol in bars and len(bars[symbol]) > 0:
                for b in bars[symbol]:
                    self._bars[symbol].append(b)
                log.info(f"加载 {symbol} 历史 {len(bars[symbol])} 根K线")
            elif hasattr(bars, 'data') and symbol in bars.data:
                for b in bars.data[symbol]:
                    self._bars[symbol].append(b)
                log.info(f"加载 {symbol} 历史 {len(bars.data[symbol])} 根K线")
        except Exception as e:
            log.warning(f"加载 {symbol} 历史K线失败: {e}")

    # ============ 生命周期 ============

    async def start(self):
        """启动 WebSocket 数据流"""
        self._running = True
        log.info("数据管理器启动，开始接收实时数据...")
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._run_stream)

    def _run_stream(self):
        try:
            self.stock_stream.run()
        except Exception as e:
            log.error(f"WebSocket 异常: {e}")
            if self._running:
                log.info("尝试重连...")
                self._run_stream()

    async def stop(self):
        self._running = False
        self.stock_stream.close()
        log.info("数据管理器已停止")

    @property
    def is_running(self) -> bool:
        return self._running
