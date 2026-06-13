"""
高波动小盘股筛选器
筛选适合策略D（VWAP动量突破）的股票：
  1. 价格 $2-$150
  2. ATR% > 0.15%（波动率足够）
  3. 相对成交量放大
  4. 按波动率×0.6 + 成交量×0.4 评分
"""

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import DataFeed
from alpaca.trading.client import TradingClient
import logging

from strategy_d.config import (
    HIGH_VOL_WATCHLIST, SCREENER_MIN_PRICE, SCREENER_MAX_PRICE,
    SCREENER_MIN_ATR_PCT, SCREENER_TOP_N,
)

log = logging.getLogger("StrategyD.Screener")


def screen_stocks(
    data_client: StockHistoricalDataClient,
    trading_client: TradingClient,
    watchlist: list = None,
    top_n: int = None,
    min_price: float = None,
    max_price: float = None,
    min_atr_pct: float = None,
) -> list[dict]:
    """
    筛选高波动小盘股

    返回: [{"symbol", "price", "atr_pct", "volume_ratio", "score"}, ...]
    """
    symbols = watchlist or HIGH_VOL_WATCHLIST
    top_n = top_n or SCREENER_TOP_N
    min_price = min_price or SCREENER_MIN_PRICE
    max_price = max_price or SCREENER_MAX_PRICE
    min_atr_pct = min_atr_pct or SCREENER_MIN_ATR_PCT

    # 用快照获取实时数据
    try:
        snapshot_request = StockSnapshotRequest(symbol_or_symbols=symbols)
        snapshots = data_client.get_stock_snapshot(snapshot_request)
    except Exception as e:
        log.warning(f"快照获取失败: {e}")
        return [{"symbol": s, "price": 0, "atr_pct": 0, "volume_ratio": 0, "score": 0}
                for s in symbols[:top_n]]

    candidates = []

    for symbol, snap in snapshots.items():
        if not snap.daily_bar:
            continue

        daily = snap.daily_bar
        price = daily.close

        # 价格过滤
        if price < min_price or price > max_price:
            continue

        # ATR%
        intraday_range = daily.high - daily.low
        atr_pct = intraday_range / price if price > 0 else 0

        if atr_pct < min_atr_pct:
            continue

        # 成交量比率
        volume = daily.volume
        volume_ratio = 1.0
        if snap.previous_daily_bar and snap.previous_daily_bar.volume > 0:
            volume_ratio = volume / snap.previous_daily_bar.volume

        # 评分：波动率权重高（策略D需要波动）
        score = atr_pct * 60 + min(volume_ratio, 3.0) * 0.4

        candidates.append({
            "symbol": symbol,
            "price": round(price, 2),
            "atr_pct": round(atr_pct, 4),
            "volume_ratio": round(volume_ratio, 2),
            "daily_high": round(daily.high, 2),
            "daily_low": round(daily.low, 2),
            "volume": volume,
            "score": round(score, 4),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    result = candidates[:top_n]
    log.info(f"选股完成: {[c['symbol'] for c in result]}")
    return result
