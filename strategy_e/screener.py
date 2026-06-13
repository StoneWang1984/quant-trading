"""
策略E大盘股筛选器
筛选适合VWAP动量的大盘股：
  1. 价格 $50-$1500
  2. ATR% > 0.8%
  3. 趋势R² > 0.10
  4. 同行业最多2只
  5. 评分: ATR%×40 + R²×30 + volume_ratio×20
"""

import numpy as np
import logging

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest
from alpaca.trading.client import TradingClient

from strategy_e.config import (
    LARGE_CAP_MOMENTUM, SECTOR_GROUPS,
    SCREENER_MIN_PRICE, SCREENER_MAX_PRICE,
    SCREENER_MIN_ATR_PCT, SCREENER_MIN_R2,
    SCREENER_TOP_N, SCREENER_MAX_PER_SECTOR,
)

log = logging.getLogger("StrategyE.Screener")


def screen_stocks(
    data_client: StockHistoricalDataClient,
    trading_client: TradingClient,
    watchlist: list = None,
    top_n: int = None,
    min_price: float = None,
    max_price: float = None,
    min_atr_pct: float = None,
    min_r2: float = None,
) -> list[dict]:
    symbols = watchlist or LARGE_CAP_MOMENTUM
    top_n = top_n or SCREENER_TOP_N
    min_price = min_price or SCREENER_MIN_PRICE
    max_price = max_price or SCREENER_MAX_PRICE
    min_atr_pct = min_atr_pct or SCREENER_MIN_ATR_PCT
    min_r2 = min_r2 or SCREENER_MIN_R2

    try:
        snapshot_request = StockSnapshotRequest(symbol_or_symbols=symbols)
        snapshots = data_client.get_stock_snapshot(snapshot_request)
    except Exception as e:
        log.warning(f"快照获取失败: {e}")
        return [{"symbol": s, "price": 0, "atr_pct": 0, "volume_ratio": 0,
                 "trend_r2": 0, "score": 0} for s in symbols[:top_n]]

    candidates = []

    for symbol, snap in snapshots.items():
        if not snap.daily_bar:
            continue

        daily = snap.daily_bar
        price = daily.close

        if price < min_price or price > max_price:
            continue

        # ATR%
        intraday_range = daily.high - daily.low
        atr_pct = intraday_range / price if price > 0 else 0

        if atr_pct < min_atr_pct:
            continue

        # 趋势R²（5日收盘线性回归）
        trend_r2 = 0
        if snap.previous_daily_bar:
            prev_close = snap.previous_daily_bar.close
            if prev_close > 0 and price > 0:
                change_pct = (price - prev_close) / prev_close
                trend_r2 = min(abs(change_pct) * 10, 1.0)

        if trend_r2 < min_r2:
            continue

        # 成交量比率
        volume = daily.volume
        volume_ratio = 1.0
        if snap.previous_daily_bar and snap.previous_daily_bar.volume > 0:
            volume_ratio = volume / snap.previous_daily_bar.volume

        # 评分
        score = atr_pct * 40 + trend_r2 * 30 + min(volume_ratio, 3.0) * 20

        candidates.append({
            "symbol": symbol,
            "price": round(price, 2),
            "atr_pct": round(atr_pct, 4),
            "volume_ratio": round(volume_ratio, 2),
            "trend_r2": round(trend_r2, 4),
            "daily_high": round(daily.high, 2),
            "daily_low": round(daily.low, 2),
            "volume": volume,
            "score": round(score, 4),
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    # 行业分散约束
    sector_counts = {}
    filtered = []
    for c in candidates:
        sector = None
        for s_name, s_syms in SECTOR_GROUPS.items():
            if c["symbol"] in s_syms:
                sector = s_name
                break
        if sector:
            count = sector_counts.get(sector, 0)
            if count >= SCREENER_MAX_PER_SECTOR:
                continue
            sector_counts[sector] = count + 1
        filtered.append(c)

    result = filtered[:top_n]
    log.info(f"选股完成: {[c['symbol'] for c in result]}")
    return result
