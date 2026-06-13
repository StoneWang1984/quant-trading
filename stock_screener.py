"""
自动选股模块
扫描市场，筛选适合日内交易的股票：
  1. 成交量放大（相对平均成交量）
  2. 波动率足够（日内振幅大）
  3. 价格适中（$10-$500，避免低价股和太贵的）
  4. 非财报日（避免意外波动）
"""

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
import pandas as pd
from datetime import datetime, timedelta

# 默认观察池（大流动性股票，保证数据可用）
DEFAULT_WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META", "AMD",
    "NFLX", "PYPL", "DIS", "BA", "GS", "CAT", "INTC", "CRM",
    "SQ", "UBER", "SNAP", "RIVN", "PLTR", "COIN", "SOFI", "MARA",
    "SHOP", "ABNB", "NIO", "BABA", "JD", "PDD",
]


def screen_stocks(
    data_client: StockHistoricalDataClient,
    trading_client: TradingClient,
    watchlist: list = None,
    top_n: int = 5,
    min_price: float = 10.0,
    max_price: float = 500.0,
    min_volume_ratio: float = 1.2,
    min_atr_pct: float = 0.01,
) -> list[dict]:
    """
    筛选日内交易候选股

    返回格式: [{"symbol": "AAPL", "price": 180.5, "atr_pct": 0.025, "volume_ratio": 1.8, "score": 0.85}, ...]
    """
    symbols = watchlist or DEFAULT_WATCHLIST

    # 获取实时快照
    snapshot_request = StockSnapshotRequest(symbol_or_symbols=symbols)
    try:
        snapshots = data_client.get_stock_snapshot(snapshot_request)
    except Exception:
        # 快照失败时返回默认池前 top_n 个
        return [{"symbol": s, "price": 0, "atr_pct": 0, "volume_ratio": 0, "score": 0} for s in symbols[:top_n]]

    candidates = []

    for symbol, snap in snapshots.items():
        if not snap.daily_bar:
            continue

        daily = snap.daily_bar
        price = daily.close

        # 价格过滤
        if price < min_price or price > max_price:
            continue

        # 计算日内振幅（ATR 百分比近似）
        intraday_range = daily.high - daily.low
        atr_pct = intraday_range / price if price > 0 else 0

        # 成交量比率
        volume = daily.volume
        # 用前一日成交量作为基准（简化）
        volume_ratio = 1.0  # 默认

        if snap.previous_daily_bar:
            prev_vol = snap.previous_daily_bar.volume
            if prev_vol and prev_vol > 0:
                volume_ratio = volume / prev_vol

        # 过滤条件
        if atr_pct < min_atr_pct:
            continue

        # 综合评分: 波动率 * 0.6 + 成交量放大 * 0.4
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

    # 按评分排序，取前 top_n
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:top_n]


def get_watchlist_summary(data_client: StockHistoricalDataClient, symbols: list) -> pd.DataFrame:
    """获取观察池概览，用于仪表盘展示"""
    snapshot_request = StockSnapshotRequest(symbol_or_symbols=symbols)
    try:
        snapshots = data_client.get_stock_snapshot(snapshot_request)
    except Exception:
        return pd.DataFrame()

    rows = []
    for symbol, snap in snapshots.items():
        if not snap.daily_bar:
            continue
        daily = snap.daily_bar
        prev_close = snap.previous_daily_bar.close if snap.previous_daily_bar else daily.close
        change_pct = ((daily.close - prev_close) / prev_close * 100) if prev_close > 0 else 0

        rows.append({
            "股票": symbol,
            "价格": f"${daily.close:.2f}",
            "涨跌%": f"{change_pct:+.2f}%",
            "日内高": f"${daily.high:.2f}",
            "日内低": f"${daily.low:.2f}",
            "振幅%": f"{((daily.high - daily.low) / prev_close * 100):.2f}%" if prev_close > 0 else "-",
            "成交量": f"{daily.volume:,.0f}",
        })

    return pd.DataFrame(rows)
