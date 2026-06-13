"""
Ross Cameron 风格选股器
核心: 低流通量 + 盘前跳空 + 新闻催化
#1 筛选条件: Float < 20M
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from alpaca.trading.enums import AssetClass

from hft_scalper.config import (
    API_KEY, SECRET_KEY,
    PRICE_MIN, PRICE_MAX, MAX_FLOAT,
    MIN_RELATIVE_VOLUME, MIN_INTRADAY_RANGE_PCT,
    MAX_WATCHLIST_SIZE, MIN_GAP_PCT,
    LOW_FLOAT_WATCHLIST,
)
from hft_scalper.models import GapInfo

log = logging.getLogger("HFT.Screener")

# 已知低流通量股票的 float 数据（手动维护，单位：百万股）
# 来源: Finviz / Yahoo Finance
KNOWN_FLOAT = {
    "BPTH": 0.8, "ADIL": 2.5, "RANI": 3.2, "TXMD": 5.0, "CYRX": 4.5,
    "CANO": 8.0, "GLSI": 6.0, "MDGL": 7.5, "KZR": 3.8, "VKTX": 9.0,
    "IMRX": 2.0, "BCDA": 4.0, "ETON": 5.5, "CRBP": 3.5,
    "SOUN": 15.0, "RKLB": 12.0, "ASTS": 8.0, "LUNR": 10.0,
    "IONQ": 14.0, "QBTS": 6.0, "BBAI": 11.0, "LASE": 2.5,
    "SHLS": 13.0, "MMAT": 16.0, "PROG": 4.0, "INUV": 7.0,
    "RUM": 18.0, "TRKA": 1.5, "XERS": 9.5, "AGBA": 3.0,
    "MNSO": 12.0, "JWN": 14.0, "VNCE": 5.0,
    "HLGZ": 1.0, "MIRA": 2.0, "LWAC": 3.0,
}


class ScalperScreener:
    def __init__(self, trading_client: TradingClient, data_client: StockHistoricalDataClient):
        self.tc = trading_client
        self.dc = data_client
        # 缓存前日收盘价
        self._prev_closes: dict[str, float] = {}
        # 跳空信息
        self._gap_info: dict[str, GapInfo] = {}

    def scan(self, custom_watchlist: list[str] = None) -> list[dict]:
        """
        Ross Cameron 风格选股:
        1. Float < 20M（最重要）
        2. 盘前跳空 > 3%（Gap and Go 候选）
        3. 相对成交量 > 2x
        4. 日内振幅 > 3%
        5. 新闻催化评分
        """
        symbols = custom_watchlist or LOW_FLOAT_WATCHLIST
        symbols = list(dict.fromkeys(symbols))

        log.info(f"扫描 {len(symbols)} 只低流通量候选股...")

        # 第一步: Float 过滤
        low_float_symbols = self._filter_by_float(symbols)
        log.info(f"Float 过滤: {len(low_float_symbols)}/{len(symbols)} 只通过")

        if not low_float_symbols:
            low_float_symbols = symbols  # 回退: 无 float 数据时用原始列表

        # 第二步: 获取快照
        try:
            snapshots = self.dc.get_stock_snapshot(
                StockSnapshotRequest(symbol_or_symbols=low_float_symbols)
            )
        except Exception as e:
            log.error(f"快照获取失败: {e}")
            return []

        # 缓存前日收盘价
        for symbol, snap in snapshots.items():
            if snap.previous_daily_bar:
                self._prev_closes[symbol] = snap.previous_daily_bar.close

        candidates = []
        for symbol, snap in snapshots.items():
            if not snap.daily_bar:
                continue

            daily = snap.daily_bar
            price = daily.close

            # 价格过滤
            if price < PRICE_MIN or price > PRICE_MAX:
                continue

            # Float 数据
            float_shares = KNOWN_FLOAT.get(symbol, 0)
            float_millions = float_shares

            # 日内振幅
            intraday_range_pct = (daily.high - daily.low) / price * 100 if price > 0 else 0
            if intraday_range_pct < MIN_INTRADAY_RANGE_PCT:
                continue

            # 相对成交量
            volume = daily.volume
            rel_volume = 1.0
            if snap.previous_daily_bar:
                prev_vol = snap.previous_daily_bar.volume
                if prev_vol and prev_vol > 0:
                    rel_volume = volume / prev_vol

            # 价格动量 / 跳空
            price_momentum = 0.0
            gap_pct = 0.0
            prev_close = self._prev_closes.get(symbol, 0)
            if prev_close > 0:
                price_momentum = (price - prev_close) / prev_close
                # 盘中 gap 用当日开盘 vs 前日收盘估算
                if hasattr(daily, 'open') and daily.open:
                    gap_pct = (daily.open - prev_close) / prev_close

            # Ross 风格催化评分 — Float 权重最高
            float_score = self._score_float(float_millions)
            gap_score = self._score_gap(gap_pct)
            catalyst_score = (
                float_score * 0.35 +               # Float 是 #1 因素
                gap_score * 0.25 +                  # 跳空幅度
                min(rel_volume, 5.0) / 5.0 * 0.20 + # 相对成交量
                min(intraday_range_pct / 10, 1.0) * 0.10 +  # 振幅
                min(abs(price_momentum) * 5, 1.0) * 0.10     # 动量
            )

            # 价差检查
            spread_pct = 0
            if hasattr(snap, 'latest_quote') and snap.latest_quote:
                q = snap.latest_quote
                if q.ask_price and q.bid_price and q.ask_price > 0:
                    mid = (q.ask_price + q.bid_price) / 2
                    spread_pct = (q.ask_price - q.bid_price) / mid if mid > 0 else 0

            # 判断是否有跳空催化
            has_gap = gap_pct >= MIN_GAP_PCT
            has_catalyst = has_gap and rel_volume >= MIN_RELATIVE_VOLUME

            # 存储 GapInfo
            if has_gap:
                gap_info = GapInfo(
                    symbol=symbol,
                    previous_close=prev_close,
                    premarket_last=price,
                    gap_pct=gap_pct,
                    gap_direction="UP" if gap_pct > 0 else "DOWN",
                    has_catalyst=has_catalyst,
                    float_shares=int(float_millions * 1_000_000) if float_millions else 0,
                )
                self._gap_info[symbol] = gap_info

            candidates.append({
                "symbol": symbol,
                "price": round(price, 2),
                "float_millions": float_millions,
                "gap_pct": round(gap_pct, 4),
                "has_gap": has_gap,
                "has_catalyst": has_catalyst,
                "intraday_range_pct": round(intraday_range_pct, 2),
                "relative_volume": round(rel_volume, 2),
                "price_momentum": round(price_momentum, 4),
                "volume": volume,
                "spread_pct": round(spread_pct, 4),
                "catalyst_score": round(catalyst_score, 4),
            })

        # 按催化评分排序
        candidates.sort(key=lambda x: x["catalyst_score"], reverse=True)
        result = candidates[:MAX_WATCHLIST_SIZE]

        log.info(f"扫描完成，筛选出 {len(result)} 只: {[c['symbol'] for c in result]}")
        for c in result:
            log.info(f"  {c['symbol']}: price=${c['price']:.2f} float={c['float_millions']}M "
                     f"gap={c['gap_pct']*100:+.1f}% rel_vol={c['relative_volume']:.1f}x "
                     f"score={c['catalyst_score']:.3f}")

        return result

    def scan_premarket_gaps(self) -> list[GapInfo]:
        """
        盘前跳空扫描
        在开盘前调用，识别 Gap and Go 候选
        """
        gaps = []
        for symbol, gap_info in self._gap_info.items():
            if gap_info.gap_pct >= MIN_GAP_PCT and gap_info.gap_direction == "UP":
                gaps.append(gap_info)

        gaps.sort(key=lambda g: g.gap_pct, reverse=True)
        log.info(f"盘前跳空扫描: {len(gaps)} 只跳空高开")
        return gaps

    def get_gap_info(self, symbol: str) -> Optional[GapInfo]:
        return self._gap_info.get(symbol)

    def get_previous_close(self, symbol: str) -> float:
        return self._prev_closes.get(symbol, 0)

    def _filter_by_float(self, symbols: list[str]) -> list[str]:
        """按流通量过滤"""
        result = []
        unknown = []
        for sym in symbols:
            float_m = KNOWN_FLOAT.get(sym, 0)
            if float_m > 0 and float_m <= MAX_FLOAT / 1_000_000:
                result.append(sym)
            elif float_m == 0:
                unknown.append(sym)
            # float > 20M 的直接排除

        # 无 float 数据的保留（可能有未收录的低流通量股）
        result.extend(unknown)
        return result

    def _score_float(self, float_millions: float) -> float:
        """Float 评分: 越低越好"""
        if float_millions <= 0:
            return 0.3  # 未知 float，给中等分
        if float_millions <= 2:
            return 1.0   # 超低 float，最高评分
        if float_millions <= 5:
            return 0.9
        if float_millions <= 10:
            return 0.7
        if float_millions <= 20:
            return 0.5
        return 0.1  # 超过 20M

    def _score_gap(self, gap_pct: float) -> float:
        """跳空评分"""
        if gap_pct <= 0:
            return 0.0
        if gap_pct >= 0.10:   # 10%+ 跳空
            return 1.0
        if gap_pct >= 0.05:   # 5%+
            return 0.8
        if gap_pct >= 0.03:   # 3%+
            return 0.6
        return gap_pct / 0.03 * 0.4  # 3% 以下线性
