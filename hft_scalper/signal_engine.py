"""
Ross Cameron 风格信号引擎
核心策略:
1. Gap and Go (30%) — 盘前跳空 + 开盘追涨
2. Opening Range Breakout (25%) — 开盘5分钟区间突破
3. VWAP Scalping (20%) — 回踩 VWAP 做多
4. Red-to-Green (15%) — 从跌转涨动量
5. 盘口确认 (10%) — 量能/失衡/动量辅助确认

止盈止损: 固定 $ 风险 + 2:1 R:R 最低要求
"""

import logging
from datetime import datetime, timedelta
from typing import Optional

from hft_scalper.data_manager import DataManager
from hft_scalper.models import (
    Signal, StrategyType, GapInfo, OpeningRange,
)
from hft_scalper.config import (
    WEIGHT_GAP_AND_GO, WEIGHT_ORB, WEIGHT_VWAP_SCALP, WEIGHT_RED_TO_GREEN,
    WEIGHT_TAPE_CONFIRM,
    WEIGHT_SPREAD_IMBALANCE, WEIGHT_VOLUME_SPIKE,
    WEIGHT_TAPE_MOMENTUM, WEIGHT_PRICE_ACTION,
    SIGNAL_MIN_STRENGTH, COOLDOWN_SECONDS,
    STOP_LOSS_CENTS_TIER1, STOP_LOSS_CENTS_TIER2, STOP_LOSS_CENTS_TIER3,
    STOP_LOSS_TIER1_MAX, STOP_LOSS_TIER2_MAX,
    MIN_REWARD_RISK_RATIO, LIMIT_ORDER_OFFSET_CENTS, MAX_SPREAD_PCT,
    VOLUME_SPIKE_WINDOW, VOLUME_SPIKE_MULTIPLIER,
    TAPE_WINDOW_SECONDS, PRICE_ACTION_LOOKBACK,
    OPENING_RANGE_MINUTES,
    POSITION_SIZE_PCT_NORMAL, POSITION_SIZE_PCT_HIGH_CONV, MIN_POSITION_VALUE,
    TOD_WEIGHT_OPENING, TOD_WEIGHT_MIDDAY_MORNING,
    TOD_WEIGHT_LUNCH, TOD_WEIGHT_AFTERNOON,
)

log = logging.getLogger("HFT.SignalEngine")


def _et_hour() -> int:
    """获取当前美东时间小时（简化版，VPS 部署后直接用本地时间）"""
    # TODO: VPS 部署后改为 datetime.now() 直接读取
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York")).hour


def _et_now() -> datetime:
    """获取美东当前时间"""
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))


def _get_tod_weight() -> float:
    """根据美东时间获取时段权重"""
    now = _et_now()
    h, m = now.hour, now.minute
    t = h * 60 + m

    # 9:30 - 10:30 (570-630): 黄金时段
    if 570 <= t < 630:
        return TOD_WEIGHT_OPENING
    # 10:30 - 12:00 (630-720): 上午
    elif 630 <= t < 720:
        return TOD_WEIGHT_MIDDAY_MORNING
    # 12:00 - 14:00 (720-840): 午餐（Ross 避免交易）
    elif 720 <= t < 840:
        return TOD_WEIGHT_LUNCH
    # 14:00 - 15:30 (840-930): 下午
    elif 840 <= t < 930:
        return TOD_WEIGHT_AFTERNOON
    else:
        return 0.1


def _calc_stop_loss_cents(price: float) -> float:
    """根据股价计算止损金额 — 基于1分钟K线P75波动优化"""
    if price <= STOP_LOSS_TIER1_MAX:
        return STOP_LOSS_CENTS_TIER1   # $0.08
    elif price <= STOP_LOSS_TIER2_MAX:
        return STOP_LOSS_CENTS_TIER2   # $0.10
    else:
        return STOP_LOSS_CENTS_TIER3   # $0.15


class SignalEngine:
    def __init__(self, data_manager: DataManager, screener=None):
        self.dm = data_manager
        self.screener = screener
        self._cooldowns: dict[str, datetime] = {}
        # 开盘区间缓存
        self._opening_ranges: dict[str, OpeningRange] = {}
        # 前日收盘价缓存
        self._prev_closes: dict[str, float] = {}

    def set_cooldown(self, symbol: str, seconds: int = None):
        self._cooldowns[symbol] = datetime.now() + timedelta(seconds=seconds or COOLDOWN_SECONDS)

    def is_cooling_down(self, symbol: str) -> bool:
        return symbol in self._cooldowns and datetime.now() < self._cooldowns[symbol]

    def set_previous_close(self, symbol: str, price: float):
        self._prev_closes[symbol] = price

    def update_opening_range(self, symbol: str, high: float, low: float, is_complete: bool):
        """更新开盘区间（由 engine 在开盘5分钟后调用）"""
        midpoint = (high + low) / 2
        range_pct = (high - low) / midpoint * 100 if midpoint > 0 else 0
        self._opening_ranges[symbol] = OpeningRange(
            symbol=symbol,
            high=high,
            low=low,
            range_pct=range_pct,
            midpoint=midpoint,
            is_complete=is_complete,
            timestamp=datetime.now(),
        )

    def evaluate(self, symbol: str, equity: float) -> Optional[Signal]:
        """评估交易信号 — Ross Cameron 风格"""
        if self.is_cooling_down(symbol):
            return None

        # 时段权重
        tod_weight = _get_tod_weight()
        if tod_weight < 0.1:
            return None

        proxy = self.dm.get_orderbook_proxy(symbol)
        if not proxy or proxy.mid_price <= 0:
            return None

        # 价差过滤
        if proxy.spread_pct > MAX_SPREAD_PCT:
            return None

        current_price = proxy.ask_price if proxy.ask_price > 0 else proxy.mid_price

        # 计算日内振幅
        day_range_pct = 0
        bars = self.dm.get_recent_bars(symbol, 60)
        if len(bars) >= 10:
            high = max(b.high for b in bars)
            low = min(b.low for b in bars)
            if low > 0:
                day_range_pct = (high - low) / low * 100

        # 高波动无催化过滤: 日内振幅>8%且无跳空催化 → 跳过
        gap_info = self.screener.get_gap_info(symbol) if self.screener else None
        has_gap = gap_info and gap_info.gap_pct >= 0.03
        if day_range_pct > 8 and not has_gap:
            return None

        # 计算固定止损金额
        risk_cents = _calc_stop_loss_cents(current_price)

        # 逐个评估 Ross 风格策略
        gap_score, gap_dir = self._gap_and_go_signal(symbol, current_price)
        orb_score, orb_dir = self._orb_signal(symbol, current_price)
        vwap_score, vwap_dir = self._vwap_scalp_signal(symbol, current_price)
        rtg_score, rtg_dir = self._red_to_green_signal(symbol, current_price)

        # 盘口确认信号（辅助）
        tape_score, tape_dir = self._tape_confirmation(symbol, proxy)

        # 策略加权强度
        raw_strength = (
            gap_score * WEIGHT_GAP_AND_GO +
            orb_score * WEIGHT_ORB +
            vwap_score * WEIGHT_VWAP_SCALP +
            rtg_score * WEIGHT_RED_TO_GREEN +
            tape_score * WEIGHT_TAPE_CONFIRM
        )

        # Gap boost: 大跳空本身就是强信号
        if gap_score > 0.5 and gap_dir == "LONG":
            raw_strength *= 1.5
        elif gap_score > 0.2 and gap_dir == "LONG":
            raw_strength *= 1.2

        # 跳空 + 在前日收盘上方 = 顺趋势确认
        if rtg_score == 0 and gap_score > 0.3 and gap_dir == "LONG":
            raw_strength += 0.15

        # 时段权重调整
        strength = raw_strength * tod_weight

        # 动态阈值: 有跳空降低要求
        threshold = SIGNAL_MIN_STRENGTH * 0.6 if gap_score > 0.3 else SIGNAL_MIN_STRENGTH
        if strength < threshold:
            return None

        # 确定方向 — 占主导的策略方向
        strategy_dirs = [
            (gap_score, gap_dir, StrategyType.GAP_AND_GO),
            (orb_score, orb_dir, StrategyType.ORB),
            (vwap_score, vwap_dir, StrategyType.VWAP_SCALP),
            (rtg_score, rtg_dir, StrategyType.RED_TO_GREEN),
        ]
        # 只看有信号的策略
        active = [(s, d, st) for s, d, st in strategy_dirs if s > 0.2 and d != "NEUTRAL"]
        if not active:
            return None

        # 方向一致性检查
        long_count = sum(1 for _, d, _ in active if d == "LONG")
        short_count = sum(1 for _, d, _ in active if d == "SHORT")

        if long_count == 0 and short_count == 0:
            return None

        direction = "LONG" if long_count >= short_count else "SHORT"

        # 至少一个主策略方向一致
        dominant = max(active, key=lambda x: x[0])
        if dominant[1] != direction and len(active) > 1:
            # 方向冲突，取最强策略方向
            direction = dominant[1]

        # 主策略
        primary_strategy = dominant[2]

        # 计算入场价、止损、止盈（Ross: 固定 $ 风险 + 2:1 R:R）
        if direction == "LONG":
            entry_price = proxy.ask_price - LIMIT_ORDER_OFFSET_CENTS
            stop_loss = round(entry_price - risk_cents, 4)
            take_profit = round(entry_price + risk_cents * MIN_REWARD_RISK_RATIO, 4)
        else:
            entry_price = proxy.bid_price + LIMIT_ORDER_OFFSET_CENTS
            stop_loss = round(entry_price + risk_cents, 4)
            take_profit = round(entry_price - risk_cents * MIN_REWARD_RISK_RATIO, 4)

        # R:R 检查
        reward = abs(take_profit - entry_price)
        rr_ratio = reward / risk_cents if risk_cents > 0 else 0
        if rr_ratio < MIN_REWARD_RISK_RATIO:
            return None

        # 高确信度判断: Gap + 催化 + 低 float
        is_high_conviction = False
        if gap_info and gap_info.has_catalyst and gap_info.float_shares <= 10_000_000:
            is_high_conviction = True

        # 仓位计算
        position_pct = POSITION_SIZE_PCT_HIGH_CONV if is_high_conviction else POSITION_SIZE_PCT_NORMAL
        position_value = equity * position_pct
        qty = int(position_value / entry_price) if entry_price > 0 else 0
        if qty * entry_price < MIN_POSITION_VALUE:
            return None

        signal = Signal(
            symbol=symbol,
            timestamp=datetime.now(),
            direction=direction,
            strength=strength,
            strategy=primary_strategy,
            components={
                "gap_and_go": round(gap_score, 3),
                "orb": round(orb_score, 3),
                "vwap_scalp": round(vwap_score, 3),
                "red_to_green": round(rtg_score, 3),
                "tape_confirm": round(tape_score, 3),
                "gap_dir": gap_dir,
                "orb_dir": orb_dir,
                "vwap_dir": vwap_dir,
                "rtg_dir": rtg_dir,
                "tod_weight": round(tod_weight, 2),
            },
            entry_price=round(entry_price, 4),
            stop_loss=stop_loss,
            take_profit=take_profit,
            risk_cents=risk_cents,
            reward_cents=round(reward * 100, 2),
            reward_risk_ratio=round(rr_ratio, 2),
            position_size=qty,
            is_high_conviction=is_high_conviction,
            gap_info=gap_info,
            opening_range=self._opening_ranges.get(symbol),
        )

        log.info(f"信号: {symbol} {direction} 策略={primary_strategy.value} "
                 f"强度={strength:.2f} R:R={rr_ratio:.1f} "
                 f"入场=${entry_price:.2f} 止损=${stop_loss:.2f} 止盈=${take_profit:.2f} "
                 f"仓={qty} {'[HIGH]' if is_high_conviction else ''}")
        return signal

    # ============ Ross 风格主策略 ============

    def _gap_and_go_signal(self, symbol: str, current_price: float) -> tuple[float, str]:
        """
        Gap and Go — Ross 主力策略
        条件: 盘前跳空高开 + 开盘后继续上涨
        """
        if not self.screener:
            return 0.0, "NEUTRAL"

        gap_info = self.screener.get_gap_info(symbol)
        if not gap_info or gap_info.gap_direction != "UP":
            return 0.0, "NEUTRAL"

        if gap_info.gap_pct < 0.03:  # 至少 3% 跳空
            return 0.0, "NEUTRAL"

        # 跳空幅度评分
        gap_score = min(gap_info.gap_pct / 0.10, 1.0)  # 10% 跳空 = 满分

        # 开盘后是否继续上涨（当前价 > 前日收盘 + gap）
        prev_close = gap_info.previous_close
        if prev_close > 0 and current_price > prev_close * (1 + gap_info.gap_pct * 0.5):
            # 价格在跳空区间的上半部分，说明在 "going"
            continuation = (current_price - prev_close) / prev_close
            cont_score = min(continuation / 0.05, 1.0)  # 5%+ 涨幅 = 满分
        else:
            cont_score = 0.0

        # 催化加分
        catalyst_bonus = 0.2 if gap_info.has_catalyst else 0.0

        # Float 加分
        float_bonus = 0.0
        if gap_info.float_shares > 0:
            if gap_info.float_shares <= 5_000_000:
                float_bonus = 0.3
            elif gap_info.float_shares <= 10_000_000:
                float_bonus = 0.2
            elif gap_info.float_shares <= 20_000_000:
                float_bonus = 0.1

        score = min(gap_score * 0.3 + cont_score * 0.4 + catalyst_bonus + float_bonus, 1.0)
        direction = "LONG"

        return score, direction

    def _orb_signal(self, symbol: str, current_price: float) -> tuple[float, str]:
        """
        Opening Range Breakout — 开盘区间突破
        条件: 价格突破开盘前5分钟的高低点
        """
        orb = self._opening_ranges.get(symbol)
        if not orb or not orb.is_complete:
            return 0.0, "NEUTRAL"

        if orb.high <= 0 or orb.low <= 0:
            return 0.0, "NEUTRAL"

        # 突破上方 → LONG
        now_et = _et_now()
        if current_price > orb.high:
            breakout_dollars = current_price - orb.high
            breakout_pct = (current_price - orb.high) / orb.high

            # 最低绝对突破门槛: $0.05 — 过滤低价股噪音突破
            if breakout_dollars < 0.05:
                return 0.0, "NEUTRAL"

            # 开盘时段更敏感 (1%突破=满分)，其他时段1.5%
            if now_et.hour == 9 and now_et.minute >= 35:
                score = min(breakout_pct / 0.01, 1.0)
            elif 10 <= now_et.hour <= 12:
                score = min(breakout_pct / 0.015, 0.9)
            else:
                score = min(breakout_pct / 0.02, 1.0)
            # 区间越窄，突破越有意义
            if orb.range_pct < 2.0:
                score = min(score * 1.3, 1.0)
            return score, "LONG"

        # 跌破下方 → SHORT
        if current_price < orb.low:
            breakdown_dollars = orb.low - current_price
            breakdown_pct = (orb.low - current_price) / orb.low

            # 最低绝对突破门槛: $0.05
            if breakdown_dollars < 0.05:
                return 0.0, "NEUTRAL"

            if now_et.hour == 9 and now_et.minute >= 35:
                score = min(breakdown_pct / 0.01, 1.0)
            elif 10 <= now_et.hour <= 12:
                score = min(breakdown_pct / 0.015, 0.9)
            else:
                score = min(breakdown_pct / 0.02, 1.0)
            if orb.range_pct < 2.0:
                score = min(score * 1.3, 1.0)
            return score, "SHORT"

        return 0.0, "NEUTRAL"

    def _vwap_scalp_signal(self, symbol: str, current_price: float) -> tuple[float, str]:
        """
        VWAP Scalping — Ross 风格
        价格回踩 VWAP 支撑后反弹做多
        """
        bars = self.dm.get_recent_bars(symbol, PRICE_ACTION_LOOKBACK + 1)
        if len(bars) < 5:
            return 0.0, "NEUTRAL"

        closes = [b.close for b in bars]
        volumes = [b.volume for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]

        # 计算 VWAP
        total_vp = sum((h + l + c) / 3 * v for h, l, c, v in zip(highs, lows, closes, volumes))
        total_vol = sum(volumes)
        vwap = total_vp / total_vol if total_vol > 0 else sum(closes) / len(closes)

        # VWAP 支撑: 价格在 VWAP 附近反弹
        if vwap <= 0:
            return 0.0, "NEUTRAL"

        price_vs_vwap = (current_price - vwap) / vwap

        # 价格在 VWAP 上方 0-1.5% → VWAP 支撑做多
        if 0 <= price_vs_vwap <= 0.015:
            score = min(price_vs_vwap * 40 + 0.3, 0.9)
            return score, "LONG"

        # 价格刚从 VWAP 下方回弹（VWAP bounce，-1.5% ~ 0%）
        elif -0.015 <= price_vs_vwap < 0:
            score = min(abs(price_vs_vwap) * 40 + 0.3, 0.9)
            return score, "LONG"

        return 0.0, "NEUTRAL"

    def _red_to_green_signal(self, symbol: str, current_price: float) -> tuple[float, str]:
        """
        Red-to-Green — Ross 经典信号
        股价从下跌（低于前日收盘）转为上涨（突破前日收盘）
        """
        prev_close = self._prev_closes.get(symbol, 0)
        if prev_close <= 0:
            # 尝试从 screener 获取
            if self.screener:
                prev_close = self.screener.get_previous_close(symbol)
            if prev_close <= 0:
                return 0.0, "NEUTRAL"

        # 当前价刚突破前日收盘价
        if current_price <= prev_close:
            return 0.0, "NEUTRAL"

        breakout_pct = (current_price - prev_close) / prev_close

        # 只在刚突破时触发（0% - 2%）
        if breakout_pct > 0.02:
            return 0.0, "NEUTRAL"

        # 越接近前日收盘（刚翻绿），信号越强
        if breakout_pct <= 0.005:
            score = 0.9  # 刚翻绿，最强
        elif breakout_pct <= 0.01:
            score = 0.7
        else:
            score = 0.4

        # 成交量确认
        flow = self.dm.get_trade_flow(symbol, TAPE_WINDOW_SECONDS)
        if flow.get("trade_count", 0) > 10:
            score = min(score * 1.2, 1.0)

        return score, "LONG"

    # ============ 盘口确认信号（辅助） ============

    def _tape_confirmation(self, symbol: str, proxy) -> tuple[float, str]:
        """
        盘口确认 — 量能/失衡/动量辅助确认
        不独立产生信号，只加强主策略
        """
        spread_score, spread_dir = self._spread_imbalance_signal(proxy)
        volume_score, volume_dir = self._volume_spike_signal(symbol)
        tape_score, tape_dir = self._tape_momentum_signal(symbol)
        price_score, price_dir = self._price_action_signal(symbol)

        # 加权
        strength = (
            spread_score * WEIGHT_SPREAD_IMBALANCE +
            volume_score * WEIGHT_VOLUME_SPIKE +
            tape_score * WEIGHT_TAPE_MOMENTUM +
            price_score * WEIGHT_PRICE_ACTION
        )

        # 确定方向
        dirs = [spread_dir, volume_dir, tape_dir, price_dir]
        long_count = dirs.count("LONG")
        short_count = dirs.count("SHORT")

        if long_count > short_count:
            direction = "LONG"
        elif short_count > long_count:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"

        return strength, direction

    # ============ 底层子信号 ============

    def _spread_imbalance_signal(self, proxy) -> tuple[float, str]:
        imbalance = proxy.imbalance
        score = min(abs(imbalance), 1.0)
        direction = proxy.imbalance_signal
        return score, direction

    def _volume_spike_signal(self, symbol: str) -> tuple[float, str]:
        bars = self.dm.get_recent_bars(symbol, VOLUME_SPIKE_WINDOW + 1)
        if len(bars) < VOLUME_SPIKE_WINDOW + 1:
            return 0.0, "NEUTRAL"

        current_bar = bars[-1]
        prev_bars = bars[-(VOLUME_SPIKE_WINDOW + 1):-1]
        avg_volume = sum(b.volume for b in prev_bars) / len(prev_bars) if prev_bars else 1
        if avg_volume <= 0:
            return 0.0, "NEUTRAL"

        volume_ratio = current_bar.volume / avg_volume
        if volume_ratio < VOLUME_SPIKE_MULTIPLIER:
            return 0.0, "NEUTRAL"

        score = min(volume_ratio / (VOLUME_SPIKE_MULTIPLIER * 2), 1.0)
        if current_bar.close > current_bar.open:
            direction = "LONG"
        elif current_bar.close < current_bar.open:
            direction = "SHORT"
        else:
            direction = "NEUTRAL"

        return score, direction

    def _tape_momentum_signal(self, symbol: str) -> tuple[float, str]:
        profile = self.dm.get_volume_profile(symbol, TAPE_WINDOW_SECONDS)
        momentum = profile.tape_momentum

        if abs(momentum) < 0.3:
            return 0.0, "NEUTRAL"

        score = min(abs(momentum), 1.0)
        direction = "LONG" if momentum > 0 else "SHORT"

        if profile.large_prints:
            score = min(score * 1.2, 1.0)

        return score, direction

    def _price_action_signal(self, symbol: str) -> tuple[float, str]:
        bars = self.dm.get_recent_bars(symbol, PRICE_ACTION_LOOKBACK + 1)
        if len(bars) < 5:
            return 0.0, "NEUTRAL"

        closes = [b.close for b in bars]
        volumes = [b.volume for b in bars]
        highs = [b.high for b in bars]
        lows = [b.low for b in bars]

        total_vp = sum((h + l + c) / 3 * v for h, l, c, v in zip(highs, lows, closes, volumes))
        total_vol = sum(volumes)
        vwap = total_vp / total_vol if total_vol > 0 else sum(closes) / len(closes)

        n = len(closes)
        std = (sum((c - vwap) ** 2 for c in closes) / n) ** 0.5 if n > 0 else 0
        current_price = closes[-1]

        if std <= 0:
            return 0.0, "NEUTRAL"

        deviation = (current_price - vwap) / std

        if deviation > 1.5:
            score = min(abs(deviation) / 3.0, 1.0)
            direction = "LONG"
        elif deviation < -1.5:
            score = min(abs(deviation) / 3.0, 1.0)
            direction = "SHORT"
        else:
            score = 0.0
            direction = "NEUTRAL"

        return score, direction
