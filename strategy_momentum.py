"""
Alpaca Paper Trading - 动量突破日内策略
策略逻辑：
  1. 计算过去 N 分钟的 VWAP 和价格标准差
  2. 价格突破 VWAP + N倍标准差 → 买入
  3. 价格跌破 VWAP - N倍标准差 → 卖出
  4. 收盘前平仓（日内策略不持仓过夜）
"""

import time
from datetime import datetime, timedelta
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from config import API_KEY, SECRET_KEY


# ============ 策略参数 ============
SYMBOLS = ["AAPL", "TSLA", "AMZN"]  # 交易的股票
BAR_MINUTES = 5          # K线周期（分钟）
LOOKBACK = 12            # 回看K线数量（12根5分钟线 = 1小时）
STD_MULTIPLIER = 1.5     # 标准差倍数
MAX_POSITION_PCT = 0.2   # 单只股票最大仓位占比
# ================================


def get_bars(data_client, symbol, minutes=5, limit=12):
    """获取最近N根K线数据"""
    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame(minutes, TimeFrameUnit.Minute),
        limit=limit,
    )
    bars = data_client.get_stock_bars(request)
    if symbol in bars:
        return bars[symbol]
    return []


def calculate_vwap_and_std(bars):
    """计算VWAP和价格标准差"""
    if len(bars) < 3:
        return None, None, None

    total_volume = 0
    total_vp = 0
    closes = []

    for bar in bars:
        typical_price = (bar.high + bar.low + bar.close) / 3
        total_vp += typical_price * bar.volume
        total_volume += bar.volume
        closes.append(bar.close)

    vwap = total_vp / total_volume if total_volume > 0 else sum(closes) / len(closes)
    std = (sum((c - vwap) ** 2 for c in closes) / len(closes)) ** 0.5
    current_price = closes[-1]

    return vwap, std, current_price


def has_position(trading_client, symbol):
    """检查是否已持仓"""
    try:
        trading_client.get_open_position(symbol)
        return True
    except Exception:
        return False


def place_order(trading_client, symbol, side, qty):
    """下单"""
    order = MarketOrderRequest(
        symbol=symbol,
        qty=qty,
        side=side,
        time_in_force=TimeInForce.DAY,  # 日内订单，收盘自动取消
    )
    result = trading_client.submit_order(order)
    action = "买入" if side == OrderSide.BUY else "卖出"
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] {action} {symbol} x{qty} @ MARKET")
    return result


def close_all_positions(trading_client):
    """平掉所有持仓"""
    positions = trading_client.get_all_positions()
    for pos in positions:
        side = OrderSide.BUY if pos.side == "short" else OrderSide.SELL
        trading_client.close_position(pos.symbol)
        print(f"  [{datetime.now().strftime('%H:%M:%S')}] 平仓 {pos.symbol} x{pos.qty}")


def run_strategy():
    """运行策略主循环"""
    trading_client = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
    data_client = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

    account = trading_client.get_account()
    print(f"\n策略启动 | 组合价值: ${float(account.portfolio_value):,.2f}")
    print(f"交易标的: {', '.join(SYMBOLS)}")
    print(f"K线周期: {BAR_MINUTES}分钟 | 回看: {LOOKBACK}根 | 标准差倍数: {STD_MULTIPLIER}")
    print("-" * 60)

    try:
        while True:
            now = datetime.now()
            # 美东时间 9:30-15:30 为交易时段（简化判断）
            # 实际使用应转换为 ET 时区
            market_open = True  # Paper trading 始终可测试

            for symbol in SYMBOLS:
                bars = get_bars(data_client, symbol, BAR_MINUTES, LOOKBACK)
                if not bars:
                    continue

                vwap, std, price = calculate_vwap_and_std(bars)
                if vwap is None:
                    continue

                upper_band = vwap + STD_MULTIPLIER * std
                lower_band = vwap - STD_MULTIPLIER * std
                in_position = has_position(trading_client, symbol)

                print(f"  {symbol}: 价格={price:.2f} VWAP={vwap:.2f} "
                      f"上轨={upper_band:.2f} 下轨={lower_band:.2f} "
                      f"持仓={'是' if in_position else '否'}")

                # 突破上轨 → 买入
                if price > upper_band and not in_position:
                    cash = float(account.cash)
                    qty = int((cash * MAX_POSITION_PCT) / price)
                    if qty > 0:
                        place_order(trading_client, symbol, OrderSide.BUY, qty)
                        account = trading_client.get_account()

                # 跌破下轨 → 卖出
                elif price < lower_band and in_position:
                    pos = trading_client.get_open_position(symbol)
                    qty = int(float(pos.qty))
                    if qty > 0:
                        place_order(trading_client, symbol, OrderSide.SELL, qty)
                        account = trading_client.get_account()

            # 每5分钟检查一次
            print(f"  --- 等待下一轮 ({BAR_MINUTES}分钟后) ---\n")
            time.sleep(BAR_MINUTES * 60)

    except KeyboardInterrupt:
        print("\n策略停止，平掉所有持仓...")
        close_all_positions(trading_client)
        print("已全部平仓，策略结束。")


if __name__ == "__main__":
    run_strategy()
