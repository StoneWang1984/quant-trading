"""
策略F配置 — 大盘股VWAP动量 + EMA趋势过滤 + ORB方向确认
策略E + ORB融合版: E的VWAP信号需与当日开盘区间突破方向一致
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import API_KEY, SECRET_KEY

# ============ VWAP 参数 ============
BAR_MINUTES = 5
LOOKBACK = 36
STD_MULTIPLIER = 1.75

# ============ EMA 趋势过滤 ============
EMA_PERIOD = 80
EMA_SLOPE_MIN = 0.0001
EMA_SLOPE_LOOKBACK = 5

# ============ 成交量确认 ============
MIN_VOLUME_RATIO = 1.2

# ============ ORB 参数 ============
ORB_BARS = 1                # 开盘区间K线数（1=5分钟）
ORB_MIN_RANGE_PCT = 0.002   # OR区间至少0.2%
ORB_MAX_RANGE_PCT = 0.03    # OR区间最大3%
ORB_CONFIRM_WINDOW = 5      # ORB突破检测窗口（前5根K线内）

# ============ 自适应止损参数 ============
SL_BASE = 0.008
SL_DEVIATION_COEFF = 0.5
SL_ATR_COEFF = 0.3
SL_MIN = 0.006
SL_MAX = 0.015

# ============ 追踪止盈参数 ============
TRAILING_ACTIVATION = 0.015
TRAILING_DRAWBACK = 0.006
TAKE_PROFIT = 0.025

# ============ 仓位和风控 ============
POSITION_SIZE_PCT = 0.15
MAX_POSITIONS = 7
MAX_DAILY_LOSS = 0.02
CONSECUTIVE_LOSS_LIMIT = 3
CONSECUTIVE_LOSS_PAUSE = 600

# ============ 重入冷却 ============
REENTRY_COOLDOWN_BARS = 3

# ============ 时段规则 ============
NO_NEW_POSITIONS_BEFORE_CLOSE = 20
FORCE_CLOSE_BEFORE_CLOSE = 10

# ============ 运行间隔 ============
SCAN_INTERVAL = 300
SIGNAL_CHECK_INTERVAL = 45

# ============ 大盘股动量池 ============
LARGE_CAP_MOMENTUM = [
    "NVDA", "AMD", "AVGO", "MU", "MRVL",
    "META", "GOOG",
    "AMZN", "SHOP",
    "TSLA",
    "COIN",
    "PANW", "CRWD",
    "CRM", "DDOG", "SNOW",
    "UBER",
    "NFLX",
    "AAPL", "MSFT",
]

SECTOR_GROUPS = {
    "半导体": ["NVDA", "AMD", "AVGO", "MU", "MRVL"],
    "互联网": ["META", "GOOG"],
    "电商": ["AMZN", "SHOP"],
    "电动车": ["TSLA"],
    "金融科技": ["COIN"],
    "网络安全": ["PANW", "CRWD"],
    "SaaS": ["CRM", "DDOG", "SNOW"],
    "出行": ["UBER"],
    "流媒体": ["NFLX"],
    "硬件": ["AAPL", "MSFT"],
}

# ============ 选股参数 ============
SCREENER_MIN_PRICE = 50.0
SCREENER_MAX_PRICE = 1500.0
SCREENER_MIN_ATR_PCT = 0.008
SCREENER_MIN_R2 = 0.10
SCREENER_TOP_N = 10
SCREENER_MAX_PER_SECTOR = 2

# ============ 状态文件 ============
STATUS_FILE = os.path.join(os.path.dirname(__file__), "strategy_f_status.json")
