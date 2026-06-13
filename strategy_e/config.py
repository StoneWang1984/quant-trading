"""
策略E配置 — 大盘股VWAP动量 + EMA趋势过滤 + ATR调整止损
针对MU, NVDA, TSLA等高流动性大盘股优化
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import API_KEY, SECRET_KEY

# ============ VWAP 参数 ============
BAR_MINUTES = 5
LOOKBACK = 36             # 36根5分钟K线 = 3小时窗口（回测最优）
STD_MULTIPLIER = 1.75     # 1.75σ（回测最优）

# ============ EMA 趋势过滤 ============
EMA_PERIOD = 80           # 80根5分钟K线 ≈ 7小时趋势（回测最优）
EMA_SLOPE_MIN = 0.0001    # EMA斜率最小值（排除横盘）
EMA_SLOPE_LOOKBACK = 5    # 计算斜率回看5根K线

# ============ 成交量确认 ============
MIN_VOLUME_RATIO = 1.2    # 当前K线成交量/均值 >= 1.2x

# ============ 自适应止损参数 ============
SL_BASE = 0.008           # 基础止损 0.8%
SL_DEVIATION_COEFF = 0.5  # 偏离度系数
SL_ATR_COEFF = 0.3        # ATR调整系数（新增）
SL_MIN = 0.006            # 止损下限 0.6%
SL_MAX = 0.015            # 止损上限 1.5%

# ============ 追踪止盈参数 ============
TRAILING_ACTIVATION = 0.015  # 盈利1.5%后激活追踪
TRAILING_DRAWBACK = 0.006    # 从最高点回撤0.6%平仓（回测最优）
TAKE_PROFIT = 0.025           # 未激活追踪时2.5%固定止盈

# ============ 仓位和风控 ============
POSITION_SIZE_PCT = 0.15    # 单笔仓位 15% 权益
MAX_POSITIONS = 7            # 最大同时持仓
MAX_DAILY_LOSS = 0.02        # 日最大亏损 2%
CONSECUTIVE_LOSS_LIMIT = 3   # 连续3笔亏损暂停
CONSECUTIVE_LOSS_PAUSE = 600 # 暂停10分钟

# ============ 重入冷却 ============
REENTRY_COOLDOWN_BARS = 3    # 止损后3根K线（15分钟）内不重入

# ============ 时段规则 ============
NO_NEW_POSITIONS_BEFORE_CLOSE = 20  # 收盘前20分钟不开新仓
FORCE_CLOSE_BEFORE_CLOSE = 10        # 收盘前10分钟强制平仓

# ============ 运行间隔 ============
SCAN_INTERVAL = 300           # 选股扫描间隔（秒）
SIGNAL_CHECK_INTERVAL = 45    # 信号检查间隔（秒）

# ============ 大盘股动量池 ============
LARGE_CAP_MOMENTUM = [
    # 半导体
    "NVDA", "AMD", "AVGO", "MU", "MRVL",
    # 互联网/广告
    "META", "GOOG",
    # 电商/云
    "AMZN", "SHOP",
    # 电动车
    "TSLA",
    # 金融科技
    "COIN",
    # 网络安全
    "PANW", "CRWD",
    # SaaS
    "CRM", "DDOG", "SNOW",
    # 出行
    "UBER",
    # 流媒体
    "NFLX",
    # 硬件/软件
    "AAPL", "MSFT",
]

# 行业分组（选股器限制同行业最多2只）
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
SCREENER_MIN_ATR_PCT = 0.008   # ATR% > 0.8%
SCREENER_MIN_R2 = 0.10         # 最低趋势R²
SCREENER_TOP_N = 10
SCREENER_MAX_PER_SECTOR = 2    # 同行业最多2只

# ============ 状态文件 ============
STATUS_FILE = os.path.join(os.path.dirname(__file__), "strategy_e_status.json")
