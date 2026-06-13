"""
策略D配置 — VWAP动量突破 + 偏离度自适应止损 + 2.5%追踪止盈
针对高波动小盘股优化
"""

import os
import sys

# 导入共享 API Keys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import API_KEY, SECRET_KEY

# ============ VWAP 参数 ============
BAR_MINUTES = 5
LOOKBACK = 12
STD_MULTIPLIER = 2.0

# ============ 自适应止损参数 ============
SL_BASE = 0.015            # 基础止损 1.5%
SL_DEVIATION_COEFF = 0.8   # 偏离度系数
SL_MIN = 0.012             # 止损下限 1.2%
SL_MAX = 0.030             # 止损上限 3.0%

# ============ 追踪止盈参数 ============
TRAILING_ACTIVATION = 0.025  # 盈利2.5%后激活追踪
TRAILING_DRAWBACK = 0.015    # 从最高点回撤1.5%平仓
TAKE_PROFIT = 0.04           # 未激活追踪时4%固定止盈

# ============ 仓位和风控 ============
POSITION_SIZE_PCT = 0.20    # 单笔仓位 20% 权益
MAX_POSITIONS = 5            # 最大同时持仓
MAX_DAILY_LOSS = 0.03        # 日最大亏损 3%
CONSECUTIVE_LOSS_LIMIT = 3   # 连续3笔亏损暂停
CONSECUTIVE_LOSS_PAUSE = 300 # 暂停5分钟

# ============ 时段规则 ============
NO_NEW_POSITIONS_BEFORE_CLOSE = 15  # 收盘前15分钟不开新仓
FORCE_CLOSE_BEFORE_CLOSE = 5        # 收盘前5分钟强制平仓

# ============ 运行间隔 ============
SCAN_INTERVAL = 300           # 选股扫描间隔（秒）
SIGNAL_CHECK_INTERVAL = 60    # 信号检查间隔（秒）

# ============ 高波动小盘股默认池 ============
HIGH_VOL_WATCHLIST = [
    # 原始 high_vol 池
    "MARA", "RIOT", "LCID", "RIVN", "NIO", "SOFI", "HOOD", "PLTR",
    "SNAP", "AFRM", "RBLX", "SIRI", "BABA", "VALE",
    # 扩充小盘股
    "SOUN", "RKLB", "IONQ", "QBTS", "ASTS", "MNSO", "RUM",
]

# ============ 选股参数 ============
SCREENER_MIN_PRICE = 2.0
SCREENER_MAX_PRICE = 150.0
SCREENER_MIN_ATR_PCT = 0.0015   # ATR% > 0.15%
SCREENER_TOP_N = 8

# ============ 状态文件 ============
STATUS_FILE = os.path.join(os.path.dirname(__file__), "strategy_d_status.json")
