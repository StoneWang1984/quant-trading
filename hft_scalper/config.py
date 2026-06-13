"""
HFT 剥头皮策略配置 — 基于 Ross Cameron 日内交易策略
核心原则: 低流通量 + 新闻催化 + 盘前跳空 + 2:1 R:R + 分批出场
"""

import os
import sys

# 导入共享 API Keys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import API_KEY, SECRET_KEY

# ============ 美东时间 (ET) ============
MARKET_OPEN_HOUR = 9
MARKET_OPEN_MINUTE = 30
MARKET_CLOSE_HOUR = 16
MARKET_CLOSE_MINUTE = 0
PREMARKET_START_HOUR = 4

# ============ 选股参数 (Ross Cameron 风格) ============
PRICE_MIN = 2.0                           # 最低股价（Ross 常交易 $2-$20）
PRICE_MAX = 20.0                          # 最高股价（Ross 偏好 <$20）
MAX_FLOAT = 20_000_000                    # 最大流通量 20M 股（Ross #1 筛选条件）
MIN_RELATIVE_VOLUME = 2.0                 # 2x 平均成交量
MIN_INTRADAY_RANGE_PCT = 3.0             # 日内振幅 > 3%
MAX_WATCHLIST_SIZE = 15                   # 最多监控15只
SCAN_INTERVAL_SECONDS = 300              # 5分钟重扫描

# ============ 盘前跳空 (Gap and Go) ============
MIN_GAP_PCT = 0.03                        # 最低跳空 3%
GAP_SCAN_START_MINUTES_BEFORE_OPEN = 30   # 开盘前30分钟开始扫描跳空

# ============ 开盘区间突破 (Opening Range Breakout) ============
OPENING_RANGE_MINUTES = 5                 # 开盘前5分钟定义区间

# ============ 信号参数 ============
SIGNAL_EVALUATION_INTERVAL = 1.0          # 每1秒评估信号
SIGNAL_MIN_STRENGTH = 0.5                 # 最低信号强度
COOLDOWN_SECONDS = 30                     # 同一股票交易后冷却30秒

# 策略类型权重 (Ross 的核心策略)
WEIGHT_GAP_AND_GO = 0.30                  # Gap and Go（Ross 主力策略）
WEIGHT_ORB = 0.25                         # Opening Range Breakout
WEIGHT_VWAP_SCALP = 0.20                  # VWAP 回踩做多
WEIGHT_RED_TO_GREEN = 0.15                # Red-to-Green 动量
WEIGHT_TAPE_CONFIRM = 0.10                # 盘口确认（辅助信号）

# 盘口确认子信号权重
WEIGHT_SPREAD_IMBALANCE = 0.25
WEIGHT_VOLUME_SPIKE = 0.30
WEIGHT_TAPE_MOMENTUM = 0.25
WEIGHT_PRICE_ACTION = 0.20

# ============ 止盈止损 (基于1分钟K线P75波动优化) ============
# 止损设为 P75 波动 ≈ 85-95% 的1分钟bar不会触及
STOP_LOSS_CENTS_TIER1 = 0.08              # $2-$5 股票止损 $0.08 (存活率~92%)
STOP_LOSS_CENTS_TIER2 = 0.10              # $5-$10 股票止损 $0.10 (存活率~96%)
STOP_LOSS_CENTS_TIER3 = 0.15              # $10-$20 股票止损 $0.15 (存活率~95%)
STOP_LOSS_TIER1_MAX = 5.0                 # Tier1 价格上限
STOP_LOSS_TIER2_MAX = 10.0                # Tier2 价格上限

MIN_REWARD_RISK_RATIO = 2.0               # 最低 2:1 R:R（Ross 核心规则）
LIMIT_ORDER_OFFSET_CENTS = 0.02           # 限价单挂在对手价内侧 $0.02
MAX_SPREAD_PCT = 0.003                     # 价差 > 0.3% 不入场
DEFAULT_TIF = "ioc"                        # IOC 即时成交或取消
USE_BRACKET_ORDERS = False                 # 不用 Bracket — 手动管理分批出场

# ============ 分批出场 (Ross 分批止盈法) ============
EXIT_FIRST_HALF_RR = 2.0                  # 1/2 仓位在 2:1 R:R 止盈
EXIT_SECOND_QUARTER_TRAILING_CENTS = 0.08 # 1/4 仓位追踪止盈，回撤 $0.08 出场
# 最后 1/4 仓位博大利，追踪止损更宽
EXIT_RUNNER_TRAILING_CENTS = 0.20         # 1/4 仓位追踪止损 $0.20
EXIT_RUNNER_MAX_HOLD_SECONDS = 300        # 1/4 仓位最长持仓 5 分钟

# ============ 时间止损 ============
TIME_STOP_SECONDS = 120                   # 2 分钟不获利自动平仓
TIME_STOP_BREAKEVEN_TOLERANCE_CENTS = 0.03 # 时间止损时，接近保本也算通过

# ============ 时段权重 ============
# Ross: 开盘1小时贡献80%利润
TOD_WEIGHT_OPENING = 1.0                  # 9:30-10:30 ET（黄金时段）
TOD_WEIGHT_MIDDAY_MORNING = 0.7           # 10:30-12:00 ET
TOD_WEIGHT_LUNCH = 0.2                    # 12:00-14:00 ET（Ross 避免交易）
TOD_WEIGHT_AFTERNOON = 0.5                # 14:00-15:30 ET
# 15:45+ 不开新仓，由收盘控制处理

# ============ 风控参数 ============
MAX_DAILY_LOSS_PCT = 0.03                 # 日最大亏损 3%
MAX_OPEN_POSITIONS = 5                    # Ross 通常持有 1-3 只（我们放宽到 5）
MAX_TRADES_PER_DAY = 200                  # 每日最大交易数
POSITION_SIZE_PCT_NORMAL = 0.05           # 普通信号仓位 5% 权益
POSITION_SIZE_PCT_HIGH_CONV = 0.10        # 高确信度仓位 10%（Gap+催化+低float）
MIN_POSITION_VALUE = 50.0                 # 最小交易金额 $50
CONSECUTIVE_LOSS_LIMIT = 3                # 连续3笔亏损暂停（Ross 更保守）
CONSECUTIVE_LOSS_PAUSE_SECONDS = 300      # 暂停5分钟

# ============ 数据参数 ============
QUOTE_BUFFER_SIZE = 500
TRADE_BUFFER_SIZE = 1000
BAR_BUFFER_SIZE = 60
VOLUME_SPIKE_WINDOW = 5
VOLUME_SPIKE_MULTIPLIER = 3.0
TAPE_WINDOW_SECONDS = 30
LARGE_PRINT_MULTIPLIER = 5.0
PRICE_ACTION_LOOKBACK = 20

# ============ 收盘控制 ============
NO_NEW_POSITIONS_BEFORE_CLOSE_MINUTES = 15  # 收盘前15分钟不开新仓
FORCE_CLOSE_BEFORE_CLOSE_MINUTES = 5        # 收盘前5分钟强制平仓

# ============ 低流通量股票池 ============
# 已知低流通量 (<20M) 的高波动小盘股
LOW_FLOAT_WATCHLIST = [
    # 生物医药 (常见低流通量板块)
    "TXMD", "CYRX", "CANO", "GLSI", "BPTH", "ADIL", "RANI", "MDGL",
    "KZR", "VKTX", "IMRX", "BCDA", "ETON", "CRBP",
    # 科技/成长 (低流通量)
    "SOUN", "RKLB", "ASTS", "LUNR", "IONQ", "QBTS", "HLGZ",
    "MIRA", "BBAI", "LASE", "SHLS", "LWAC",
    # 清洁能源/SPAC
    "MNSO", "JWN", "VNCE", "MMAT", "PROG", "INUV",
    # 传媒/娱乐
    "RUM", "TRKA", "XERS", "AGBA",
]

# ============ 状态文件 ============
STATUS_FILE = os.path.join(os.path.dirname(__file__), "scalper_status.json")
