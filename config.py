import os

# Alpaca Paper Trading API Keys
# 从环境变量读取，避免硬编码密钥
API_KEY = os.environ.get("ALPACA_API_KEY", "")
SECRET_KEY = os.environ.get("ALPACA_SECRET_KEY", "")

# Paper Trading 基础 URL
BASE_URL = "https://paper-api.alpaca.markets"

# 数据 URL
DATA_URL = "https://data.alpaca.markets"
