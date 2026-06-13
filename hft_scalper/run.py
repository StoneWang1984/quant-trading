"""
HFT 剥头皮引擎启动入口
"""

import asyncio
import os
import sys

# 确保可以导入父目录模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 加载 API Keys
from dotenv import load_dotenv
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
if os.path.exists(env_path):
    load_dotenv(env_path)

from hft_scalper.engine import ScalperEngine


def main():
    print("=" * 60)
    print("  HFT 超短线剥头皮交易引擎")
    print("  Paper Trading 模式")
    print("=" * 60)

    engine = ScalperEngine()
    try:
        asyncio.run(engine.run())
    except KeyboardInterrupt:
        print("\n正在停止引擎...")
        asyncio.run(engine.shutdown())


if __name__ == "__main__":
    main()
