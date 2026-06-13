"""
策略E启动入口
"""

from strategy_e.engine import StrategyEEngine


def main():
    engine = StrategyEEngine()
    engine.run()


if __name__ == "__main__":
    main()
