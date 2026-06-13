"""
策略F启动入口
"""

from strategy_f.engine import StrategyFEngine


def main():
    engine = StrategyFEngine()
    engine.run()


if __name__ == "__main__":
    main()
