"""
策略D启动入口
"""

from strategy_d.engine import StrategyDEngine


def main():
    engine = StrategyDEngine()
    engine.run()


if __name__ == "__main__":
    main()
