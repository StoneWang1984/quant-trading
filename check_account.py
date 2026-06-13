"""
Alpaca Paper Trading - 账户检查脚本
验证 API 连接是否正常，查看账户状态
"""

from alpaca.trading.client import TradingClient
from config import API_KEY, SECRET_KEY

def main():
    if not API_KEY or not SECRET_KEY:
        print("请先设置环境变量：")
        print("  export ALPACA_API_KEY='你的API Key'")
        print("  export ALPACA_SECRET_KEY='你的Secret Key'")
        return

    client = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)

    # 获取账户信息
    account = client.get_account()

    print("=" * 50)
    print("  Alpaca Paper Trading 账户信息")
    print("=" * 50)
    print(f"  账户状态:     {account.status}")
    print(f"  现金余额:     ${float(account.cash):,.2f}")
    print(f"  组合价值:     ${float(account.portfolio_value):,.2f}")
    print(f"  购买力:       ${float(account.buying_power):,.2f}")
    print(f"  已用保证金:   ${float(account.initial_margin):,.2f}")
    print(f"  当日盈亏:     ${float(account.equity) - float(account.last_equity):,.2f}")
    print(f"  持仓数量:     {len(client.get_all_positions())}")
    print("=" * 50)
    print("  连接成功！纸盘交易环境已就绪。")

if __name__ == "__main__":
    main()
