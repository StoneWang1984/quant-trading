"""
Alpaca 自动交易仪表盘（升级版）
整合：自动选股 + VWAP动量策略 + 风控止损 + 实时监控
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import json
import os
from datetime import datetime

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest, GetOrdersRequest
from alpaca.trading.enums import OrderSide, TimeInForce, QueryOrderStatus
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest, StockSnapshotRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from config import API_KEY, SECRET_KEY
from stock_screener import screen_stocks, DEFAULT_WATCHLIST, get_watchlist_summary
from risk_manager import RiskManager

# ============ 页面配置 ============
st.set_page_config(page_title="Alpaca 自动交易系统", layout="wide", page_icon="📈")

# ============ 初始化 ============
@st.cache_resource
def get_trading_client():
    return TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)

@st.cache_resource
def get_data_client():
    return StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

tc = get_trading_client()
dc = get_data_client()

# ============ 侧边栏 ============
st.sidebar.title("控制面板")
engine_mode = st.sidebar.radio("运行模式", ["监控模式", "自动交易模式"])

bar_minutes = st.sidebar.selectbox("K线周期(分钟)", [1, 5, 15], index=1)
lookback = st.sidebar.slider("回看K线数", 6, 48, 12)
std_mult = st.sidebar.slider("标准差倍数", 0.5, 3.0, 1.5, 0.1)

auto_refresh = st.sidebar.checkbox("自动刷新", value=True)
refresh_sec = st.sidebar.slider("刷新间隔(秒)", 10, 120, 60)

# ============ 标题 ============
st.title("Alpaca 自动交易系统")
mode_label = "🤖 自动交易" if engine_mode == "自动交易模式" else "👀 监控"
st.caption(f"当前模式: {mode_label} | Paper Trading")

# ============ 1. 账户概览 ============
try:
    account = tc.get_account()
    daily_pnl = float(account.equity) - float(account.last_equity)
    daily_pnl_pct = (daily_pnl / float(account.last_equity)) * 100 if float(account.last_equity) > 0 else 0

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("组合价值", f"${float(account.portfolio_value):,.2f}")
    col2.metric("现金余额", f"${float(account.cash):,.2f}")
    col3.metric("购买力", f"${float(account.buying_power):,.2f}")
    col4.metric("当日盈亏", f"${daily_pnl:,.2f}", f"{daily_pnl_pct:+.2f}%")
    col5.metric("持仓数", f"{len(tc.get_all_positions())}")
except Exception as e:
    st.error(f"获取账户失败: {e}")
    st.stop()

# ============ 2. 风控状态 ============
st.header("风控状态")
rm = RiskManager(tc)
risk_status = rm.get_status()

rc1, rc2, rc3, rc4, rc5 = st.columns(5)
rc1.metric("日初权益", f"${risk_status['daily_start_equity']:,.2f}")
rc2.metric("当日盈亏", f"${risk_status['daily_pnl']:,.2f}", f"{risk_status['daily_pnl_pct']:+.2f}%")
rc3.metric("持仓/上限", f"{risk_status['current_positions']}/{risk_status['max_positions']}")
rc4.metric("单笔止损", f"{risk_status['stop_loss_pct']}%")
rc5.metric("日亏限额", f"{risk_status['daily_loss_limit_pct']}%", delta="STOPPED" if risk_status['stopped'] else "正常")

if risk_status['stopped']:
    st.error("已触发单日最大亏损限制，交易已停止！")

# ============ 3. 自动选股 ============
st.header("自动选股")
with st.spinner("扫描市场中..."):
    candidates = screen_stocks(dc, tc, top_n=5)

if candidates:
    cand_df = pd.DataFrame(candidates)
    cand_df = cand_df.rename(columns={
        "symbol": "股票", "price": "价格", "atr_pct": "振幅率",
        "volume_ratio": "量比", "score": "评分", "daily_high": "日高", "daily_low": "日低",
    })
    st.dataframe(cand_df, use_container_width=True)
    top_symbols = [c["symbol"] for c in candidates]
else:
    st.info("未筛选到符合条件的股票")
    top_symbols = DEFAULT_WATCHLIST[:5]

# ============ 4. K线图 + 信号 ============
st.header("K线图 & 交易信号")
selected = st.selectbox("选择股票", top_symbols + DEFAULT_WATCHLIST[:10])

try:
    tf = TimeFrame(bar_minutes, TimeFrameUnit.Minute)
    bars_req = StockBarsRequest(symbol_or_symbols=selected, timeframe=tf, limit=lookback + 10)
    bars_data = dc.get_stock_bars(bars_req)

    # 兼容新版 alpaca-py BarSet
    if hasattr(bars_data, 'data'):
        bar_list = bars_data.data.get(selected, [])
    elif selected in bars_data:
        bar_list = bars_data[selected]
    else:
        bar_list = []

    if len(bar_list) > 0:
        df = pd.DataFrame([{
            "time": b.timestamp, "open": b.open, "high": b.high,
            "low": b.low, "close": b.close, "volume": b.volume,
        } for b in bar_list])

        # VWAP 和布林
        df["tp"] = (df["high"] + df["low"] + df["close"]) / 3
        df["vwap"] = (df["tp"] * df["volume"]).cumsum() / df["volume"].cumsum()
        rolling_mean = df["close"].rolling(lookback).mean()
        rolling_std = df["close"].rolling(lookback).std()
        df["upper"] = rolling_mean + std_mult * rolling_std
        df["lower"] = rolling_mean - std_mult * rolling_std

        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            row_heights=[0.7, 0.3],
                            subplot_titles=[f"{selected} K线图", "成交量"])

        fig.add_trace(go.Candlestick(
            x=df["time"], open=df["open"], high=df["high"],
            low=df["low"], close=df["close"], name="K线",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(x=df["time"], y=df["vwap"], mode="lines",
                                 name="VWAP", line=dict(color="blue", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df["time"], y=df["upper"], mode="lines",
                                 name=f"上轨({std_mult}x)", line=dict(color="red", dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df["time"], y=df["lower"], mode="lines",
                                 name=f"下轨({std_mult}x)", line=dict(color="green", dash="dash")), row=1, col=1)

        # 信号标记
        buy_sig = df[df["close"] > df["upper"]]
        sell_sig = df[df["close"] < df["lower"]]
        if not buy_sig.empty:
            fig.add_trace(go.Scatter(x=buy_sig["time"], y=buy_sig["close"], mode="markers",
                                     name="买入信号", marker=dict(symbol="triangle-up", size=12, color="red")), row=1, col=1)
        if not sell_sig.empty:
            fig.add_trace(go.Scatter(x=sell_sig["time"], y=sell_sig["close"], mode="markers",
                                     name="卖出信号", marker=dict(symbol="triangle-down", size=12, color="green")), row=1, col=1)

        colors = ["red" if c >= o else "green" for c, o in zip(df["close"], df["open"])]
        fig.add_trace(go.Bar(x=df["time"], y=df["volume"], marker_color=colors, name="成交量"), row=2, col=1)
        fig.update_layout(height=650, xaxis_rangeslider_visible=False, showlegend=True)
        st.plotly_chart(fig, use_container_width=True)

        # 当前信号判断
        last = df.iloc[-1]
        cp, vwap, upper, lower = last["close"], last["vwap"], last["upper"], last["lower"]
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("价格", f"${cp:.2f}")
        sc2.metric("VWAP", f"${vwap:.2f}")
        sc3.metric("上轨", f"${upper:.2f}" if pd.notna(upper) else "-")
        sc4.metric("下轨", f"${lower:.2f}" if pd.notna(lower) else "-")

        if pd.notna(upper) and cp > upper:
            st.success(f"**买入信号**: {selected} 价格 {cp:.2f} 突破上轨 {upper:.2f}")
        elif pd.notna(lower) and cp < lower:
            st.error(f"**卖出信号**: {selected} 价格 {cp:.2f} 跌破下轨 {lower:.2f}")
        else:
            st.info(f"**等待信号**: {selected} 价格在区间内，无交易信号")
    else:
        st.warning(f"无法获取 {selected} 数据（可能非交易时段）")
except Exception as e:
    st.error(f"获取数据失败: {e}")

# ============ 5. 当前持仓 + 模拟持仓 ============
st.header("持仓 & 盈亏")

# 5a. 真实持仓（交易时段成交的）
real_positions = tc.get_all_positions()
real_pnl = 0.0
if real_positions:
    st.subheader("实盘持仓")
    pos_data = []
    for p in real_positions:
        pnl = float(p.unrealized_pl)
        pnl_pct = float(p.unrealized_plpc) * 100
        real_pnl += pnl
        pos_data.append({
            "股票": p.symbol,
            "方向": "多" if p.side == "long" else "空",
            "数量": int(float(p.qty)),
            "均价": f"${float(p.avg_entry_price):.2f}",
            "现价": f"${float(p.current_price):.2f}",
            "市值": f"${float(p.market_value):,.2f}",
            "浮盈亏": f"${pnl:,.2f}",
            "浮盈亏%": f"{pnl_pct:+.2f}%",
        })
    st.dataframe(pd.DataFrame(pos_data), use_container_width=True)
    stops = rm.check_stop_loss()
    if stops:
        st.warning(f"以下持仓接近止损: {stops}")

# 5b. 模拟持仓（非交易时段也能看盈亏）
# 用引擎选出的股票 + 快照数据模拟
SIM_PORTFOLIO_FILE = os.path.join(os.path.dirname(__file__), "sim_portfolio.json")

# 初始化模拟持仓（如果不存在）
if not os.path.exists(SIM_PORTFOLIO_FILE):
    default_sim = {
        "MU": {"qty": 22, "entry": 893.41},
        "AMD": {"qty": 16, "entry": 120.50},
        "TSLA": {"qty": 5, "entry": 342.00},
        "COIN": {"qty": 8, "entry": 265.00},
        "RIVN": {"qty": 80, "entry": 13.50},
    }
    with open(SIM_PORTFOLIO_FILE, "w") as f:
        json.dump(default_sim, f, indent=2)

with open(SIM_PORTFOLIO_FILE) as f:
    sim_portfolio = json.load(f)

if sim_portfolio:
    st.subheader("模拟持仓（实时盈亏）")
    sim_symbols = list(sim_portfolio.keys())

    # 获取实时快照
    try:
        snap_req = StockSnapshotRequest(symbol_or_symbols=sim_symbols)
        snapshots = dc.get_stock_snapshot(snap_req)
    except Exception:
        snapshots = {}

    sim_rows = []
    total_value = 0
    total_cost = 0

    for sym, info in sim_portfolio.items():
        qty = info["qty"]
        entry = info["entry"]
        cost = qty * entry

        # 获取当前价格
        current_price = entry  # 默认
        if sym in snapshots and snapshots[sym].daily_bar:
            current_price = snapshots[sym].daily_bar.close

        market_val = qty * current_price
        pnl = market_val - cost
        pnl_pct = (pnl / cost * 100) if cost > 0 else 0

        total_value += market_val
        total_cost += cost

        sim_rows.append({
            "股票": sym,
            "数量": qty,
            "均价": f"${entry:.2f}",
            "现价": f"${current_price:.2f}",
            "成本": f"${cost:,.2f}",
            "市值": f"${market_val:,.2f}",
            "浮盈亏": f"${pnl:,.2f}",
            "浮盈亏%": f"{pnl_pct:+.2f}%",
        })

    sim_df = pd.DataFrame(sim_rows)
    st.dataframe(sim_df, use_container_width=True)

    # 汇总
    total_pnl = total_value - total_cost
    total_pnl_pct = (total_pnl / total_cost * 100) if total_cost > 0 else 0

    pc1, pc2, pc3, pc4 = st.columns(4)
    pc1.metric("总成本", f"${total_cost:,.2f}")
    pc2.metric("总市值", f"${total_value:,.2f}")
    pc3.metric("总浮盈亏", f"${total_pnl:,.2f}", f"{total_pnl_pct:+.2f}%")
    pc4.metric("持仓数", f"{len(sim_portfolio)}")

    # 盈亏柱状图
    fig_pnl = go.Figure()
    fig_pnl.add_trace(go.Bar(
        x=[r["股票"] for r in sim_rows],
        y=[float(r["浮盈亏"].replace("$", "").replace(",", "")) for r in sim_rows],
        marker_color=["green" if float(r["浮盈亏%"].replace("%", "").replace("+", "")) >= 0 else "red" for r in sim_rows],
        text=[r["浮盈亏%"] for r in sim_rows],
        textposition="auto",
    ))
    fig_pnl.update_layout(
        title="各持仓盈亏",
        yaxis_title="盈亏 ($)",
        height=350,
        showlegend=False,
    )
    st.plotly_chart(fig_pnl, use_container_width=True)

    # 持仓占比饼图
    fig_pie = go.Figure(data=[go.Pie(
        labels=[r["股票"] for r in sim_rows],
        values=[float(r["市值"].replace("$", "").replace(",", "")) for r in sim_rows],
        hole=0.4,
    )])
    fig_pie.update_layout(title="持仓市值占比", height=350)
    st.plotly_chart(fig_pie, use_container_width=True)

    # 修改模拟持仓
    st.subheader("修改模拟持仓")
    with st.form("edit_sim"):
        edit_sym = st.selectbox("股票代码", options=list(sim_portfolio.keys()) + ["新增"])
        if edit_sym == "新增":
            new_sym = st.text_input("新股票代码", value="")
            new_qty = st.number_input("数量", min_value=1, value=10)
            new_entry = st.number_input("均价", min_value=0.01, value=100.0, step=0.01)
        else:
            new_sym = edit_sym
            new_qty = st.number_input("数量", min_value=1, value=sim_portfolio[edit_sym]["qty"])
            new_entry = st.number_input("均价", min_value=0.01, value=sim_portfolio[edit_sym]["entry"], step=0.01)

        action = st.selectbox("操作", ["更新", "删除"])
        if st.form_submit_button("确认"):
            if action == "删除" and edit_sym != "新增":
                del sim_portfolio[edit_sym]
            elif new_sym:
                sim_portfolio[new_sym] = {"qty": new_qty, "entry": new_entry}
            with open(SIM_PORTFOLIO_FILE, "w") as f:
                json.dump(sim_portfolio, f, indent=2)
            st.success("已更新模拟持仓")
            st.rerun()
else:
    st.info("无持仓")

if not real_positions and not sim_portfolio:
    st.info("当前无持仓")

# ============ 6. 最近订单 ============
st.header("最近订单")
orders = tc.get_orders(filter=GetOrdersRequest(status=QueryOrderStatus.ALL, limit=20))
if orders:
    od = [{
        "时间": str(o.submitted_at)[:19] if o.submitted_at else "",
        "股票": o.symbol,
        "方向": "买入" if o.side == "buy" else "卖出",
        "类型": o.type,
        "数量": o.qty,
        "状态": o.status,
        "成交价": f"${float(o.filled_avg_price):.2f}" if o.filled_avg_price else "-",
    } for o in orders]
    st.dataframe(pd.DataFrame(od), use_container_width=True)
else:
    st.info("暂无订单")

# ============ 7. 引擎状态 ============
st.header("自动交易引擎")
status_file = "engine_status.json"
if os.path.exists(status_file):
    with open(status_file) as f:
        engine_status = json.load(f)

    ec1, ec2 = st.columns(2)
    ec1.metric("引擎状态", "运行中" if engine_status.get("running") else "已停止")
    ec2.metric("监控股票", ", ".join(engine_status.get("watchlist", [])))

    if engine_status.get("trade_log"):
        st.subheader("最近自动交易记录")
        st.dataframe(pd.DataFrame(engine_status["trade_log"][-10:]), use_container_width=True)

    if engine_status.get("signals"):
        st.subheader("最新信号")
        sig_df = pd.DataFrame(engine_status["signals"])
        st.dataframe(sig_df, use_container_width=True)
else:
    st.info("自动交易引擎未启动。在终端运行: `python trading_engine.py`")

# ============ 8. 手动下单 ============
st.header("手动下单")
with st.form("manual_order"):
    c1, c2, c3, c4 = st.columns(4)
    o_sym = c1.text_input("股票代码", value="AAPL")
    o_side = c2.selectbox("方向", ["buy", "sell"])
    o_qty = c3.number_input("数量", min_value=1, value=1)
    o_type = c4.selectbox("类型", ["market", "limit"])
    limit_px = st.number_input("限价（限价单必填）", min_value=0.01, value=150.0, step=0.01) if o_type == "limit" else None

    if st.form_submit_button("下单"):
        side = OrderSide.BUY if o_side == "buy" else OrderSide.SELL
        try:
            if o_type == "market":
                req = MarketOrderRequest(symbol=o_sym.upper(), qty=o_qty, side=side, time_in_force=TimeInForce.DAY)
            else:
                req = LimitOrderRequest(symbol=o_sym.upper(), qty=o_qty, side=side, time_in_force=TimeInForce.DAY, limit_price=limit_px)
            res = tc.submit_order(req)
            st.success(f"下单成功！{'买入' if o_side == 'buy' else '卖出'} {o_sym.upper()} x{o_qty}")
        except Exception as e:
            st.error(f"下单失败: {e}")

# ============ 自动刷新 ============
if auto_refresh:
    import time
    time.sleep(refresh_sec)
    st.rerun()
