"""
Ross Cameron 风格 HFT 仪表盘
显示: Gap 信息 / Float / 开盘区间 / 分批出场状态 / 时段指标
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

from alpaca.trading.client import TradingClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.requests import StockSnapshotRequest

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import API_KEY, SECRET_KEY
from hft_scalper.config import STATUS_FILE

ET = ZoneInfo("America/New_York")

st.set_page_config(page_title="Ross Cameron Scalper", layout="wide", page_icon="⚡")

tc = TradingClient(api_key=API_KEY, secret_key=SECRET_KEY, paper=True)
dc = StockHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

st.title("Ross Cameron 风格超短线交易系统")
st.caption("Paper Trading | 止损$0.05-$0.10 | 2:1 R:R | 分批出场 | 黄金时段9:30-10:30 ET")

now_et = datetime.now(ET)
st.info(f"美东时间: {now_et.strftime('%Y-%m-%d %H:%M:%S')}")

# ============ 1. 账户 & 风控 ============
try:
    account = tc.get_account()
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("组合价值", f"${float(account.portfolio_value):,.2f}")
    col2.metric("现金余额", f"${float(account.cash):,.2f}")
    col3.metric("购买力", f"${float(account.buying_power):,.2f}")

    daily_pnl = float(account.equity) - float(account.last_equity)
    daily_pnl_pct = (daily_pnl / float(account.last_equity)) * 100 if float(account.last_equity) > 0 else 0
    col4.metric("当日盈亏", f"${daily_pnl:,.2f}", f"{daily_pnl_pct:+.2f}%")
    col5.metric("持仓数", f"{len(tc.get_all_positions())}")
except Exception as e:
    st.error(f"获取账户失败: {e}")

# ============ 2. 引擎状态 & 时段 ============
status = {}
if os.path.exists(STATUS_FILE):
    with open(STATUS_FILE) as f:
        status = json.load(f)

if status:
    risk = status.get("risk", {})
    rc1, rc2, rc3, rc4, rc5 = st.columns(5)
    rc1.metric("今日交易数", f"{risk.get('trades_today', 0)}")
    rc2.metric("日盈亏", f"${risk.get('daily_pnl', 0):,.2f}", f"{risk.get('daily_pnl_pct', 0):+.2f}%")
    rc3.metric("连续亏损", f"{risk.get('consecutive_losses', 0)}")
    rc4.metric("时段", risk.get("tod_desc", "未知"))
    rc5.metric("引擎", "运行中" if status.get("running") else "已停止")

    # ============ 3. 监控列表（含 Gap & Float） ============
    st.header("监控列表 (低流通量 + 跳空)")
    candidates = status.get("candidates", [])
    if candidates:
        cand_rows = []
        for c in candidates:
            cand_rows.append({
                "股票": c["symbol"],
                "价格": f"${c.get('price', 0):.2f}",
                "Float(M)": c.get("float_millions", "?"),
                "跳空%": f"{c.get('gap_pct', 0)*100:+.1f}%",
                "催化": "Y" if c.get("has_catalyst") else "N",
                "相对量": f"{c.get('relative_volume', 0):.1f}x",
                "振幅%": f"{c.get('intraday_range_pct', 0):.1f}%",
                "评分": f"{c.get('catalyst_score', 0):.3f}",
            })
        st.dataframe(pd.DataFrame(cand_rows), use_container_width=True)
    else:
        watchlist = status.get("watchlist", [])
        if watchlist:
            try:
                snaps = dc.get_stock_snapshot(StockSnapshotRequest(symbol_or_symbols=watchlist))
                rows = []
                for sym, snap in snaps.items():
                    if snap.daily_bar:
                        d = snap.daily_bar
                        prev = snap.previous_daily_bar.close if snap.previous_daily_bar else d.close
                        change = (d.close - prev) / prev * 100 if prev > 0 else 0
                        rows.append({
                            "股票": sym, "价格": f"${d.close:.2f}",
                            "涨跌%": f"{change:+.2f}%",
                            "成交量": f"{d.volume:,.0f}",
                        })
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
            except Exception:
                st.info(f"监控: {', '.join(watchlist)}")

    # ============ 4. 开盘区间 ============
    opening_ranges = status.get("opening_ranges", {})
    if opening_ranges:
        st.header("开盘区间 (9:30-9:35 ET)")
        orb_rows = []
        for sym, orb in opening_ranges.items():
            orb_rows.append({
                "股票": sym,
                "高点": f"${orb.get('high', 0):.2f}",
                "低点": f"${orb.get('low', 0):.2f}",
                "区间%": f"{orb.get('range_pct', 0):.2f}%",
                "完成": "Y" if orb.get("is_complete") else "N",
            })
        if orb_rows:
            st.dataframe(pd.DataFrame(orb_rows), use_container_width=True)

    # ============ 5. 实时持仓（含分批出场状态） ============
    st.header("当前持仓")
    positions = status.get("open_positions", {})
    if positions:
        pos_rows = []
        for sym, pos in positions.items():
            pos_rows.append({
                "股票": sym,
                "策略": pos.get("strategy", ""),
                "数量": f"{pos.get('qty', 0)}/{pos.get('original_qty', 0)}",
                "均价": f"${pos.get('entry_price', 0):.2f}",
                "止损": f"${pos.get('stop_loss', 0):.2f}",
                "止盈": f"${pos.get('take_profit', 0):.2f}",
                "浮盈亏": f"${pos.get('unrealized_pnl', 0):.2f}",
                "浮盈亏%": f"{pos.get('unrealized_pnl_pct', 0):+.2f}%",
                "阶段": pos.get("exit_phase", "full"),
                "持仓秒": f"{pos.get('hold_seconds', 0):.0f}",
            })
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True)
    else:
        st.info("当前无持仓")

    # ============ 6. 交易流 ============
    st.header("最近交易")
    trade_log = status.get("trade_log", [])
    if trade_log:
        tl_rows = []
        for t in trade_log:
            tl_rows.append({
                "ID": t.get("trade_id", ""),
                "股票": t.get("symbol", ""),
                "策略": t.get("strategy", ""),
                "入场": f"${t.get('entry_price', 0):.2f}",
                "出场": f"${t.get('exit_price', 0):.2f}",
                "盈亏": f"${t.get('pnl', 0):.2f}",
                "盈亏%": f"{t.get('pnl_pct', 0):+.2f}%",
                "出场原因": t.get("exit_reason", ""),
                "持仓秒": f"{t.get('duration_seconds', 0):.0f}",
            })
        st.dataframe(pd.DataFrame(tl_rows), use_container_width=True)
    else:
        st.info("暂无交易记录（等待美股开盘）")

    # ============ 7. 绩效分析 ============
    stats = status.get("stats", {})
    if stats.get("trades_today", 0) > 0:
        st.header("绩效分析")
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sc1.metric("胜率", f"{stats.get('win_rate', 0)*100:.1f}%")
        sc2.metric("总盈亏", f"${stats.get('total_pnl', 0):,.2f}")
        sc3.metric("平均盈亏", f"${stats.get('avg_trade_pnl', 0):.2f}")
        sc4.metric("平均持仓", f"{stats.get('avg_duration_sec', 0):.0f}秒")
        sc5.metric("胜/负", f"{stats.get('wins', 0)}/{stats.get('losses', 0)}")

        # 策略分项
        strategy_breakdown = stats.get("strategy_breakdown", {})
        if strategy_breakdown:
            st.subheader("策略分项")
            sb_rows = []
            for strategy, data in strategy_breakdown.items():
                wr = data["wins"] / data["count"] * 100 if data["count"] > 0 else 0
                sb_rows.append({
                    "策略": strategy,
                    "交易数": data["count"],
                    "盈亏": f"${data['pnl']:.2f}",
                    "胜率": f"{wr:.1f}%",
                })
            st.dataframe(pd.DataFrame(sb_rows), use_container_width=True)

        # 累计盈亏图
        if trade_log and len(trade_log) > 1:
            cum_pnl = []
            total = 0
            for t in trade_log:
                total += t.get("pnl", 0)
                cum_pnl.append(total)

            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=["累计盈亏", "单笔盈亏分布", "出场原因分布", "持仓时间分布"]
            )

            fig.add_trace(go.Scatter(
                y=cum_pnl, mode="lines", name="累计盈亏",
                line=dict(color="blue", width=2),
            ), row=1, col=1)

            pnls = [t.get("pnl", 0) for t in trade_log]
            fig.add_trace(go.Histogram(
                x=pnls, name="盈亏分布",
                marker_color=["green" if p >= 0 else "red" for p in pnls],
            ), row=1, col=2)

            # 出场原因分布
            exit_reasons = [t.get("exit_reason", "unknown") for t in trade_log if t.get("exit_reason")]
            if exit_reasons:
                reason_counts = {}
                for r in exit_reasons:
                    reason_counts[r] = reason_counts.get(r, 0) + 1
                fig.add_trace(go.Bar(
                    x=list(reason_counts.keys()),
                    y=list(reason_counts.values()),
                    name="出场原因",
                    marker_color="steelblue",
                ), row=2, col=1)

            durations = [t.get("duration_seconds", 0) for t in trade_log if t.get("duration_seconds", 0) > 0]
            if durations:
                fig.add_trace(go.Histogram(
                    x=durations, name="持仓时间(秒)",
                    marker_color="steelblue",
                ), row=2, col=2)

            fig.update_layout(height=500, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

else:
    st.warning("引擎未启动。运行: `cd ~/quant-trading && source venv/bin/activate && source .env && python -m hft_scalper.run`")

# ============ 自动刷新 ============
refresh = st.sidebar.checkbox("自动刷新", value=True)
interval = st.sidebar.slider("刷新间隔(秒)", 3, 30, 5)
if refresh:
    import time
    time.sleep(interval)
    st.rerun()
