"""
策略F仪表盘 — Streamlit
端口: 8505
显示: 账户/风控/监控列表/信号(含EMA+ORB)/持仓(含ATR止损)/交易流/追踪止盈状态
"""

import os
import sys
import json
import time
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strategy_f.config import STATUS_FILE

ET = ZoneInfo("America/New_York")

st.set_page_config(page_title="策略F — 动量+ORB", layout="wide")
st.title("策略F — 大盘股VWAP动量 + EMA趋势 + ORB方向确认")


def load_status():
    try:
        with open(STATUS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return {}


refresh_interval = st.sidebar.selectbox("刷新间隔", [3, 5, 10, 30], index=1)
st.sidebar.markdown("---")

status = load_status()

if not status:
    st.warning("引擎未运行或状态文件不存在")
    st.stop()

# ============ 1. 账户 + 风控概览 ============
col1, col2, col3, col4 = st.columns(4)

account = status.get("account", {})
risk = status.get("risk", {})

with col1:
    equity = account.get("equity", 0)
    st.metric("权益", f"${equity:,.2f}")

with col2:
    daily_pnl = risk.get("daily_pnl", 0)
    daily_pnl_pct = risk.get("daily_pnl_pct", 0)
    st.metric("今日盈亏", f"${daily_pnl:,.2f}", f"{daily_pnl_pct:+.2f}%")

with col3:
    positions_count = risk.get("current_positions", 0)
    max_pos = risk.get("max_positions", 7)
    st.metric("持仓数", f"{positions_count}/{max_pos}")

with col4:
    stopped = risk.get("stopped", False)
    consecutive = risk.get("consecutive_losses", 0)
    status_text = "停机" if stopped else f"运行中 (连亏{consecutive})"
    st.metric("风控状态", status_text)

st.info(f"止损算法: {risk.get('adaptive_sl', '0.8%+偏离×0.5+ATR×0.3 [0.6%-1.5%]')}  |  "
        f"追踪止盈: 盈利1.5%激活, 回撤0.6%平仓  |  "
        f"ORB确认: 信号方向需与开盘区间突破一致  |  "
        f"今日交易: {risk.get('trade_count_today', 0)}笔")

# ============ 2. 监控列表 + 信号(含EMA+ORB) ============
st.markdown("---")
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("监控列表")
    watchlist = status.get("watchlist", [])
    if watchlist:
        st.write(", ".join(watchlist))
    else:
        st.write("暂无监控")

with col_right:
    st.subheader("最新信号")
    signals = status.get("signals", [])
    if signals:
        sig_df = pd.DataFrame(signals)
        cols = ["symbol", "signal", "price", "vwap", "ema_value", "volume_ratio", "trend_confirmed", "orb_direction", "deviation_pct", "current_sl_pct"]
        cols = [c for c in cols if c in sig_df.columns]
        sig_df = sig_df[cols]
        display_names = ["股票", "信号", "价格", "VWAP", "EMA", "量比", "趋势", "ORB", "偏离%", "止损%"]
        sig_df.columns = display_names[:len(cols)]
        st.dataframe(sig_df, use_container_width=True, hide_index=True)
    else:
        st.write("暂无信号")

# ============ 3. 持仓追踪 ============
st.markdown("---")
st.subheader("持仓追踪")

positions = status.get("positions", [])
if positions:
    pos_rows = []
    for p in positions:
        entry = p.get("entry", 0)
        current = p.get("current", 0)
        pnl_pct = p.get("pnl_pct", 0)
        sl_pct = p.get("current_sl_pct", 0)
        dev_pct = p.get("deviation_pct", 0)
        atr_pct = p.get("atr_pct", 0)
        trailing = p.get("trailing_active", False)
        peak = p.get("trailing_peak")
        ema_val = p.get("ema_value")
        orb_dir = p.get("orb_direction", "-")

        trailing_status = ""
        if trailing and peak:
            if p.get("side") == "long":
                trailing_status = f"峰值${peak:.2f}"
            else:
                trailing_status = f"谷值${peak:.2f}"
        else:
            trailing_status = "未激活"

        pos_rows.append({
            "股票": p["symbol"],
            "方向": p.get("side", ""),
            "数量": p.get("qty", 0),
            "入场": f"${entry:.2f}",
            "现价": f"${current:.2f}",
            "盈亏%": f"{pnl_pct:+.2f}%",
            "EMA": f"${ema_val:.2f}" if ema_val else "-",
            "ORB": orb_dir,
            "ATR%": f"{atr_pct:.2f}%",
            "偏离VWAP": f"{dev_pct:.2f}%",
            "当前止损": f"{sl_pct:.2f}%",
            "追踪状态": trailing_status,
        })
    st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)

    if len(positions) > 0:
        fig = go.Figure()
        for p in positions:
            fig.add_trace(go.Bar(
                name=p["symbol"],
                x=["ATR%", "偏离VWAP%", "当前止损%"],
                y=[p.get("atr_pct", 0), p.get("deviation_pct", 0), p.get("current_sl_pct", 0)],
            ))
        fig.update_layout(title="持仓 — ATR / 偏离度 / 自适应止损", height=300)
        st.plotly_chart(fig, use_container_width=True)
else:
    st.write("暂无持仓")

# ============ 4. 追踪止盈状态 ============
st.markdown("---")
st.subheader("追踪止盈详情")

tracked = status.get("tracked_positions", {})
if tracked:
    track_rows = []
    for sym, t in tracked.items():
        entry = t.get("entry", 0)
        direction = t.get("direction", "")
        if direction == "LONG":
            highest = t.get("highest", entry)
            best_pct = (highest - entry) / entry * 100 if entry > 0 else 0
            activated = best_pct >= 1.5
            track_rows.append({
                "股票": sym,
                "方向": direction,
                "入场": f"${entry:.2f}",
                "最高": f"${highest:.2f}",
                "最佳涨幅": f"{best_pct:.2f}%",
                "追踪激活": "是" if activated else "否",
                "等待激活": f"{1.5 - best_pct:.2f}%" if not activated else "-",
            })
        else:
            lowest = t.get("lowest", entry)
            best_pct = (entry - lowest) / entry * 100 if entry > 0 else 0
            activated = best_pct >= 1.5
            track_rows.append({
                "股票": sym,
                "方向": direction,
                "入场": f"${entry:.2f}",
                "最低": f"${lowest:.2f}",
                "最佳涨幅": f"{best_pct:.2f}%",
                "追踪激活": "是" if activated else "否",
                "等待激活": f"{1.5 - best_pct:.2f}%" if not activated else "-",
            })
    st.dataframe(pd.DataFrame(track_rows), use_container_width=True, hide_index=True)
else:
    st.write("暂无追踪中的持仓")

# ============ 5. 交易流 ============
st.markdown("---")
st.subheader("最近交易")

trade_log = status.get("trade_log", [])
if trade_log:
    trade_df = pd.DataFrame(trade_log[-20:])
    st.dataframe(trade_df, use_container_width=True, hide_index=True)
else:
    st.write("暂无交易记录")

# ============ 6. 策略说明 ============
st.markdown("---")
with st.expander("策略F算法说明"):
    st.markdown("""
    **四重门控信号**:
    1. VWAP带突破: 价格 > VWAP + 1.75σ → BUY / 价格 < VWAP - 1.75σ → SELL
    2. EMA趋势过滤: 做多需 price > EMA80 且斜率 > 0 / 做空需 price < EMA80 且斜率 < 0
    3. 成交量确认: 当前K线成交量 >= 1.2x均值
    4. ORB方向确认: 信号方向需与当日开盘区间突破方向一致（不一致则过滤）

    **ATR调整自适应止损**: SL = 0.8% + |price-VWAP|/VWAP × 0.5 + ATR% × 0.3, 范围 [0.6%, 1.5%]

    | ATR% | 偏离VWAP | 止损幅度 |
    |------|---------|---------|
    | 1% | 0.5% | 1.05% |
    | 2% | 1.0% | 1.3% |
    | 3% | 1.5% | 1.5% (上限) |

    **追踪止盈**: 盈利1.5%激活，回撤0.6%平仓

    **ORB确认**: 开盘前5分钟形成区间，若信号方向与区间突破方向一致则通过，不一致则过滤。
    这过滤掉了大量与当日趋势相反的假突破。

    **vs 策略E**: F = E + ORB方向确认。回测180天50股：F +573% vs E +291%，ORB过滤掉1268笔劣质交易，平均每笔贡献-0.22%。
    """)

st.markdown(f"<small>最后更新: {datetime.now(ET).strftime('%H:%M:%S ET')} | "
            f"策略: {status.get('strategy', 'N/A')}</small>",
            unsafe_allow_html=True)

time.sleep(refresh_interval)
st.rerun()
