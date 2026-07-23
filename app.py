# -*- coding: utf-8 -*-
"""
指数策略回测系统 — Streamlit Web UI
启动方式: streamlit run app.py
"""
import sys
import io
import contextlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from datetime import datetime

import streamlit as st
import plotly.graph_objects as go

from src.collector import load_data, IndexDataCollector
from src.backtest import (
    run_backtest, CostConfig, BacktestResult, Trade,
    run_ensemble_backtest, EnsembleConfig, EnsembleResult,
)
from src.strategies import BUY_STRATEGIES, SELL_STRATEGIES, StrategyDef
from src.analyzer import (
    run_all_backtests, rank_and_save, best_per_index, best_overall,
    run_split_backtest, run_backtests_by_regime, generate_strategy_combos,
)
from src.daily_runner import run_daily
from src.saver import save_detailed_results
from src.walkforward import run_walkforward, run_walkforward_state_adaptive

# ══════════════════════════════════════════════════════════════
#  Page config
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="A股指数策略回测系统",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
#  Helpers
# ══════════════════════════════════════════════════════════════


def capture_stdout(fn, *args, **kwargs):
    """调用 fn，返回 (result, captured_stdout_string)。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def _result_to_dict(r: BacktestResult) -> dict:
    """将 BacktestResult 转为可缓存的纯 dict。"""
    return {
        "index_name": r.index_name,
        "buy_strategy": r.buy_strategy,
        "buy_params": r.buy_params,
        "sell_strategy": r.sell_strategy,
        "sell_params": r.sell_params,
        "total_return": r.total_return,
        "cagr": r.cagr,
        "max_drawdown": r.max_drawdown,
        "win_rate": r.win_rate,
        "num_trades": r.num_trades,
        "sharpe": r.sharpe,
        "calmar": r.calmar,
        "sortino": r.sortino,
        "profit_factor": r.profit_factor,
        "buy_hold_return": r.buy_hold_return,
        "trades": [
            (t.buy_date, t.buy_price, t.sell_date, t.sell_price, t.return_pct, t.hold_days)
            for t in r.trades
        ],
        "equity_curve": r.equity_curve,
    }


def _dict_to_result(d: dict) -> dict:
    """将缓存的 dict 转回可展示的结构。"""
    trades = [
        Trade(buy_date=t[0], buy_price=t[1], sell_date=t[2],
              sell_price=t[3], return_pct=t[4], hold_days=t[5])
        for t in d.get("trades", [])
    ]
    return {**d, "trades": trades}


def _serialize_results(results: list) -> list[dict]:
    return [_result_to_dict(r) for r in results]


def _buy_name_map() -> dict:
    return {s.func.__name__: s.name for s in BUY_STRATEGIES}


def _sell_name_map() -> dict:
    return {s.func.__name__: s.name for s in SELL_STRATEGIES}


# ══════════════════════════════════════════════════════════════
#  Plotting
# ══════════════════════════════════════════════════════════════


def plot_equity_curve(dates, equity_list, title="策略净值", benchmark=None):
    """Plotly 交互式净值曲线。"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=equity_list,
        mode="lines", name="策略净值",
        line=dict(color="#1f77b4", width=2),
        fill="tozeroy", fillcolor="rgba(31,119,180,0.1)",
    ))
    if benchmark is not None and len(benchmark) == len(dates):
        fig.add_trace(go.Scatter(
            x=dates, y=benchmark,
            mode="lines", name="买入持有",
            line=dict(color="gray", width=1, dash="dot"),
        ))
    fig.update_layout(
        title=title, xaxis_title="日期", yaxis_title="净值",
        hovermode="x unified", template="plotly_white",
        height=450, margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def plot_price_history(df: pd.DataFrame):
    """三大指数收盘价走势。"""
    fig = go.Figure()
    colors = {"沪深300": "#1f77b4", "中证500": "#ff7f0e", "中证1000": "#2ca02c"}
    for col in ["沪深300", "中证500", "中证1000"]:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[col], mode="lines", name=col,
                line=dict(color=colors.get(col, "#333"), width=1.5),
            ))
    fig.update_layout(
        title="指数收盘价走势", height=400,
        template="plotly_white", hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


# ══════════════════════════════════════════════════════════════
#  Cached functions
# ══════════════════════════════════════════════════════════════


@st.cache_data(ttl=3600, show_spinner=False)
def cached_load_data():
    return load_data()


@st.cache_data(ttl=3600, show_spinner="Running grid backtest...")
def cached_run_all_backtests(
    df_json: str, quick: bool, commission: float, stamp_duty: float,
    slippage: float, cost_enabled: bool, vol_filter: bool,
    vol_window: int, vol_threshold: float,
):
    df = pd.read_json(df_json, orient="split")
    cost = CostConfig(
        commission=commission, stamp_duty=stamp_duty,
        slippage=slippage, enabled=cost_enabled,
    )
    results, logs = capture_stdout(
        run_all_backtests, df, quick=quick, cost_config=cost,
        vol_filter=vol_filter, vol_window=vol_window, vol_threshold=vol_threshold,
    )
    return _serialize_results(results), logs


@st.cache_data(ttl=600, show_spinner=False)
def cached_run_single_backtest(
    index_name: str, df_json: str, buy_func_name: str,
    buy_params_json: str, sell_func_name: str, sell_params_json: str,
    commission: float, stamp_duty: float, slippage: float, cost_enabled: bool,
):
    import json
    df = pd.read_json(df_json, orient="split")
    prices = df[index_name].dropna()

    buy_map = {s.func.__name__: s.func for s in BUY_STRATEGIES}
    sell_map = {s.func.__name__: s.func for s in SELL_STRATEGIES}
    buy_func = buy_map[buy_func_name]
    sell_func = sell_map[sell_func_name]
    buy_params = json.loads(buy_params_json)
    sell_params = json.loads(sell_params_json)
    cost = CostConfig(
        commission=commission, stamp_duty=stamp_duty,
        slippage=slippage, enabled=cost_enabled,
    )
    return _result_to_dict(run_backtest(
        prices, index_name, buy_func, buy_params, sell_func, sell_params,
        cost_config=cost,
    ))


# ══════════════════════════════════════════════════════════════
#  Sidebar — cost config builder
# ══════════════════════════════════════════════════════════════


def sidebar_cost_config(prefix: str = "") -> CostConfig:
    """在侧栏渲染交易成本配置，返回 CostConfig。"""
    with st.sidebar.expander("⚙️ 交易成本配置", expanded=False):
        enabled = st.checkbox("启用交易成本", value=True, key=f"{prefix}cost_enabled")
        commission = st.number_input(
            "佣金 (买入+卖出)", value=0.0003, format="%.4f",
            help="默认 0.03%", key=f"{prefix}comm",
        )
        stamp_duty = st.number_input(
            "印花税 (仅卖出)", value=0.0005, format="%.4f",
            help="默认 0.05%，ETF 免收", key=f"{prefix}stamp",
        )
        slippage = st.number_input(
            "滑点", value=0.0001, format="%.4f",
            help="默认 0.01%", key=f"{prefix}slip",
        )
    return CostConfig(
        commission=commission, stamp_duty=stamp_duty,
        slippage=slippage, enabled=enabled,
    )


def sidebar_data_status(df: pd.DataFrame):
    """侧栏数据状态指示器。"""
    if df is None or df.empty:
        st.sidebar.warning("⚠️ 数据未加载")
        return
    start = df.index[0].strftime("%Y-%m-%d") if hasattr(df.index[0], "strftime") else str(df.index[0])
    end = df.index[-1].strftime("%Y-%m-%d") if hasattr(df.index[-1], "strftime") else str(df.index[-1])
    st.sidebar.info(f"📅 {start} ~ {end}\n📊 {len(df)} 行")


# ══════════════════════════════════════════════════════════════
#  Page: 数据管理
# ══════════════════════════════════════════════════════════════


def page_data_management():
    st.title("📡 数据管理")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🔄 全量拉取数据", use_container_width=True):
            with st.status("正在拉取数据...", expanded=True) as status:
                try:
                    collector = IndexDataCollector()
                    _, logs = capture_stdout(collector.fetch_all)
                    st.text(logs)
                    st.cache_data.clear()
                    st.session_state.df = cached_load_data()
                    st.session_state.data_loaded = True
                    status.update(label="拉取完成！", state="complete")
                    st.rerun()
                except Exception as e:
                    status.update(label="拉取失败", state="error")
                    st.error(f"数据拉取失败: {e}")

    with col2:
        if st.button("📥 增量更新数据", use_container_width=True):
            with st.status("正在更新数据...", expanded=True) as status:
                try:
                    collector = IndexDataCollector()
                    _, logs = capture_stdout(collector.update)
                    st.text(logs)
                    st.cache_data.clear()
                    st.session_state.df = cached_load_data()
                    st.session_state.data_loaded = True
                    status.update(label="更新完成！", state="complete")
                    st.rerun()
                except Exception as e:
                    status.update(label="更新失败", state="error")
                    st.error(f"数据更新失败: {e}")

    df = st.session_state.get("df")
    if df is None or df.empty:
        st.warning("尚未加载数据，请先拉取或更新数据。")
        return

    # 数据概览
    st.subheader("📋 数据概览")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("数据起始", df.index[0].strftime("%Y-%m-%d"))
    c2.metric("数据截止", df.index[-1].strftime("%Y-%m-%d"))
    c3.metric("交易日数", len(df))
    c4.metric("覆盖指数", "3 个")

    # 价格走势图
    st.subheader("📈 指数走势")
    st.plotly_chart(plot_price_history(df), use_container_width=True)

    # 原始数据表
    st.subheader("📊 原始数据")
    date_range = st.slider(
        "日期范围",
        min_value=df.index[0].to_pydatetime(),
        max_value=df.index[-1].to_pydatetime(),
        value=(df.index[-90].to_pydatetime() if len(df) > 90 else df.index[0].to_pydatetime(),
               df.index[-1].to_pydatetime()),
        format="YYYY-MM-DD",
    )
    mask = (df.index >= pd.Timestamp(date_range[0])) & (df.index <= pd.Timestamp(date_range[1]))
    st.dataframe(
        df[mask].style.format("{:.2f}"),
        use_container_width=True,
        height=400,
    )


# ══════════════════════════════════════════════════════════════
#  Page: 策略回测
# ══════════════════════════════════════════════════════════════


def page_strategy_backtest():
    st.title("🔬 策略回测（网格搜索）")

    df = st.session_state.get("df")
    if df is None or df.empty:
        st.warning("请先在「数据管理」页面加载数据。")
        return

    cost = sidebar_cost_config(prefix="grid_")

    # 控制面板
    c1, c2, c3 = st.columns(3)
    with c1:
        indices = st.multiselect(
            "指数选择", ["沪深300", "中证500", "中证1000"],
            default=["沪深300", "中证500", "中证1000"],
        )
    with c2:
        quick = st.radio("回测模式", ["quick", "full"], format_func=lambda x: "快速模式" if x == "quick" else "全量模式")
    with c3:
        vol_filter = st.checkbox("波动率过滤", value=False)
        vol_window = st.number_input("波动率窗口", value=20, min_value=5, max_value=60) if vol_filter else 20
        vol_threshold = st.number_input("波动率阈值", value=0.03, format="%.3f", min_value=0.005, max_value=0.15) if vol_filter else 0.03

    if st.button("🚀 运行回测", type="primary", use_container_width=True):
        if not st.session_state.get("data_loaded"):
            st.warning("请先加载数据")
            return

        df_json = df.to_json(orient="split")
        is_quick = (quick == "quick")

        serialized, logs = cached_run_all_backtests(
            df_json, is_quick, cost.commission, cost.stamp_duty,
            cost.slippage, cost.enabled, vol_filter, vol_window, vol_threshold,
        )

        # 构建 DataFrame（用 rank_and_save 的格式）
        rows = []
        for d in serialized:
            buy_name = _buy_name_map().get(d["buy_strategy"], d["buy_strategy"])
            sell_name = _sell_name_map().get(d["sell_strategy"], d["sell_strategy"])
            rows.append({
                "指数": d["index_name"],
                "买入策略": buy_name,
                "买入参数": str(d["buy_params"]),
                "卖出策略": sell_name,
                "卖出参数": str(d["sell_params"]),
                "总收益率": d["total_return"],
                "年化收益率": d["cagr"],
                "最大回撤": d["max_drawdown"],
                "胜率": d["win_rate"],
                "交易次数": d["num_trades"],
                "夏普比率": d["sharpe"],
                "Calmar比率": d["calmar"],
                "Sortino比率": d["sortino"],
                "盈亏比": d["profit_factor"],
                "买入持有基准": d["buy_hold_return"],
                "超额收益": d["total_return"] - d["buy_hold_return"],
                "_raw": d,
            })

        df_rank = pd.DataFrame(rows)
        if not df_rank.empty:
            df_rank = df_rank.sort_values("总收益率", ascending=False)

        # 按指数筛选
        if indices:
            df_rank = df_rank[df_rank["指数"].isin(indices)]

        st.session_state.df_rank = df_rank
        st.session_state.backtest_serialized = serialized
        st.session_state.backtest_logs = logs

        st.success(f"回测完成！共 {len(df_rank)} 组策略组合。")

        with st.expander("📜 控制台输出"):
            st.text(logs)

    # 展示缓存的结果
    if "df_rank" not in st.session_state or st.session_state.df_rank is None:
        st.info("点击「运行回测」查看结果。")
        return

    df_rank = st.session_state.df_rank
    if df_rank.empty:
        st.info("无回测结果。")
        return

    # 排名表
    st.subheader(f"🏆 策略排名（共 {len(df_rank)} 组）")
    display_cols = [c for c in df_rank.columns if not c.startswith("_")]
    st.dataframe(
        df_rank[display_cols],
        column_config={
            "总收益率": st.column_config.NumberColumn(format="+.2%"),
            "年化收益率": st.column_config.NumberColumn(format="+.2%"),
            "最大回撤": st.column_config.NumberColumn(format=".2%"),
            "胜率": st.column_config.NumberColumn(format=".1%"),
            "夏普比率": st.column_config.NumberColumn(format=".2f"),
            "Calmar比率": st.column_config.NumberColumn(format=".2f"),
            "Sortino比率": st.column_config.NumberColumn(format=".2f"),
            "盈亏比": st.column_config.NumberColumn(format=".2f"),
            "买入持有基准": st.column_config.NumberColumn(format="+.2%"),
            "超额收益": st.column_config.NumberColumn(format="+.2%"),
        },
        use_container_width=True,
        hide_index=True,
        height=400,
    )

    # 各指数最优
    st.subheader("🥇 各指数最优策略")
    best = df_rank.loc[df_rank.groupby("指数")["总收益率"].idxmax()].sort_values("总收益率", ascending=False)
    st.dataframe(
        best[display_cols],
        column_config={
            "总收益率": st.column_config.NumberColumn(format="+.2%"),
            "年化收益率": st.column_config.NumberColumn(format="+.2%"),
            "最大回撤": st.column_config.NumberColumn(format=".2%"),
            "胜率": st.column_config.NumberColumn(format=".1%"),
            "夏普比率": st.column_config.NumberColumn(format=".2f"),
            "Calmar比率": st.column_config.NumberColumn(format=".2f"),
        },
        use_container_width=True,
        hide_index=True,
    )

    # 选中行查看详情
    st.subheader("🔍 查看策略详情")
    selected_idx = st.selectbox(
        "选择策略",
        range(len(df_rank)),
        format_func=lambda i: f"#{i+1} {df_rank.iloc[i]['指数']} | {df_rank.iloc[i]['买入策略']} + {df_rank.iloc[i]['卖出策略']} → {df_rank.iloc[i]['总收益率']:+.2%}",
    )
    if selected_idx is not None:
        row = df_rank.iloc[selected_idx]
        raw = row["_raw"]
        _show_single_result(df, raw)


def _show_single_result(df: pd.DataFrame, raw: dict):
    """显示单次回测的详情 — 复用于页面2和页面3。"""
    result = _dict_to_result(raw)
    trades = result["trades"]
    equity = result.get("equity_curve", [])
    idx_name = result["index_name"]
    prices = df[idx_name].dropna()

    # KPI 指标
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("总收益率", f"{result['total_return']:+.2%}")
    c2.metric("年化收益率", f"{result['cagr']:+.2%}")
    c3.metric("最大回撤", f"{result['max_drawdown']:.2%}", delta_color="inverse")
    c4.metric("夏普比率", f"{result['sharpe']:.2f}")
    c5.metric("胜率", f"{result['win_rate']:.1%}")
    c6.metric("交易次数", result["num_trades"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Calmar比率", f"{result['calmar']:.2f}")
    c2.metric("Sortino比率", f"{result['sortino']:.2f}")
    pf = result["profit_factor"]
    c3.metric("盈亏比", "N/A" if pf > 99 else f"{pf:.2f}")
    c4.metric("vs 买入持有", f"{result['total_return'] - result['buy_hold_return']:+.2%}")

    # 净值曲线
    st.subheader("📈 净值曲线")
    if equity and len(equity) == len(prices):
        buy_hold = (prices / prices.iloc[0]).tolist() if len(prices) > 0 else None
        fig = plot_equity_curve(prices.index, equity, f"{idx_name} 策略净值", benchmark=buy_hold)
        st.plotly_chart(fig, use_container_width=True)

    # 交易明细
    if trades:
        st.subheader("📋 交易明细")
        trade_rows = []
        for i, t in enumerate(trades, 1):
            trade_rows.append({
                "#": i, "买入日": t.buy_date, "买入价": f"{t.buy_price:.2f}",
                "卖出日": t.sell_date, "卖出价": f"{t.sell_price:.2f}",
                "收益": f"{t.return_pct:+.2%}", "持仓天数": t.hold_days,
                "结果": "✅ 盈利" if t.return_pct > 0 else "❌ 亏损",
            })
        st.dataframe(pd.DataFrame(trade_rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════
#  Page: 单策略测试
# ══════════════════════════════════════════════════════════════


def page_single_test():
    st.title("🎯 单策略测试")

    df = st.session_state.get("df")
    if df is None or df.empty:
        st.warning("请先在「数据管理」页面加载数据。")
        return

    cost = sidebar_cost_config(prefix="single_")

    # 指数选择
    index_name = st.selectbox("指数", ["沪深300", "中证500", "中证1000"])

    # 买入策略
    st.subheader("买入策略")
    buy_names = [s.name for s in BUY_STRATEGIES]
    buy_name = st.selectbox("选择买入策略", buy_names, key="buy_select")
    buy_def = next(s for s in BUY_STRATEGIES if s.name == buy_name)

    buy_params = {}
    if buy_def.params_grid:
        col_count = min(len(buy_def.params_grid), 4)
        if col_count > 1:
            param_keys = list(buy_def.params_grid[0].keys())
            # 为每个参数生成选择器 — 取所有可选值
            cols = st.columns(col_count)
            for pi, key in enumerate(param_keys):
                values = sorted(set(p[key] for p in buy_def.params_grid))
                with cols[pi]:
                    buy_params[key] = st.selectbox(
                        f"{key}", values, key=f"buy_param_{key}",
                        format_func=lambda v: f"{key}={v}",
                    )
        else:
            # 只有一个参数组合
            buy_params = buy_def.params_grid[0].copy()
            st.caption(f"参数: {buy_params}")
    else:
        buy_params = {}
        st.caption("该策略无参数")

    # 卖出策略
    st.subheader("卖出策略")
    sell_names = [s.name for s in SELL_STRATEGIES]
    sell_name = st.selectbox("选择卖出策略", sell_names, key="sell_select")
    sell_def = next(s for s in SELL_STRATEGIES if s.name == sell_name)

    sell_params = {}
    if sell_def.params_grid:
        param_keys = list(sell_def.params_grid[0].keys())
        col_count = min(len(sell_def.params_grid), 4)
        if col_count > 1:
            cols = st.columns(col_count)
            for pi, key in enumerate(param_keys):
                values = sorted(set(p[key] for p in sell_def.params_grid))
                with cols[pi]:
                    sell_params[key] = st.selectbox(
                        f"{key}", values, key=f"sell_param_{key}",
                        format_func=lambda v: f"{key}={v}",
                    )
        else:
            sell_params = sell_def.params_grid[0].copy()
            st.caption(f"参数: {sell_params}")
    else:
        sell_params = {}
        st.caption("该策略无参数")

    # 策略描述
    buy_desc = buy_def.description or f"{buy_def.name}策略"
    sell_desc = sell_def.description or f"{sell_def.name}策略"
    st.info(f"📌 {buy_name}({buy_params}) + {sell_name}({sell_params}) | {buy_desc} | {sell_desc}")

    if st.button("🎯 运行单策略回测", type="primary", use_container_width=True):
        import json

        df_json = df.to_json(orient="split")
        raw = cached_run_single_backtest(
            index_name, df_json,
            buy_def.func.__name__, json.dumps(buy_params),
            sell_def.func.__name__, json.dumps(sell_params),
            cost.commission, cost.stamp_duty, cost.slippage, cost.enabled,
        )
        st.session_state.single_result = raw
        st.success("回测完成！")

    if "single_result" in st.session_state and st.session_state.single_result:
        st.divider()
        _show_single_result(df, st.session_state.single_result)


# ══════════════════════════════════════════════════════════════
#  Page: 每日日报
# ══════════════════════════════════════════════════════════════


def page_daily_report():
    st.title("📰 每日日报")

    df = st.session_state.get("df")
    if df is None or df.empty:
        st.warning("请先在「数据管理」页面加载数据。")
        return

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("📝 生成今日日报", type="primary", use_container_width=True):
            with st.status("正在生成日报...", expanded=True) as status:
                try:
                    report_md, logs = capture_stdout(run_daily, df, auto=True)
                    st.session_state.daily_report_md = report_md
                    st.session_state.daily_report_logs = logs
                    status.update(label="日報生成完成！", state="complete")
                except Exception as e:
                    status.update(label="生成失败", state="error")
                    st.error(f"日报生成失败: {e}")

    # 展示已生成的日报
    if "daily_report_md" in st.session_state:
        report_md = st.session_state.daily_report_md
        with col2:
            today_str = datetime.now().strftime("%Y%m%d")
            st.download_button(
                f"📥 下载日报 ({today_str}.md)",
                data=report_md,
                file_name=f"daily_report_{today_str}.md",
                mime="text/markdown",
            )

        st.divider()
        st.markdown(report_md, unsafe_allow_html=False)

        if "daily_report_logs" in st.session_state:
            with st.expander("📜 控制台输出"):
                st.text(st.session_state.daily_report_logs)
    else:
        st.info("点击「生成今日日报」查看最新策略信号和操作建议。")


# ══════════════════════════════════════════════════════════════
#  Page: 高级分析
# ══════════════════════════════════════════════════════════════


def page_advanced():
    st.title("🧪 高级分析")

    df = st.session_state.get("df")
    if df is None or df.empty:
        st.warning("请先在「数据管理」页面加载数据。")
        return

    cost = sidebar_cost_config(prefix="adv_")

    tab_a, tab_b, tab_c, tab_d = st.tabs([
        "Walk-Forward 验证", "样本内外对比", "市场状态分析", "Excel 导出",
    ])

    # ── Tab A: Walk-Forward ──
    with tab_a:
        st.subheader("Walk-Forward 滚动验证")

        c1, c2, c3 = st.columns(3)
        with c1:
            window_years = st.slider("窗口年数", 2, 8, 4)
        with c2:
            step_years = st.slider("滑动步长(年)", 1, 3, 1)
        with c3:
            wf_quick = st.checkbox("快速模式", value=False, key="wf_quick")
            wf_state = st.checkbox("状态自适应模式 (v4.0)", value=False, key="wf_state")

        if st.button("🚀 运行 Walk-Forward", type="primary", key="btn_wf"):
            with st.status("正在运行 Walk-Forward 验证...", expanded=True) as status:
                try:
                    if wf_state:
                        wf_result, logs = capture_stdout(
                            run_walkforward_state_adaptive,
                            df, window_years=window_years, step_years=step_years,
                            cost_config=cost, quick=wf_quick,
                        )
                    else:
                        wf_result, logs = capture_stdout(
                            run_walkforward,
                            df, window_years=window_years, step_years=step_years,
                            cost_config=cost, quick=wf_quick,
                        )
                    st.session_state.wf_result = wf_result
                    st.session_state.wf_logs = logs
                    status.update(label="验证完成！", state="complete")
                except Exception as e:
                    status.update(label="运行失败", state="error")
                    st.error(f"Walk-Forward 失败: {e}")

        if "wf_result" in st.session_state and st.session_state.wf_result:
            wf_result = st.session_state.wf_result
            if isinstance(wf_result, dict):
                for idx_name, wr in wf_result.items():
                    if hasattr(wr, "windows"):
                        st.subheader(f"📊 {idx_name}")
                        c1, c2, c3 = st.columns(3)
                        c1.metric("盈利窗口", f"{wr.profitable_windows}/{wr.total_windows}")
                        c2.metric("一致性评分", f"{wr.consistency_score:.2f}")
                        c3.metric("平均测试收益", f"{wr.avg_test_return:+.2%}")
                        st.caption(f"可交易判定: {'✅ 可交易' if wr.is_tradable else '❌ 不推荐'}")

                        # 各窗口明细
                        win_rows = []
                        for w in wr.windows:
                            win_rows.append({
                                "窗口": w.window_id,
                                "训练期": f"{w.train_start}~{w.train_end}",
                                "测试期": f"{w.test_start}~{w.test_end}",
                                "训练收益": f"{w.train_return:+.2%}" if w.train_return else "—",
                                "测试收益": f"{w.test_return:+.2%}",
                                "测试夏普": f"{w.test_sharpe:.2f}",
                                "过拟合比": f"{w.overfit_ratio:.2f}" if w.overfit_ratio else "—",
                            })
                        st.dataframe(pd.DataFrame(win_rows), use_container_width=True, hide_index=True)

            with st.expander("📜 控制台输出"):
                st.text(st.session_state.get("wf_logs", ""))

    # ── Tab B: 样本内外对比 ──
    with tab_b:
        st.subheader("样本内外对比测试")

        split_date = st.text_input("分割日期", value="2023-01-01")
        vol_filter_b = st.checkbox("波动率过滤", value=False, key="split_vol")

        if st.button("🚀 运行样本内外测试", type="primary", key="btn_split"):
            with st.status("正在运行样本内外测试...", expanded=True) as status:
                try:
                    split_result, logs = capture_stdout(
                        run_split_backtest, df,
                        split_date=split_date, cost_config=cost,
                        vol_filter=vol_filter_b,
                    )
                    st.session_state.split_result = split_result
                    st.session_state.split_logs = logs
                    status.update(label="测试完成！", state="complete")
                except Exception as e:
                    status.update(label="运行失败", state="error")
                    st.error(f"样本内外测试失败: {e}")

        if "split_result" in st.session_state:
            split_result = st.session_state.split_result
            if isinstance(split_result, dict):
                c1, c2 = st.columns(2)
                with c1:
                    st.metric("平均过拟合比", f"{split_result.get('avg_overfit_ratio', 0):.2f}")
                with c2:
                    st.metric("分割日期", split_result.get("split_date", "—"))

                if split_result.get("train_rank") is not None:
                    st.subheader("📗 训练期最优策略")
                    st.dataframe(split_result["train_rank"].head(10), use_container_width=True, hide_index=True)
                if split_result.get("test_rank") is not None:
                    st.subheader("📕 测试期表现")
                    st.dataframe(split_result["test_rank"].head(10), use_container_width=True, hide_index=True)

            with st.expander("📜 控制台输出"):
                st.text(st.session_state.get("split_logs", ""))

    # ── Tab C: 市场状态分析 ──
    with tab_c:
        st.subheader("市场状态分析 (牛/熊/震荡)")

        top_n = st.slider("每指数分析 Top N 策略", 1, 20, 5)

        if st.button("🚀 运行市场状态分析", type="primary", key="btn_regime"):
            with st.status("正在分析市场状态...", expanded=True) as status:
                try:
                    regime_df, logs = capture_stdout(
                        run_backtests_by_regime, df,
                        cost_config=cost, top_n=top_n,
                    )
                    st.session_state.regime_df = regime_df
                    st.session_state.regime_logs = logs
                    status.update(label="分析完成！", state="complete")
                except Exception as e:
                    status.update(label="分析失败", state="error")
                    st.error(f"市场状态分析失败: {e}")

        if "regime_df" in st.session_state and st.session_state.regime_df is not None:
            regime_df = st.session_state.regime_df
            st.dataframe(
                regime_df,
                column_config={
                    "总收益": st.column_config.NumberColumn(format="+.2%"),
                    "年化": st.column_config.NumberColumn(format="+.2%"),
                    "回撤": st.column_config.NumberColumn(format=".2%"),
                    "夏普": st.column_config.NumberColumn(format=".2f"),
                    "Calmar": st.column_config.NumberColumn(format=".2f"),
                    "胜率": st.column_config.NumberColumn(format=".1%"),
                },
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("📜 控制台输出"):
                st.text(st.session_state.get("regime_logs", ""))

    # ── Tab D: Excel 导出 ──
    with tab_d:
        st.subheader("📦 Excel 详细导出")

        c1, c2 = st.columns(2)
        with c1:
            exp_quick = st.radio("回测模式", ["quick", "full"], key="exp_mode",
                                 format_func=lambda x: "快速模式" if x == "quick" else "全量模式")
        with c2:
            exp_top_n = st.slider("导出 Top N 策略明细", 5, 50, 20)

        if st.button("📦 导出 Excel", type="primary", key="btn_export"):
            with st.status("正在生成 Excel...", expanded=True) as status:
                try:
                    file_path, logs = capture_stdout(
                        save_detailed_results,
                        quick=(exp_quick == "quick"), top_n=exp_top_n,
                    )
                    st.session_state.export_path = file_path
                    st.session_state.export_logs = logs
                    status.update(label="导出完成！", state="complete")
                except Exception as e:
                    status.update(label="导出失败", state="error")
                    st.error(f"Excel 导出失败: {e}")

        if "export_path" in st.session_state:
            file_path = st.session_state.export_path
            st.success(f"文件已保存: {file_path}")
            try:
                with open(file_path, "rb") as f:
                    st.download_button(
                        "📥 下载 Excel 文件",
                        data=f.read(),
                        file_name=Path(file_path).name,
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    )
            except FileNotFoundError:
                st.warning("文件已不存在，请重新导出。")

            with st.expander("📜 控制台输出"):
                st.text(st.session_state.get("export_logs", ""))


# ══════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════

PAGES = {
    "📡 数据管理": page_data_management,
    "🔬 策略回测": page_strategy_backtest,
    "🎯 单策略测试": page_single_test,
    "📰 每日日报": page_daily_report,
    "🧪 高级分析": page_advanced,
}


def main():
    # 初始化 session state
    if "df" not in st.session_state:
        try:
            st.session_state.df = cached_load_data()
            st.session_state.data_loaded = not st.session_state.df.empty
        except Exception as e:
            st.session_state.df = None
            st.session_state.data_loaded = False

    for key in ["df_rank", "backtest_serialized", "backtest_logs",
                "single_result", "daily_report_md", "daily_report_logs",
                "wf_result", "wf_logs", "split_result", "split_logs",
                "regime_df", "regime_logs", "export_path", "export_logs"]:
        if key not in st.session_state:
            st.session_state[key] = None

    # 侧栏
    with st.sidebar:
        st.title("📊 指数回测系统")
        st.caption("A股指数策略回测 v3.0")

        page = st.radio("导航", list(PAGES.keys()), label_visibility="collapsed")

        st.divider()
        df = st.session_state.get("df")
        sidebar_data_status(df)

        st.divider()
        st.caption("基于 Streamlit · 数据来源 akshare")

    # 路由到页面
    PAGES[page]()


if __name__ == "__main__":
    main()
