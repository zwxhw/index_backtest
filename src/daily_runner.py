"""
每日执行器 — 复盘昨日预测 + 生成今日信号 + 明日预测 + 输出日报
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from .collector import IndexDataCollector
from .strategies import BUY_STRATEGIES, SELL_STRATEGIES, StrategyDef
from .backtest import check_sell, CostConfig
from .analyzer import rank_and_save, best_per_index, run_all_backtests
from .report import generate_daily_report

OUTPUT_DIR = Path(__file__).parent.parent / "output"


def _find_strategy_def(strat_name: str, is_buy: bool = True) -> Optional[StrategyDef]:
    pool = BUY_STRATEGIES if is_buy else SELL_STRATEGIES
    for s in pool:
        if s.func.__name__ == strat_name:
            return s
    return None


def _parse_params(param_str: str) -> dict:
    try:
        return eval(param_str)
    except Exception:
        return {}


def generate_signals(
    df: pd.DataFrame,
    index_name: str,
    buy_func_name: str,
    buy_params: dict,
    sell_func_name: str,
    sell_params: dict,
) -> tuple[str, str, dict]:
    """
    根据最优策略参数生成最新买卖信号。

    返回: (signal, description, extra)
      signal ∈ {"buy", "sell", "hold"}
      extra: {"entry_price": float, "highest": float, "days_held": int}
    """
    prices = df[index_name].dropna()
    if len(prices) < 5:
        return "hold", "数据不足", {}

    buy_def = _find_strategy_def(buy_func_name, is_buy=True)
    if buy_def is None:
        return "hold", "策略未找到", {}

    # 预计算买入信号
    raw_buy = buy_def.func(prices, **buy_params)
    n = len(prices)

    # 快速模拟持仓状态
    in_position = False
    entry_price = 0.0
    highest_since_entry = 0.0
    buy_index = 0
    last_new_high_index = 0

    for i in range(1, n):
        prev_close = prices.iloc[i - 1]
        today_close = prices.iloc[i]

        if in_position:
            if today_close > highest_since_entry:
                last_new_high_index = i
            highest_since_entry = max(highest_since_entry, today_close)
            do_sell = check_sell(
                sell_func_name, prices, i, entry_price, prev_close,
                today_close, highest_since_entry, buy_index,
                last_new_high_index, **sell_params,
            )
            if do_sell:
                in_position = False
                entry_price = 0.0
                highest_since_entry = 0.0
        else:
            if raw_buy.iloc[i]:
                in_position = True
                entry_price = today_close
                buy_index = i
                highest_since_entry = today_close
                last_new_high_index = i

    # 最新状态 → 今日信号
    extra = {
        "entry_price": entry_price,
        "highest": highest_since_entry,
        "days_held": (n - 1 - buy_index) if in_position else 0,
    }

    if in_position:
        prev_close = prices.iloc[-2] if n >= 2 else prices.iloc[-1]
        today_close = prices.iloc[-1]
        do_sell = check_sell(
            sell_func_name, prices, n - 1, entry_price, prev_close,
            today_close, highest_since_entry, buy_index,
            last_new_high_index, **sell_params,
        )
        if do_sell:
            sell_name = _get_sell_name(sell_func_name)
            return "sell", f"触发卖出: {sell_name}", extra
        gain = (today_close - entry_price) / entry_price if entry_price > 0 else 0
        return "hold", f"持仓中 · 浮盈{gain:+.2%} · 已持{extra['days_held']}天", extra
    else:
        if raw_buy.iloc[-1]:
            sell_name = _get_sell_name(sell_func_name)
            return "buy", f"触发买入: {buy_def.name}", extra
        return "hold", "空仓等待信号", extra


def _get_sell_name(func_name: str) -> str:
    for s in SELL_STRATEGIES:
        if s.func.__name__ == func_name:
            return s.name
    return func_name


def predict_tomorrow(
    df: pd.DataFrame,
    index_name: str,
    signal_today: str,
) -> dict:
    """
    基于今日信号 + 近期走势，生成明日预测。

    返回: {"direction": "↑"|"↓"|"—", "confidence": "高"|"中"|"低", "reason": str}
    """
    prices = df[index_name].dropna()
    if len(prices) < 5:
        return {"direction": "—", "confidence": "低", "reason": "数据不足"}

    today_close = prices.iloc[-1]
    yesterday_close = prices.iloc[-2] if len(prices) >= 2 else today_close

    # 近期统计
    recent_5 = prices.iloc[-5:]
    ma5 = recent_5.mean()
    ret_5d = (today_close - prices.iloc[-5]) / prices.iloc[-5] if len(prices) >= 5 else 0
    volatility = recent_5.pct_change().std()

    # 综合判断
    reasons = []

    if signal_today == "buy":
        direction = "↑"
        confidence = "中"
        reasons.append("今日触发买入信号")
        if ret_5d < -0.02:
            confidence = "高"
            reasons.append("近5日超跌，反弹概率大")
    elif signal_today == "sell":
        direction = "↓"
        confidence = "中"
        reasons.append("今日触发卖出信号")
        if ret_5d > 0.03:
            confidence = "高"
            reasons.append("近5日涨幅较大，回调压力")
    else:
        # hold
        if ret_5d > 0:
            direction = "↑"
            reasons.append("趋势延续中")
        else:
            direction = "↓"
            reasons.append("弱势震荡")
        confidence = "低"

    # 关键点位
    if today_close > ma5:
        reasons.append(f"收盘价{today_close:.0f} > MA5({ma5:.0f})，短期偏强")
    else:
        reasons.append(f"收盘价{today_close:.0f} < MA5({ma5:.0f})，短期偏弱")

    return {
        "direction": direction,
        "confidence": confidence,
        "reason": "；".join(reasons),
    }


def run_daily(df: pd.DataFrame, auto: bool = False) -> str:
    """每日主流程"""
    results_csv = OUTPUT_DIR / "backtest_results.csv"

    if results_csv.exists():
        df_rank = pd.read_csv(results_csv, encoding="utf-8-sig")
    else:
        if not auto:
            print("[daily] 未找到回测结果，先运行快速回测...")
        results = run_all_backtests(df, quick=True, cost_config=CostConfig(enabled=True))
        df_rank = rank_and_save(results, quick=True)

    best_df = best_per_index(df_rank)
    best_params = {}
    signals_today = {}
    signals_yesterday = {}
    predictions = {}
    extra_info = {}

    for _, row in best_df.iterrows():
        name = row["指数"]
        buy_func = row["买入策略"]
        buy_params = _parse_params(row["买入参数"])
        sell_func = row["卖出策略"]
        sell_params = _parse_params(row["卖出参数"])

        best_params[name] = {
            "buy": buy_func,
            "buy_params": buy_params,
            "sell": sell_func,
            "sell_params": sell_params,
            "description": f"{row['买入策略']}({buy_params})+{row['卖出策略']}({sell_params})",
        }

        # 今日信号
        sig, desc, extra = generate_signals(df, name, buy_func, buy_params, sell_func, sell_params)
        signals_today[name] = sig
        extra_info[name] = {**extra, "sig_desc": desc}

        # 昨日信号（用昨天之前的数据）
        yesterday = datetime.now() - timedelta(days=1)
        df_y = df[df.index <= pd.Timestamp(yesterday.strftime("%Y-%m-%d"))]
        if len(df_y) < 5:
            signals_yesterday[name] = "hold"
        else:
            sig_y, _, _ = generate_signals(df_y, name, buy_func, buy_params, sell_func, sell_params)
            signals_yesterday[name] = sig_y

        # 明日预测
        predictions[name] = predict_tomorrow(df, name, sig)

    # ── v6.0: 市场动力学诊断 ──
    market_state = None
    try:
        from .market_state import get_market_state
        market_state = get_market_state(df, verbose=not auto)
    except Exception as e:
        if not auto:
            print(f"[daily] 市场状态诊断跳过: {e}")

    report = generate_daily_report(
        df=df,
        best_params=best_params,
        signals_today=signals_today,
        signals_yesterday=signals_yesterday,
        predictions=predictions,
        extra_info=extra_info,
        perf_summary=best_df,
        market_state=market_state,
    )

    if auto:
        today_str = datetime.now().strftime("%Y-%m-%d")
        print(f"[daily] 日报已保存: output/reports/{today_str}.md")
    else:
        print(report)

    return report
