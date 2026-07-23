"""
CSI300 非均值回归策略框架 (v9.0) — Agent 团队设计

问题诊断:
  - 沪深300 Hurst≈0.5 (类随机游走), 机构定价, 连跌5天≠"恐慌" → 均值回归失效
  - 低波动使 8%止盈几乎永远达不到
  - PE分位过滤使 Beta→0.16, 策略沦为债券替代品

新框架核心原则:
  1. 放弃"抄底反弹"思维 — 用趋势确认/动量突破替代连跌买入
  2. 放弃"固定止盈"模式 — 用跟踪止损/趋势破坏/多原因退出替代
  3. 放弃"二元择时" — 用连续仓位管理替代 全仓/空仓 切换
  4. PE 分位从"阻断"改为"缩放" — 贵时少买, 便宜时多买, 不清仓

三个策略:
  A. 趋势确认 + PE 缩放仓位管理   (稳健型, 始终持仓, 仓位浮动)
  B. ADX 动量捕捉                (进攻型, 只在有趋势时交易)
  C. 核心+卫星 战术覆盖           (混合型, 底仓+投机仓)
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable
from pathlib import Path

# 复用现有信号函数
from .strategies import (
    buy_n_day_high, buy_momentum_breakout, buy_ma_golden_cross,
    buy_sharp_drop, buy_pullback, buy_consecutive_decline,
    sell_trailing_stop, sell_no_new_high, sell_below_ma,
    sell_profit_retrace, sell_macd_death_cross,
    detect_market_regime, detect_market_regime_hysteresis,
)
from .backtest import (
    BacktestResult, Trade, CostConfig, RiskConfig,
    run_backtest, check_sell, _fmt_date, _days_between,
    compute_adx,
)

# ═══════════════════════════════════════════════════════════════
# 辅助: PE分位数仓位缩放器
# ═══════════════════════════════════════════════════════════════

def get_pe_position_scaler(prices: pd.Series, index_name: str = "沪深300") -> pd.Series:
    """
    连续PE仓位缩放 — 替代二元PE阻断。

    映射表 (基于滚动5年PE分位数):
        PE分位 <20%  → ×1.3  (极度低估, 超配)
        PE分位 20-40% → ×1.0  (低估, 满仓)
        PE分位 40-60% → ×0.7  (合理, 轻仓)
        PE分位 60-80% → ×0.4  (偏贵, 更低)
        PE分位 >80%   → ×0.15 (高估, 极轻)
        PE分位 >95%   → ×0.05 (泡沫, 几乎清仓)

    返回: Series, index=prices.index, 值∈[0.05, 1.3]
    """
    try:
        from .valuation import load_or_fetch_valuation
    except ImportError:
        return pd.Series(1.0, index=prices.index)

    val_df = load_or_fetch_valuation(index_name)
    if val_df.empty or 'pe' not in val_df.columns:
        return pd.Series(1.0, index=prices.index)

    pe_aligned = val_df['pe'].reindex(prices.index, method='ffill')
    pe_pct = pe_aligned.rolling(window=1260, min_periods=252).rank(pct=True)

    def _map(pct_val):
        if pd.isna(pct_val):
            return 1.0
        if pct_val <= 0.2:
            return 1.3
        elif pct_val <= 0.4:
            return 1.0
        elif pct_val <= 0.6:
            return 0.7
        elif pct_val <= 0.8:
            return 0.4
        elif pct_val <= 0.95:
            return 0.15
        else:
            return 0.05

    return pe_pct.apply(_map).fillna(1.0).clip(0.0, 1.5)


# ═══════════════════════════════════════════════════════════════
# 策略 A: 趋势确认 + PE 仓位缩放 (稳健型)
# ═══════════════════════════════════════════════════════════════

@dataclass
class StrategyAResult:
    """策略A回测结果 — 仓位管理产生连续净值"""
    index_name: str
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe: float
    calmar: float
    sortino: float
    buy_hold_return: float
    equity_curve: list[float]
    position_curve: list[float]
    avg_position: float
    rebalance_count: int


def run_strategy_a(
    prices: pd.Series,
    index_name: str = "沪深300",
    initial_capital: float = 100_000.0,
    cost_config: Optional[CostConfig] = None,
    ma_trend_period: int = 200,
    pe_scaler: Optional[pd.Series] = None,
    target_position: float = 0.70,
    rebalance_band: float = 0.10,
    risk_free_rate: float = 0.02,
) -> StrategyAResult:
    """
    策略A: 趋势确认 + PE分位仓位缩放

    核心理念:
      - 不是"什么时候买卖"，而是"持多少仓位"
      - 始终持有底仓 (base = 70%资金)，根据两个维度缩放:
        1. PE分位: 便宜→超配(×1.3), 贵→减配(×0.15)
        2. MA200趋势: 价格>MA200→×1.0, 价格<MA200→×0.3
      - 仓位 = target_position × PE_scaler × trend_mult
      - 每周检查一次, 偏差>10%则调仓

    为什么适合沪深300:
      - Hurst≈0.5 → 择时无效, 但仓位管理有效
      - 机构定价 → 不会恐慌性崩盘, 底仓风险可控
      - PE分位缩放 → 被动低买高卖, 不依赖择时精度
    """
    n = len(prices)
    cost = cost_config or CostConfig(enabled=False)

    if pe_scaler is None:
        pe_scaler = get_pe_position_scaler(prices, index_name)

    ma200 = prices.rolling(window=ma_trend_period, min_periods=60).mean()
    trend_mult = pd.Series(1.0, index=prices.index)
    trend_mult[prices < ma200] = 0.3

    target_positions = pd.Series(target_position, index=prices.index, dtype=float)
    for i in range(len(prices)):
        date = prices.index[i]
        pe_m = pe_scaler.iloc[i] if i < len(pe_scaler) else 1.0
        t_m = trend_mult.iloc[i] if i < len(trend_mult) else 1.0
        target_positions.iloc[i] = min(1.0, target_position * pe_m * t_m)

    # 模拟执行: 每周检查调仓
    cash = initial_capital
    shares = 0.0
    rebalance_count = 0
    position_curve = np.zeros(n)
    equity = pd.Series(initial_capital, index=prices.index, dtype=float)

    rebalance_dates = set()
    for i in range(n):
        d = prices.index[i]
        if d.weekday() == 4:  # 周五
            rebalance_dates.add(i)

    for i in range(n):
        today_close = prices.iloc[i]
        current_equity = cash + shares * today_close

        if i in rebalance_dates or i == n - 1:
            target_pos = target_positions.iloc[i]
            current_pos = (shares * today_close) / current_equity if current_equity > 0 else 0.0

            if abs(current_pos - target_pos) > rebalance_band:
                target_shares = (current_equity * target_pos) / today_close
                delta_shares = target_shares - shares

                if delta_shares > 0:
                    # 买入
                    buy_cost = delta_shares * today_close + cost.buy_cost(today_close) * delta_shares
                    if buy_cost <= cash:
                        cash -= buy_cost
                        shares += delta_shares
                        rebalance_count += 1
                elif delta_shares < 0:
                    # 卖出
                    sell_shares = -delta_shares
                    sell_value = sell_shares * (today_close - cost.sell_cost(today_close))
                    cash += sell_value
                    shares -= sell_shares
                    rebalance_count += 1

        position_curve[i] = (shares * today_close) / (cash + shares * today_close) if (cash + shares * today_close) > 0 else 0.0
        equity.iloc[i] = cash + shares * today_close

    # 绩效
    final_value = equity.iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital
    years = max(n / 252, 0.5)
    cagr = (1 + total_return) ** (1 / years) - 1

    peak = equity.iloc[0]
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    daily_rets = equity.pct_change().dropna()
    sharpe = 0.0
    if len(daily_rets) > 0 and daily_rets.std() > 0:
        sharpe = (daily_rets.mean() - risk_free_rate / 252) / daily_rets.std() * np.sqrt(252)

    calmar = round(cagr / max_dd, 4) if max_dd > 0 else 0.0

    sortino = 0.0
    if len(daily_rets) > 0:
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 1 and downside.std() > 0:
            sortino = (daily_rets.mean() - risk_free_rate / 252) / downside.std() * np.sqrt(252)

    buy_hold = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]
    avg_pos = float(np.mean(position_curve))

    return StrategyAResult(
        index_name=index_name,
        total_return=round(total_return, 6),
        cagr=round(cagr, 6),
        max_drawdown=round(max_dd, 6),
        sharpe=round(sharpe, 4),
        calmar=calmar,
        sortino=round(sortino, 4),
        buy_hold_return=round(buy_hold, 6),
        equity_curve=equity.tolist(),
        position_curve=[round(p, 4) for p in position_curve.tolist()],
        avg_position=round(avg_pos, 4),
        rebalance_count=rebalance_count,
    )


def pprint_strategy_a(r: StrategyAResult) -> str:
    return (
        f"{r.index_name} | 策略A: 趋势+PE仓位管理\n"
        f"  总收益={r.total_return:+.2%}  年化={r.cagr:+.2%}  最大回撤={r.max_drawdown:.2%}\n"
        f"  夏普={r.sharpe:.2f}  Calmar={r.calmar:.2f}  Sortino={r.sortino:.2f}\n"
        f"  平均仓位={r.avg_position:.0%}  调仓次数={r.rebalance_count}\n"
        f"  买入持有={r.buy_hold_return:+.2%}"
    )


# ═══════════════════════════════════════════════════════════════
# 策略 B: ADX 动量捕捉 (进攻型)
# ═══════════════════════════════════════════════════════════════

def buy_adx_breakout(prices: pd.Series, n_days: int = 20,
                     adx_threshold: float = 20.0) -> pd.Series:
    """
    ADX确认的突破买入信号。

    逻辑:
      - ADX > threshold → 市场有趋势 (不论是涨是跌)
      - 价格突破 N 日高点 → 向上趋势确认
      - 两个条件同时满足 → 买入信号
    """
    if len(prices) < max(n_days, 30):
        return pd.Series(0, index=prices.index, dtype=int)

    signal = pd.Series(0, index=prices.index, dtype=int)

    for i in range(max(n_days, 30), len(prices)):
        subset = prices.iloc[:i + 1]
        adx = compute_adx(subset)
        if pd.isna(adx.iloc[-1]):
            continue
        n_high = prices.iloc[i - n_days:i].max()
        if adx.iloc[-1] > adx_threshold and prices.iloc[i] > n_high:
            signal.iloc[i] = 1

    # 连续突破去重
    breakout = signal == 1
    signal = signal.astype(int)
    for i in range(1, len(signal)):
        if breakout.iloc[i] and breakout.iloc[i - 1]:
            signal.iloc[i] = 0
    return signal


def sell_adx_weakening(prices: pd.Series, positions: pd.Series,
                       entry_prices: pd.Series,
                       adx_threshold: float = 18.0,
                       trail_pct: float = 0.06) -> pd.Series:
    """
    ADX减弱卖出: ADX < threshold 或 移动止损触发。

    逻辑:
      - ADX 下降到阈值以下 → 趋势消失了, 退出
      - 从最高点回落 trail_pct → 止损保护
    """
    n = len(prices)
    signal = pd.Series(0, index=prices.index, dtype=int)

    for i in range(30, n):
        if not positions.iloc[i]:
            continue
        subset = prices.iloc[:i + 1]
        adx = compute_adx(subset)
        if pd.isna(adx.iloc[-1]):
            continue
        if adx.iloc[-1] < adx_threshold:
            signal.iloc[i] = 1

    return signal


@dataclass
class StrategyBResult:
    """策略B回测结果"""
    index_name: str
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe: float
    calmar: float
    sortino: float
    win_rate: float
    num_trades: int
    profit_factor: float
    buy_hold_return: float
    equity_curve: list[float]
    trades: list[Trade]
    avg_hold_days: float


def run_strategy_b(
    prices: pd.Series,
    index_name: str = "沪深300",
    initial_capital: float = 100_000.0,
    cost_config: Optional[CostConfig] = None,
    breakout_days: int = 20,
    adx_entry_threshold: float = 20.0,
    adx_exit_threshold: float = 18.0,
    trailing_stop_pct: float = 0.06,
    vol_filter: bool = True,
    risk_free_rate: float = 0.02,
) -> StrategyBResult:
    """
    策略B: ADX动量捕捉

    核心理念:
      - 只在趋势明确时交易 (ADX > 20)
      - ADX < 20 → 空仓等待, 不勉强交易
      - 突破 N 日高点入场, ADX 减弱离场
      - 移动止损作为第二层保护

    为什么适合沪深300:
      - ADX 过滤了无效震荡期 (Hurst≈0.5时大部分时间ADX<20)
      - 只在"趋势来了"时参与, 避免被随机游走磨损
      - 机构定价慢趋势可持续数周, 跟踪止损能捕捉主要波段
    """
    n = len(prices)
    cost = cost_config or CostConfig(enabled=False)

    buy_signal = buy_adx_breakout(prices, n_days=breakout_days,
                                  adx_threshold=adx_entry_threshold)

    # 模拟交易
    cash = initial_capital
    shares = 0.0
    entry_price = 0.0
    buy_date = None
    highest_since_entry = 0.0
    entry_index = 0

    equity = pd.Series(initial_capital, index=prices.index, dtype=float)
    trades: list[Trade] = []

    for i in range(1, n):
        prev_close = prices.iloc[i - 1]
        today_close = prices.iloc[i]
        today_date = prices.index[i]

        if shares > 0:
            highest_since_entry = max(highest_since_entry, today_close)

            # 移动止损
            stop_triggered = today_close < highest_since_entry * (1 - trailing_stop_pct)

            # ADX减弱卖出
            adx_triggered = False
            if i >= 30:
                subset = prices.iloc[:i + 1]
                adx = compute_adx(subset)
                if not pd.isna(adx.iloc[-1]) and adx.iloc[-1] < adx_exit_threshold:
                    adx_triggered = True

            do_sell = stop_triggered or adx_triggered

            if do_sell:
                sell_price_net = today_close - cost.sell_cost(today_close)
                cash += shares * sell_price_net
                ret = (sell_price_net - entry_price) / entry_price
                hold_days = max(1, _days_between(buy_date, today_date))
                trades.append(Trade(
                    buy_date=_fmt_date(buy_date or today_date),
                    buy_price=round(entry_price, 4),
                    sell_date=_fmt_date(today_date),
                    sell_price=round(today_close, 4),
                    return_pct=round(ret, 6),
                    hold_days=hold_days,
                ))
                shares = 0.0
                entry_price = 0.0
                buy_date = None
                highest_since_entry = 0.0
        else:
            if buy_signal.iloc[i] and cash > 0:
                # 波动率过滤
                if vol_filter and i >= 22:
                    recent_vol = prices.iloc[max(1, i - 20):i].pct_change().dropna().std() * np.sqrt(252)
                    if recent_vol > 0.35:  # 极端波动不追
                        continue

                buy_price_net = today_close + cost.buy_cost(today_close)
                shares = cash / buy_price_net
                cash = 0.0
                entry_price = buy_price_net
                buy_date = today_date
                entry_index = i
                highest_since_entry = today_close

        equity.iloc[i] = cash + shares * today_close

    # 期末清仓
    if shares > 0:
        final_price_net = prices.iloc[-1] - cost.sell_cost(prices.iloc[-1])
        cash += shares * final_price_net
        ret = (final_price_net - entry_price) / entry_price
        trades.append(Trade(
            buy_date=_fmt_date(buy_date or prices.index[-1]),
            buy_price=round(entry_price, 4),
            sell_date=_fmt_date(prices.index[-1]),
            sell_price=round(prices.iloc[-1], 4),
            return_pct=round(ret, 6),
            hold_days=max(1, _days_between(buy_date, prices.index[-1])),
        ))

    # 绩效
    final_value = cash
    total_return = (final_value - initial_capital) / initial_capital
    years = max(n / 252, 0.5)
    cagr = (1 + total_return) ** (1 / years) - 1

    peak = equity.iloc[0]
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    num_trades = len(trades)
    wins = sum(1 for t in trades if t.return_pct > 0)
    win_rate = wins / max(num_trades, 1)

    daily_rets = equity.pct_change().dropna()
    sharpe = 0.0
    if len(daily_rets) > 0 and daily_rets.std() > 0:
        sharpe = (daily_rets.mean() - risk_free_rate / 252) / daily_rets.std() * np.sqrt(252)

    calmar = round(cagr / max_dd, 4) if max_dd > 0 else 0.0

    sortino = 0.0
    if len(daily_rets) > 0:
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 1 and downside.std() > 0:
            sortino = (daily_rets.mean() - risk_free_rate / 252) / downside.std() * np.sqrt(252)

    profit_factor = 0.0
    if trades:
        total_win = sum(t.return_pct for t in trades if t.return_pct > 0)
        total_loss = abs(sum(t.return_pct for t in trades if t.return_pct < 0))
        profit_factor = round(total_win / total_loss, 4) if total_loss > 0 else (99.0 if total_win > 0 else 0.0)

    buy_hold = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]
    avg_hold = sum(t.hold_days for t in trades) / max(num_trades, 1)

    return StrategyBResult(
        index_name=index_name,
        total_return=round(total_return, 6),
        cagr=round(cagr, 6),
        max_drawdown=round(max_dd, 6),
        sharpe=round(sharpe, 4),
        calmar=calmar,
        sortino=round(sortino, 4),
        win_rate=round(win_rate, 6),
        num_trades=num_trades,
        profit_factor=profit_factor,
        buy_hold_return=round(buy_hold, 6),
        equity_curve=equity.tolist(),
        trades=trades,
        avg_hold_days=round(avg_hold, 1),
    )


def pprint_strategy_b(r: StrategyBResult) -> str:
    return (
        f"{r.index_name} | 策略B: ADX动量捕捉\n"
        f"  总收益={r.total_return:+.2%}  年化={r.cagr:+.2%}  最大回撤={r.max_drawdown:.2%}\n"
        f"  夏普={r.sharpe:.2f}  Calmar={r.calmar:.2f}  Sortino={r.sortino:.2f}\n"
        f"  胜率={r.win_rate:.1%}  交易={r.num_trades}次  ProfitFactor={r.profit_factor:.2f}\n"
        f"  平均持仓={r.avg_hold_days:.0f}天  买入持有={r.buy_hold_return:+.2%}"
    )


# ═══════════════════════════════════════════════════════════════
# 策略 C: 核心+卫星 战术覆盖 (混合型)
# ═══════════════════════════════════════════════════════════════

@dataclass
class StrategyCResult:
    """策略C回测结果"""
    index_name: str
    total_return: float
    cagr: float
    max_drawdown: float
    sharpe: float
    calmar: float
    sortino: float
    buy_hold_return: float
    equity_curve: list[float]
    core_equity: list[float]
    satellite_equity: list[float]
    num_tactical_trades: int
    tactical_win_rate: float
    avg_core_position: float


def run_strategy_c(
    prices: pd.Series,
    index_name: str = "沪深300",
    initial_capital: float = 100_000.0,
    cost_config: Optional[CostConfig] = None,
    core_weight: float = 0.60,
    pe_scaler: Optional[pd.Series] = None,
    ma_trend_period: int = 200,
    tactical_drop_days: int = 3,
    tactical_drop_pct: float = 0.05,
    tactical_gain_pct: float = 0.08,
    tactical_max_hold: int = 10,
    volatility_cap: float = 0.35,
    risk_free_rate: float = 0.02,
) -> StrategyCResult:
    """
    策略C: 核心+卫星 战术覆盖

    核心理念:
      - 核心仓位 (60%): 始终持有, PE分位缩放, MA200趋势作为减仓信号
      - 卫星仓位 (40%): 只在有明确机会时出击
        买入: 3日累计跌>5% (短期恐慌) 且 波动率<35% (非崩盘)
        卖出: 涨幅>8% 或 持仓>10天
      - 卫星和核心的资金完全隔离, 互不影响

    为什么适合沪深300:
      - 核心仓位捕获 ERP (风险溢价, 长期正期望)
      - 卫星仓位只在"胜率最高"的窗口出击 (急跌后反弹)
      - 波动率上限过滤掉真正的崩盘 (2008/2015/2024)
      - PE分位 + MA200 保护核心仓位不暴露于尾部风险
    """
    n = len(prices)
    cost = cost_config or CostConfig(enabled=False)

    if pe_scaler is None:
        pe_scaler = get_pe_position_scaler(prices, index_name)

    ma200 = prices.rolling(window=ma_trend_period, min_periods=60).mean()

    # ── 核心仓位 ──
    core_capital = initial_capital * core_weight
    core_cash = core_capital
    core_shares = 0.0
    core_equity = pd.Series(core_capital, index=prices.index, dtype=float)

    # ── 卫星仓位 ──
    satellite_capital = initial_capital * (1 - core_weight)
    sat_cash = satellite_capital
    sat_shares = 0.0
    sat_entry_price = 0.0
    sat_buy_date = None
    sat_buy_index = 0
    sat_equity = pd.Series(satellite_capital, index=prices.index, dtype=float)

    num_tactical = 0
    tactical_wins = 0

    # 预计算卫星买入信号
    sat_buy_signal = pd.Series(0, index=prices.index, dtype=int)
    for i in range(tactical_drop_days, n):
        ret_n = (prices.iloc[i] - prices.iloc[i - tactical_drop_days]) / prices.iloc[i - tactical_drop_days]
        if ret_n <= -tactical_drop_pct:
            # 检查波动率
            if i >= 22:
                recent_vol = prices.iloc[max(1, i - 20):i].pct_change().dropna().std() * np.sqrt(252)
                if recent_vol < volatility_cap:
                    sat_buy_signal.iloc[i] = 1
            else:
                sat_buy_signal.iloc[i] = 1

    for i in range(n):
        today_close = prices.iloc[i]
        today_date = prices.index[i]

        # ── 核心仓位管理 (每周检查) ──
        if i % 5 == 0 or i == n - 1:
            pe_m = pe_scaler.iloc[i] if i < len(pe_scaler) else 1.0
            t_m = 1.0
            if i >= ma_trend_period:
                t_m = 1.0 if today_close > ma200.iloc[i] else 0.3
            target_core_pos = core_weight * pe_m * t_m

            current_core_val = core_cash + core_shares * today_close
            current_core_pos = (core_shares * today_close) / current_core_val if current_core_val > 0 else 0
            target_core_val = initial_capital * target_core_pos

            if abs(current_core_pos * initial_capital - target_core_val) > initial_capital * 0.05:
                target_shares = target_core_val / today_close if today_close > 0 else 0
                delta = target_shares - core_shares
                if delta > 0:
                    buy_cost = delta * (today_close + cost.buy_cost(today_close))
                    if buy_cost <= core_cash:
                        core_cash -= buy_cost
                        core_shares += delta
                elif delta < 0:
                    sell_shares = -delta
                    core_cash += sell_shares * (today_close - cost.sell_cost(today_close))
                    core_shares -= sell_shares

        core_equity.iloc[i] = core_cash + core_shares * today_close

        # ── 卫星仓位战术交易 ──
        if sat_shares > 0:
            gain = (today_close - sat_entry_price) / sat_entry_price
            hold_days = i - sat_buy_index
            if gain >= tactical_gain_pct or hold_days >= tactical_max_hold:
                sell_value = sat_shares * (today_close - cost.sell_cost(today_close))
                sat_cash += sell_value
                sat_shares = 0.0
                num_tactical += 1
                if gain > 0:
                    tactical_wins += 1
        else:
            if sat_buy_signal.iloc[i] and sat_cash > 0:
                buy_price = today_close + cost.buy_cost(today_close)
                sat_shares = sat_cash / buy_price
                sat_cash = 0.0
                sat_entry_price = buy_price
                sat_buy_date = today_date
                sat_buy_index = i

        sat_equity.iloc[i] = sat_cash + sat_shares * today_close

    # 期末清仓卫星
    if sat_shares > 0:
        sat_cash += sat_shares * (prices.iloc[-1] - cost.sell_cost(prices.iloc[-1]))
        sat_shares = 0.0
        num_tactical += 1

    # 汇总
    total_equity = core_equity + sat_equity
    final_value = total_equity.iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital
    years = max(n / 252, 0.5)
    cagr = (1 + total_return) ** (1 / years) - 1

    peak = total_equity.iloc[0]
    max_dd = 0.0
    for v in total_equity:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    daily_rets = total_equity.pct_change().dropna()
    sharpe = 0.0
    if len(daily_rets) > 0 and daily_rets.std() > 0:
        sharpe = (daily_rets.mean() - risk_free_rate / 252) / daily_rets.std() * np.sqrt(252)

    calmar = round(cagr / max_dd, 4) if max_dd > 0 else 0.0

    sortino = 0.0
    if len(daily_rets) > 0:
        downside = daily_rets[daily_rets < 0]
        if len(downside) > 1 and downside.std() > 0:
            sortino = (daily_rets.mean() - risk_free_rate / 252) / downside.std() * np.sqrt(252)

    buy_hold = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]
    twr = tactical_wins / max(num_tactical, 1)
    avg_core = float(np.mean([(core_shares * prices.iloc[i]) / max(core_equity.iloc[i], 1)
                              for i in range(n)]))

    return StrategyCResult(
        index_name=index_name,
        total_return=round(total_return, 6),
        cagr=round(cagr, 6),
        max_drawdown=round(max_dd, 6),
        sharpe=round(sharpe, 4),
        calmar=calmar,
        sortino=round(sortino, 4),
        buy_hold_return=round(buy_hold, 6),
        equity_curve=total_equity.tolist(),
        core_equity=core_equity.tolist(),
        satellite_equity=sat_equity.tolist(),
        num_tactical_trades=num_tactical,
        tactical_win_rate=round(twr, 4),
        avg_core_position=round(avg_core, 4),
    )


def pprint_strategy_c(r: StrategyCResult) -> str:
    return (
        f"{r.index_name} | 策略C: 核心+卫星\n"
        f"  总收益={r.total_return:+.2%}  年化={r.cagr:+.2%}  最大回撤={r.max_drawdown:.2%}\n"
        f"  夏普={r.sharpe:.2f}  Calmar={r.calmar:.2f}  Sortino={r.sortino:.2f}\n"
        f"  战术交易={r.num_tactical_trades}次  战术胜率={r.tactical_win_rate:.1%}\n"
        f"  平均核心仓位={r.avg_core_position:.0%}  买入持有={r.buy_hold_return:+.2%}"
    )


# ═══════════════════════════════════════════════════════════════
# 注册到策略注册表 (可选, 用于 analyzer 集成)
# ═══════════════════════════════════════════════════════════════

CSI300_NON_MR_PRESETS = {
    "策略A_趋势PE仓位": {
        "type": "position_management",
        "description": "始终持仓, PE分位+MA200缩放仓位, 每周调仓",
        "target_position": 0.70,
        "ma_period": 200,
        "rebalance_band": 0.10,
    },
    "策略B_ADX动量": {
        "type": "trend_following",
        "description": "ADX>20+突破入场, ADX<18或移动止损离场, 非趋势时空仓",
        "breakout_days": 20,
        "adx_entry": 20.0,
        "adx_exit": 18.0,
        "trailing_stop": 0.06,
    },
    "策略C_核心卫星": {
        "type": "hybrid",
        "description": "60%核心长期持有+40%卫星急跌反弹, 波动率上限过滤崩盘",
        "core_weight": 0.60,
        "tactical_drop": 0.05,
        "tactical_gain": 0.08,
        "volatility_cap": 0.35,
    },
}
