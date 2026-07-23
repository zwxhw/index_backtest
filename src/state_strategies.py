"""
状态自适应策略引擎 (v4.0) — Agent 团队设计

核心理念: 不是"找一个万能策略"，而是"在不同市场状态下用不同策略"

v3.0 Walk-Forward 证明了每窗口最优策略都不同。
这说明市场一直在变——策略也必须跟随变化。

架构:
  1. detect_market_regime() → 识别当前状态 (bull/bear/sideways)
  2. train_state_strategies() → 在历史同状态数据上分别训练最优策略
  3. run_state_adaptive_backtest() → 根据每日状态动态切换策略
"""
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Callable, Optional

from .strategies import (
    detect_market_regime, regime_stats,
    BUY_STRATEGIES, SELL_STRATEGIES, StrategyDef,
)
from .backtest import (
    run_backtest, BacktestResult, CostConfig, RiskConfig,
    check_sell, _days_between, _fmt_date, _compute_vol_filter,
    compute_adx, is_liquidation_crisis, _add_trading_days, _trading_days_between,
)
from .analyzer import generate_strategy_combos

OUTPUT_DIR = Path(__file__).parent.parent / "output"


@dataclass
class StateStrategyConfig:
    """单个市场状态下的策略配置"""
    state: str  # 'bull' | 'bear' | 'sideways'
    buy_func: Callable
    buy_params: dict
    sell_func: Callable
    sell_params: dict
    # 该状态下的历史回测表现
    train_return: float = 0.0
    train_sharpe: float = 0.0


@dataclass
class StateAdaptiveResult:
    """状态自适应策略回测结果"""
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
    equity_curve: list[float] = field(default_factory=list)
    # 状态策略详情
    state_configs: dict[str, StateStrategyConfig] = field(default_factory=dict)
    # 状态切换统计
    state_switches: int = 0

    def summary(self) -> str:
        return (
            f"{self.index_name} | State-Adaptive\n"
            f"  总收益={self.total_return:+.2%}  年化={self.cagr:+.2%}  "
            f"最大回撤={self.max_drawdown:.2%}  "
            f"夏普={self.sharpe:.2f}  Calmar={self.calmar:.2f}  "
            f"切换={self.state_switches}次"
        )


def _get_regime_at_date(date_str: str, regime: pd.Series) -> str:
    """根据日期字符串查找对应市场状态"""
    try:
        ts = pd.Timestamp(date_str)
        if ts in regime.index:
            return str(regime.loc[ts])
        idx = regime.index.searchsorted(ts)
        if idx < len(regime):
            return str(regime.iloc[idx])
    except Exception:
        pass
    return "sideways"


def train_state_strategies(
    prices: pd.Series,
    regime: pd.Series,
    cost_config: CostConfig,
    quick: bool = False,
    date_range: tuple = None,
    verbose: bool = False,
) -> dict[str, StateStrategyConfig]:
    """
    在每个市场状态上分别训练最优策略。

    方法: 在完整连续价格序列上运行回测，按每笔交易入场时的市场状态
    分类计算各状态复利收益，选出每状态最优策略。

    这避免了旧版"切段训练"的严重缺陷——在10-50天的孤立片段上
    根本无法评估策略，只能让触发最快的策略胜出。

    参数:
        date_range: (start, end) 限制训练数据范围，Walk-Forward 用
    """
    if date_range:
        start, end = date_range
        mask = (prices.index >= pd.Timestamp(start)) & (prices.index <= pd.Timestamp(end))
        prices = prices[mask]
        regime = regime[mask]

    combos = generate_strategy_combos()

    if quick:
        # 每个 (买入函数, 买入参数, 卖出函数) 组合保留一组
        # 这样不同买入参数（如 days=2/3/4/5）都会被测试到
        seen = set()
        quick_combos = []
        for c in combos:
            key = (c["buy_func"].__name__, str(c["buy_params"]), c["sell_func"].__name__)
            if key not in seen:
                quick_combos.append(c)
                seen.add(key)
        combos = quick_combos

    if verbose:
        print(f"  [训练] {len(combos)} 种策略组合, {len(prices)} 个交易日")

    TARGET_STATES = ["bull", "bear", "sideways"]
    best_per_state: dict[str, tuple] = {s: (None, -999.0, 0) for s in TARGET_STATES}

    for ci, combo in enumerate(combos):
        try:
            r = run_backtest(
                prices=prices,
                index_name="train",
                buy_signal_func=combo["buy_func"],
                buy_params=combo["buy_params"],
                sell_signal_func=combo["sell_func"],
                sell_params=combo["sell_params"],
                cost_config=cost_config,
            )
        except Exception:
            continue

        if not r.trades:
            continue

        # 按入场时的市场状态对交易分类
        state_rets: dict[str, list[float]] = {s: [] for s in TARGET_STATES}
        for t in r.trades:
            s = _get_regime_at_date(t.buy_date, regime)
            if s in state_rets:
                state_rets[s].append(t.return_pct)

        # 评分: 胜率 × 平均收益
        for state in TARGET_STATES:
            returns = state_rets[state]
            if len(returns) < 2:
                continue
            wins = [r_ for r_ in returns if r_ > 0]
            win_rate = len(wins) / len(returns)
            avg_ret = sum(returns) / len(returns)
            n_trades = len(returns)
            score = win_rate * avg_ret

            _, best_score, best_count = best_per_state[state]
            if score > best_score or (
                abs(score - best_score) < 0.0001 and n_trades > best_count
            ):
                best_per_state[state] = (combo, score, n_trades)

        if verbose and (ci + 1) % 100 == 0:
            b_name = best_per_state['bull'][0]['buy_name'] if best_per_state['bull'][0] else 'N/A'
            be_name = best_per_state['bear'][0]['buy_name'] if best_per_state['bear'][0] else 'N/A'
            print(f"    [{ci+1}/{len(combos)}] bull={b_name}, bear={be_name}")

    state_configs = {}
    for state in TARGET_STATES:
        combo, score, count = best_per_state[state]
        if combo:
            state_configs[state] = StateStrategyConfig(
            state=state,
            buy_func=combo["buy_func"],
            buy_params=combo["buy_params"],
            sell_func=combo["sell_func"],
            sell_params=combo["sell_params"],
            train_return=score,
        )
        if verbose:
            print(f"  [{state}] {combo['buy_name']}+{combo['sell_name']} "
                  f"score={score:+.4f} trades={count}")

    return state_configs


def run_state_adaptive_backtest(
    prices: pd.Series,
    index_name: str,
    regime: pd.Series,
    state_configs: dict[str, StateStrategyConfig],
    initial_capital: float = 100_000.0,
    risk_free_rate: float = 0.02,
    cost_config: Optional[CostConfig] = None,
    ma_timing_period: int = 0,
    val_filter: Optional["pd.Series"] = None,
    risk_config: Optional["RiskConfig"] = None,
    risk_configs: Optional[dict[str, "RiskConfig"]] = None,
    volume: Optional["pd.Series"] = None,  # v7.0: 多原因退出
) -> StateAdaptiveResult:
    """
    状态自适应回测 — 每日根据市场状态切换策略。

    ma_timing_period: MA择时周期
    val_filter: 估值择时过滤器
    risk_config: 静态风控（所有状态通用）
    risk_configs: 状态感知风控 {'bull': RiskConfig, 'bear': ..., 'sideways': ...}
    """
    n = len(prices)
    if n < 3 or not state_configs:
        return StateAdaptiveResult(
            index_name=index_name, total_return=0, cagr=0,
            max_drawdown=0, sharpe=0, calmar=0, sortino=0,
            win_rate=0, num_trades=0, profit_factor=0, buy_hold_return=0,
            state_configs=state_configs,
        )

    cost = cost_config or CostConfig(enabled=False)

    # MA择时
    ma_timing = None
    if ma_timing_period > 0:
        ma_timing = prices.rolling(window=ma_timing_period).mean()

    # 风控 — 静态 or 状态感知
    static_risk = risk_config or RiskConfig(stop_loss_pct=0, max_consecutive_losses=0, trend_break_ma=0)
    state_risks = risk_configs or {}

    # 预计算各状态的 MA 趋势线
    ma_breaks = {}
    all_ma_periods = set()
    if state_risks:
        for s, r in state_risks.items():
            if r.trend_break_ma > 0:
                all_ma_periods.add(r.trend_break_ma)
    else:
        if static_risk.trend_break_ma > 0:
            all_ma_periods.add(static_risk.trend_break_ma)
    for period in all_ma_periods:
        ma_breaks[period] = prices.rolling(window=period).mean()

    # ATR 动态止损
    atr_series = None
    if static_risk.use_atr_stop or any(r.use_atr_stop for r in state_risks.values()):
        tr = pd.DataFrame({'h': prices, 'l': prices, 'c': prices.shift(1)})
        true_range = pd.concat([
            tr['h'] - tr['l'],
            (tr['h'] - tr['c']).abs(),
            (tr['l'] - tr['c']).abs(),
        ], axis=1).max(axis=1)
        atr_series = true_range.rolling(window=static_risk.atr_period).mean()

    consecutive_losses = 0
    loss_history: list[int] = []
    pause_until = -1
    pause_strike = 0
    loss_score = 0.0         # v6.2
    portfolio_peak = initial_capital  # v6.2

    def _active_risk(state: str) -> RiskConfig:
        return state_risks.get(state, static_risk)

    # 全场停赛: 跟踪各状态滚动收益
    global_pause_active = False
    state_recent_rets: dict[str, list[float]] = {s: [] for s in state_configs}
    # L6 check helper
    def _check_global_pause(i: int) -> bool:
        """检查是否触发全场停赛: 所有状态最近N天都亏钱"""
        if not static_risk.global_pause_enabled:
            return False
        lookback = static_risk.global_pause_lookback
        if i < lookback:
            return False
        for s in state_configs:
            rets = state_recent_rets[s][-lookback:]
            if len(rets) < lookback // 2:
                return False  # 数据不足
            if sum(rets) >= static_risk.global_pause_threshold * len(rets):
                return False  # 有状态赚钱，不暂停
        return True  # 所有状态都在亏

    # 为每个状态预计算买入信号
    raw_buy_signals = {}
    for state, cfg in state_configs.items():
        raw_buy_signals[state] = cfg.buy_func(prices, **cfg.buy_params)

    # ── 模拟交易 ──
    cash = initial_capital
    shares = 0.0
    entry_price = 0.0
    buy_date = None
    highest_since_entry = 0.0
    buy_index = 0
    last_new_high_index = 0
    current_state = "sideways"
    state_switches = 0

    from .backtest import Trade

    equity = pd.Series(initial_capital, index=prices.index, dtype=float)
    trades: list[Trade] = []

    for i in range(1, n):
        prev_close = prices.iloc[i - 1]
        today_close = prices.iloc[i]
        today_date = prices.index[i]

        # 检测当前市场状态
        today_regime = regime.iloc[i] if i < len(regime) else "sideways"
        prev_regime = regime.iloc[i - 1] if i > 0 else "sideways"

        # 状态切换检测
        if today_regime != current_state:
            # 如果持仓且状态切换，先按旧策略判断是否该卖
            if shares > 0 and current_state in state_configs:
                cfg = state_configs[current_state]
                do_sell = check_sell(
                    cfg.sell_func.__name__, prices, i, entry_price,
                    prev_close, today_close, highest_since_entry,
                    buy_index, last_new_high_index, **cfg.sell_params,
                )
                if do_sell:
                    sell_price_net = today_close - cost.sell_cost(today_close)
                    cash += shares * sell_price_net
                    ret = (sell_price_net - entry_price) / entry_price
                    trades.append(Trade(
                        buy_date=_fmt_date(buy_date or today_date),
                        buy_price=round(entry_price, 4),
                        sell_date=_fmt_date(today_date),
                        sell_price=round(today_close, 4),
                        return_pct=round(ret, 6),
                        hold_days=max(1, _days_between(buy_date, today_date)),
                    ))
                    shares = 0
                    entry_price = 0
                    # L2: 连亏追踪 (滚动窗口 + 分级暂停)
                    ar2 = _active_risk(current_state)
                    if ret <= 0:
                        loss_history.append(i)
                        loss_score += 0.7  # 亏一次扣0.7
                        if ar2.rolling_loss_window > 0:
                            cutoff = i - ar2.rolling_loss_window
                            recent = [li for li in loss_history if li >= cutoff]
                            consecutive_losses = len(recent)
                        else:
                            consecutive_losses += 1
                        if ar2.max_consecutive_losses > 0 and consecutive_losses >= ar2.max_consecutive_losses:
                            pause_strike += 1
                            pause_until = i + ar2.get_pause_days(pause_strike)
                            loss_history.clear()
                            consecutive_losses = 0
                    else:
                        if ar2.rolling_loss_window > 0:
                            cutoff = i - ar2.rolling_loss_window
                            recent = [li for li in loss_history if li >= cutoff]
                            consecutive_losses = len(recent)
                        else:
                            consecutive_losses = 0
                        loss_score = max(0, loss_score - 1.2)
                        pause_strike = 0

            current_state = today_regime
            state_switches += 1

        # 当前状态对应的策略
        cfg = state_configs.get(current_state)
        if cfg is None:
            equity.iloc[i] = cash + shares * today_close
            continue

        if shares > 0:
            # 持仓中 — 用当前状态策略判断卖出
            if today_close > highest_since_entry:
                last_new_high_index = i
            highest_since_entry = max(highest_since_entry, today_close)

            # L3: 趋势破坏
            force_close = False
            ar = _active_risk(current_state)
            if ar.trend_break_ma > 0 and ar.trend_break_ma in ma_breaks:
                mb = ma_breaks[ar.trend_break_ma]
                if not pd.isna(mb.iloc[i]) and today_close < mb.iloc[i]:
                    force_close = True
            # L1: 硬止损 (支持 ATR 动态)
            if not force_close:
                ar = _active_risk(current_state)
                stop_threshold = 0.0
                if ar.use_atr_stop and atr_series is not None and not pd.isna(atr_series.iloc[i]):
                    stop_threshold = ar.atr_multiplier * atr_series.iloc[i] / entry_price
                elif ar.stop_loss_pct > 0:
                    stop_threshold = ar.stop_loss_pct
                if stop_threshold > 0:
                    if (entry_price - today_close) / entry_price >= stop_threshold:
                        force_close = True

            # v7.0: 多原因退出 — 暂不启用 (与均值回归策略冲突)
            # 启用时取消下面注释:
            # if not force_close and volume is not None:
            #     from src.enhanced import check_multi_reason_exit
            #     should_exit, reason = check_multi_reason_exit(...)
            #     if should_exit: force_close = True

            # v8.3: 利润里程碑(默认关闭, 启用时赚越多止损越紧)
            # if not force_close and entry_price > 0:
            #     from src.strategies import get_trailing_stop_pct
            #     floating_pct = (highest_since_entry - entry_price) / entry_price
            #     trail_pct = get_trailing_stop_pct(floating_pct)
            #     drawdown_from_peak = (highest_since_entry - today_close) / highest_since_entry
            #     if floating_pct >= 0.05 and drawdown_from_peak >= trail_pct:
            #         force_close = True

            do_sell = force_close or check_sell(
                cfg.sell_func.__name__, prices, i, entry_price,
                prev_close, today_close, highest_since_entry,
                buy_index, last_new_high_index, **cfg.sell_params,
            )
            if do_sell:
                sell_price_net = today_close - cost.sell_cost(today_close)
                cash = shares * sell_price_net
                ret = (sell_price_net - entry_price) / entry_price
                trades.append(Trade(
                    buy_date=_fmt_date(buy_date or today_date),
                    buy_price=round(entry_price, 4),
                    sell_date=_fmt_date(today_date),
                    sell_price=round(today_close, 4),
                    return_pct=round(ret, 6),
                    hold_days=max(1, _days_between(buy_date, today_date)),
                ))
                shares = 0
                entry_price = 0
                buy_date = None
        else:
            # 空仓 — 用当前状态策略判断买入
            raw_buy = raw_buy_signals.get(current_state,
                pd.Series(0, index=prices.index, dtype=int))
            if raw_buy.iloc[i] and cash > 0:
                ar_buy = _active_risk(current_state)
                # L2: 连亏暂停 / 连亏积分
                if ar_buy.use_loss_scoring:
                    if loss_score >= 10.0:
                        continue
                elif pause_until > 0 and i < pause_until:
                    continue
                # L6: 全场停赛
                if _check_global_pause(i):
                    continue
                # MA择时
                if ma_timing is not None and not pd.isna(ma_timing.iloc[i]):
                    if today_close < ma_timing.iloc[i]:
                        equity.iloc[i] = cash
                        continue
                # v8.6: 中证1000清算危机闸门 — 5日跌6%或波动率>40%禁止买入
                if index_name == '中证1000':
                    ret5 = (prices.iloc[i] - prices.iloc[i-5]) / prices.iloc[i-5] if i >= 5 else 0
                    if ret5 <= -0.06 or (i >= 22 and prices.pct_change().iloc[max(1,i-20):i+1].std()*np.sqrt(252) > 0.40):
                        continue
                # v8.6: 沪深300全趋势 — 去ADX闸门(不需要了)
                # 估值择时
                if val_filter is not None and i < len(val_filter):
                    if not val_filter.iloc[i]:
                        equity.iloc[i] = cash
                        continue

                # v6.2: 净值回撤硬熔断 (独立于仓位缩放)
                if ar_buy.use_position_sizing:
                    equity_dd = max(0, (portfolio_peak - equity.iloc[i]) / portfolio_peak) if portfolio_peak > 0 else 0
                    if equity_dd >= 0.25:  # 回撤超25% → 硬停
                        continue

                # v6.2: 仓位乘数 (基于连亏积分 + 波动率, 不含equity_dd)
                invest_pct = 1.0
                if ar_buy.use_position_sizing:
                    recent_vol = 0.0
                    if ar_buy.use_vol_sizing and i >= 22:
                        recent_rets = prices.iloc[max(1, i-20):i].pct_change().dropna()
                        if len(recent_rets) > 5:
                            recent_vol = recent_rets.std() * np.sqrt(252)
                    pos_mult = ar_buy.get_position_multiplier(
                        floating_dd=0, loss_score=loss_score,
                        current_vol=recent_vol)
                    invest_pct *= pos_mult
                    if invest_pct <= 0:
                        continue

                buy_cash = cash * invest_pct
                buy_price_net = today_close + cost.buy_cost(today_close)
                shares = buy_cash / buy_price_net
                entry_price = buy_price_net
                buy_date = today_date
                buy_index = i
                highest_since_entry = today_close
                last_new_high_index = i
                cash -= buy_cash

        # v8.6: 闲置现金生息
        if shares == 0 and cash > 0 and static_risk.cash_yield > 0:
            cash *= (1 + static_risk.cash_yield / 252)

        equity.iloc[i] = cash + shares * today_close
        # v6.2: 组合净值峰值
        if equity.iloc[i] > portfolio_peak:
            portfolio_peak = equity.iloc[i]

        # L6: 全场停赛 — 记录各状态日收益
        if static_risk.global_pause_enabled and i > 1:
            prev_eq = equity.iloc[i - 1]
            if prev_eq > 0:
                daily_ret = (equity.iloc[i] - prev_eq) / prev_eq
                if current_state in state_recent_rets:
                    state_recent_rets[current_state].append(daily_ret)
                    max_len = static_risk.global_pause_lookback * 2
                    if len(state_recent_rets[current_state]) > max_len:
                        state_recent_rets[current_state] = state_recent_rets[current_state][-max_len:]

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

    # ── 绩效计算 ──
    final_value = cash
    total_return = (final_value - initial_capital) / initial_capital
    years = max(len(prices) / 252, 0.5)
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

    daily_returns = equity.pct_change().dropna()
    sharpe = 0.0
    if len(daily_returns) > 0 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() - risk_free_rate / 252) / daily_returns.std() * np.sqrt(252)

    calmar = round(cagr / max_dd, 4) if max_dd > 0 else 0.0
    sortino = 0.0
    if len(daily_returns) > 0:
        downside = daily_returns[daily_returns < 0]
        if len(downside) > 1 and downside.std() > 0:
            sortino = (daily_returns.mean() - risk_free_rate / 252) / downside.std() * np.sqrt(252)
    profit_factor = 0.0
    buy_hold = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]

    return StateAdaptiveResult(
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
        state_configs=state_configs,
        state_switches=state_switches,
    )
