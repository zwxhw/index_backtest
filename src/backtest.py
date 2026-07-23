"""
回测引擎 — 对单只指数、单个策略组合执行逐日模拟交易

v2.0 新增:
  - 交易成本 (佣金/印花税/滑点)
  - Calmar / Sortino / Profit Factor 风险指标
  - SELL_CHECKERS dispatch dict (消除 if/elif 链)
  - 波动率过滤器 (可选)
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional


# ═══════════════════════════════════════════════════════════════
# 交易成本配置
# ═══════════════════════════════════════════════════════════════

@dataclass
class CostConfig:
    """交易成本配置（A股 ETF 参考值）"""
    commission: float = 0.0003    # 佣金 0.03%（买卖双向）
    stamp_duty: float = 0.0005    # 印花税 0.05%（仅卖出，ETF 豁免）
    slippage: float = 0.0001      # 滑点 0.01%
    enabled: bool = True

    def buy_cost(self, price: float) -> float:
        """买入时每单位成本: 佣金 + 滑点"""
        if not self.enabled:
            return 0.0
        return price * (self.commission + self.slippage)

    def sell_cost(self, price: float) -> float:
        """卖出时每单位成本: 佣金 + 印花税 + 滑点"""
        if not self.enabled:
            return 0.0
        return price * (self.commission + self.stamp_duty + self.slippage)


# ═══════════════════════════════════════════════════════════════
# 风控配置 (v5.1)
# ═══════════════════════════════════════════════════════════════

@dataclass
class RiskConfig:
    """多层硬风控 — 策略信号之外的独立安全网 (v6.1 自适应升级)"""
    # L1: 单笔止损
    stop_loss_pct: float = 0.05       # 固定百分比止损, 0=禁用
    use_atr_stop: bool = False        # 使用 ATR 动态止损 (替代固定%)
    atr_period: int = 20              # ATR 计算周期
    atr_multiplier: float = 2.0       # 止损 = atr_multiplier × ATR

    # L2: 连亏暂停
    max_consecutive_losses: int = 3    # 连亏N次触发, 0=禁用
    pause_trading_days: int = 20       # 固定暂停天数
    rolling_loss_window: int = 0       # 滚动窗口天数 (0=累计全部, 30=最近30天)
    tiered_pause: bool = False         # 分级暂停: (3,7,15) 天阶梯

    # L3: 趋势破坏 — 价格跌破 MA 强制清仓+禁止买入
    trend_break_ma: int = 0            # 0=禁用, 60=MA60趋势破坏

    # L4: 动力学感知仓位 (v6.0)
    lam_sizing: bool = False
    lam_value: float = 1.0
    lam_thresholds: tuple = (0.95, 0.85, 0.70)
    position_multipliers: tuple = (1.0, 0.75, 0.5, 0.3)

    # L5: RQA 风险监控 (v6.0)
    rqa_risk_enabled: bool = False
    rqa_risk_level: str = "GREEN"
    rqa_force_defensive: bool = False

    # L6: 全场停赛 (v6.1) — 所有状态策略都亏钱时空仓
    global_pause_enabled: bool = False
    global_pause_lookback: int = 60
    global_pause_threshold: float = 0.0

    # v8.6: 闲置现金生息 (货基年化3%)
    cash_yield: float = 0.0

    # L7: 连续仓位管理 (v6.2)
    use_position_sizing: bool = False
    # 回撤梯度: 浮亏达到阈值→仓位乘数
    dd_thresholds: tuple = (0.05, 0.10, 0.15, 0.20)
    dd_multipliers: tuple = (0.70, 0.40, 0.20, 0.00)
    # 连亏积分: 亏+0.7 赢-1.2, 每分扣0.12, 下限0.1倍仓
    use_loss_scoring: bool = False
    loss_score_decay: float = 0.12
    loss_score_floor: float = 0.10
    # 波动率调整
    use_vol_sizing: bool = False
    vol_target: float = 0.20          # 目标年化波动率20%
    # 最大仓位
    max_position_pct: float = 1.0

    def any_enabled(self) -> bool:
        return (self.stop_loss_pct > 0 or self.use_atr_stop
                or self.max_consecutive_losses > 0
                or self.trend_break_ma > 0 or self.lam_sizing
                or self.rqa_risk_enabled)

    def get_lam_multiplier(self) -> float:
        if not self.lam_sizing:
            return 1.0
        lam = self.lam_value
        for threshold, multiplier in zip(self.lam_thresholds, self.position_multipliers):
            if lam >= threshold:
                return multiplier
        return self.position_multipliers[-1]

    def get_pause_days(self, strike_count: int) -> int:
        """分级暂停: 第1次3天, 第2次7天, 第3次+ 15天"""
        if self.tiered_pause:
            tiers = [3, 7, 15]
            idx = min(strike_count - 1, len(tiers) - 1)
            return tiers[idx]
        return self.pause_trading_days

    def get_position_multiplier(self, floating_dd: float = 0, loss_score: float = 0,
                                  current_vol: float = 0) -> float:
        """计算仓位乘数 (v6.2 连续仓位管理)

        注意: equity_dd 不在这里处理, 作为独立硬熔断在外部判断,
        避免"回撤→缩仓→永不能恢复"的死亡螺旋。
        """
        if not self.use_position_sizing:
            return 1.0
        mult = 1.0

        # 浮亏梯度: 越亏越减仓 (仅持仓中生效, 买入时 floating_dd=0)
        for threshold, m in zip(self.dd_thresholds, self.dd_multipliers):
            if floating_dd >= threshold:
                mult = min(mult, m)

        # 连亏积分: 累计亏损→降仓位 (替代硬暂停)
        if self.use_loss_scoring and loss_score > 0:
            loss_mult = max(self.loss_score_floor, 1.0 - loss_score * self.loss_score_decay)
            mult = min(mult, loss_mult)

        # 波动率调整: 高波降仓
        if self.use_vol_sizing and current_vol > 0:
            vol_mult = self.vol_target / max(current_vol, 0.01)
            mult *= max(0.3, min(1.5, vol_mult))

        return max(0.0, min(mult, self.max_position_pct))


# ═══════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════

@dataclass
class Trade:
    buy_date: str
    buy_price: float
    sell_date: str
    sell_price: float
    return_pct: float
    hold_days: int


@dataclass
class BacktestResult:
    index_name: str
    buy_strategy: str
    buy_params: dict
    sell_strategy: str
    sell_params: dict
    total_return: float
    cagr: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    sharpe: float
    calmar: float = 0.0
    sortino: float = 0.0
    profit_factor: float = 0.0
    buy_hold_return: float = 0.0
    trades: list[Trade] = field(default_factory=list, repr=False)
    equity_curve: list[float] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        return (
            f"{self.index_name} | {self.buy_strategy}({self.buy_params}) + "
            f"{self.sell_strategy}({self.sell_params})\n"
            f"  总收益={self.total_return:+.2%}  年化={self.cagr:+.2%}  "
            f"最大回撤={self.max_drawdown:.2%}  胜率={self.win_rate:.1%}  "
            f"交易={self.num_trades}次  夏普={self.sharpe:.2f}  "
            f"Calmar={self.calmar:.2f}  Sortino={self.sortino:.2f}"
        )


# ═══════════════════════════════════════════════════════════════
# 卖出条件判断（快速单日版）
# ═══════════════════════════════════════════════════════════════

def _should_sell_gain_pct(today_close: float, entry_price: float, pct: float) -> bool:
    return (today_close - entry_price) / entry_price >= pct


def _should_sell_integer_breakup(prev_close: float, today_close: float, round_to: int) -> bool:
    upper_int = np.ceil(prev_close / round_to) * round_to
    return prev_close < upper_int <= today_close


def _should_sell_ma_death_cross(prices: pd.Series, i: int, fast: int, slow: int) -> bool:
    if i < slow:
        return False
    fast_ma = prices.iloc[i - fast + 1:i + 1].mean()
    slow_ma = prices.iloc[i - slow + 1:i + 1].mean()
    prev_fast = prices.iloc[i - fast:i].mean()
    prev_slow = prices.iloc[i - slow:i].mean()
    return prev_fast >= prev_slow and fast_ma < slow_ma


def _should_sell_rsi_overbought(prices: pd.Series, i: int, period: int, threshold: float) -> bool:
    if i < period:
        return False
    window = prices.iloc[i - period:i + 1]
    delta = window.diff().dropna()
    if len(delta) == 0:
        return False
    gain = delta.clip(lower=0).mean()
    loss = (-delta).clip(lower=0).mean()
    rsi = 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)
    return rsi > threshold


def _should_sell_bollinger_upper(prices: pd.Series, i: int, period: int, std: float) -> bool:
    if i < period:
        return False
    window = prices.iloc[i - period:i + 1]
    mid = window.mean()
    upper = mid + std * window.std()
    return prices.iloc[i] > upper


def _should_sell_trailing_stop(today_close: float, highest_since_entry: float, pct: float) -> bool:
    if highest_since_entry <= 0:
        return False
    return today_close < highest_since_entry * (1 - pct)


def _should_sell_hold_days(i: int, buy_index: int, days: int) -> bool:
    return (i - buy_index) >= days


def _should_sell_n_day_low(prices: pd.Series, i: int, days: int) -> bool:
    if i < days:
        return False
    return prices.iloc[i] < prices.iloc[i - days:i].min()


def _should_sell_below_ma(prices: pd.Series, i: int, period: int) -> bool:
    if i < period:
        return False
    ma_today = prices.iloc[i - period + 1:i + 1].mean()
    ma_yesterday = prices.iloc[i - period:i].mean()
    return prices.iloc[i - 1] >= ma_yesterday and prices.iloc[i] < ma_today


def _should_sell_macd_death_cross(prices: pd.Series, i: int, fast: int,
                                   slow: int, signal_period: int) -> bool:
    if i < slow + signal_period:
        return False
    subset = prices.iloc[:i + 1]
    ema_fast = subset.ewm(span=fast, adjust=False).mean()
    ema_slow = subset.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal_period, adjust=False).mean()
    return dif.iloc[-2] >= dea.iloc[-2] and dif.iloc[-1] < dea.iloc[-1]


def _should_sell_target_or_time(today_close: float, entry_price: float,
                                 pct: float, i: int, buy_index: int,
                                 days: int) -> bool:
    profit = (today_close - entry_price) / entry_price
    return profit >= pct or (i - buy_index) >= days


def _should_sell_profit_retrace(today_close: float, entry_price: float,
                                 highest_since_entry: float,
                                 peak_pct: float, keep_pct: float) -> bool:
    if entry_price <= 0:
        return False
    ever_peak = (highest_since_entry - entry_price) / entry_price
    current = (today_close - entry_price) / entry_price
    return ever_peak >= peak_pct and current <= keep_pct


def _should_sell_no_new_high(i: int, buy_index: int, last_new_high_index: int,
                              hold_days: int, stale_days: int) -> bool:
    return (i - buy_index) >= hold_days and (i - last_new_high_index) >= stale_days


def _should_sell_consecutive_up(prices: pd.Series, i: int, days: int) -> bool:
    if i < days:
        return False
    window = prices.iloc[i - days:i + 1]
    return all(window.iloc[j] > window.iloc[j - 1] for j in range(1, len(window)))


# ═══════════════════════════════════════════════════════════════
# 卖出策略 dispatch 表 — 消除 if/elif 链
# ═══════════════════════════════════════════════════════════════

# 每个 checker 的签名: (today_close, entry_price, prev_close, prices, i,
#                       highest_since_entry, buy_index, last_new_high_index, **params) -> bool

def _check_sell_gain_pct(prices, i, entry_price, prev_close, today_close,
                          highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_gain_pct(today_close, entry_price, kw.get("pct", 0.01))


def _check_sell_integer_breakup(prices, i, entry_price, prev_close, today_close,
                                 highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_integer_breakup(prev_close, today_close, kw.get("round_to", 100))


def _check_sell_ma_death_cross(prices, i, entry_price, prev_close, today_close,
                                highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_ma_death_cross(prices, i, kw.get("fast", 5), kw.get("slow", 20))


def _check_sell_rsi_overbought(prices, i, entry_price, prev_close, today_close,
                                highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_rsi_overbought(prices, i, kw.get("period", 14), kw.get("threshold", 70))


def _check_sell_bollinger_upper(prices, i, entry_price, prev_close, today_close,
                                 highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_bollinger_upper(prices, i, kw.get("period", 20), kw.get("std", 2.0))


def _check_sell_trailing_stop(prices, i, entry_price, prev_close, today_close,
                               highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_trailing_stop(today_close, highest_since_entry, kw.get("pct", 0.05))


def _check_sell_hold_days(prices, i, entry_price, prev_close, today_close,
                           highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_hold_days(i, buy_index, kw.get("days", 5))


def _check_sell_n_day_low(prices, i, entry_price, prev_close, today_close,
                           highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_n_day_low(prices, i, kw.get("days", 20))


def _check_sell_below_ma(prices, i, entry_price, prev_close, today_close,
                          highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_below_ma(prices, i, kw.get("period", 20))


def _check_sell_macd_death_cross(prices, i, entry_price, prev_close, today_close,
                                  highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_macd_death_cross(
        prices, i, kw.get("fast", 12), kw.get("slow", 26), kw.get("signal_period", 9))


def _check_sell_target_or_time(prices, i, entry_price, prev_close, today_close,
                                highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_target_or_time(
        today_close, entry_price, kw.get("pct", 0.05), i, buy_index, kw.get("days", 10))


def _check_sell_profit_retrace(prices, i, entry_price, prev_close, today_close,
                                highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_profit_retrace(
        today_close, entry_price, highest_since_entry,
        kw.get("peak_pct", 0.10), kw.get("keep_pct", 0.03))


def _check_sell_no_new_high(prices, i, entry_price, prev_close, today_close,
                             highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_no_new_high(
        i, buy_index, last_new_high_index,
        kw.get("hold_days", 5), kw.get("stale_days", 3))


def _check_sell_consecutive_up(prices, i, entry_price, prev_close, today_close,
                                highest_since_entry, buy_index, last_new_high_index, **kw):
    return _should_sell_consecutive_up(prices, i, kw.get("days", 3))


# 统一 dispatch 表
SELL_CHECKERS: dict[str, Callable] = {
    "sell_gain_pct": _check_sell_gain_pct,
    "sell_integer_breakup": _check_sell_integer_breakup,
    "sell_ma_death_cross": _check_sell_ma_death_cross,
    "sell_rsi_overbought": _check_sell_rsi_overbought,
    "sell_bollinger_upper": _check_sell_bollinger_upper,
    "sell_trailing_stop": _check_sell_trailing_stop,
    "sell_hold_days": _check_sell_hold_days,
    "sell_n_day_low": _check_sell_n_day_low,
    "sell_below_ma": _check_sell_below_ma,
    "sell_macd_death_cross": _check_sell_macd_death_cross,
    "sell_target_or_time": _check_sell_target_or_time,
    "sell_profit_retrace": _check_sell_profit_retrace,
    "sell_no_new_high": _check_sell_no_new_high,
    "sell_consecutive_up": _check_sell_consecutive_up,
}


def check_sell(sell_name: str, prices, i, entry_price, prev_close, today_close,
               highest_since_entry, buy_index, last_new_high_index, **sell_params) -> bool:
    """统一的卖出条件判断 — 通过 dispatch 表路由"""
    checker = SELL_CHECKERS.get(sell_name)
    if checker is None:
        return False
    return checker(
        prices=prices, i=i, entry_price=entry_price,
        prev_close=prev_close, today_close=today_close,
        highest_since_entry=highest_since_entry,
        buy_index=buy_index, last_new_high_index=last_new_high_index,
        **sell_params,
    )


# ═══════════════════════════════════════════════════════════════
# 波动率过滤器
# ═══════════════════════════════════════════════════════════════

def _compute_vol_filter(prices: pd.Series, vol_window: int = 20,
                        vol_threshold: float = 0.03) -> pd.Series:
    """
    计算波动率过滤信号。返回布尔 Series:
      True  = 波动率正常，允许买入
      False = 波动率过高，跳过买入
    """
    if len(prices) < vol_window + 1:
        return pd.Series(True, index=prices.index)
    returns = prices.pct_change()
    volatility = returns.rolling(window=vol_window).std()
    return (volatility < vol_threshold).fillna(True)


# ═══════════════════════════════════════════════════════════════
# 主回测函数
# ═══════════════════════════════════════════════════════════════

def run_backtest(
    prices: pd.Series,
    index_name: str,
    buy_signal_func: Callable,
    buy_params: dict,
    sell_signal_func: Callable,
    sell_params: dict,
    initial_capital: float = 100_000.0,
    risk_free_rate: float = 0.02,
    cost_config: Optional[CostConfig] = None,
    vol_filter: bool = False,
    vol_window: int = 20,
    vol_threshold: float = 0.03,
    ma_timing_period: int = 0,
    val_filter: Optional["pd.Series"] = None,
    risk_config: Optional["RiskConfig"] = None,
    position_sizer: Optional["pd.Series"] = None,
) -> BacktestResult:
    """
    执行单次回测。

    参数:
        cost_config: 交易成本配置
        vol_filter: 是否启用波动率过滤
        ma_timing_period: MA择时周期，0=不启用
        val_filter: 估值择时过滤器
        risk_config: 三层硬风控配置
    """
    n = len(prices)
    if n < 3:
        return _empty_result(index_name, buy_params, sell_params, initial_capital)

    cost = cost_config or CostConfig(enabled=False)
    sell_name = sell_signal_func.__name__

    # ── 预计算买入信号 ──
    raw_buy = buy_signal_func(prices, **buy_params)

    # ── 波动率过滤 ──
    vol_ok = None
    if vol_filter:
        vol_ok = _compute_vol_filter(prices, vol_window, vol_threshold)

    # ── MA择时 ──
    ma_timing = None
    if ma_timing_period > 0:
        ma_timing = prices.rolling(window=ma_timing_period).mean()

    # ── 风控 ──
    risk = risk_config or RiskConfig(stop_loss_pct=0, max_consecutive_losses=0, trend_break_ma=0)
    ma_break = None
    if risk.trend_break_ma > 0:
        ma_break = prices.rolling(window=risk.trend_break_ma).mean()

    # ATR 动态止损
    atr_series = None
    if risk.use_atr_stop:
        high = prices  # 用收盘价近似（日线无 high/low 时）
        low = prices
        tr = pd.DataFrame({'h': high, 'l': low, 'c': prices.shift(1)})
        true_range = pd.concat([
            tr['h'] - tr['l'],
            (tr['h'] - tr['c']).abs(),
            (tr['l'] - tr['c']).abs(),
        ], axis=1).max(axis=1)
        atr_series = true_range.rolling(window=risk.atr_period).mean()

    consecutive_losses = 0
    loss_history: list[int] = []
    pause_until = -1
    pause_strike = 0
    loss_score = 0.0         # v6.2: 连亏积分 (0=无亏损, 5=高风险)
    portfolio_peak = initial_capital  # v6.2: 组合净值峰值

    # ── 模拟交易 ──
    cash = initial_capital
    shares = 0.0
    entry_price = 0.0
    buy_date = None
    highest_since_entry = 0.0
    buy_index = 0
    last_new_high_index = 0

    equity = pd.Series(initial_capital, index=prices.index, dtype=float)
    trades: list[Trade] = []

    for i in range(1, n):
        prev_close = prices.iloc[i - 1]
        today_close = prices.iloc[i]
        today_date = prices.index[i]

        if shares > 0:
            # ── 持仓中 ──
            if today_close > highest_since_entry:
                last_new_high_index = i
            highest_since_entry = max(highest_since_entry, today_close)

            # L3: 趋势破坏 — 跌破 MA → 无条件清仓
            force_close = False
            if ma_break is not None and not pd.isna(ma_break.iloc[i]):
                if today_close < ma_break.iloc[i]:
                    force_close = True

            # L1: 硬止损 — 浮亏达标 → 无条件清仓
            if not force_close:
                stop_threshold = 0.0
                if risk.use_atr_stop and atr_series is not None and not pd.isna(atr_series.iloc[i]):
                    # ATR 动态止损
                    stop_threshold = risk.atr_multiplier * atr_series.iloc[i] / entry_price
                elif risk.stop_loss_pct > 0:
                    stop_threshold = risk.stop_loss_pct
                if stop_threshold > 0:
                    floating_loss = (entry_price - today_close) / entry_price
                    if floating_loss >= stop_threshold:
                        force_close = True

            # 使用 dispatch 表判断卖出（force_close 时跳过策略判断直接卖）
            do_sell = force_close or check_sell(
                sell_name, prices, i, entry_price, prev_close, today_close,
                highest_since_entry, buy_index, last_new_high_index,
                **sell_params,
            )

            if do_sell:
                # 卖出时扣除成本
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
                # L2: 连亏追踪 (支持滚动窗口 + 分级暂停)
                if ret <= 0:
                    loss_history.append(i)
                    # v6.2: 连亏积分 (亏+0.7, 赢-1.2)
                    loss_score += 0.7
                    # 滚动窗口
                    if risk.rolling_loss_window > 0:
                        cutoff = i - risk.rolling_loss_window
                        recent = [li for li in loss_history if li >= cutoff]
                        consecutive_losses = len(recent)
                    else:
                        consecutive_losses += 1
                    # v6.1: 硬暂停触发 (v6.2 积分模式下不触发)
                    if not risk.use_loss_scoring and risk.max_consecutive_losses > 0 and consecutive_losses >= risk.max_consecutive_losses:
                        pause_strike += 1
                        pause_days = risk.get_pause_days(pause_strike)
                        pause_until = i + pause_days
                        loss_history.clear()
                        consecutive_losses = 0
                else:
                    # v6.2: 盈利降低积分 (赢-1.2 快于 亏+0.7)
                    loss_score = max(0, loss_score - 1.2)
                    if risk.rolling_loss_window > 0:
                        cutoff = i - risk.rolling_loss_window
                        recent = [li for li in loss_history if li >= cutoff]
                        consecutive_losses = len(recent)
                    else:
                        consecutive_losses = 0
                    pause_strike = 0

                shares = 0
                entry_price = 0
                buy_date = None

        else:
            # ── 空仓中 ──
            if raw_buy.iloc[i] and cash > 0:
                # L2: 连亏暂停 — 冷却期内不买入 (v6.2: 被连亏积分替代时不生效)
                if not risk.use_loss_scoring and pause_until > 0 and i < pause_until:
                    continue

                # v6.2: 连亏积分过高→暂停 (阈值放宽到10, 正常由仓位缩放处理)
                if risk.use_loss_scoring and loss_score >= 10.0:
                    continue

                # 波动率过滤
                if vol_filter and vol_ok is not None and not vol_ok.iloc[i]:
                    continue

                # MA择时：价格在均线下方 → 空仓
                if ma_timing is not None and not pd.isna(ma_timing.iloc[i]):
                    if today_close < ma_timing.iloc[i]:
                        continue

                # 估值择时：高估区 → 空仓
                if val_filter is not None and i < len(val_filter):
                    if not val_filter.iloc[i]:
                        continue

                # 波动率仓位控制: 只投入 pos_pct 比例资金
                invest_pct = 1.0
                if position_sizer is not None and i < len(position_sizer):
                    invest_pct = position_sizer.iloc[i]
                    if pd.isna(invest_pct):
                        invest_pct = 1.0

                # LAM 仓位调节 (v6.0)
                if risk_config and risk_config.lam_sizing:
                    lam_mult = risk_config.get_lam_multiplier()
                    invest_pct *= lam_mult

                # RQA 风险防御 (v6.0): RED 级别强制减半
                if risk_config and risk_config.rqa_risk_enabled and risk_config.rqa_risk_level == "RED":
                    invest_pct *= 0.5

                # v6.2: 净值回撤硬熔断
                if risk.use_position_sizing:
                    equity_dd = max(0, (portfolio_peak - equity.iloc[i]) / portfolio_peak) if portfolio_peak > 0 else 0
                    if equity_dd >= 0.25:
                        continue

                # v6.2: 仓位缩放 (连亏积分 + 波动率)
                if risk.use_position_sizing:
                    recent_vol = 0.0
                    if risk.use_vol_sizing and i >= 22:
                        recent_rets = prices.iloc[max(1, i-20):i].pct_change().dropna()
                        if len(recent_rets) > 5:
                            recent_vol = recent_rets.std() * np.sqrt(252)
                    pos_mult = risk.get_position_multiplier(
                        floating_dd=0, loss_score=loss_score,
                        current_vol=recent_vol)
                    invest_pct *= pos_mult
                    if invest_pct <= 0:
                        continue

                # 买入时扣除成本
                invest_cash = cash * invest_pct
                buy_price_net = today_close + cost.buy_cost(today_close)
                shares = invest_cash / buy_price_net
                cash = cash - invest_cash  # 保留未投资部分
                entry_price = buy_price_net
                buy_date = today_date
                buy_index = i
                highest_since_entry = today_close
                last_new_high_index = i
                # cash already deducted above (invest_cash), keep remainder

        equity.iloc[i] = cash + shares * today_close
        # v6.2: 跟踪组合净值峰值
        if equity.iloc[i] > portfolio_peak:
            portfolio_peak = equity.iloc[i]

    # ── 期末强制清仓 ──
    if shares > 0:
        final_price = prices.iloc[-1]
        final_price_net = final_price - cost.sell_cost(final_price)
        cash += shares * final_price_net
        ret = (final_price_net - entry_price) / entry_price
        hold_days = max(1, _days_between(buy_date, prices.index[-1]))
        trades.append(Trade(
            buy_date=_fmt_date(buy_date or prices.index[-1]),
            buy_price=round(entry_price, 4),
            sell_date=_fmt_date(prices.index[-1]),
            sell_price=round(final_price, 4),
            return_pct=round(ret, 6),
            hold_days=hold_days,
        ))

    # ═══════════════════════════════════════════════════════════
    # 绩效计算
    # ═══════════════════════════════════════════════════════════
    final_value = cash
    total_return = (final_value - initial_capital) / initial_capital
    years = max(len(prices) / 252, 0.5)
    cagr = (1 + total_return) ** (1 / years) - 1

    # 最大回撤
    peak = equity.iloc[0]
    max_dd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    # 胜率
    num_trades = len(trades)
    wins = sum(1 for t in trades if t.return_pct > 0)
    win_rate = wins / max(num_trades, 1)

    # 日收益率序列
    daily_returns = equity.pct_change().dropna() if len(equity) > 2 else pd.Series(dtype=float)

    # ── 夏普比率 ──
    sharpe = 0.0
    if len(daily_returns) > 0 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() - risk_free_rate / 252) / daily_returns.std() * np.sqrt(252)

    # ── Calmar 比率 = CAGR / max_drawdown ──
    calmar = round(cagr / max_dd, 4) if max_dd > 0 else 0.0

    # ── Sortino 比率 = (年化收益 - 无风险) / 下行标准差 ──
    sortino = 0.0
    if len(daily_returns) > 0:
        downside = daily_returns[daily_returns < 0]
        if len(downside) > 1 and downside.std() > 0:
            sortino = (daily_returns.mean() - risk_free_rate / 252) / downside.std() * np.sqrt(252)

    # ── Profit Factor = 总盈利 / 总亏损 ──
    profit_factor = 0.0
    if trades:
        total_profit = sum(t.return_pct for t in trades if t.return_pct > 0)
        total_loss = abs(sum(t.return_pct for t in trades if t.return_pct < 0))
        profit_factor = round(total_profit / total_loss, 4) if total_loss > 0 else (99.0 if total_profit > 0 else 0.0)

    # 买入持有基准
    buy_hold = (prices.iloc[-1] - prices.iloc[0]) / prices.iloc[0]

    return BacktestResult(
        index_name=index_name,
        buy_strategy=buy_signal_func.__name__,
        buy_params=buy_params,
        sell_strategy=sell_name,
        sell_params=sell_params,
        total_return=round(total_return, 6),
        cagr=round(cagr, 6),
        max_drawdown=round(max_dd, 6),
        win_rate=round(win_rate, 6),
        num_trades=num_trades,
        sharpe=round(sharpe, 4),
        calmar=calmar,
        sortino=round(sortino, 4),
        profit_factor=profit_factor,
        buy_hold_return=round(buy_hold, 6),
        trades=trades,
        equity_curve=equity.tolist(),
    )


# ═══════════════════════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════════════════════

def _days_between(d1, d2) -> int:
    try:
        return abs((pd.Timestamp(d2) - pd.Timestamp(d1)).days)
    except Exception:
        return 1


# v8.3: 交易日历 — 替代 pd.DateOffset 避免节假日失效
def _get_trading_dates(prices: "pd.Series"):
    """从价格索引提取交易日列表"""
    return list(prices.index)


def _add_trading_days(date, n: int, prices: "pd.Series"):
    """日期 + N 个交易日"""
    dates = prices.index
    try:
        pos = dates.get_loc(date)
    except KeyError:
        pos = dates.searchsorted(date)
    target = min(pos + n, len(dates) - 1)
    return dates[target]


def _trading_days_between(d1, d2, prices: "pd.Series") -> int:
    """两个日期间隔多少个交易日"""
    dates = prices.index
    try:
        p1 = dates.get_loc(d1) if hasattr(d1, 'date') else dates.searchsorted(pd.Timestamp(d1))
        p2 = dates.get_loc(d2) if hasattr(d2, 'date') else dates.searchsorted(pd.Timestamp(d2))
    except Exception:
        return 30
    return max(1, abs(p2 - p1))


# v8.6: 清算危机检测 (中证1000)
def is_liquidation_crisis(prices: "pd.Series", i: int) -> bool:
    """5日跌超8% 或 波动率>50% → 禁止买入"""
    if i < 22:
        return False
    ret5 = (prices.iloc[i] - prices.iloc[i-5]) / prices.iloc[i-5]
    if ret5 <= -0.08:
        return True
    rets = prices.pct_change().iloc[max(1,i-20):i+1].dropna()
    if len(rets) > 5:
        vol = rets.std() * np.sqrt(252)
        if vol > 0.50:
            return True
    return False


# v8.3: ADX 趋势强度
def compute_adx(prices: "pd.Series", period: int = 14) -> "pd.Series":
    """计算 ADX (Average Directional Index), 衡量趋势强度"""
    high = prices; low = prices; close = prices
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > 0) & (up > down), 0.0)
    minus_dm = down.where((down > 0) & (down > up), 0.0)

    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 0.0001)
    adx = dx.rolling(period).mean()
    return adx


def _fmt_date(d) -> str:
    if hasattr(d, "strftime"):
        return d.strftime("%Y-%m-%d")
    return str(d)[:10]


def _empty_result(index_name: str, buy_params: dict, sell_params: dict,
                  capital: float) -> BacktestResult:
    return BacktestResult(
        index_name=index_name,
        buy_strategy="", buy_params=buy_params,
        sell_strategy="", sell_params=sell_params,
        total_return=0, cagr=0, max_drawdown=0,
        win_rate=0, num_trades=0, sharpe=0,
        calmar=0, sortino=0, profit_factor=0,
        buy_hold_return=0,
    )


# ═══════════════════════════════════════════════════════════════
# 集成策略回测 (v3.0)
# ═══════════════════════════════════════════════════════════════

@dataclass
class EnsembleConfig:
    """集成策略配置 — 一个策略组合的完整定义"""
    buy_func: Callable
    buy_params: dict
    sell_func: Callable
    sell_params: dict
    weight: float = 1.0  # 资金权重
    name: str = ""


@dataclass
class EnsembleResult:
    """集成策略回测结果"""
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
    sub_results: list[BacktestResult] = field(default_factory=list)
    sub_equities: dict[str, list[float]] = field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.index_name} | Ensemble({len(self.sub_results)} strategies)\n"
            f"  总收益={self.total_return:+.2%}  年化={self.cagr:+.2%}  "
            f"最大回撤={self.max_drawdown:.2%}  "
            f"夏普={self.sharpe:.2f}  Calmar={self.calmar:.2f}"
        )


def run_ensemble_backtest(
    prices: pd.Series,
    index_name: str,
    strategies: list[EnsembleConfig],
    initial_capital: float = 100_000.0,
    risk_free_rate: float = 0.02,
    cost_config: Optional[CostConfig] = None,
) -> EnsembleResult:
    """
    集成策略回测 — 多策略分仓并行交易。

    每个策略按 weight 分配初始资金，独立运行买卖逻辑。
    每日汇总所有子策略的净值得到总净值曲线。

    参数:
        strategies: 策略配置列表，weight 总和应 = 1.0
    """
    n = len(prices)
    if n < 3 or not strategies:
        return EnsembleResult(
            index_name=index_name, total_return=0, cagr=0,
            max_drawdown=0, sharpe=0, calmar=0, sortino=0,
            win_rate=0, num_trades=0, profit_factor=0, buy_hold_return=0,
        )

    cost = cost_config or CostConfig(enabled=False)
    total_weight = sum(s.weight for s in strategies)

    # ── 每个子策略独立运行 ──
    sub_equities = {}       # strategy_name → equity Series
    sub_results = []
    total_trades = 0
    total_wins = 0

    for si, strat in enumerate(strategies):
        sub_capital = initial_capital * (strat.weight / total_weight)
        sub_eq = pd.Series(sub_capital, index=prices.index, dtype=float)

        sell_name = strat.sell_func.__name__
        raw_buy = strat.buy_func(prices, **strat.buy_params)

        cash = sub_capital
        shares = 0.0
        entry_price = 0.0
        buy_date = None
        highest_since_entry = 0.0
        buy_index = 0
        last_new_high_index = 0

        for i in range(1, n):
            prev_close = prices.iloc[i - 1]
            today_close = prices.iloc[i]
            today_date = prices.index[i]

            if shares > 0:
                if today_close > highest_since_entry:
                    last_new_high_index = i
                highest_since_entry = max(highest_since_entry, today_close)

                do_sell = check_sell(
                    sell_name, prices, i, entry_price, prev_close, today_close,
                    highest_since_entry, buy_index, last_new_high_index,
                    **strat.sell_params,
                )
                if do_sell:
                    sell_price_net = today_close - cost.sell_cost(today_close)
                    cash += shares * sell_price_net
                    ret = (sell_price_net - entry_price) / entry_price
                    total_trades += 1
                    if ret > 0:
                        total_wins += 1
                    shares = 0
                    entry_price = 0
                    buy_date = None
            else:
                if raw_buy.iloc[i] and cash > 0:
                    buy_price_net = today_close + cost.buy_cost(today_close)
                    shares = cash / buy_price_net
                    entry_price = buy_price_net
                    buy_date = today_date
                    buy_index = i
                    highest_since_entry = today_close
                    last_new_high_index = i

            sub_eq.iloc[i] = cash + shares * today_close

        # 期末清仓
        if shares > 0:
            final_price_net = prices.iloc[-1] - cost.sell_cost(prices.iloc[-1])
            cash = shares * final_price_net
            ret = (final_price_net - entry_price) / entry_price
            total_trades += 1
            if ret > 0:
                total_wins += 1

        sub_eq.iloc[-1] = cash
        name = strat.name or f"strategy_{si}"
        sub_equities[name] = sub_eq.tolist()

    # ── 汇总总净值 = 各子策略净值之和 ──
    total_equity = pd.Series(0.0, index=prices.index, dtype=float)
    for name, eq_list in sub_equities.items():
        total_equity += pd.Series(eq_list, index=prices.index, dtype=float)

    # ── 绩效计算 ──
    final_value = total_equity.iloc[-1]
    total_return = (final_value - initial_capital) / initial_capital
    years = max(len(prices) / 252, 0.5)
    cagr = (1 + total_return) ** (1 / years) - 1

    peak = total_equity.iloc[0]
    max_dd = 0.0
    for v in total_equity:
        peak = max(peak, v)
        dd = (peak - v) / peak if peak > 0 else 0
        max_dd = max(max_dd, dd)

    win_rate = total_wins / max(total_trades, 1)

    daily_returns = total_equity.pct_change().dropna()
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

    return EnsembleResult(
        index_name=index_name,
        total_return=round(total_return, 6),
        cagr=round(cagr, 6),
        max_drawdown=round(max_dd, 6),
        sharpe=round(sharpe, 4),
        calmar=calmar,
        sortino=round(sortino, 4),
        win_rate=round(win_rate, 6),
        num_trades=total_trades,
        profit_factor=profit_factor,
        buy_hold_return=round(buy_hold, 6),
        equity_curve=total_equity.tolist(),
        sub_equities=sub_equities,
    )
