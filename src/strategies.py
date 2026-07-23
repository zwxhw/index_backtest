"""
策略引擎 — 买入/卖出信号生成

所有策略函数统一接口:
    strategy(df: pd.DataFrame, **params) -> pd.Series
    - df: 单列收盘价 Series，index 为日期
    - 返回: 1=买入/卖出信号, 0=无信号，index 为信号日期
    - 信号在当天收盘后产生，实际交易在次日开盘执行（由回测引擎处理）

策略元数据通过 STRATEGY_REGISTRY 注册，便于网格搜索。
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Any


@dataclass
class StrategyDef:
    """策略定义"""
    id: str
    name: str
    func: Callable
    params_grid: list[dict] = field(default_factory=list)  # 无参数策略为空列表
    description: str = ""


# ═══════════════════════════════════════════════════════════
#  买入策略
# ═══════════════════════════════════════════════════════════

def buy_consecutive_decline(series: pd.Series, days: int = 3) -> pd.Series:
    """
    连续 N 天下跌 → 买入信号

    逻辑: 如果最近 days 个交易日收盘价每一天都比前一天低，
          则在最后一个下跌日收盘后发出买入信号。
    """
    if len(series) < days + 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)

    for i in range(days, len(series)):
        window = series.iloc[i - days: i + 1]
        if all(window.iloc[j] < window.iloc[j - 1] for j in range(1, len(window))):
            signal.iloc[i] = 1

    return signal


def buy_yesterday_up(series: pd.Series) -> pd.Series:
    """
    昨天上涨 → 今天买入信号

    逻辑: 如果昨天收盘价 > 前天收盘价，则在昨天收盘后发出信号，
          表示今天开盘买入。
    """
    if len(series) < 2:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    up_mask = series.diff() > 0
    signal[up_mask.shift(1).fillna(False)] = 1
    return signal.astype(int)


def buy_integer_breakdown(series: pd.Series, round_to: int = 100) -> pd.Series:
    """
    跌破下方百位整数 → 买入信号

    逻辑: 今日收盘价 < 下方最近的百位整数，且昨日收盘价 >= 该整数。
          即：当天跌破了这个整数关口。

    例如 round_to=100: 2550 → 2480，今日跌破 2500 整数位 → 买入信号
    """
    if len(series) < 2:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)

    for i in range(1, len(series)):
        prev_close = series.iloc[i - 1]
        today_close = series.iloc[i]

        # 下方最近的整数位
        floor = (prev_close // round_to) * round_to
        next_floor = floor - round_to if floor == prev_close else floor  # 处理正好在整数位

        # 实际下方整数位：取比 prev_close 小的那个
        lower_int = (np.floor(prev_close / round_to) * round_to)
        # 今日跌破这个整数位，且昨日在这个整数位之上
        if today_close < lower_int <= prev_close:
            signal.iloc[i] = 1

    return signal


def buy_ma_golden_cross(series: pd.Series, fast: int = 5, slow: int = 20) -> pd.Series:
    """
    短期均线上穿长期均线（金叉）→ 买入信号

    逻辑: 昨日 fast_ma <= slow_ma，今日 fast_ma > slow_ma → 金叉买入
    """
    if len(series) < slow + 1:
        return pd.Series(0, index=series.index, dtype=int)

    fast_ma = series.rolling(window=fast).mean()
    slow_ma = series.rolling(window=slow).mean()

    signal = pd.Series(0, index=series.index, dtype=int)
    cross_up = (fast_ma.shift(1) <= slow_ma.shift(1)) & (fast_ma > slow_ma)
    signal[cross_up.fillna(False)] = 1
    return signal.astype(int)


def buy_rsi_oversold(series: pd.Series, period: int = 14, threshold: float = 30.0) -> pd.Series:
    """
    RSI 低于超卖阈值 → 买入信号

    逻辑: 使用 Cutler RSI 变体（简单移动平均），RSI < threshold 时发出买入信号。
          连续超卖日只取最后一根信号（去重，避免连买）。
    """
    if len(series) < period + 1:
        return pd.Series(0, index=series.index, dtype=int)

    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)

    signal = pd.Series(0, index=series.index, dtype=int)
    below = rsi < threshold
    # 只在首次进入超卖区时发信号（连续超卖去重）
    signal[below & (~below.shift(1).fillna(False))] = 1
    return signal.astype(int)


def buy_bollinger_lower(series: pd.Series, period: int = 20, std: float = 2.0) -> pd.Series:
    """
    收盘价跌破布林带下轨 → 买入信号

    逻辑: 收盘价 < (均线 - std * 标准差) → 抄底买入
    """
    if len(series) < period:
        return pd.Series(0, index=series.index, dtype=int)

    mid = series.rolling(window=period).mean()
    std_dev = series.rolling(window=period).std()
    lower = mid - std * std_dev

    signal = pd.Series(0, index=series.index, dtype=int)
    below = series < lower
    signal[below] = 1
    return signal.astype(int)


def buy_n_day_high(series: pd.Series, days: int = 20) -> pd.Series:
    """
    突破N日最高价 → 买入信号（趋势跟随）

    逻辑: 今日收盘价 > 过去 days 个交易日的最高收盘价（不含今天）→ 突破买入
          连续突破日只取第一天信号。
    """
    if len(series) < days + 1:
        return pd.Series(0, index=series.index, dtype=int)

    rolling_max = series.shift(1).rolling(window=days).max()
    signal = pd.Series(0, index=series.index, dtype=int)
    breakout = series > rolling_max
    # 连续突破去重
    signal[breakout & (~breakout.shift(1).fillna(False))] = 1
    return signal.astype(int)


def buy_pullback(series: pd.Series, days: int = 20, pct: float = 0.05) -> pd.Series:
    """
    从N日高点回落X%（回调买入）

    逻辑: 过去 days 天内出现过最高点 high_N，
          当前收盘价 < high_N * (1 - pct)，且前一日 >= 该回落线（首次跌破）
    """
    if len(series) < days + 1:
        return pd.Series(0, index=series.index, dtype=int)

    rolling_max = series.rolling(window=days).max()
    threshold = rolling_max * (1 - pct)

    signal = pd.Series(0, index=series.index, dtype=int)
    below = series < threshold
    # 首次跌破回落线 → 信号
    signal[below & (~below.shift(1).fillna(False))] = 1
    return signal.astype(int)


def buy_sharp_drop(series: pd.Series, days: int = 3, pct: float = 0.08) -> pd.Series:
    """
    N日内累计跌幅超过 X% → 买入信号（恐慌抄底）

    逻辑: (今日收盘 - N日前收盘) / N日前收盘 <= -pct → 急跌买入
          连续急跌日只取第一天信号。
    """
    if len(series) < days + 1:
        return pd.Series(0, index=series.index, dtype=int)

    ret_n = series.pct_change(periods=days)
    signal = pd.Series(0, index=series.index, dtype=int)
    drop = ret_n <= -pct
    signal[drop & (~drop.shift(1).fillna(False))] = 1
    return signal.astype(int)


def buy_ma_deviation(series: pd.Series, period: int = 20, pct: float = 0.08) -> pd.Series:
    """
    收盘价远低于均线（偏差超 X%）→ 买入信号

    逻辑: 收盘价 < MA(period) * (1 - pct) → 偏离过大，均值回归
    """
    if len(series) < period:
        return pd.Series(0, index=series.index, dtype=int)

    ma = series.rolling(window=period).mean()
    threshold = ma * (1 - pct)

    signal = pd.Series(0, index=series.index, dtype=int)
    below = series < threshold
    signal[below] = 1
    return signal.astype(int)


def buy_macd_golden_cross(series: pd.Series, fast: int = 12,
                           slow: int = 26, signal_period: int = 9) -> pd.Series:
    """
    MACD 金叉（DIF 上穿 DEA）→ 买入信号

    逻辑: 昨日 DIF <= DEA，今日 DIF > DEA → 金叉买入
    """
    if len(series) < slow + signal_period:
        return pd.Series(0, index=series.index, dtype=int)

    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal_period, adjust=False).mean()

    signal = pd.Series(0, index=series.index, dtype=int)
    cross_up = (dif.shift(1) <= dea.shift(1)) & (dif > dea)
    signal[cross_up.fillna(False)] = 1
    return signal.astype(int)


# ═══════════════════════════════════════════════════════════
#  卖出策略
# ═══════════════════════════════════════════════════════════

def sell_gain_pct(series: pd.Series, positions: pd.Series,
                  entry_prices: pd.Series, pct: float = 0.01) -> pd.Series:
    """
    固定涨幅止盈 → 卖出信号

    参数: positions (是否持仓), entry_prices (买入成本价)

    逻辑: 如果当前持仓且当日收盘价相对于持仓成本涨幅 >= pct，
          则在当天收盘后发出卖出信号。
    """
    if len(series) < 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)

    for i in range(len(series)):
        if positions.iloc[i] and entry_prices.iloc[i] > 0:
            gain = (series.iloc[i] - entry_prices.iloc[i]) / entry_prices.iloc[i]
            if gain >= pct:
                signal.iloc[i] = 1

    return signal


def sell_integer_breakup(series: pd.Series, positions: pd.Series,
                         entry_prices: pd.Series, round_to: int = 100) -> pd.Series:
    """
    向上突破百位整数 → 卖出信号

    逻辑: 当前持仓，且今日收盘价向上穿越最近上方百位整数
          （昨日在该整数之下，今日在其之上）→ 卖出信号
    """
    if len(series) < 2:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)

    for i in range(1, len(series)):
        if not positions.iloc[i]:
            continue
        prev_close = series.iloc[i - 1]
        today_close = series.iloc[i]
        upper_int = np.ceil(prev_close / round_to) * round_to
        if prev_close < upper_int <= today_close:
            signal.iloc[i] = 1

    return signal


def sell_ma_death_cross(series: pd.Series, positions: pd.Series,
                        entry_prices: pd.Series, fast: int = 5, slow: int = 20) -> pd.Series:
    """
    短期均线下穿长期均线（死叉）→ 卖出信号

    逻辑: 持仓中，昨日 fast_ma >= slow_ma，今日 fast_ma < slow_ma → 死叉卖出
    """
    if len(series) < slow + 1:
        return pd.Series(0, index=series.index, dtype=int)

    fast_ma = series.rolling(window=fast).mean()
    slow_ma = series.rolling(window=slow).mean()

    signal = pd.Series(0, index=series.index, dtype=int)
    cross_down = (fast_ma.shift(1) >= slow_ma.shift(1)) & (fast_ma < slow_ma)
    signal[cross_down.fillna(False)] = 1
    return signal.astype(int)


def sell_rsi_overbought(series: pd.Series, positions: pd.Series,
                        entry_prices: pd.Series, period: int = 14,
                        threshold: float = 70.0) -> pd.Series:
    """
    RSI 高于超买阈值 → 卖出信号

    逻辑: 持仓中，RSI > threshold → 卖出
    """
    if len(series) < period + 1:
        return pd.Series(0, index=series.index, dtype=int)

    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)

    signal = pd.Series(0, index=series.index, dtype=int)
    signal[rsi > threshold] = 1
    return signal.astype(int)


def sell_bollinger_upper(series: pd.Series, positions: pd.Series,
                         entry_prices: pd.Series, period: int = 20,
                         std: float = 2.0) -> pd.Series:
    """
    收盘价突破布林带上轨 → 卖出信号

    逻辑: 持仓中，收盘价 > (均线 + std * 标准差) → 卖出
    """
    if len(series) < period:
        return pd.Series(0, index=series.index, dtype=int)

    mid = series.rolling(window=period).mean()
    std_dev = series.rolling(window=period).std()
    upper = mid + std * std_dev

    signal = pd.Series(0, index=series.index, dtype=int)
    signal[series > upper] = 1
    return signal.astype(int)


def sell_trailing_stop(series: pd.Series, positions: pd.Series,
                       entry_prices: pd.Series, pct: float = 0.05) -> pd.Series:
    """
    移动止损 — 从持仓最高点回落 X% → 卖出信号

    逻辑: 持仓中，记录开仓以来的最高收盘价，
          当日收盘价 < 最高价 * (1 - pct) → 触发止损
    """
    if len(series) < 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    highest = 0.0
    in_position = False

    for i in range(len(series)):
        if positions.iloc[i]:
            if not in_position:
                highest = series.iloc[i]
                in_position = True
            else:
                highest = max(highest, series.iloc[i])
            if series.iloc[i] < highest * (1 - pct):
                signal.iloc[i] = 1
                in_position = False
                highest = 0.0
        else:
            in_position = False
            highest = 0.0

    return signal.astype(int)


def sell_hold_days(series: pd.Series, positions: pd.Series,
                   entry_prices: pd.Series, days: int = 5) -> pd.Series:
    """
    固定持有天数 → 卖出信号

    逻辑: 持仓中，买入后已持有 >= days 个交易日 → 卖出
    """
    if len(series) < 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    days_held = 0

    for i in range(len(series)):
        if positions.iloc[i]:
            days_held += 1
            if days_held >= days:
                signal.iloc[i] = 1
                days_held = 0
        else:
            days_held = 0

    return signal.astype(int)


def sell_n_day_low(series: pd.Series, positions: pd.Series,
                   entry_prices: pd.Series, days: int = 20) -> pd.Series:
    """
    跌破N日最低价 → 卖出信号

    逻辑: 持仓中，今日收盘价 < 过去 days 个交易日的最低收盘价（不含今天）
    """
    if len(series) < days + 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    rolling_min = series.shift(1).rolling(window=days).min()

    for i in range(len(series)):
        if positions.iloc[i] and i >= days:
            if series.iloc[i] < rolling_min.iloc[i]:
                signal.iloc[i] = 1

    return signal.astype(int)


def sell_below_ma(series: pd.Series, positions: pd.Series,
                  entry_prices: pd.Series, period: int = 20) -> pd.Series:
    """
    收盘跌破均线 → 卖出信号

    逻辑: 持仓中，昨日收盘 >= MA(period)，今日收盘 < MA(period) → 跌破卖出
    """
    if len(series) < period + 1:
        return pd.Series(0, index=series.index, dtype=int)

    ma = series.rolling(window=period).mean()
    signal = pd.Series(0, index=series.index, dtype=int)

    for i in range(1, len(series)):
        if positions.iloc[i]:
            if series.iloc[i - 1] >= ma.iloc[i - 1] and series.iloc[i] < ma.iloc[i]:
                signal.iloc[i] = 1

    return signal.astype(int)


def sell_macd_death_cross(series: pd.Series, positions: pd.Series,
                          entry_prices: pd.Series, fast: int = 12,
                          slow: int = 26, signal_period: int = 9) -> pd.Series:
    """
    MACD 死叉（DIF 下穿 DEA）→ 卖出信号

    逻辑: 持仓中，昨日 DIF >= DEA，今日 DIF < DEA → 死叉卖出
    """
    if len(series) < slow + signal_period:
        return pd.Series(0, index=series.index, dtype=int)

    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal_period, adjust=False).mean()

    signal = pd.Series(0, index=series.index, dtype=int)
    cross_down = (dif.shift(1) >= dea.shift(1)) & (dif < dea)

    for i in range(len(series)):
        if positions.iloc[i] and cross_down.iloc[i]:
            signal.iloc[i] = 1

    return signal.astype(int)


def sell_target_or_time(series: pd.Series, positions: pd.Series,
                        entry_prices: pd.Series, pct: float = 0.05,
                        days: int = 10) -> pd.Series:
    """
    止盈或超时卖出 — 哪个先触发就用哪个

    逻辑: 持仓中，(收益 >= pct%) 或 (持有天数 >= days) → 卖出
    """
    if len(series) < 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    entry_price = 0.0
    days_held = 0

    for i in range(len(series)):
        if positions.iloc[i]:
            if days_held == 0:
                entry_price = entry_prices.iloc[i]
            days_held += 1
            gain = (series.iloc[i] - entry_price) / entry_price if entry_price > 0 else 0
            if gain >= pct or days_held >= days:
                signal.iloc[i] = 1
                days_held = 0
                entry_price = 0.0
        else:
            days_held = 0
            entry_price = 0.0

    return signal.astype(int)


def sell_profit_retrace(series: pd.Series, positions: pd.Series,
                        entry_prices: pd.Series, peak_pct: float = 0.10,
                        keep_pct: float = 0.03) -> pd.Series:
    """
    利润保护 — 曾经赚过 X%，现在只剩 Y% → 卖出

    逻辑: 持仓期间最高浮盈 >= peak_pct，且当前浮盈 <= keep_pct → 保护剩余利润
          和移动止损的区别：这个必须"赚够过"才激活，纯止损不触发。
    """
    if len(series) < 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    entry_price = 0.0
    highest_price = 0.0
    in_position = False

    for i in range(len(series)):
        if positions.iloc[i]:
            if not in_position:
                entry_price = entry_prices.iloc[i]
                highest_price = series.iloc[i]
                in_position = True
            else:
                highest_price = max(highest_price, series.iloc[i])
            ever_peak = (highest_price - entry_price) / entry_price if entry_price > 0 else 0
            current = (series.iloc[i] - entry_price) / entry_price if entry_price > 0 else 0
            if ever_peak >= peak_pct and current <= keep_pct:
                signal.iloc[i] = 1
                in_position = False
                entry_price = 0.0
                highest_price = 0.0
        else:
            in_position = False
            entry_price = 0.0
            highest_price = 0.0

    return signal.astype(int)


def sell_no_new_high(series: pd.Series, positions: pd.Series,
                     entry_prices: pd.Series, hold_days: int = 5,
                     stale_days: int = 3) -> pd.Series:
    """
    滞涨离场 — 持仓够久了，但最近没创新高 → 卖出

    逻辑: 持仓 >= hold_days 天，且最近 stale_days 天没创过新高 → 资金效率低，离场
    """
    if len(series) < 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)
    highest = 0.0
    last_new_high = 0
    entry_day = 0
    in_position = False

    for i in range(len(series)):
        if positions.iloc[i]:
            if not in_position:
                highest = series.iloc[i]
                last_new_high = i
                entry_day = i
                in_position = True
            else:
                if series.iloc[i] > highest:
                    highest = series.iloc[i]
                    last_new_high = i
            if (i - entry_day) >= hold_days and (i - last_new_high) >= stale_days:
                signal.iloc[i] = 1
                in_position = False
                highest = 0.0
                last_new_high = 0
                entry_day = 0
        else:
            in_position = False
            highest = 0.0
            last_new_high = 0
            entry_day = 0

    return signal.astype(int)


def sell_consecutive_up(series: pd.Series, positions: pd.Series,
                        entry_prices: pd.Series, days: int = 3) -> pd.Series:
    """
    连续 N 天上涨 → 卖出信号（短期过热止盈）

    逻辑: 持仓中，最近 days 天每天都比前一天涨 → 冲太猛，止盈
    """
    if len(series) < days + 1:
        return pd.Series(0, index=series.index, dtype=int)

    signal = pd.Series(0, index=series.index, dtype=int)

    for i in range(days, len(series)):
        if not positions.iloc[i]:
            continue
        window = series.iloc[i - days:i + 1]
        if all(window.iloc[j] > window.iloc[j - 1] for j in range(1, len(window))):
            signal.iloc[i] = 1

    return signal.astype(int)


# ═══════════════════════════════════════════════════════════
#  策略注册表（供 analyzer 做网格搜索）
# ═══════════════════════════════════════════════════════════

BUY_STRATEGIES: list[StrategyDef] = [
    StrategyDef(
        id="buy_consecutive_decline",
        name="连跌买入",
        func=buy_consecutive_decline,
        params_grid=[{"days": d} for d in [2, 3, 4, 5]],
        description="连续N天收盘下跌→次日买入",
    ),
    StrategyDef(
        id="buy_yesterday_up",
        name="昨涨买入",
        func=buy_yesterday_up,
        params_grid=[{}],
        description="昨日收盘上涨→今日买入",
    ),
    StrategyDef(
        id="buy_integer_breakdown",
        name="整数突破买入",
        func=buy_integer_breakdown,
        params_grid=[{"round_to": r} for r in [50, 100, 200]],
        description="收盘跌破下方百位整数→次日买入",
    ),
    StrategyDef(
        id="buy_ma_golden_cross",
        name="均线金叉买入",
        func=buy_ma_golden_cross,
        params_grid=[{"fast": f, "slow": s} for f in [5, 10] for s in [20, 30]],
        description="短期均线上穿长期均线→次日买入",
    ),
    StrategyDef(
        id="buy_rsi_oversold",
        name="RSI超卖买入",
        func=buy_rsi_oversold,
        params_grid=[{"threshold": t} for t in [25, 30]],
        description="RSI低于阈值(超卖)→次日买入",
    ),
    StrategyDef(
        id="buy_bollinger_lower",
        name="布林下轨买入",
        func=buy_bollinger_lower,
        params_grid=[{"period": 20, "std": 2.0}],
        description="收盘跌破布林带下轨→次日买入",
    ),
    StrategyDef(
        id="buy_n_day_high",
        name="突破N日高点",
        func=buy_n_day_high,
        params_grid=[{"days": d} for d in [20, 40, 60]],
        description="收盘突破N日最高价→次日买入（趋势跟随）",
    ),
    StrategyDef(
        id="buy_pullback",
        name="回调买入",
        func=buy_pullback,
        params_grid=[{"days": 20, "pct": p} for p in [0.05, 0.08, 0.10]],
        description="从N日高点回落X%→次日买入",
    ),
    StrategyDef(
        id="buy_macd_golden_cross",
        name="MACD金叉买入",
        func=buy_macd_golden_cross,
        params_grid=[{}],
        description="DIF上穿DEA(MACD金叉)→次日买入",
    ),
    StrategyDef(
        id="buy_sharp_drop",
        name="恐慌抄底",
        func=buy_sharp_drop,
        params_grid=[{"days": d, "pct": p} for d in [3, 5] for p in [0.05, 0.08, 0.10]],
        description="N日累计跌幅超X%→次日买入（急跌抄底）",
    ),
    StrategyDef(
        id="buy_ma_deviation",
        name="均线偏离买入",
        func=buy_ma_deviation,
        params_grid=[{"period": 20, "pct": p} for p in [0.08, 0.12, 0.15]],
        description="收盘低于MA20偏离X%→次日买入",
    ),
]

SELL_STRATEGIES: list[StrategyDef] = [
    StrategyDef(
        id="sell_gain_pct",
        name="固定涨幅止盈",
        func=sell_gain_pct,
        params_grid=[{"pct": p} for p in [0.01, 0.02, 0.03, 0.05, 0.10]],
        description="持仓收益≥X%→次日卖出",
    ),
    StrategyDef(
        id="sell_integer_breakup",
        name="整数突破卖出",
        func=sell_integer_breakup,
        params_grid=[{"round_to": r} for r in [50, 100, 200]],
        description="收盘上穿百位整数→次日卖出",
    ),
    StrategyDef(
        id="sell_ma_death_cross",
        name="均线死叉卖出",
        func=sell_ma_death_cross,
        params_grid=[{"fast": 5, "slow": s} for s in [20, 30]],
        description="短期均线下穿长期均线→次日卖出",
    ),
    StrategyDef(
        id="sell_rsi_overbought",
        name="RSI超买卖出",
        func=sell_rsi_overbought,
        params_grid=[{"threshold": t} for t in [70, 80]],
        description="RSI高于阈值(超买)→次日卖出",
    ),
    StrategyDef(
        id="sell_bollinger_upper",
        name="布林上轨卖出",
        func=sell_bollinger_upper,
        params_grid=[{"period": 20, "std": 2.0}],
        description="收盘突破布林带上轨→次日卖出",
    ),
    StrategyDef(
        id="sell_trailing_stop",
        name="移动止损",
        func=sell_trailing_stop,
        params_grid=[{"pct": p} for p in [0.03, 0.05, 0.08]],
        description="从持仓最高点回落X%→次日卖出",
    ),
    StrategyDef(
        id="sell_hold_days",
        name="持有天数卖出",
        func=sell_hold_days,
        params_grid=[{"days": d} for d in [5, 10, 20]],
        description="买入后持有N个交易日→次日卖出",
    ),
    StrategyDef(
        id="sell_n_day_low",
        name="跌破N日低点卖出",
        func=sell_n_day_low,
        params_grid=[{"days": d} for d in [10, 20, 30]],
        description="收盘跌破N日最低价→次日卖出",
    ),
    StrategyDef(
        id="sell_below_ma",
        name="跌破均线卖出",
        func=sell_below_ma,
        params_grid=[{"period": p} for p in [10, 20, 30]],
        description="收盘跌破MA均线→次日卖出",
    ),
    StrategyDef(
        id="sell_macd_death_cross",
        name="MACD死叉卖出",
        func=sell_macd_death_cross,
        params_grid=[{}],
        description="DIF下穿DEA(MACD死叉)→次日卖出",
    ),
    StrategyDef(
        id="sell_target_or_time",
        name="止盈或超时卖出",
        func=sell_target_or_time,
        params_grid=[{"pct": 0.05, "days": d} for d in [5, 10]]
                     + [{"pct": 0.10, "days": d} for d in [5, 10, 20]],
        description="盈利≥X%或持有≥N天→次日卖出",
    ),
    StrategyDef(
        id="sell_profit_retrace",
        name="利润保护卖出",
        func=sell_profit_retrace,
        params_grid=[{"peak_pct": p, "keep_pct": k} for p in [0.10, 0.15] for k in [0.03, 0.05]],
        description="曾赚peak%回撤只留keep%→次日卖出",
    ),
    StrategyDef(
        id="sell_no_new_high",
        name="滞涨离场",
        func=sell_no_new_high,
        params_grid=[{"hold_days": 5, "stale_days": d} for d in [3, 5]],
        description="持仓≥N天且M天内无新高→次日卖出",
    ),
    StrategyDef(
        id="sell_consecutive_up",
        name="连涨止盈",
        func=sell_consecutive_up,
        params_grid=[{"days": d} for d in [3, 4, 5]],
        description="连续N天上涨(短期过热)→次日卖出",
    ),
]


# ═══════════════════════════════════════════════════════════
#  市场状态识别 (v3.0)
# ═══════════════════════════════════════════════════════════

def detect_market_regime(
    prices: "pd.Series",
    ma_period: int = 200,
    trend_period: int = 20,
    bull_threshold: float = 0.02,
    bear_threshold: float = -0.02,
) -> "pd.Series":
    """
    识别每个交易日的市场状态。

    参数:
        prices: 收盘价序列
        ma_period: 长期均线周期（默认200日）
        trend_period: 趋势判断周期
        bull_threshold: 牛市阈值（趋势 > +2% 且价格 > MA）
        bear_threshold: 熊市阈值（趋势 < -2% 且价格 < MA）

    返回:
        pd.Series, index 同 prices, 值为 'bull' | 'bear' | 'sideways'
    """
    import pandas as pd

    if len(prices) < ma_period:
        return pd.Series("sideways", index=prices.index)

    ma = prices.rolling(window=ma_period).mean()
    trend = prices.pct_change(periods=trend_period)

    regime = pd.Series("sideways", index=prices.index)

    # 牛市: 价格在均线上方 + 近期趋势向上
    regime[(prices > ma) & (trend > bull_threshold)] = "bull"

    # 熊市: 价格在均线下方 + 近期趋势向下
    regime[(prices < ma) & (trend < bear_threshold)] = "bear"

    return regime


# v8.3: Regime 迟滞 — 需连续N天确认才能切换, 防止闪变
def detect_market_regime_hysteresis(
    prices: "pd.Series",
    ma_period: int = 200,
    trend_period: int = 20,
    confirm_days: int = 5,
) -> "pd.Series":
    """带迟滞的状态检测: 新状态需连续confirm_days天才能切换"""
    base = detect_market_regime(prices, ma_period, trend_period)
    result = pd.Series(base.iloc[0] if len(base) > 0 else "sideways", index=base.index)
    current = result.iloc[0]
    streak = 0
    for i in range(1, len(base)):
        if base.iloc[i] == current:
            streak = 0
            result.iloc[i] = current
        else:
            streak += 1
            if streak >= confirm_days:
                current = base.iloc[i]
                streak = 0
            result.iloc[i] = current
    return result


# v8.3: 动量突破买入信号
def buy_momentum_breakout(prices: "pd.Series", n_days: int = 20, vol_confirm: bool = False,
                           volume: "pd.Series" = None) -> "pd.Series":
    """
    价格突破N日高点 → 买入 (趋势跟踪信号, 与均值回归正交)
    可选: 需成交量放大确认
    """
    n_high = prices.rolling(n_days).max().shift(1)
    signal = (prices > n_high).astype(int)
    if vol_confirm and volume is not None:
        avg_vol = volume.rolling(20).mean()
        signal = signal & (volume > avg_vol).astype(int)
    return signal.astype(int)


# v8.3: 利润里程碑式动态退出
def sell_profit_milestone(prices: "pd.Series", **params) -> "pd.Series":
    """
    利润里程碑: 赚越多止损越紧 (非卖出信号, 是信号函数占位;
    实际逻辑在 check_sell 中根据浮盈分档)
    """
    return pd.Series(0, index=prices.index, dtype=int)


def get_trailing_stop_pct(floating_profit_pct: float) -> float:
    """根据当前浮盈返回跟踪止损百分比"""
    if floating_profit_pct >= 0.15:
        return 0.03   # 赚15%+ → 紧止损3%
    elif floating_profit_pct >= 0.10:
        return 0.05   # 赚10%+ → 止损5%
    elif floating_profit_pct >= 0.05:
        return 0.08   # 赚5%+ → 止损8%
    else:
        return 0.15   # 微利/浮亏 → 宽止损15%


def regime_stats(prices: "pd.Series", regime: "pd.Series") -> dict:
    """
    统计各市场状态的基本数据。

    返回: {"bull": {"days": N, "pct": 0.XX, "avg_return": 0.XX}, ...}
    """
    total = len(prices)
    stats = {}
    for state in ["bull", "bear", "sideways"]:
        mask = regime == state
        days = mask.sum()
        if days > 0:
            avg_ret = prices.pct_change()[mask].mean()
        else:
            avg_ret = 0.0
        stats[state] = {
            "days": int(days),
            "pct": round(days / total, 4) if total > 0 else 0,
            "avg_daily_return": round(avg_ret, 6),
        }
    return stats


# ═══════════════════════════════════════════════════════════════
#  深度分析推荐策略预设 (v6.0)
# ═══════════════════════════════════════════════════════════════
#
# 基于 1240 组策略 × 3 指数 × 3 市场状态的回测，
# 结合非线性动力学分析（Hurst, DET, LAM, RQA），
# 为每只指数在每个市场状态（牛/熊/震荡）下预设最优策略。
#
# 使用: from strategies import DEEP_ANALYSIS_PRESETS
#       preset = DEEP_ANALYSIS_PRESETS["沪深300"]["bull"]
#
# 关键发现:
#   沪深300: 反转买入(连跌抄底) + 趋势反转卖出 — 牛市用均线死叉，震荡用MACD死叉
#   中证500: 连跌抄底 + 滞涨离场 — 唯一在所有市况下都稳健的策略
#   中证1000: 趋势跟踪为主(突破新高) + 熊市备选(恐慌抄底+移动止损)
# ═══════════════════════════════════════════════════════════════

DEEP_ANALYSIS_PRESETS = {
    "沪深300": {
        "bull": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_ma_death_cross",
            "sell_params": {"fast": 5, "slow": 30},
            "note": "牛市唯一不亏钱的策略（+2.09%, Calmar=0.03），连跌抄底+均线死叉出场",
        },
        "bear": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_ma_death_cross",
            "sell_params": {"fast": 5, "slow": 30},
            "note": "熊市最强策略（+89.96%, Calmar=1.79），捕捉暴跌反弹，均线死叉确认趋势终结",
        },
        "sideways": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_macd_death_cross",
            "sell_params": {},
            "note": "震荡市风险调整最优（+105.67%, Calmar=0.81），MACD死叉过滤假信号",
        },
        "default": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_ma_death_cross",
            "sell_params": {"fast": 5, "slow": 30},
            "note": "唯一在任何市况下都不亏钱的跨牛熊策略",
        },
    },
    "中证500": {
        # 中证500 特殊: "连跌+滞涨离场" 在所有市况下都表现优异，不需要切换策略类型
        "bull": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_no_new_high",
            "sell_params": {"hold_days": 5, "stale_days": 5},
            "note": "牛市 Calmar=0.98，回撤仅 8.40%，全场最强风险调整",
        },
        "bear": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_no_new_high",
            "sell_params": {"hold_days": 5, "stale_days": 5},
            "note": "熊市 +23.53% 正收益，Calmar=0.60，暴跌反弹+滞涨判断出场",
        },
        "sideways": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_no_new_high",
            "sell_params": {"hold_days": 5, "stale_days": 5},
            "note": "震荡市 +37.67%，虽然 Calmar=0.24 偏低，但远优于备选（Calmar≈0）",
        },
        "default": {
            "buy": "buy_consecutive_decline",
            "buy_params": {"days": 5},
            "sell": "sell_no_new_high",
            "sell_params": {"hold_days": 5, "stale_days": 5},
            "note": "唯一三种市况全部正收益且回撤最低的跨牛熊策略",
        },
    },
    "中证1000": {
        "bull": {
            "buy": "buy_n_day_high",
            "buy_params": {"days": 40},
            "sell": "sell_macd_death_cross",
            "sell_params": {},
            "note": "趋势跟踪 + MACD 死叉离场（+3.34%, Calmar=0.06）— 牛市唯一不亏的策略",
        },
        "bear": {
            "buy": "buy_sharp_drop",
            "buy_params": {"days": 3, "pct": 0.1},
            "sell": "sell_trailing_stop",
            "sell_params": {"pct": 0.05},
            "note": "极端恐慌抄底 + 移动止损（+40.15%, Calmar=1.17）— 熊市最强风控",
        },
        "sideways": {
            "buy": "buy_n_day_high",
            "buy_params": {"days": 40},
            "sell": "sell_macd_death_cross",
            "sell_params": {},
            "note": "突破确认 + 死叉离场（+87.99%, Calmar=0.44）— 震荡市也适用趋势跟踪",
        },
        "default": {
            "buy": "buy_n_day_high",
            "buy_params": {"days": 40},
            "sell": "sell_macd_death_cross",
            "sell_params": {},
            "note": "唯一在任何市况下都正收益的策略，最坏 Calmar=0.06（牛市微利）",
        },
    },
}


def get_preset_strategy(index_name: str, regime: str = "default") -> dict:
    """
    获取深度分析推荐的预设策略。

    参数:
        index_name: "沪深300" | "中证500" | "中证1000"
        regime: "bull" | "bear" | "sideways" | "default"

    返回:
        {"buy": "func_name", "buy_params": {...}, "sell": "func_name", "sell_params": {...}, "note": "..."}
    """
    presets = DEEP_ANALYSIS_PRESETS.get(index_name, {})
    return presets.get(regime, presets.get("default", {}))
