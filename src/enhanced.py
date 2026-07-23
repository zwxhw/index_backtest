"""
增强策略引擎 (v6.3 W3) — 多时间框架 + 参数条件化 + 多原因退出

A. 参数条件化: 同一策略在不同市场状态下使用不同参数
B. 多时间框架: 日线信号 + 周线趋势确认
C. 多原因退出: 止盈/止损/滞涨/时间 + 状态条件化阈值
"""
import pandas as pd
import numpy as np

STATE_CN = {'bull': '牛市', 'bear': '熊市', 'sideways': '震荡'}


# ═══════════════════════════════════════════════
# A. 状态参数条件化
# ═══════════════════════════════════════════════

CONDITIONAL_PARAMS = {
    'buy_consecutive_decline': {
        # 牛市: 连跌5天+3%跌幅才买 (等深回调)
        # 熊市: 连跌2天就买 (快进快出抓反弹)
        # 震荡: 连跌3天 (折中)
        'bull':      {'days': 5},
        'bear':      {'days': 2},
        'sideways':  {'days': 3},
    },
    'buy_sharp_drop': {
        'bull':      {'days': 5, 'pct': 0.08},   # 等深跌
        'bear':      {'days': 3, 'pct': 0.05},   # 快抓反弹
        'sideways':  {'days': 5, 'pct': 0.05},
    },
    'buy_n_day_high': {
        'bull':      {'days': 20},   # 牛市突破确认短
        'bear':      {'days': 60},   # 熊市突破需要更长时间确认
        'sideways':  {'days': 40},
    },
    'buy_rsi_oversold': {
        'bull':      {'threshold': 25},   # 等更深超卖
        'bear':      {'threshold': 35},   # 熊市本身就弱, 放宽
        'sideways':  {'threshold': 30},
    },
}

CONDITIONAL_PARAMS_SELL = {
    'sell_gain_pct': {
        # 牛市: 止盈设高(15%), 不要错过趋势
        # 熊市: 止盈设低(5%), 见好就收
        # 震荡: 止盈设中(8%)
        'bull':      {'pct': 0.15},
        'bear':      {'pct': 0.05},
        'sideways':  {'pct': 0.08},
    },
    'sell_trailing_stop': {
        'bull':      {'pct': 0.08},   # 牛市给趋势空间
        'bear':      {'pct': 0.03},   # 熊市紧止损
        'sideways':  {'pct': 0.05},
    },
    'sell_no_new_high': {
        'bull':      {'hold_days': 5, 'stale_days': 10},  # 牛市给更长时间
        'bear':      {'hold_days': 3, 'stale_days': 3},   # 熊市快跑
        'sideways':  {'hold_days': 5, 'stale_days': 5},
    },
    'sell_hold_days': {
        'bull':      {'days': 20},   # 牛市可以拿久
        'bear':      {'days': 5},    # 熊市快跑
        'sideways':  {'days': 10},
    },
}


def get_conditional_params(func_name: str, state: str, default_params: dict) -> dict:
    """获取某状态下某函数的条件化参数, 兜底到默认值"""
    table = CONDITIONAL_PARAMS.get(func_name, {})
    sell_table = CONDITIONAL_PARAMS_SELL.get(func_name, {})
    table = {**table, **sell_table}
    return table.get(state, default_params)


# ═══════════════════════════════════════════════
# B. 多时间框架确认
# ═══════════════════════════════════════════════

def compute_weekly_trend(prices: pd.Series, ma_period: int = 10) -> pd.Series:
    """
    周线趋势: 周收盘 > MA(周线, 10) → 上升趋势
    日频输出, 每周最后一个交易日更新
    """
    weekly = prices.resample('W').last()
    weekly_ma = weekly.rolling(ma_period).mean()
    weekly_trend = (weekly > weekly_ma).astype(int)
    # 回填到日频 (前向填充)
    daily_trend = weekly_trend.reindex(prices.index, method='ffill').fillna(0)
    return daily_trend


def weekly_trend_filter(prices: pd.Series, ma_period: int = 10) -> pd.Series:
    """
    周线趋势过滤: True=周线上升(允许做多), False=周线下降(禁止做多)

    逻辑: 日线信号出现时, 必须周线也在上升趋势才执行
    这能过滤掉大部分逆势假信号
    """
    trend = compute_weekly_trend(prices, ma_period)
    return trend == 1


# ═══════════════════════════════════════════════
# 0a. 逻辑驱动预设 (非数据挖掘, 基于经济学逻辑)
# ═══════════════════════════════════════════════

LOGIC_PRESETS = {
    '沪深300': {
        # 大盘蓝筹: 趋势性强, 牛市跟趋势, 熊市快进快出
        'bull':     ('buy_n_day_high',     {'days': 40}, 'sell_trailing_stop', {'pct': 0.08}),
        'bear':     ('buy_sharp_drop',      {'days': 3, 'pct': 0.08}, 'sell_gain_pct', {'pct': 0.05}),
        'sideways': ('buy_consecutive_decline', {'days': 3}, 'sell_no_new_high', {'hold_days': 5, 'stale_days': 5}),
    },
    '中证500': {
        # 中盘: 平衡
        'bull':     ('buy_n_day_high',     {'days': 40}, 'sell_trailing_stop', {'pct': 0.08}),
        'bear':     ('buy_consecutive_decline', {'days': 2}, 'sell_gain_pct', {'pct': 0.05}),
        'sideways': ('buy_consecutive_decline', {'days': 3}, 'sell_no_new_high', {'hold_days': 5, 'stale_days': 5}),
    },
    '中证1000': {
        # 小盘: 高波动, 牛市用小突破确认, 熊市快抄底
        'bull':     ('buy_n_day_high',     {'days': 30}, 'sell_trailing_stop', {'pct': 0.10}),
        'bear':     ('buy_consecutive_decline', {'days': 2}, 'sell_gain_pct', {'pct': 0.05}),
        'sideways': ('buy_consecutive_decline', {'days': 3}, 'sell_no_new_high', {'hold_days': 3, 'stale_days': 3}),
    },
}


# ═══════════════════════════════════════════════
# 0b. 多原因退出 (可注册为 sell 策略)
# ═══════════════════════════════════════════════

# 需要在策略函数中访问的全局状态
_exit_volume = None  # 成交量 Series, 由外部设置


def set_exit_volume(vol: pd.Series):
    global _exit_volume
    _exit_volume = vol


def sell_multi_reason(prices: pd.Series, **params) -> pd.Series:
    """
    多原因退出作为卖出信号生成器。

    注意: 这是一个"始终返回0"的信号生成器 — 实际退出决策由
    check_multi_reason_exit() 在交易循环中完成。
    这里返回全0, 让引擎的卖出判断走 multi_reason 逻辑。
    """
    return pd.Series(0, index=prices.index, dtype=int)


# ═══════════════════════════════════════════════
# C. 多原因退出融合
# ═══════════════════════════════════════════════

EXIT_REASONS = {
    'take_profit':     '止盈离场',
    'stop_loss':       '止损离场',
    'trend_broken':    '趋势破坏',
    'stale_exit':      '滞涨离场',
    'time_exit':       '时间到期',
    'vol_spike_exit':  '暴量离场',
    'regime_change':   '状态切换',
}


def compute_dynamic_exit_thresholds(state: str) -> dict:
    """根据市场状态计算动态退出阈值 (v7.0 放宽版)"""
    thresholds = {
        'bull': {
            'take_profit_pct': 0.20,     # 牛市长拿
            'trailing_stop_pct': 0.10,
            'stale_days': 20,             # 给足时间
            'max_hold_days': 60,          # 2-3个月
        },
        'bear': {
            'take_profit_pct': 0.08,     # 熊市快跑
            'trailing_stop_pct': 0.05,
            'stale_days': 5,
            'max_hold_days': 15,
        },
        'sideways': {
            'take_profit_pct': 0.12,
            'trailing_stop_pct': 0.06,
            'stale_days': 10,
            'max_hold_days': 30,
        },
    }
    return thresholds.get(state, thresholds['sideways'])


def check_multi_reason_exit(prices: pd.Series, i: int, entry_price: float,
                             buy_index: int, highest_since_entry: float,
                             last_new_high_index: int, current_state: str,
                             volume: pd.Series = None) -> tuple[bool, str]:
    """
    多原因退出检查。

    返回: (是否退出, 退出原因)
    优先级: 止损 > 趋势破坏 > 暴量 > 滞涨 > 时间 > 止盈
    """
    today_close = prices.iloc[i]
    thresholds = compute_dynamic_exit_thresholds(current_state)
    hold_days = i - buy_index

    # 1. 硬止损 (12%, 与主止损一致)
    if (entry_price - today_close) / entry_price >= 0.12:
        return True, 'stop_loss'

    # 2. 趋势破坏: 跌破 MA60 (宽趋势, 不因小回调误杀)
    if i >= 60:
        ma60 = prices.iloc[i-59:i+1].mean()
        if today_close < ma60:
            return True, 'trend_broken'

    # 3. 暴量离场: 当日成交量 > 20日均量 × 3.5 (放宽, 避免正常放量误杀)
    if volume is not None and i >= 20:
        avg_vol = volume.iloc[i-20:i].mean()
        if volume.iloc[i] > avg_vol * 3.5:
            return True, 'vol_spike_exit'

    # 4. 滞涨离场: N天内未创新高
    stale_days = thresholds['stale_days']
    if i - last_new_high_index >= stale_days:
        return True, 'stale_exit'

    # 5. 时间到期
    if hold_days >= thresholds['max_hold_days']:
        return True, 'time_exit'

    # 6. 止盈: 从最高点回撤超过跟踪止损
    take_profit_pct = thresholds['take_profit_pct']
    if (highest_since_entry - entry_price) / entry_price >= take_profit_pct:
        # 已经达到止盈目标, 用跟踪止损保护
        trailing_stop = thresholds['trailing_stop_pct']
        if (highest_since_entry - today_close) / highest_since_entry >= trailing_stop:
            return True, 'take_profit'

    return False, ''
