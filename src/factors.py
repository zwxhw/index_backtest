"""
正交信号因子 (v6.2 W2) — 与价格信号低相关的新维度

VR (量比): 缩量=底部确认, 放量=顶部预警
低波稳定性: 波动率收缩=趋势蓄力, 扩张=风险
炸板率: 市场情绪温度计, >35% 不开新仓
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / 'data'

# ═══════════════════════════════════════════════
# 1. VR 量比因子
# ═══════════════════════════════════════════════

def load_volume() -> pd.DataFrame:
    """加载三指数成交量数据"""
    path = DATA_DIR / 'index_volume.csv'
    if not path.exists():
        raise FileNotFoundError(f'{path} 不存在, 先运行 collector')
    return pd.read_csv(path, index_col=0, parse_dates=True)


def compute_vr(volume: pd.Series, period: int = 20) -> pd.Series:
    """量比 = 当日成交量 / N日均量"""
    ma_vol = volume.rolling(period).mean()
    return volume / ma_vol


def vr_oversold_filter(volume: pd.Series, period: int = 20, threshold: float = 0.5) -> pd.Series:
    """
    地量见地价: VR < 0.5 → 卖盘枯竭, 反弹在即

    返回: bool Series, True=通过(可以买), False=量能异常(观望)
    """
    vr = compute_vr(volume, period)
    # VR < 0.5: 极度缩量, 底部确认 → 可以买
    # VR > 2.0: 天量, 顶部预警 → 观望
    # VR 0.5-2.0: 正常 → 可以买
    result = pd.Series(True, index=volume.index)
    result[vr > 2.0] = False  # 天量不买
    # 缩量也是 OK 的 (底部特征)
    return result


def vr_signal(volume: pd.Series, period: int = 20) -> pd.Series:
    """
    VR 连续信号: -1=天量(卖出), 0=正常, +1=地量(买入机会)
    """
    vr = compute_vr(volume, period)
    signal = pd.Series(0, index=volume.index)
    signal[vr < 0.5] = 1   # 地量 → 底部信号
    signal[vr > 2.0] = -1  # 天量 → 顶部信号
    return signal


# ═══════════════════════════════════════════════
# 2. 低波动稳定性因子
# ═══════════════════════════════════════════════

def compute_stability(prices: pd.Series, period: int = 20, lookback: int = 252) -> pd.Series:
    """
    波动率稳定性: 当前20日波动率 / 历史1年波动率

    < 0.7: 低波动蓄力期 → 突破在即
    > 1.5: 高波动不稳定 → 观望
    """
    rets = prices.pct_change()
    vol_short = rets.rolling(period).std() * np.sqrt(252)
    vol_long = rets.rolling(lookback).std() * np.sqrt(252)
    return vol_short / vol_long


def stability_filter(prices: pd.Series, period: int = 20, max_ratio: float = 1.5) -> pd.Series:
    """
    波动率稳定过滤: 当前波动率不超过历史波动率的1.5倍

    返回: bool Series, True=稳定(可以买), False=不稳定(观望)
    """
    ratio = compute_stability(prices, period)
    return ratio <= max_ratio


def stability_signal(prices: pd.Series, period: int = 20) -> pd.Series:
    """
    稳定性信号: -1=高波(减仓), 0=正常, +1=低波蓄力(加仓)
    """
    ratio = compute_stability(prices, period)
    signal = pd.Series(0, index=prices.index)
    signal[ratio < 0.7] = 1    # 低波蓄力 → 加仓
    signal[ratio > 1.5] = -1   # 高波不稳 → 减仓
    return signal


# ═══════════════════════════════════════════════
# 3. 炸板率情绪因子
# ═══════════════════════════════════════════════

def fetch_daily_zt_data(date_str: str):
    """获取某日涨停和炸板数据"""
    try:
        import akshare as ak
        zt = ak.stock_zt_pool_em(date=date_str)
        zb = ak.stock_zt_pool_zbgc_em(date=date_str)
        return len(zt), len(zb)
    except Exception:
        return 0, 0


def compute_zt_ratio_cache(dates: list, cache_path: Path = None) -> pd.Series:
    """
    获取历史炸板率序列（带缓存）

    炸板率 = 炸板数 / (涨停数 + 炸板数)
    > 35%: 市场情绪脆弱, 不开新仓
    """
    if cache_path is None:
        cache_path = DATA_DIR / 'zt_ratio.csv'

    # 读缓存
    if cache_path.exists():
        cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        cached_dates = set(str(d.date()) for d in cached.index)
    else:
        cached = pd.DataFrame(columns=['zt_count', 'zb_count', 'ratio'])
        cached_dates = set()

    new_data = {}
    for d in dates:
        ds = str(d.date()) if hasattr(d, 'date') else str(d)[:10]
        if ds in cached_dates:
            continue
        zt_n, zb_n = fetch_daily_zt_data(ds)
        if zt_n + zb_n > 0:
            new_data[pd.Timestamp(ds)] = {
                'zt_count': zt_n, 'zb_count': zb_n,
                'ratio': zb_n / (zt_n + zb_n)
            }

    if new_data:
        new_df = pd.DataFrame.from_dict(new_data, orient='index')
        cached = pd.concat([cached, new_df])
        cached = cached[~cached.index.duplicated(keep='last')]
        cached.sort_index(inplace=True)
        cached.to_csv(cache_path)

    return cached['ratio'] if 'ratio' in cached.columns else pd.Series(dtype=float)


def zt_ratio_filter(ratio_series: pd.Series, threshold: float = 0.35) -> pd.Series:
    """
    炸板率过滤: >35% → False (不开仓)

    返回: bool Series, True=可以交易, False=暂停
    """
    result = pd.Series(True, index=ratio_series.index)
    result[ratio_series > threshold] = False
    return result


# ═══════════════════════════════════════════════
# 4. 综合因子评分 (用于仓位调整)
# ═══════════════════════════════════════════════

def composite_factor_score(prices: pd.Series, volume: pd.Series,
                            zt_ratio: pd.Series = None) -> pd.DataFrame:
    """
    计算综合因子评分表

    返回 DataFrame, 包含:
      vr_score: -1/0/+1
      stability_score: -1/0/+1
      zt_ok: True/False
      composite: 综合仓位系数 (0~1.5)
    """
    result = pd.DataFrame(index=prices.index)

    # VR
    result['vr_score'] = vr_signal(volume)
    result['vr_ok'] = vr_oversold_filter(volume)

    # 稳定性
    result['stability_score'] = stability_signal(prices)
    result['stability_ok'] = stability_filter(prices)

    # 炸板率
    if zt_ratio is not None:
        result['zt_ok'] = zt_ratio_filter(zt_ratio)
    else:
        result['zt_ok'] = True

    # 综合: 三个过滤器 AND
    result['all_ok'] = result['vr_ok'] & result['stability_ok'] & result['zt_ok']

    # 综合仓位系数: 基础1.0 ± VR ± 稳定性
    result['position_adj'] = 1.0 + result['vr_score'] * 0.15 + result['stability_score'] * 0.15
    result['position_adj'] = result['position_adj'].clip(0.5, 1.5)

    # 任何一个过滤器不通过 → 仓位系数减半
    result.loc[~result['all_ok'], 'position_adj'] *= 0.5

    return result
