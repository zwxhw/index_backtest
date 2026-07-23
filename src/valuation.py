"""
估值数据与择时信号 (v5.0) — Agent 团队设计

核心理念:
  PE+PB 双分位数 + 股权风险溢价 (ERP) 过滤 → 替代 MA200 纯价格择时

数据源: akshare
  - ak.stock_index_pe_lg()   → PE (滚动市盈率)
  - ak.stock_index_pb_lg()   → PB (市净率)

择时规则:
  1. 计算 PE 和 PB 在各时间点的历史分位数（滚动窗口）
  2. PE分位 < 30% AND PB分位 < 30% → 低估区 → 允许买入
  3. PE分位 > 70% OR  PB分位 > 70% → 高估区 → 强制空仓
  4. 中间地带 → 允许交易但不加仓
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

try:
    import akshare as ak
except ImportError:
    ak = None

DATA_DIR = Path(__file__).parent.parent / "data"

# 指数代码映射
INDEX_CODE_MAP = {
    "沪深300": "沪深300",
    "中证500": "中证500",
    "中证1000": "中证1000",
}


def fetch_pe_pb(index_name: str) -> pd.DataFrame:
    """
    拉取指数 PE/PB 历史数据。

    返回 DataFrame，index 为日期，columns:
      - pe: 滚动市盈率
      - pb: 市净率
    """
    symbol = INDEX_CODE_MAP.get(index_name, index_name)

    try:
        pe_raw = ak.stock_index_pe_lg(symbol=symbol)
        pe_df = pe_raw[["日期", "滚动市盈率"]].copy()
        pe_df["日期"] = pd.to_datetime(pe_df["日期"])
        pe_df = pe_df.rename(columns={"滚动市盈率": "pe"}).set_index("日期")
    except Exception:
        pe_df = pd.DataFrame(columns=["pe"])

    try:
        pb_raw = ak.stock_index_pb_lg(symbol=symbol)
        pb_df = pb_raw[["日期", "市净率"]].copy()
        pb_df["日期"] = pd.to_datetime(pb_df["日期"])
        pb_df = pb_df.rename(columns={"市净率": "pb"}).set_index("日期")
    except Exception:
        pb_df = pd.DataFrame(columns=["pb"])

    df = pe_df.join(pb_df, how="outer").sort_index()
    return df


def load_or_fetch_valuation(index_name: str) -> pd.DataFrame:
    """加载本地缓存或拉取 PE/PB"""
    path = DATA_DIR / f"valuation_{index_name}.csv"
    if path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True, encoding="utf-8-sig")
        if "pe" in df.columns and "pb" in df.columns and len(df) > 10:
            return df

    print(f"  [valuation] 拉取 {index_name} PE/PB 数据...")
    for attempt in range(3):
        df = fetch_pe_pb(index_name)
        if not df.empty and len(df) > 10:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, encoding="utf-8-sig", float_format="%.4f")
            return df
        if attempt < 2:
            import time; time.sleep(1)
    return df


def compute_valuation_percentile(
    series: pd.Series,
    window: int = 1260,  # 5年滚动窗口 (~252*5)
) -> pd.Series:
    """
    计算每个时间点的滚动历史分位数。

    例如 window=1260 (5年): 在时间 t，看过去5年内当前值的百分位。
    分位 = 0.1 表示当前 PE 比过去5年中90%的时间都低 → 便宜。
    """
    result = pd.Series(np.nan, index=series.index)
    for i in range(window, len(series)):
        window_data = series.iloc[i - window:i]
        current = series.iloc[i]
        if len(window_data) > 0 and not pd.isna(current):
            result.iloc[i] = (window_data < current).mean()
    return result


def generate_valuation_signal(
    prices: pd.Series,
    index_name: str,
    pe_percentile_window: int = 1260,
    low_threshold: float = 0.30,
    high_threshold: float = 0.70,
    verbose: bool = False,
) -> pd.Series:
    """
    生成估值择时信号。

    返回:
      pd.Series, index 同 prices, 值:
        1  → 低估区，允许买入
        0  → 中性区，允许交易
        -1 → 高估区，强制空仓
    """
    val_df = load_or_fetch_valuation(index_name)
    if val_df.empty:
        # 无估值数据，允许所有交易
        return pd.Series(0, index=prices.index)

    # 对齐到交易日历
    pe_aligned = val_df["pe"].reindex(prices.index, method="ffill")
    pb_aligned = val_df["pb"].reindex(prices.index, method="ffill")

    # 计算滚动分位数
    pe_pct = compute_valuation_percentile(pe_aligned, window=pe_percentile_window)
    pb_pct = compute_valuation_percentile(pb_aligned, window=pe_percentile_window)

    signal = pd.Series(0, index=prices.index)

    # 低估区：PE和PB都在低位 → 可以买
    low_mask = (pe_pct < low_threshold) & (pb_pct < low_threshold)
    signal[low_mask] = 1

    # 高估区：PE或PB在高位 → 强制空仓
    high_mask = (pe_pct > high_threshold) | (pb_pct > high_threshold)
    signal[high_mask] = -1

    if verbose:
        low_days = (signal == 1).sum()
        high_days = (signal == -1).sum()
        neutral_days = (signal == 0).sum()
        total = len(signal)
        print(f"  [{index_name}] 估值择时: "
              f"低估={low_days}d({low_days/total:.0%}) "
              f"中性={neutral_days}d({neutral_days/total:.0%}) "
              f"高估={high_days}d({high_days/total:.0%})")

    return signal


def get_valuation_timing_filter(
    prices: pd.Series,
    index_name: str,
    verbose: bool = False,
) -> pd.Series:
    """
    便捷函数：返回布尔 Series —— True=允许买入, False=强制空仓。

    用于在 backtest 中作为额外的买入条件。
    """
    signal = generate_valuation_signal(prices, index_name, verbose=verbose)
    return signal >= 0  # 低估或中性都允许，仅高估时空仓


def current_valuation_summary() -> dict:
    """获取当前估值快照"""
    summary = {}
    for idx_name in INDEX_CODE_MAP:
        val_df = load_or_fetch_valuation(idx_name)
        if val_df.empty or len(val_df.dropna()) == 0:
            continue
        latest = val_df.dropna().iloc[-1]
        pe_now = latest.get("pe", np.nan)
        pb_now = latest.get("pb", np.nan)

        # 计算当前分位（用全部历史）
        if not pd.isna(pe_now):
            pe_hist = val_df["pe"].dropna()
            pe_pct = (pe_hist < pe_now).mean()
        else:
            pe_pct = np.nan
        if not pd.isna(pb_now):
            pb_hist = val_df["pb"].dropna()
            pb_pct = (pb_hist < pb_now).mean()
        else:
            pb_pct = np.nan

        summary[idx_name] = {
            "pe": round(pe_now, 2) if not pd.isna(pe_now) else None,
            "pb": round(pb_now, 2) if not pd.isna(pb_now) else None,
            "pe_percentile": round(pe_pct, 2) if not pd.isna(pe_pct) else None,
            "pb_percentile": round(pb_pct, 2) if not pd.isna(pb_pct) else None,
        }
    return summary


# ═══════════════════════════════════════════════════════════════
# EP 因子过滤器 (v5.2)
# ═══════════════════════════════════════════════════════════════

def get_ep_filter(prices: pd.Series, index_name: str) -> pd.Series:
    """
    EP (Earnings Price = 1/PE) 趋势过滤器。

    逻辑:
      - PE 低可能是因为价格跌了(真便宜)，也可能是因为盈利崩了(价值陷阱)
      - EP = 1/PE = 盈利收益率。EP 在涨 → 盈利在改善 → 是真便宜
      - EP 在跌 → 盈利在恶化 → PE 低是假象 → 不要买

    规则: EP > 过去1年(252日)均值 → 允许买入。否则 → 盈利恶化，不买。

    返回: 布尔 Series, True=允许买入, False=盈利恶化不买
    """
    val_df = load_or_fetch_valuation(index_name)
    if val_df.empty or 'pe' not in val_df.columns:
        return pd.Series(True, index=prices.index)

    # 对齐到交易日历
    pe_aligned = val_df['pe'].reindex(prices.index, method='ffill')

    # 计算 EP = 1/PE
    ep = 1.0 / pe_aligned.replace(0, np.nan)

    # EP 的 1 年均线 — EP 高于均线 = 盈利在改善
    ep_ma = ep.rolling(window=252, min_periods=60).mean()

    # EP > 均线 → 盈利改善中 → 允许买入
    return ep > ep_ma


def get_pe_percentile_position(prices: pd.Series, index_name: str) -> pd.Series:
    """
    PE 分位数仓位缩放 (v8.2) — 替代二元 EP 过滤。

    逻辑: PE 分位数越低 → 越便宜 → 仓位越大。用连续缩放替代二元阻断。

    映射:
      PE <20%分位 → 100%仓位 (极度低估)
      PE 20-40%   → 80%
      PE 40-60%   → 60% (正常)
      PE 60-80%   → 40%
      PE >80%     → 20% (高估, 但不清仓)

    返回: 仓位乘数 [0.2, 1.0], 同 prices.index
    """
    val_df = load_or_fetch_valuation(index_name)
    if val_df.empty or 'pe' not in val_df.columns:
        return pd.Series(1.0, index=prices.index)

    pe_aligned = val_df['pe'].reindex(prices.index, method='ffill')

    # 滚动 5 年 (1260 日) 分位数
    pe_pct = pe_aligned.rolling(window=1260, min_periods=252).rank(pct=True)

    # 分位数 → 仓位映射
    def map_position(pct):
        if pd.isna(pct):
            return 1.0
        if pct <= 0.1:   return 1.2   # 极度低估→超配
        elif pct <= 0.3: return 1.0
        elif pct <= 0.5: return 0.7
        elif pct <= 0.7: return 0.4
        elif pct <= 0.9: return 0.15  # 高估→极轻仓
        else:            return 0.05  # 极度高估→几乎清仓

    position = pe_pct.apply(map_position)

    # MA200 趋势系数: 价格 < MA200 → 仓位 ×0.5
    ma200 = prices.rolling(200, min_periods=60).mean()
    trend_mult = pd.Series(1.0, index=prices.index)
    trend_mult[prices < ma200] = 0.5

    return (position * trend_mult).clip(0, 1.0)


# ═══════════════════════════════════════════════════════════════
# v5.3 新因子: 量比 / 情绪反转 / 波动率择时
# ═══════════════════════════════════════════════════════════════

def get_volume_filter(
    df: "pd.DataFrame", index_name: str, vol_window: int = 20, vol_ratio: float = 1.5
) -> "pd.Series":
    """
    量比过滤器 — 放量下跌不抄底。

    逻辑: 今日成交量 > 20日均量的 vol_ratio 倍 → 恐慌性抛售 → 不买。
          缩量下跌才是真正的底部。

    akshare 的指数日线数据不含成交量。用涨跌幅的绝对值作为代理:
      今日涨跌幅绝对值 > 20日平均涨跌幅的 vol_ratio 倍 → 异常波动 → 不买。

    返回: True=允许买入, False=放量恐慌不买
    """
    prices = df[index_name].dropna()
    if len(prices) < vol_window + 1:
        return pd.Series(True, index=prices.index)

    returns_abs = prices.pct_change().abs()
    avg_vol = returns_abs.rolling(window=vol_window).mean()
    return returns_abs < avg_vol * vol_ratio


def get_panic_reversal_signal(
    df: "pd.DataFrame", index_name: str, drop_days: int = 3, drop_pct: float = 0.06
) -> "pd.Series":
    """
    极端情绪反转信号 — 连续暴跌后大概率反弹。

    逻辑: 过去 drop_days 个交易日累计跌幅 >= drop_pct → 恐慌顶部 →
          接下来 3 天内大概率出现技术性反弹。
          返回 True 表示"现在可以买"（刚经历过恐慌）。

    返回: True=恐慌刚发生允许抄底, False=正常状态
    """
    prices = df[index_name].dropna()
    if len(prices) < drop_days + 1:
        return pd.Series(False, index=prices.index)

    ret_n = prices.pct_change(periods=drop_days)
    panic = ret_n <= -drop_pct

    # 恐慌信号持续 3 天（给反弹窗口）
    signal = pd.Series(False, index=prices.index)
    for i in range(len(prices)):
        if panic.iloc[i]:
            for j in range(i, min(i + 3, len(prices))):
                signal.iloc[j] = True
    return signal


def get_vol_target_position(
    df: "pd.DataFrame", index_name: str, vol_window: int = 20, target_vol: float = 0.015
) -> "pd.Series":
    """
    波动率目标仓位 — 高波动时减仓。

    逻辑: 如果近期日波动率 > 目标波动率，仓位 = 目标/实际。
          波动率 3% 时仓位 = 1.5%/3% = 50%——只买一半。

    返回: Series, 值=仓位比例(0-1), 1=全仓, 0.5=半仓
    """
    prices = df[index_name].dropna()
    if len(prices) < vol_window + 1:
        return pd.Series(1.0, index=prices.index)

    returns = prices.pct_change()
    realized_vol = returns.rolling(window=vol_window).std() * np.sqrt(252)
    position = target_vol / realized_vol.replace(0, np.nan)
    return position.clip(0, 1.0).fillna(1.0)
