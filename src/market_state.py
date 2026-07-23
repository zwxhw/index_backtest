"""
市场状态诊断模块 (v6.0) — 基于深度分析报告的动力学指标

提供:
  - compute_lam()     → 滚动层流性 (Laminarity)
  - compute_det()     → 滚动确定性 (Determinism)
  - compute_hurst()   → Hurst 指数
  - compute_pe()      → 滚动排列熵（简化版）
  - assess_risk()     → 综合风险评估
  - get_market_state() → 一站式状态诊断

缓存策略: 每周重新计算一次（周五收盘后），其余时间读缓存。
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

OUTPUT_DIR = Path(__file__).parent.parent / "output" / "deep_analysis"
CACHE_FILE = OUTPUT_DIR / "market_state_cache.json"


# ═══════════════════════════════════════════════════════════════
#  核心算法（从 deep_analysis.py 提取，做了性能优化）
# ═══════════════════════════════════════════════════════════════

def _takens_embedding(series: np.ndarray, dim: int, tau: int) -> np.ndarray:
    """Takens 延迟坐标嵌入"""
    n = len(series) - (dim - 1) * tau
    if n < 1:
        return np.array([])
    emb = np.zeros((n, dim))
    for i in range(dim):
        emb[:, i] = series[i * tau:i * tau + n]
    return emb


def _log_returns(prices: np.ndarray) -> np.ndarray:
    return np.diff(np.log(np.maximum(prices, 1e-10)))


def compute_hurst(prices: np.ndarray, window: int = 252, max_lag: int = 60) -> float:
    """
    滚动 Hurst 指数（R/S 方法）。

    H > 0.5: 趋势持续, H ≈ 0.5: 随机游走, H < 0.5: 均值回归
    """
    n = len(prices)
    if n < 100:
        return 0.5

    # 使用最近 window 个数据点
    data = prices[-window:] if n > window else prices
    rets = _log_returns(data)
    n_data = len(rets)
    lags = range(10, min(max_lag, n_data // 3))

    rs_values = []
    for lag in lags:
        n_segments = n_data // lag
        if n_segments < 2:
            continue
        rs_list = []
        for seg in range(n_segments):
            chunk = rets[seg * lag:(seg + 1) * lag]
            if len(chunk) < 4:
                continue
            dev = chunk - np.mean(chunk)
            z = np.cumsum(dev)
            r = np.max(z) - np.min(z)
            s = np.std(chunk)
            if s > 1e-12:
                rs_list.append(r / s)
        if rs_list:
            rs_values.append(np.mean(rs_list))

    if len(rs_values) < 5:
        return 0.5

    valid_lags = list(lags)[:len(rs_values)]
    log_lags = np.log(valid_lags)
    log_rs = np.log(rs_values)
    slope = np.polyfit(log_lags, log_rs, 1)[0]
    return round(slope, 4)


def compute_pe(prices: np.ndarray, window: int = 60, order: int = 3) -> float:
    """
    滚动排列熵 — 简化版。

    0 = 完全有序（强趋势）, 1 = 完全随机
    只用最近 window 个数据点。
    """
    import math
    n = len(prices)
    data = prices[-window:] if n > window else prices
    if len(data) < order * 2:
        return 0.5

    # 对最近 window 的每日涨跌排序模式
    rets = np.diff(data) / np.maximum(np.abs(data[:-1]), 1e-10)
    patterns = []
    for i in range(len(rets) - order + 1):
        pattern = tuple(np.argsort(rets[i:i + order]))
        patterns.append(pattern)

    from collections import Counter
    counts = Counter(patterns)
    total = len(patterns)
    if total < 2:
        return 0.5
    probs = np.array(list(counts.values())) / total
    # 归一化到 [0, 1]
    max_entropy = np.log(math.factorial(order))
    entropy = -np.sum(probs * np.log(np.maximum(probs, 1e-12)))
    return round(entropy / max_entropy, 4)


def _recurrence_plot_chunk(prices: np.ndarray, dim: int = 4, tau: int = 5,
                           threshold: float = 0.15) -> np.ndarray:
    """计算局部递归图（降采样以加速）"""
    emb = _takens_embedding(prices, dim, tau)
    if len(emb) < 10:
        return np.zeros((1, 1))
    n = len(emb)
    # 降采样到最多 1500 点
    if n > 1500:
        step = n // 1500
        emb = emb[::step]
        n = len(emb)

    from scipy.spatial.distance import pdist, squareform
    dist = squareform(pdist(emb, metric='euclidean'))
    thresh = np.percentile(dist, threshold * 100)
    return (dist < thresh).astype(np.uint8)


def _rqa_metrics_from_rp(rp: np.ndarray, min_line: int = 2) -> dict:
    """从递归图提取 RQA 指标"""
    n = rp.shape[0]
    total_rec = max(np.sum(rp) - n, 1)  # 排除主对角线

    # 对角线分析
    diags = []
    for k in range(1, n):
        d = np.diag(rp, k)
        length = 0
        for v in d:
            if v:
                length += 1
            else:
                if length >= min_line:
                    diags.append(length)
                length = 0
        if length >= min_line:
            diags.append(length)

    det = sum(diags) / total_rec if total_rec > 0 else 0
    l_max = max(diags) if diags else 0
    l_mean = np.mean(diags) if diags else 0

    # 递归熵
    from collections import Counter
    if diags:
        counts = Counter(diags)
        probs = np.array(list(counts.values())) / len(diags)
        entr = -np.sum(probs * np.log(np.maximum(probs, 1e-12)))
    else:
        entr = 0.0

    # 垂直线（层流性）
    v_lines = []
    for k in range(n):
        col = rp[:, k]
        length = 0
        for v in col:
            if v:
                length += 1
            else:
                if length >= min_line:
                    v_lines.append(length)
                length = 0
        if length >= min_line:
            v_lines.append(length)

    lam = sum(v_lines) / total_rec if total_rec > 0 else 0
    tt = np.mean(v_lines) if v_lines else 0

    return {
        "DET": round(det, 4),
        "LAM": round(lam, 4),
        "L_max": l_max,
        "L_mean": round(l_mean, 1),
        "ENTR": round(entr, 4),
        "TT": round(tt, 1),
    }


def compute_rqa(prices: np.ndarray, window: int = 500,
                dim: int = 4, tau: int = 5) -> dict:
    """
    计算最新 RQA 指标（只用最近 window 天）。

    返回: {"DET": float, "LAM": float, "L_max": int, ...}
    """
    n = len(prices)
    data = prices[-window:] if n > window else prices
    if len(data) < 100:
        return {"DET": 0.5, "LAM": 0.5, "L_max": 0, "L_mean": 0, "ENTR": 0, "TT": 0}

    rp = _recurrence_plot_chunk(data, dim=dim, tau=tau, threshold=0.15)
    return _rqa_metrics_from_rp(rp)


# ═══════════════════════════════════════════════════════════════
#  风险评估
# ═══════════════════════════════════════════════════════════════

@dataclass
class RiskAssessment:
    """风险评估结果"""
    level: str  # "GREEN" | "YELLOW" | "RED"
    det_trend: str  # "rising" | "stable" | "declining"
    lam_status: str  # "extreme_stable" | "stable" | "weakening" | "breaking"
    warnings: list[str] = field(default_factory=list)
    position_multiplier: float = 1.0


def assess_risk(det_current: float, det_prev: Optional[float] = None,
                det_prev2: Optional[float] = None,
                lam_current: float = 1.0,
                lam_prev: Optional[float] = None,
                l_max: int = 0) -> RiskAssessment:
    """
    综合风险评估。

    规则（基于深度分析报告）:
      RED:   DET 连降 3 周 (>0.03 每次) 或 LAM 骤降 >0.1 或 L_max < 100
      YELLOW: DET 连降 2 周 或 LAM < 0.85 或 LAM 周降 > 0.05
      GREEN:  其余

    LAM 仓位乘数:
      >= 0.95 → 1.0 (满仓)
      >= 0.85 → 0.75
      >= 0.70 → 0.50
      < 0.70  → 0.30
    """
    warnings = []
    det_declines = 0

    if det_prev is not None:
        if det_current < det_prev - 0.01:
            det_declines += 1
        if det_prev2 is not None and det_prev < det_prev2 - 0.01:
            det_declines += 1

    # LAM 仓位乘数
    if lam_current >= 0.95:
        pos_mult = 1.0
        lam_status = "extreme_stable"
    elif lam_current >= 0.85:
        pos_mult = 0.75
        lam_status = "stable"
    elif lam_current >= 0.70:
        pos_mult = 0.50
        lam_status = "weakening"
    else:
        pos_mult = 0.30
        lam_status = "breaking"

    # 风险判定
    if det_declines >= 2:
        warnings.append(f"DET 连续下降 {det_declines} 周（当前={det_current:.3f}）")
    if lam_prev is not None and lam_current < lam_prev - 0.1:
        warnings.append(f"LAM 骤降 {lam_prev:.3f}→{lam_current:.3f}")
    if lam_prev is not None and lam_current < lam_prev - 0.05:
        warnings.append(f"LAM 周降超过 0.05（{lam_prev:.3f}→{lam_current:.3f}）")
    if l_max > 0 and l_max < 100:
        warnings.append(f"L_max={l_max} < 100 — 最长趋势结构已大幅缩减")
    if lam_current < 0.70:
        warnings.append(f"LAM={lam_current:.3f} < 0.70 — 市场状态极不稳定")

    # 综合等级
    if det_declines >= 2 or (lam_prev is not None and lam_current < lam_prev - 0.1) or (l_max > 0 and l_max < 100):
        level = "RED"
    elif det_declines >= 1 or lam_current < 0.85 or (lam_prev is not None and lam_current < lam_prev - 0.05):
        level = "YELLOW"
    else:
        level = "GREEN"

    det_trend = "declining" if det_declines >= 1 else "stable"

    return RiskAssessment(
        level=level,
        det_trend=det_trend,
        lam_status=lam_status,
        warnings=warnings,
        position_multiplier=pos_mult,
    )


# ═══════════════════════════════════════════════════════════════
#  缓存管理
# ═══════════════════════════════════════════════════════════════

def _should_refresh() -> bool:
    """判断是否需要重新计算（每周五刷新，或缓存不存在）"""
    if not CACHE_FILE.exists():
        return True
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        last_date = cache.get("last_computed", "")
        if not last_date:
            return True
        last = datetime.strptime(last_date, "%Y-%m-%d")
        today = datetime.now()
        # 如果超过 5 天，或者是周五之后的第一天
        days_since = (today - last).days
        return days_since >= 5 or (today.weekday() == 0 and days_since >= 3)
    except Exception:
        return True


def _load_cache() -> dict:
    if CACHE_FILE.exists():
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_cache(data: dict):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data["last_computed"] = datetime.now().strftime("%Y-%m-%d")
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════
#  主入口：一站式状态诊断
# ═══════════════════════════════════════════════════════════════

def get_market_state(df: pd.DataFrame, force_refresh: bool = False,
                     verbose: bool = False) -> dict:
    """
    一站式市场状态诊断。

    参数:
        df: 三指数日线 DataFrame（index=日期, columns=沪深300/中证500/中证1000）
        force_refresh: 强制重新计算

    返回:
        {
            "沪深300": {"hurst": 0.576, "pe": 0.972, "det": 0.466, "lam": 0.976,
                         "risk": RiskAssessment(...)},
            "中证500": {...},
            "中证1000": {...},
            "global_risk": "GREEN" | "YELLOW" | "RED",
            "regime": {"沪深300": "bull", ...},
            "recommendations": {...},
        }
    """
    if not force_refresh and not _should_refresh():
        cache = _load_cache()
        if "states" in cache and len(cache.get("states", {})) >= 3:
            if verbose:
                print("[market_state] 使用缓存 (上次更新: {})".format(
                    cache.get("last_computed", "未知")))
            return _enrich_cache(cache, df)

    if verbose:
        print("[market_state] 计算市场状态...")

    indices = ["沪深300", "中证500", "中证1000"]
    states = {}

    for name in indices:
        prices = df[name].dropna()
        log_p = np.log(prices.values)

        # 计算各指标
        hurst = compute_hurst(prices.values, window=252)
        pe = compute_pe(prices.values, window=60)
        rqa = compute_rqa(log_p, window=500, dim=4, tau=5)

        det = rqa["DET"]
        lam = rqa["LAM"]
        l_max = rqa["L_max"]

        # 查找历史 DET/LAM（从缓存中取，用于趋势判断）
        cache = _load_cache()
        prev_det = None
        prev_lam = None
        prev2_det = None
        if "states" in cache and name in cache["states"]:
            prev_det = cache["states"][name].get("det")
            prev_lam = cache["states"][name].get("lam")
        if "det_history" in cache and name in cache["det_history"]:
            history = cache["det_history"][name]
            if len(history) >= 1:
                prev_det = history[-1]
            if len(history) >= 2:
                prev2_det = history[-2]

        risk = assess_risk(det, prev_det, prev2_det, lam, prev_lam, l_max)

        states[name] = {
            "hurst": hurst,
            "pe": pe,
            "det": det,
            "lam": lam,
            "l_max": l_max,
            "l_mean": rqa["L_mean"],
            "entr": rqa["ENTR"],
            "risk_level": risk.level,
            "det_trend": risk.det_trend,
            "lam_status": risk.lam_status,
            "warnings": risk.warnings,
            "position_multiplier": risk.position_multiplier,
        }

        if verbose:
            print(f"  {name}: LAM={lam:.3f} DET={det:.3f} Hurst={hurst:.3f} "
                  f"PE={pe:.3f} 风险={risk.level}")

    # 保存缓存
    det_history = _load_cache().get("det_history", {})
    for name in indices:
        if name not in det_history:
            det_history[name] = []
        det_history[name].append(states[name]["det"])
        # 只保留最近 10 周
        if len(det_history[name]) > 10:
            det_history[name] = det_history[name][-10:]

    # 全局风险
    levels = [s["risk_level"] for s in states.values()]
    global_risk = "RED" if "RED" in levels else ("YELLOW" if "YELLOW" in levels else "GREEN")

    # 当前市场 regime（简化版：基于 MA200 + 趋势）
    from .strategies import detect_market_regime
    regime = {}
    for name in indices:
        prices = df[name].dropna()
        r = detect_market_regime(prices)
        recent = r.iloc[-60:]
        bull_pct = (recent == "bull").sum() / 60
        bear_pct = (recent == "bear").sum() / 60
        if bull_pct > 0.4:
            regime[name] = "bull"
        elif bear_pct > 0.4:
            regime[name] = "bear"
        else:
            regime[name] = "sideways"

    # 推荐策略
    from .strategies import DEEP_ANALYSIS_PRESETS
    recommendations = {}
    for name in indices:
        presets = DEEP_ANALYSIS_PRESETS.get(name, {})
        rec = presets.get(regime[name], presets.get("default"))
        if rec:
            # 解析策略名称
            recommendations[name] = {
                "buy": _strategy_name(rec["buy"], is_buy=True),
                "sell": _strategy_name(rec["sell"], is_buy=False),
                "buy_func": rec["buy"],
                "buy_params": rec["buy_params"],
                "sell_func": rec["sell"],
                "sell_params": rec["sell_params"],
                "regime": regime[name],
            }

    _save_cache({
        "states": states,
        "det_history": det_history,
        "global_risk": global_risk,
        "regime": regime,
        "last_computed": datetime.now().strftime("%Y-%m-%d"),
    })

    return {
        "沪深300": states["沪深300"],
        "中证500": states["中证500"],
        "中证1000": states["中证1000"],
        "global_risk": global_risk,
        "regime": regime,
        "recommendations": recommendations,
    }


def _strategy_name(func_name: str, is_buy: bool = True) -> str:
    """将函数名映射为中文策略名"""
    from .strategies import BUY_STRATEGIES, SELL_STRATEGIES
    pool = BUY_STRATEGIES if is_buy else SELL_STRATEGIES
    for s in pool:
        if s.func.__name__ == func_name:
            return s.name
    return func_name


def _enrich_cache(cache: dict, df: pd.DataFrame) -> dict:
    """从缓存恢复状态（补充 regime 和 recommendations）"""
    states = cache.get("states", {})
    global_risk = cache.get("global_risk", "GREEN")
    regime = cache.get("regime", {})
    recommendations = cache.get("recommendations", {})

    # 如果缓存没有 regime/recommendations，重新计算
    if not regime:
        from .strategies import detect_market_regime
        for name in ["沪深300", "中证500", "中证1000"]:
            prices = df[name].dropna()
            r = detect_market_regime(prices)
            recent = r.iloc[-60:]
            bull_pct = (recent == "bull").sum() / 60
            if bull_pct > 0.4:
                regime[name] = "bull"
            elif (recent == "bear").sum() / 60 > 0.4:
                regime[name] = "bear"
            else:
                regime[name] = "sideways"

    if not recommendations:
        from .strategies import DEEP_ANALYSIS_PRESETS
        recs = {}
        for name in ["沪深300", "中证500", "中证1000"]:
            presets = DEEP_ANALYSIS_PRESETS.get(name, {})
            r = regime.get(name, "default")
            rec = presets.get(r, presets.get("default"))
            if rec:
                recs[name] = {
                    "buy": _strategy_name(rec["buy"], is_buy=True),
                    "sell": _strategy_name(rec["sell"], is_buy=False),
                    "buy_func": rec["buy"],
                    "buy_params": rec["buy_params"],
                    "sell_func": rec["sell"],
                    "sell_params": rec["sell_params"],
                    "regime": r,
                }
        recommendations = recs

    return {
        "沪深300": states.get("沪深300", {}),
        "中证500": states.get("中证500", {}),
        "中证1000": states.get("中证1000", {}),
        "global_risk": global_risk,
        "regime": regime,
        "recommendations": recommendations,
    }


# ═══════════════════════════════════════════════════════════════
#  CLI 调试入口
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.collector import load_data

    df = load_data()
    state = get_market_state(df, force_refresh=True, verbose=True)

    print("\n" + "=" * 60)
    print("  当前市场状态诊断")
    print("=" * 60)
    print(f"  全局风险: {state['global_risk']}")

    for name in ["沪深300", "中证500", "中证1000"]:
        s = state[name]
        r = state["recommendations"].get(name, {})
        print(f"\n  [{name}]")
        print(f"    Hurst={s.get('hurst', '?')}  PE={s.get('pe', '?')}  "
              f"DET={s.get('det', '?')}  LAM={s.get('lam', '?')}")
        print(f"    风险: {s.get('risk_level', '?')}  "
              f"仓位乘数: {s.get('position_multiplier', '?')}")
        if s.get("warnings"):
            for w in s["warnings"]:
                print(f"    [警告] {w}")
        if r:
            print(f"    推荐: {r['buy']} + {r['sell']} (regime={r['regime']})")
