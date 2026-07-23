"""
收盘价深度分析 — 从纯价格序列中压榨最大信息量

多透镜分析框架:
  透镜1: 诊断层 — Hurst, Lyapunov, 关联维 → "这个市场能分析吗？"
  透镜2: 分解层 — SSA 奇异谱分析 → 趋势+周期+噪声分离
  透镜3: 信息层 — 排列熵, 互信息, 传递熵 → 序列的记忆结构和因果
  透镜4: 动力学层 — 相空间重构, 递归图 → 市场的几何结构
  透镜5: 网络层 — 可视图, 因果网络 → 从序列到图, 拓扑特征

用法:
    python deep_analysis.py diagnose      快速诊断三只指数的可分析性
    python deep_analysis.py decompose      SSA + 小波多尺度分解
    python deep_analysis.py information    信息论分析（熵/互信息/传递熵）
    python deep_analysis.py dynamics       相空间重构 + 递归量化分析
    python deep_analysis.py network        可视图 + 传递熵因果网络
    python deep_analysis.py full           运行所有分析并生成综合报告
    python deep_analysis.py report         从已有结果生成 HTML 报告
"""
import sys
import json
import warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── 路径 ────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "index_daily.csv"
OUTPUT_DIR = ROOT / "output" / "deep_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INDICES = ["沪深300", "中证500", "中证1000"]

# ============================================================
#  数据加载
# ============================================================

def load_data() -> pd.DataFrame:
    """加载三大指数收盘价，统一 index 为日期"""
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    for col in INDICES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna()


# ============================================================
#  工具函数
# ============================================================

def log_returns(prices: np.ndarray) -> np.ndarray:
    """对数收益率"""
    return np.diff(np.log(prices))


def rolling_window(arr: np.ndarray, window: int, step: int = 1):
    """滑动窗口生成器，返回 (start_idx, window_data)"""
    for i in range(0, len(arr) - window + 1, step):
        yield i, arr[i:i + window]


# ============================================================
#  透镜 1: 诊断层 — 这个市场能分析吗？
# ============================================================

def hurst_exponent(prices: np.ndarray, max_lag: int = 100) -> float:
    """
    R/S 分析计算 Hurst 指数。

    H > 0.5: 趋势持续（有长期记忆）
    H ≈ 0.5: 随机游走
    H < 0.5: 均值回归（反转倾向）
    """
    n = len(prices)
    if n < 50:
        return np.nan

    rets = log_returns(prices)
    lags = range(10, min(max_lag, n // 3))

    rs_values = []
    for lag in lags:
        n_segments = n // lag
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
        return np.nan

    valid_lags = list(lags)[:len(rs_values)]
    log_lags = np.log(valid_lags)
    log_rs = np.log(rs_values)
    slope = np.polyfit(log_lags, log_rs, 1)[0]
    return round(slope, 4)


def lyapunov_exponent(prices: np.ndarray, dim: int = 4, tau: int = 5,
                      evolve: int = 10) -> float:
    """
    最大 Lyapunov 指数 — 预测能力的衰减速度。

    λ > 0: 混沌，可预测时间 ≈ 1/λ 天
    λ ≈ 0: 周期或稳定
    """
    n = len(prices)
    # Takens 嵌入
    emb = _takens_embedding(prices, dim, tau)
    if len(emb) < 50:
        return np.nan

    n_pts = len(emb)
    # KDTree 找最近邻
    from scipy.spatial import KDTree
    tree = KDTree(emb)
    divergences = []

    for i in range(0, n_pts - evolve, 5):
        # 找最近邻（排除时间上太近的点）
        dists, idxs = tree.query(emb[i], k=15)
        for j, d0 in zip(idxs[1:], dists[1:]):
            if abs(i - j) > 30 and i + evolve < n_pts and j + evolve < n_pts:
                d1 = np.linalg.norm(emb[i + evolve] - emb[j + evolve])
                if d0 > 1e-12 and d1 > 1e-12:
                    divergences.append(np.log(d1 / d0))
                break

    if not divergences:
        return np.nan
    return round(np.mean(divergences) / evolve, 6)


def false_nearest_neighbors(prices: np.ndarray, max_dim: int = 10,
                            tau: int = 5, threshold: float = 10.0) -> int:
    """
    假近邻法 — 确定最优嵌入维数。

    返回嵌入维数 dim 使得假近邻比例 < 1%
    """
    n = len(prices)
    best_dim = 1
    for dim in range(1, max_dim):
        emb = _takens_embedding(prices, dim, tau)
        emb_next = _takens_embedding(prices, dim + 1, tau)
        if len(emb) < 100 or len(emb_next) < 100:
            continue

        # 对齐: emb[i] 和 emb_next[i] 对应同一个原始时间点
        # (因为 emb 和 emb_next 的前 n - dim*tau 个点在原始序列中是对齐的)
        n_aligned = min(len(emb), len(emb_next))
        emb_aligned = emb[:n_aligned]
        emb_next_aligned = emb_next[:n_aligned]

        from scipy.spatial import KDTree
        tree = KDTree(emb_aligned)
        fnn_count = 0
        sample = np.random.choice(n_aligned, min(500, n_aligned), replace=False)

        for i in sample:
            dist, idx = tree.query(emb_aligned[i], k=min(10, n_aligned))
            # 找第一个时间上不太近的邻居
            j = 1
            while j < len(idx) and abs(i - idx[j]) < 10:
                j += 1
            if j >= len(idx):
                continue
            nn_idx = idx[j]
            r_d = dist[j] if dist[j] > 1e-12 else 1e-12
            r_d1 = np.abs(emb_next_aligned[i, -1] - emb_next_aligned[nn_idx, -1])
            if r_d1 / r_d > threshold:
                fnn_count += 1

        fnn_ratio = fnn_count / max(len(sample), 1)
        if fnn_ratio < 0.01:
            best_dim = dim
            break
        best_dim = dim

    return best_dim


def _takens_embedding(series: np.ndarray, dim: int, tau: int) -> np.ndarray:
    """Takens 延迟坐标嵌入"""
    n = len(series) - (dim - 1) * tau
    if n < 1:
        return np.array([])
    emb = np.zeros((n, dim))
    for i in range(dim):
        emb[:, i] = series[i * tau:i * tau + n]
    return emb


def diagnose(prices: dict) -> pd.DataFrame:
    """
    快速诊断三只指数的可分析性。

    输出:
        Hurst    — 长期记忆强度
        Lyapunov — 预测窗口（天）
        EmbDim   — 最优嵌入维数（独立驱动因子数）
        结论     — 是否值得深入分析
    """
    rows = []
    print("\n" + "=" * 64)
    print("  透镜 1: 市场可分析性诊断")
    print("=" * 64)

    for name, p in prices.items():
        print(f"\n  [{name}] 计算中...")
        H = hurst_exponent(p)
        lyap = lyapunov_exponent(p, dim=4, tau=5)
        emb_dim = false_nearest_neighbors(p, max_dim=8, tau=5)
        horizon = round(1.0 / lyap, 0) if (lyap and lyap > 0) else float('inf')

        # 综合判断
        signals = []
        if H is not None and abs(H - 0.5) > 0.03:
            signals.append(f"Hurst={H:.3f}（{'趋势' if H > 0.5 else '反转'}性）")
        if lyap and 0 < lyap < 0.1:
            signals.append(f"可预测~{horizon:.0f}天")
        if emb_dim and emb_dim <= 6:
            signals.append(f"{emb_dim}个主驱动因子")

        verdict = "[可分析] 值得深入" if signals else "[警告] 接近随机游走"

        rows.append({
            "指数": name,
            "数据天数": len(p),
            "Hurst指数": H,
            "记忆类型": "趋势持续" if (H and H > 0.5) else ("均值回归" if H else "—"),
            "Lyapunov λ": lyap,
            "可预测窗口(天)": horizon if horizon < 99999 else "∞",
            "嵌入维数": emb_dim,
            "诊断": verdict,
        })

        print(f"    Hurst={H:.3f}  Lyapunov={lyap:.6f}  "
              f"预测窗口≈{horizon:.0f}天  EmbDim={emb_dim}  → {verdict}")

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "diagnosis.csv", encoding="utf-8-sig", index=False)
    print(f"\n  [已保存] {OUTPUT_DIR / 'diagnosis.csv'}")
    return df


# ============================================================
#  透镜 2: 分解层 — 剥离趋势、周期、噪声
# ============================================================

def ssa_decompose(series: np.ndarray, window: int = 60,
                  n_components: int = 8) -> dict:
    """
    奇异谱分析 (SSA) — 无参数时间序列分解。

    优势: 不需要预设周期长度，数据自适应。
    返回: {"trend": ..., "cycles": [...], "noise": ..., "variance_ratio": [...]}
    """
    n = len(series)
    if n < window * 2:
        return {}

    # Hankel 矩阵
    K = n - window + 1
    X = np.zeros((window, K))
    for i in range(window):
        X[i, :] = series[i:i + K]

    # SVD
    U, S, Vt = np.linalg.svd(X, full_matrices=False)

    # 重构每个分量
    components = []
    for k in range(min(n_components, len(S))):
        Xk = S[k] * np.outer(U[:, k], Vt[k, :])
        comp = np.zeros(n)
        count = np.zeros(n)
        for i in range(window):
            for j in range(K):
                comp[i + j] += Xk[i, j]
                count[i + j] += 1
        comp = comp / np.maximum(count, 1)
        components.append(comp)

    # 分类: 趋势 vs 周期 vs 噪声
    variance_ratios = (S[:n_components] ** 2) / np.sum(S ** 2)

    # 用 FFT 主频分类: 低频 → 趋势, 中频 → 周期, 高频 → 噪声
    classifications = []
    for comp in components:
        # FFT
        fft_vals = np.abs(np.fft.rfft(comp - np.mean(comp)))
        freqs = np.fft.rfftfreq(len(comp))
        if len(fft_vals) < 3:
            classifications.append("noise")
            continue

        # 找主频（排除零频即第一个）
        top_idx = np.argmax(fft_vals[1:]) + 1
        dominant_period = 1.0 / freqs[top_idx] if freqs[top_idx] > 0 else float('inf')

        # 低频能量占比
        # 频率低于 1/60（周期 > 60天）视为低频
        cutoff_idx = max(1, int(len(freqs) * (1/60) / (0.5)))
        low_energy = np.sum(fft_vals[1:cutoff_idx+1] ** 2)
        total_energy = np.sum(fft_vals[1:] ** 2)
        low_ratio = low_energy / total_energy if total_energy > 0 else 0

        if low_ratio > 0.7:
            classifications.append("trend")
        elif dominant_period > 20 and dominant_period < len(comp) / 2:
            classifications.append("cycle")
        else:
            classifications.append("noise")

    trend = np.zeros(n)
    cycles = []
    noise = np.zeros(n)
    for comp, cls, vr in zip(components, classifications, variance_ratios):
        if cls == "trend":
            trend += comp
        elif cls == "cycle":
            cycles.append({"component": comp, "variance_ratio": round(vr, 4)})
        else:
            noise += comp

    return {
        "trend": trend,
        "cycles": cycles,
        "noise": noise,
        "variance_ratios": [round(vr, 4) for vr in variance_ratios],
        "classifications": classifications,
        "components": components,
    }


def decompose_and_report(prices: dict):
    """SSA 分解 + 小波分解，输出多尺度特征"""
    print("\n" + "=" * 64)
    print("  透镜 2: 多尺度分解 (SSA)")
    print("=" * 64)

    all_results = {}

    for name, p in prices.items():
        log_p = np.log(p.values)
        print(f"\n  [{name}] SSA 分解中 (window=120)...")
        result = ssa_decompose(log_p, window=120, n_components=10)

        if not result:
            continue

        # 打印分解结果
        print(f"    趋势分量: {result['classifications'].count('trend')} 个")
        print(f"    周期分量: {result['classifications'].count('cycle')} 个")
        print(f"    噪声分量: {result['classifications'].count('noise')} 个")
        print(f"    方差占比: {[f'{v:.1%}' for v in result['variance_ratios'][:5]]}")

        # 周期分量的主周期
        for i, cyc in enumerate(result['cycles']):
            # 用 FFT 找主周期
            comp = cyc['component']
            if len(comp) < 30:
                continue
            fft = np.abs(np.fft.rfft(comp - np.mean(comp)))
            freqs = np.fft.rfftfreq(len(comp))
            if len(fft) > 1:
                # 排除零频
                top_idx = np.argmax(fft[1:]) + 1
                if freqs[top_idx] > 0:
                    period_days = round(1.0 / freqs[top_idx], 0)
                    print(f"      周期{i+1}: ~{period_days:.0f}天 "
                          f"(方差占比={cyc['variance_ratio']:.1%})")

        all_results[name] = result

    # 保存
    save_data = {}
    for name, r in all_results.items():
        save_data[name] = {
            "trend": r["trend"].tolist() if len(r["trend"]) < 5000 else r["trend"][::5].tolist(),
            "variance_ratios": r["variance_ratios"],
            "classifications": r["classifications"],
            "n_cycles": len(r["cycles"]),
        }

    with open(OUTPUT_DIR / "ssa_decomposition.json", "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"\n  [save] 已保存: {OUTPUT_DIR / 'ssa_decomposition.json'}")
    return all_results


# ============================================================
#  透镜 3: 信息论 — 序列的记忆和因果
# ============================================================

def permutation_entropy(series: np.ndarray, order: int = 3,
                        delay: int = 1) -> float:
    """
    排列熵 — 度量序列的"随机性"。

    把连续 order 个点的大小顺序看作一个"模式"（如 涨跌涨=模式102），
    熵 = 模式分布的均匀度。

    熵高 = 市场混乱（震荡）
    熵低 = 市场有序（趋势）
    熵突变 = 事件冲击
    """
    n = len(series)
    if n < order * delay + order:
        return np.nan

    # 生成所有排列模式
    patterns = []
    for i in range(n - (order - 1) * delay):
        indices = [series[i + j * delay] for j in range(order)]
        # 模式 = 排序后各元素的原始位置
        pattern = tuple(np.argsort(indices))
        patterns.append(pattern)

    # 计算熵
    from collections import Counter
    counts = Counter(patterns)
    total = len(patterns)
    probs = np.array(list(counts.values())) / total
    import math
    return round(-np.sum(probs * np.log(probs)) / np.log(math.factorial(order)), 4)


def permutation_entropy_rolling(series: np.ndarray, window: int = 120,
                                order: int = 3) -> np.ndarray:
    """滑动排列熵 — 得到市场"混乱度"的时间序列"""
    pe_series = np.full(len(series), np.nan)
    for i, w in rolling_window(series, window, step=5):
        pe = permutation_entropy(w, order=order)
        for j in range(i, min(i + 5, i + window)):
            if j < len(pe_series):
                pe_series[j] = pe
    # 前向填充 NaN
    mask = np.isnan(pe_series)
    pe_series[mask] = np.interp(np.flatnonzero(mask), np.flatnonzero(~mask),
                                 pe_series[~mask])
    return pe_series


def _mutual_info(x: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    """纯 numpy 实现的互信息"""
    x_bins = np.linspace(np.percentile(x, 1), np.percentile(x, 99), bins)
    y_bins = np.linspace(np.percentile(y, 1), np.percentile(y, 99), bins)
    x_d = np.digitize(x, x_bins)
    y_d = np.digitize(y, y_bins)

    # 联合直方图
    joint = np.zeros((bins + 1, bins + 1))
    np.add.at(joint, (x_d, y_d), 1)
    joint = joint / len(x)

    # 边缘分布
    px = joint.sum(axis=1)
    py = joint.sum(axis=0)

    # MI = sum p(x,y) * log(p(x,y) / (p(x)*p(y)))
    mi = 0.0
    for i in range(bins + 1):
        for j in range(bins + 1):
            if joint[i, j] > 0 and px[i] > 0 and py[j] > 0:
                mi += joint[i, j] * np.log(joint[i, j] / (px[i] * py[j]))
    return mi


def mutual_information_decay(returns: np.ndarray, max_lag: int = 60,
                             bins: int = 20) -> np.ndarray:
    """
    互信息随时间衰减曲线。

    MI(lag) = I(r_t ; r_{t-lag})，度量序列的"自我记忆"。
    衰减越慢 → 记忆越长 → 可预测窗口越大。
    """
    mi = np.zeros(max_lag)
    for lag in range(1, max_lag + 1):
        x = returns[:-lag] if lag < len(returns) else returns
        y = returns[lag:]
        min_len = min(len(x), len(y))
        mi[lag - 1] = _mutual_info(x[:min_len], y[:min_len], bins=bins)
    return mi


def transfer_entropy(source: np.ndarray, target: np.ndarray,
                     lag: int = 1, bins: int = 15,
                     n_shuffles: int = 100) -> dict:
    """
    传递熵 TE_{source→target} — source 的历史对预测 target 的额外的信息量。

    这是 Wiener-Granger 因果的非线性推广。
    对价格数据先做符号化（涨/跌/平）。

    返回: {"te": float, "p_value": float, "significant": bool}
    """
    n = len(target) - lag
    if n < 50:
        return {"te": 0, "p_value": 1.0, "significant": False}

    # 符号化: +1(涨), 0(平), -1(跌)
    def symbolize(x):
        d = np.diff(x)
        sym = np.zeros(len(d), dtype=int)
        sym[d > 0.002] = 1
        sym[d < -0.002] = -1
        return sym

    s_sym = symbolize(source)
    t_sym = symbolize(target)

    # 确保对齐
    min_len = min(len(s_sym), len(t_sym)) - lag
    if min_len < 50:
        return {"te": 0, "p_value": 1.0, "significant": False}

    # 当前和过去的 target
    t_future = t_sym[lag:lag + min_len]
    t_past = t_sym[:min_len]
    s_past = s_sym[:min_len]

    # 联合符号编码
    joint_past = t_past * 3 + s_past + 4  # 映射到 0-8

    te = _mutual_info(joint_past, t_future, bins=9) - _mutual_info(t_past, t_future, bins=3)
    te = max(te, 0)  # TE 不应为负

    # 显著性检验: 打乱 source 时间顺序
    null_dist = []
    for _ in range(n_shuffles):
        s_shuffled = s_sym[np.random.permutation(len(s_sym))]
        sp_shuffled = s_shuffled[:min_len]
        jp_shuffled = t_past * 3 + sp_shuffled + 4
        null_te = _mutual_info(jp_shuffled, t_future, bins=9) - _mutual_info(t_past, t_future, bins=3)
        null_dist.append(max(null_te, 0))

    p_value = np.mean(np.array(null_dist) >= te)

    return {
        "te": round(te, 6),
        "p_value": round(p_value, 4),
        "significant": p_value < 0.05,
    }


def information_analysis(prices: dict):
    """信息论综合分析"""
    print("\n" + "=" * 64)
    print("  透镜 3: 信息论分析")
    print("=" * 64)

    results = {}

    for name, p in prices.items():
        print(f"\n  [{name}]")
        rets = log_returns(p.values)

        # 1. 排列熵
        pe_full = permutation_entropy(p.values, order=3)
        pe_rolling = permutation_entropy_rolling(p.values, window=120)
        print(f"    全期排列熵: {pe_full:.4f}  "
              f"(0=完全有序, 1=完全随机)")

        # 熵的近期趋势
        recent_pe = pe_rolling[-252:] if len(pe_rolling) >= 252 else pe_rolling
        pe_early = np.nanmean(pe_rolling[:252]) if len(pe_rolling) >= 504 else np.nan
        pe_late = np.nanmean(pe_rolling[-252:])
        pe_trend = "↑ 市场越来越混乱" if pe_late > pe_early + 0.05 else \
                   ("↓ 市场越来越有序" if pe_late < pe_early - 0.05 else "→ 稳定")
        print(f"    近期排列熵均值: {pe_late:.4f}  (vs 早期 {pe_early:.4f}) {pe_trend}")

        # 2. 互信息衰减
        mi = mutual_information_decay(rets, max_lag=30)
        # 找到 MI 降到 1/e 的 lag（记忆长度）
        mi_threshold = mi[0] / np.e if mi[0] > 0 else 0
        memory_lag = 1
        for i, m in enumerate(mi):
            if m < mi_threshold:
                memory_lag = i + 1
                break
        print(f"    互信息记忆长度: ~{memory_lag}天 (MI 衰减到 1/e)")

        results[name] = {
            "perm_entropy": pe_full,
            "pe_rolling": pe_rolling,
            "mi_decay": mi,
            "memory_lag": memory_lag,
            "pe_early": round(float(pe_early), 4),
            "pe_late": round(float(pe_late), 4),
        }

    # 3. 传递熵矩阵 (三只指数之间的因果)
    print(f"\n  [传递熵 — 跨指数因果]")
    names = list(prices.keys())
    te_matrix = np.zeros((3, 3))
    sig_matrix = np.zeros((3, 3), dtype=bool)

    for i, src_name in enumerate(names):
        for j, tgt_name in enumerate(names):
            if i == j:
                continue
            te_result = transfer_entropy(
                prices[src_name].values,
                prices[tgt_name].values,
                lag=3,
            )
            te_matrix[i, j] = te_result["te"]
            sig_matrix[i, j] = te_result["significant"]
            sig = "[OK]显著" if te_result["significant"] else " 不显著"
            print(f"    {src_name} → {tgt_name}: TE={te_result['te']:.6f} "
                  f"(p={te_result['p_value']:.3f}) {sig}")

    # 保存
    save_data = {
        "perm_entropy": {k: {"full": v["perm_entropy"], "memory_lag": v["memory_lag"]}
                         for k, v in results.items()},
        "transfer_entropy": {
            "labels": names,
            "matrix": te_matrix.tolist(),
            "significant": sig_matrix.tolist(),
        },
    }
    with open(OUTPUT_DIR / "information_analysis.json", "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    # 打印因果总结
    print(f"\n  [chart] 因果链条:")
    for i, src in enumerate(names):
        for j, tgt in enumerate(names):
            if i != j and sig_matrix[i, j]:
                print(f"    {src} ──→ {tgt}  (有预测信息)")
        if not any(sig_matrix[i, j] for j in range(3) if i != j):
            print(f"    {src} ──→ (无显著对外因果)")

    print(f"\n  [save] 已保存: {OUTPUT_DIR / 'information_analysis.json'}")
    return results


# ============================================================
#  透镜 4: 动力学 — 相空间重构 + 递归量化分析
# ============================================================

def recurrence_plot(prices: np.ndarray, dim: int = 3, tau: int = 5,
                    threshold: float = 0.15) -> np.ndarray:
    """
    递归图 (Recurrence Plot) — 把 1D 序列变成 2D 纹理。

    对角线结构 → 系统是确定性的（可预测）
    水平/垂直线 → 系统卡在某个状态（盘整）
    白色区域 → 状态快速切换（剧烈波动）
    """
    emb = _takens_embedding(prices, dim, tau)
    if len(emb) < 2:
        return np.zeros((1, 1))

    n = len(emb)
    # 降采样以减少计算量
    if n > 2000:
        step = n // 2000
        emb = emb[::step]
        n = len(emb)

    # 距离矩阵
    from scipy.spatial.distance import pdist, squareform
    dist = squareform(pdist(emb))

    # 自适应阈值
    thresh = np.percentile(dist, threshold * 100)
    rp = (dist < thresh).astype(np.uint8)

    return rp


def rqa_metrics(rp: np.ndarray, min_line: int = 2) -> dict:
    """
    递归量化分析 (RQA) — 从递归图中提取结构化指标。

    返回:
        RR: 递归率 (Recurrence Rate)
        DET: 确定性 (Determinism) — 对角线结构占比
        LAM: 层流性 (Laminarity) — 垂直线结构占比
        ENTR: 递归熵
        L_max: 最长对角线 → 可预测性
        TT: 捕获时间 (Trapping Time) → 状态稳定性
    """
    n = rp.shape[0]
    total = n * n

    # 递归率
    rr = np.sum(rp) / total if total > 0 else 0

    # 对角线分析: 排除主对角线
    diags = []
    for k in range(1, n):
        d = np.diag(rp, k)
        # 统计连续 1 的长度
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

    n_diag_points = sum(diags)
    total_rec = np.sum(rp) - n  # 减去主对角线（都是1）
    det = n_diag_points / max(total_rec, 1)

    l_max = max(diags) if diags else 0
    l_mean = np.mean(diags) if diags else 0

    # 递归熵
    if diags:
        from collections import Counter
        counts = Counter(diags)
        total_d = len(diags)
        probs = np.array(list(counts.values())) / total_d
        entr = -np.sum(probs * np.log(probs))
    else:
        entr = 0

    # 垂直线分析（转置 = 水平线变垂直线）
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

    n_v_points = sum(v_lines)
    lam = n_v_points / max(total_rec, 1)
    tt = np.mean(v_lines) if v_lines else 0

    return {
        "RR": round(rr, 4),
        "DET": round(det, 4),
        "LAM": round(lam, 4),
        "ENTR": round(entr, 4),
        "L_max": l_max,
        "L_mean": round(l_mean, 1),
        "TT": round(tt, 1),
    }


def dynamics_analysis(prices: dict):
    """相空间重构 + RQA 分析"""
    print("\n" + "=" * 64)
    print("  透镜 4: 非线性动力学分析")
    print("=" * 64)

    results = {}

    for name, p in prices.items():
        print(f"\n  [{name}]")
        log_p = np.log(p.values)

        # 确定嵌入参数
        dim = false_nearest_neighbors(log_p, max_dim=8, tau=5)
        tau = 5
        if dim is None or dim < 2:
            dim = 4
        print(f"    嵌入参数: dim={dim}, tau={tau}")

        # Lyapunov
        lyap = lyapunov_exponent(log_p, dim=dim, tau=tau, evolve=5)
        horizon = round(1.0 / lyap, 0) if (lyap and lyap > 0) else float('inf')
        print(f"    Lyapunov λ={lyap:.6f} → 预测窗口≈{horizon:.0f}天")

        # 计算滚动 RQA（看动力学如何随时间变化）
        print(f"    计算滚动 RQA (window=500, step=60)...")
        window = 500
        step = 60
        rqa_ts = defaultdict(list)
        rqa_dates = []

        for i in range(0, len(log_p) - window, step):
            chunk = log_p[i:i + window]
            rp = recurrence_plot(chunk, dim=dim, tau=tau, threshold=0.12)
            metrics = rqa_metrics(rp)
            rqa_dates.append(p.index[i + window // 2])
            for k, v in metrics.items():
                rqa_ts[k].append(v)

        # 打印最新状态 vs 历史均值
        for key in ["DET", "LAM", "L_max", "ENTR"]:
            vals = rqa_ts[key]
            if vals:
                print(f"    {key}: 当前={vals[-1]:.3f}  |  均值={np.mean(vals):.3f}  "
                      f" |  范围=[{np.min(vals):.3f}, {np.max(vals):.3f}]")

        # 检测"临界转变" — DET 突变 > 2σ
        det_vals = np.array(rqa_ts.get("DET", []))
        if len(det_vals) > 5:
            det_diff = np.abs(np.diff(det_vals))
            det_threshold = np.mean(det_diff) + 2 * np.std(det_diff)
            critical_points = np.where(det_diff > det_threshold)[0]
            if len(critical_points) > 0:
                print(f"\n    [WARN] 检测到 {len(critical_points)} 个临界转变点:")
                for cp in critical_points[:5]:
                    if cp < len(rqa_dates):
                        d = rqa_dates[cp]
                        print(f"      {d.strftime('%Y-%m-%d') if hasattr(d, 'strftime') else d}  "
                              f"DET 突变={det_diff[cp]:.4f}")

        results[name] = {
            "dim": dim,
            "tau": tau,
            "lyapunov": lyap,
            "pred_horizon": horizon,
            "rqa_rolling": dict(rqa_ts),
            "rqa_dates": [str(d) for d in rqa_dates],
        }

    # 保存
    save_data = {}
    for name, r in results.items():
        save_data[name] = {
            "dim": r["dim"],
            "tau": r["tau"],
            "lyapunov": r["lyapunov"],
            "pred_horizon": r["pred_horizon"],
            "rqa_latest": {k: v[-1] if v else None
                           for k, v in r["rqa_rolling"].items()},
        }
    with open(OUTPUT_DIR / "dynamics_analysis.json", "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"\n  [save] 已保存: {OUTPUT_DIR / 'dynamics_analysis.json'}")
    return results


# ============================================================
#  透镜 5: 网络层 — 从序列到图
# ============================================================

def visibility_graph(prices: np.ndarray, max_gap: int = 500) -> dict:
    """
    可视图 (Visibility Graph) — 从时间序列直接构造网络。

    原理: 每个时间点是一个节点，如果两点之间可以"看到"
    （没有中间点挡住视线），就连边。

    为什么有效:
      周期序列 → 规则图
      随机序列 → 指数度分布
      分形序列 → 无标度网络
    """
    n = len(prices)
    # 对长序列降采样
    if n > 1500:
        step = n // 1500
        p = prices[::step]
        n = len(p)
    else:
        p = prices

    # 构建邻接表
    degrees = np.zeros(n, dtype=int)
    for i in range(n):
        max_slope = -np.inf
        for j in range(i + 1, min(n, i + max_gap)):
            # 直线 i→j: y = p[i] + (p[j]-p[i]) * (x-i) / (j-i)
            slope = (p[j] - p[i]) / (j - i)
            if slope > max_slope:
                degrees[i] += 1
                degrees[j] += 1
                max_slope = slope

    # 网络统计
    avg_degree = np.mean(degrees)
    degree_std = np.std(degrees)

    # 度分布 → 幂律拟合
    from collections import Counter
    deg_counts = Counter(degrees)
    degs = np.array(sorted(deg_counts.keys()))
    freqs = np.array([deg_counts[d] for d in degs])

    # 对高度节点做对数拟合  log(p(k)) = -α * log(k) + C
    valid = (degs > 0) & (freqs > 0)
    if sum(valid) >= 5:
        log_k = np.log(degs[valid])
        log_pk = np.log(freqs[valid] / n)
        alpha = -np.polyfit(log_k, log_pk, 1)[0]
    else:
        alpha = np.nan

    # 聚类系数
    # 简化: 对随机采样节点计算
    clustering = []
    adj = defaultdict(set)
    max_slopes = {i: -np.inf for i in range(n)}
    for i in range(n):
        max_slope = -np.inf
        for j in range(i + 1, min(n, i + max_gap)):
            slope = (p[j] - p[i]) / (j - i)
            if slope > max_slope:
                adj[i].add(j)
                adj[j].add(i)
                max_slope = slope

    sample_nodes = np.random.choice(n, min(300, n), replace=False)
    for node in sample_nodes:
        neighbors = list(adj[node])
        if len(neighbors) < 2:
            continue
        # 邻居之间的边数
        edges = 0
        for a in neighbors:
            for b in neighbors:
                if a < b and b in adj[a]:
                    edges += 1
        max_edges = len(neighbors) * (len(neighbors) - 1) / 2
        clustering.append(edges / max_edges if max_edges > 0 else 0)

    avg_clustering = np.mean(clustering) if clustering else 0

    return {
        "n_nodes": n,
        "avg_degree": round(avg_degree, 2),
        "degree_std": round(degree_std, 2),
        "power_law_alpha": round(alpha, 3) if not np.isnan(alpha) else None,
        "avg_clustering": round(avg_clustering, 4),
        "graph_type": _classify_graph(alpha, avg_clustering),
    }


def _classify_graph(alpha: float, clustering: float) -> str:
    """根据度分布和聚类系数判断网络类型"""
    if np.isnan(alpha):
        return "未知"
    if 2.0 < alpha < 3.5 and clustering > 0.1:
        return "无标度网络（分形序列 — 大波动稀少但影响大）"
    elif abs(alpha - 1.0) < 0.5 and clustering > 0.3:
        return "接近规则图（周期性序列 — 预测性强）"
    elif alpha > 3.5 and clustering < 0.05:
        return "接近随机图（白噪声 — 不可预测）"
    else:
        return f"混合型 (α={alpha:.2f}, C={clustering:.3f})"


def build_causal_network(prices: dict) -> pd.DataFrame:
    """
    用传递熵构建三只指数之间的因果网络。

    输出: N×N 有向加权矩阵 TE[i,j] = i 对 j 的预测信息量
    """
    names = list(prices.keys())
    n = len(names)

    print("\n  构建传递熵因果网络...")
    te_mat = np.zeros((n, n))
    sig_mat = np.zeros((n, n), dtype=bool)

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            print(f"    {names[i]} → {names[j]} ...", end=" ")
            te = transfer_entropy(
                prices[names[i]].values,
                prices[names[j]].values,
                lag=3, n_shuffles=200,
            )
            te_mat[i, j] = te["te"]
            sig_mat[i, j] = te["significant"]
            print(f"TE={te['te']:.4f} p={te['p_value']:.3f} {'✓' if te['significant'] else ''}")

    # 转换为 DataFrame
    df_te = pd.DataFrame(te_mat, index=names, columns=names)
    df_te.index.name = "source"
    df_te.columns.name = "target"

    # 网络指标
    for i, name in enumerate(names):
        out_degree = sig_mat[i, :].sum()
        in_degree = sig_mat[:, i].sum()
        total_te_out = te_mat[i, :].sum()
        total_te_in = te_mat[:, i].sum()
        print(f"\n  {name}:")
        print(f"    出度={out_degree} (影响别人)  入度={in_degree} (被人影响)")
        print(f"    TE流出={total_te_out:.4f}  TE流入={total_te_in:.4f}")
        if total_te_out > total_te_in:
            print(f"    → 净信息输出者（领先指标）")
        elif total_te_in > total_te_out:
            print(f"    → 净信息接收者（滞后指标）")

    df_te.to_csv(OUTPUT_DIR / "causal_network.csv", encoding="utf-8-sig")
    print(f"\n  [save] 已保存: {OUTPUT_DIR / 'causal_network.csv'}")
    return df_te


def network_analysis(prices: dict):
    """可视图 + 传递熵网络"""
    print("\n" + "=" * 64)
    print("  透镜 5: 网络分析")
    print("=" * 64)

    # 可视图
    print("\n  [可视图 — 从价格序列到网络拓扑]")
    vg_results = {}
    for name, p in prices.items():
        vg = visibility_graph(p.values)
        vg_results[name] = vg
        print(f"    {name}: 度={vg['avg_degree']} σ={vg['degree_std']}  "
              f"幂律α={vg['power_law_alpha']} 聚类系数={vg['avg_clustering']}")
        print(f"      类型: {vg['graph_type']}")

    # 因果网络
    print(f"\n  [传递熵因果网络]")
    te_df = build_causal_network(prices)

    # 保存
    save_data = {"visibility_graph": vg_results}
    with open(OUTPUT_DIR / "network_analysis.json", "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)
    print(f"\n  [save] 已保存: {OUTPUT_DIR / 'network_analysis.json'}")
    return vg_results, te_df


# ============================================================
#  综合报告
# ============================================================

def generate_html_report(prices: dict):
    """从所有 JSON 结果生成 HTML 可视化报告"""
    import base64
    from io import BytesIO

    # 检查是否有 matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.dates import DateFormatter

        # 中文字体
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei",
                                            "WenQuanYi Micro Hei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        HAS_MPL = True
    except ImportError:
        HAS_MPL = False

    charts_html = []

    if HAS_MPL:
        # ── 图表 1: 价格走势 + SSA 趋势 ──
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        colors = {"沪深300": "#E74C3C", "中证500": "#3498DB", "中证1000": "#2ECC71"}
        for idx, (name, p) in enumerate(prices.items()):
            ax = axes[idx]
            ax.plot(p.index, p.values, color=colors[name], alpha=0.3, linewidth=0.8, label="原始价格")
            # 120日均线
            ma = pd.Series(p.values, index=p.index).rolling(120).mean()
            ax.plot(ma.index, ma.values, color=colors[name], linewidth=2, label="120日均线")
            ax.set_ylabel(name, fontsize=12)
            ax.legend(loc="upper left", fontsize=9)
            ax.grid(True, alpha=0.3)
            # 标注关键时间
            for dt_str in ["2015-06-12", "2016-01-28", "2018-12-28", "2021-02-18",
                           "2024-02-05", "2025-10-08"]:
                try:
                    dt = pd.Timestamp(dt_str)
                    if dt in p.index or dt > p.index[0]:
                        ax.axvline(x=dt, color="gray", linestyle="--", alpha=0.3, linewidth=0.5)
                except Exception:
                    pass
        axes[-1].set_xlabel("日期")
        fig.suptitle("三大指数收盘价走势 (2015–2026)", fontsize=16, fontweight="bold")
        plt.tight_layout()
        charts_html.append(_fig_to_html(fig, "price_trends"))
        plt.close(fig)

        # ── 图表 2: Hurst + Lyapunov 对比 ──
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # 重新计算诊断指标用于画图
        diag_data = []
        for name, p in prices.items():
            H = hurst_exponent(p.values)
            lyap = lyapunov_exponent(np.log(p.values), dim=4, tau=5)
            diag_data.append({"name": name, "H": H, "lyap": lyap})

        names_list = [d["name"] for d in diag_data]
        hurst_vals = [d["H"] for d in diag_data]
        lyap_vals = [d["lyap"] for d in diag_data]
        bar_colors = [colors[n] for n in names_list]

        ax = axes[0]
        bars = ax.bar(names_list, hurst_vals, color=bar_colors, alpha=0.7)
        ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1.5, label="随机游走")
        ax.set_title("Hurst 指数 (记忆强度)", fontsize=13)
        ax.set_ylabel("Hurst")
        for bar, val in zip(bars, hurst_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", fontsize=10)
        ax.legend()

        ax = axes[1]
        bars = ax.bar(names_list, lyap_vals, color=bar_colors, alpha=0.7)
        ax.set_title("最大 Lyapunov 指数 (预测难度)", fontsize=13)
        ax.set_ylabel("λ")
        for bar, val in zip(bars, lyap_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0001,
                    f"{val:.5f}", ha="center", fontsize=10)

        fig.suptitle("市场可分析性诊断", fontsize=15, fontweight="bold")
        plt.tight_layout()
        charts_html.append(_fig_to_html(fig, "diagnosis_chart"))
        plt.close(fig)

        # ── 图表 3: 滚动排列熵 ──
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        for idx, (name, p) in enumerate(prices.items()):
            ax = axes[idx]
            pe_rolling = permutation_entropy_rolling(p.values, window=120)
            ax.plot(p.index, pe_rolling, color=colors[name], linewidth=1.2)
            ax.axhline(y=np.nanmean(pe_rolling), color="gray", linestyle="--", alpha=0.5)
            ax.set_ylabel(f"{name}\n排列熵", fontsize=10)
            ax.grid(True, alpha=0.3)
            # 标注熵突变
            pe_diff = np.abs(np.diff(pe_rolling))
            pe_thresh = np.nanmean(pe_diff) + 2 * np.nanstd(pe_diff)
            spike_idx = np.where(pe_diff > pe_thresh)[0]
            for si in spike_idx[:5]:
                if si < len(p.index):
                    ax.axvline(x=p.index[si], color="red", alpha=0.2, linewidth=0.5)

        axes[-1].set_xlabel("日期")
        fig.suptitle("滚动排列熵 (市场混乱度变化)", fontsize=15, fontweight="bold")
        plt.tight_layout()
        charts_html.append(_fig_to_html(fig, "perm_entropy"))
        plt.close(fig)

        # ── 图表 4: 传递熵网络图 ──
        fig, ax = plt.subplots(figsize=(8, 8))
        # 手动画有向图
        import math
        center = (0.5, 0.5)
        radius = 0.3
        angles = {name: 2 * math.pi * i / 3 - math.pi / 2 for i, name in enumerate(INDICES)}
        pos = {name: (0.5 + radius * math.cos(a), 0.5 + radius * math.sin(a))
               for name, a in angles.items()}

        for name, (x, y) in pos.items():
            ax.scatter(x, y, s=800, color=colors[name], zorder=5, edgecolors="white", linewidth=2)
            ax.text(x, y, name, ha="center", va="center", fontsize=12,
                    fontweight="bold", color="white")

        # 计算 TE 并画箭头
        te_data = {}
        for src in INDICES:
            for tgt in INDICES:
                if src == tgt:
                    continue
                te = transfer_entropy(prices[src].values, prices[tgt].values, lag=3)
                te_data[(src, tgt)] = te

        for (src, tgt), te in te_data.items():
            if te["significant"]:
                sx, sy = pos[src]
                tx, ty = pos[tgt]
                dx, dy = tx - sx, ty - sy
                dist = math.sqrt(dx ** 2 + dy ** 2)
                if dist > 0:
                    dx, dy = dx / dist, dy / dist
                # 缩进一点避免覆盖节点
                offset = 0.08
                ax.annotate("", xy=(tx - dx * offset, ty - dy * offset),
                            xytext=(sx + dx * offset, sy + dy * offset),
                            arrowprops=dict(arrowstyle="->", color=colors[src],
                                            lw=2 + te["te"] * 50, alpha=0.7))
                # TE 标签
                mx, my = (sx + tx) / 2, (sy + ty) / 2
                ax.text(mx + 0.02, my - 0.02, f"TE={te['te']:.4f}", fontsize=8,
                        ha="center", color="gray", alpha=0.8)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("传递熵因果网络\n(箭头=显著因果关系)", fontsize=14, fontweight="bold")
        charts_html.append(_fig_to_html(fig, "causal_network_chart"))
        plt.close(fig)

        # ── 图表 5: 互信息衰减曲线 ──
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, p in prices.items():
            rets = log_returns(p.values)
            mi = mutual_information_decay(rets, max_lag=40)
            ax.plot(range(1, 41), mi, color=colors[name], linewidth=2,
                    marker="o", markersize=3, label=name)
            # 标注记忆长度
            mi_thresh = mi[0] / np.e
            mem_lag = next((i + 1 for i, m in enumerate(mi) if m < mi_thresh), 40)
            ax.axvline(x=mem_lag, color=colors[name], linestyle="--", alpha=0.4)
            ax.text(mem_lag + 0.5, mi[0] * 0.5, f"{mem_lag}天",
                    color=colors[name], fontsize=9)

        ax.set_xlabel("滞后 (天)")
        ax.set_ylabel("互信息 (bits)")
        ax.set_title("收益率互信息衰减曲线 → 记忆长度", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        charts_html.append(_fig_to_html(fig, "mi_decay"))
        plt.close(fig)

        # ── 图表 6: SSA 分解示例 (沪深300) ──
        p300 = prices["沪深300"].values
        log_p300 = np.log(p300)
        ssa = ssa_decompose(log_p300, window=120, n_components=8)
        if ssa:
            fig, axes = plt.subplots(4, 1, figsize=(14, 12),
                                     sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1, 1, 1]})
            dates = prices["沪深300"].index

            # 原始 + 趋势
            ax = axes[0]
            ax.plot(dates, log_p300, color="gray", alpha=0.4, linewidth=0.8, label="原始(log)")
            ax.plot(dates, ssa["trend"], color=colors["沪深300"], linewidth=2, label="SSA 趋势")
            ax.set_ylabel("log 价格")
            ax.legend(loc="upper left")
            ax.grid(True, alpha=0.3)

            # 前 3 个分量
            comps = ssa["components"]
            for i in range(min(3, len(comps))):
                ax = axes[i + 1]
                ax.plot(dates, comps[i], color=colors[INDICES[i % 3]], linewidth=1)
                cls = ssa["classifications"][i] if i < len(ssa["classifications"]) else "?"
                vr = ssa["variance_ratios"][i] if i < len(ssa["variance_ratios"]) else 0
                ax.set_ylabel(f"{cls}\n({vr:.1%})", fontsize=9)
                ax.grid(True, alpha=0.3)

            axes[-1].set_xlabel("日期")
            fig.suptitle("沪深300 SSA 奇异谱分解", fontsize=15, fontweight="bold")
            plt.tight_layout()
            charts_html.append(_fig_to_html(fig, "ssa_decomposition"))
            plt.close(fig)

        # ── 图表 7: 递归图 (沪深300 最近 500 天) ──
        rp = recurrence_plot(log_p300[-500:], dim=4, tau=5, threshold=0.15)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(rp, cmap="binary", aspect="equal", interpolation="none")
        ax.set_title("沪深300 递归图 (最近 500 天)\n"
                     "对角线=确定性  白块=快速切换  纹理变化=状态转变",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("时间 →")
        ax.set_ylabel("时间 →")
        charts_html.append(_fig_to_html(fig, "recurrence_plot"))
        plt.close(fig)

    # 组装 HTML
    # 读取诊断 CSV 和各项 JSON
    diag_df = None
    diag_path = OUTPUT_DIR / "diagnosis.csv"
    if diag_path.exists():
        diag_df = pd.read_csv(diag_path, encoding="utf-8-sig")
    diag_html = diag_df.to_html(index=False, classes="diagnosis-table") if diag_df is not None else ""

    # 各项 JSON 数据
    info_json = _load_json("information_analysis.json")

    css = """
    <style>
        body { font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
               max-width: 1100px; margin: 0 auto; padding: 20px;
               background: #f5f7fa; color: #2c3e50; }
        h1 { color: #1a1a2e; border-bottom: 3px solid #3498db; padding-bottom: 10px; }
        h2 { color: #2c3e50; margin-top: 40px; border-left: 4px solid #3498db; padding-left: 12px; }
        h3 { color: #34495e; }
        table { width: 100%; border-collapse: collapse; margin: 15px 0;
                background: white; box-shadow: 0 2px 8px rgba(0,0,0,0.08); border-radius: 8px;
                overflow: hidden; }
        th { background: #3498db; color: white; padding: 12px 14px; text-align: left;
             font-weight: 600; }
        td { padding: 10px 14px; border-bottom: 1px solid #eee; }
        tr:hover { background: #f0f6ff; }
        .chart { background: white; border-radius: 8px; padding: 15px; margin: 20px 0;
                 box-shadow: 0 2px 12px rgba(0,0,0,0.06); text-align: center; }
        .chart img { max-width: 100%; height: auto; }
        .highlight { background: #e8f6e8; padding: 4px 8px; border-radius: 4px;
                     font-weight: 600; color: #27ae60; }
        .warning { background: #fde8e8; padding: 4px 8px; border-radius: 4px;
                   font-weight: 600; color: #e74c3c; }
        .insight-box { background: white; border-radius: 8px; padding: 20px; margin: 20px 0;
                       box-shadow: 0 2px 12px rgba(0,0,0,0.06); border-left: 4px solid #3498db; }
        .insight-box h4 { margin-top: 0; color: #3498db; }
        .footer { text-align: center; color: #95a5a6; margin-top: 50px; font-size: 12px; }
    </style>
    """

    # 信息论 JSON
    info_json = _load_json("information_analysis.json")
    te_section = ""
    if info_json and "transfer_entropy" in info_json:
        te = info_json["transfer_entropy"]
        labels = te["labels"]
        matrix = te["matrix"]
        sig = te["significant"]
        te_section = "<h3>传递熵矩阵</h3><table><tr><th>源 ↓ / 目标 →</th>"
        for l in labels:
            te_section += f"<th>{l}</th>"
        te_section += "</tr>"
        for i, src in enumerate(labels):
            te_section += f"<tr><td><b>{src}</b></td>"
            for j in range(len(labels)):
                if i == j:
                    te_section += "<td>—</td>"
                else:
                    marker = " [OK]" if sig[i][j] else ""
                    te_section += f"<td>{matrix[i][j]:.4f}{marker}</td>"
            te_section += "</tr>"
        te_section += "</table>"

    # 动力学 JSON
    dyn_json = _load_json("dynamics_analysis.json")
    dyn_section = ""
    if dyn_json:
        dyn_section = "<table><tr><th>指数</th><th>嵌入维数</th><th>Lyapunov λ</th><th>预测窗口(天)</th></tr>"
        for name, d in dyn_json.items():
            dyn_section += (f"<tr><td>{name}</td><td>{d['dim']}</td>"
                            f"<td>{d['lyapunov']:.6f}</td><td>{d['pred_horizon']}</td></tr>")
        dyn_section += "</table>"

    # 网络 JSON
    net_json = _load_json("network_analysis.json")
    vg_section = ""
    if net_json and "visibility_graph" in net_json:
        vg_section = "<table><tr><th>指数</th><th>平均度</th><th>幂律α</th><th>聚类系数</th><th>网络类型</th></tr>"
        for name, vg in net_json["visibility_graph"].items():
            vg_section += (f"<tr><td>{name}</td><td>{vg['avg_degree']}</td>"
                           f"<td>{vg['power_law_alpha']}</td><td>{vg['avg_clustering']}</td>"
                           f"<td>{vg['graph_type']}</td></tr>")
        vg_section += "</table>"

    charts_block = ""
    for chart in charts_html:
        charts_block += f'<div class="chart">{chart}</div>'

    # 关键发现
    insights = _generate_insights(prices)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>收盘价深度分析报告 — 沪深300·中证500·中证1000</title>
{css}
</head>
<body>

<h1>[chart] 收盘价深度分析报告</h1>
<p>数据范围: 2015-01-05 → 2026-07-16 | 三大指数 | ~2800 个交易日</p>
<p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>

<div class="insight-box">
<h4>[insight] 核心发现</h4>
{insights}
</div>

<h2>1. 价格走势概览</h2>
{charts_block[0:charts_block.find('</div>')+6] if charts_block else ''}

<h2>2. 市场可分析性诊断</h2>
<p>Hurst 指数反映市场的"记忆"属性；Lyapunov 指数衡量预测难度</p>
{diag_html}
{_chart_by_id(charts_block, 'diagnosis_chart')}

<h2>3. 信息论分析</h2>
<h3>传递熵因果网络</h3>
<p>传递熵度量一只指数的历史对另一只指数未来的 <b>额外预测信息量</b>（非线性 Granger 因果）</p>
{te_section}
{_chart_by_id(charts_block, 'causal_network_chart')}

<h2>4. 市场混乱度时序</h2>
<p>排列熵: 0=完全有序(强趋势), 1=完全随机(无法预测)。<b>熵的突变往往对应重大事件。</b></p>
{_chart_by_id(charts_block, 'perm_entropy')}

<h2>5. 记忆结构</h2>
<p>互信息衰减到 1/e 的滞后期 = 市场的"有效记忆长度"</p>
{_chart_by_id(charts_block, 'mi_decay')}

<h2>6. 非线性动力学</h2>
{dyn_section}
{_chart_by_id(charts_block, 'recurrence_plot')}

<h2>7. 多尺度分解 (SSA)</h2>
{_chart_by_id(charts_block, 'ssa_decomposition')}

<h2>8. 可视图网络分析</h2>
{vg_section}

<h2>9. 方法论说明</h2>
<div class="insight-box">
<h4>分析透镜体系</h4>
<ol>
<li><b>诊断层</b>: Hurst (R/S分析) + Lyapunov 指数 + 假近邻法 → 判断市场是否值得分析</li>
<li><b>分解层</b>: SSA 奇异谱分析 → 数据自适应的趋势/周期/噪声分离</li>
<li><b>信息层</b>: 排列熵 + 互信息衰减 + 传递熵 → 记忆结构和因果关系</li>
<li><b>动力学层</b>: 相空间重构 + 递归量化分析 → 市场的几何结构</li>
<li><b>网络层</b>: 可视图 + 因果网络 → 从序列到图的拓扑特征</li>
</ol>
<p><b>核心理念</b>: 不要急着预测。先用多透镜理解市场，再决定什么策略适合当前状态。</p>
</div>

<div class="footer">
由 deep_analysis.py 自动生成 | 数据来源: index_daily.csv
</div>

</body>
</html>"""

    report_path = OUTPUT_DIR / "deep_analysis_report.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n{'=' * 64}")
    print(f"  [report] 综合报告已生成: {report_path}")
    print(f"{'=' * 64}")
    return report_path


def _fig_to_html(fig, chart_id: str) -> str:
    """将 matplotlib figure 转为 base64 HTML img"""
    import base64
    from io import BytesIO
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode()
    return f'<img id="{chart_id}" src="data:image/png;base64,{img_b64}" alt="{chart_id}">'


def _chart_by_id(html_block: str, chart_id: str) -> str:
    """从 HTML block 中提取指定 id 的图表"""
    import re
    pattern = f'<img id="{chart_id}"[^>]*>'
    match = re.search(pattern, html_block)
    return match.group(0) if match else ""


def _load_json(filename: str) -> dict:
    """加载 JSON 结果文件（处理 BOM）"""
    path = OUTPUT_DIR / filename
    if path.exists():
        with open(path, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    return {}


def _generate_insights(prices: dict) -> str:
    """从数据中自动生成关键发现"""
    insights = ["<ul>"]

    for name, p in prices.items():
        H = hurst_exponent(p.values)
        if H is not None:
            if H > 0.55:
                insights.append(
                    f'<li>[up] <b>{name}</b>: Hurst={H:.3f}，<span class="highlight">趋势持续性显著</span>，'
                    f'适合趋势跟踪策略</li>')
            elif H < 0.45:
                insights.append(
                    f'<li>[reverse] <b>{name}</b>: Hurst={H:.3f}，<span class="highlight">均值回归倾向</span>，'
                    f'适合反转/抄底策略</li>')
            else:
                insights.append(
                    f'<li>[random] <b>{name}</b>: Hurst={H:.3f}，接近随机游走，'
                    f'<span class="warning">短期择时难度大</span></li>')

    # 添加传递熵洞察
    names = list(prices.keys())
    te_significant = []
    for src in names:
        for tgt in names:
            if src == tgt:
                continue
            te = transfer_entropy(prices[src].values, prices[tgt].values, lag=3, n_shuffles=100)
            if te["significant"]:
                te_significant.append((src, tgt, te["te"]))

    if te_significant:
        te_significant.sort(key=lambda x: x[2], reverse=True)
        top_te = te_significant[0]
        insights.append(
            f'<li>🔗 <b>最强因果</b>: {top_te[0]} → {top_te[1]} '
            f'(TE={top_te[2]:.4f})，前者的价格形态对后者有额外预测信息</li>')

    insights.append("</ul>")
    return "\n".join(insights)


# ============================================================
#  命令行入口
# ============================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="收盘价深度分析 — 多透镜挖掘纯价格信息",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python deep_analysis.py diagnose     快速诊断
  python deep_analysis.py decompose    SSA 分解
  python deep_analysis.py information   信息论分析
  python deep_analysis.py dynamics      动力学分析
  python deep_analysis.py network       网络分析
  python deep_analysis.py full          全量分析 + HTML 报告
""")
    parser.add_argument("command", nargs="?", default="full",
                        choices=["diagnose", "decompose", "information",
                                 "dynamics", "network", "full", "report"])
    args = parser.parse_args()

    print("加载数据...")
    df = load_data()
    prices = {name: df[name] for name in INDICES}
    print(f"  数据: {len(df)} 行, {df.index[0].strftime('%Y-%m-%d')} → "
          f"{df.index[-1].strftime('%Y-%m-%d')}")

    cmd = args.command

    if cmd == "diagnose":
        diagnose(prices)

    elif cmd == "decompose":
        decompose_and_report(prices)

    elif cmd == "information":
        information_analysis(prices)

    elif cmd == "dynamics":
        dynamics_analysis(prices)

    elif cmd == "network":
        network_analysis(prices)

    elif cmd == "full":
        print("\n" + "=" * 64)
        print("  收盘价深度分析 — 全量运行")
        print("=" * 64)
        diagnose(prices)
        decompose_and_report(prices)
        information_analysis(prices)
        dynamics_analysis(prices)
        network_analysis(prices)
        print("\n" + "=" * 64)
        print("  生成综合 HTML 报告...")
        print("=" * 64)
        generate_html_report(prices)

    elif cmd == "report":
        generate_html_report(prices)

    print("\n[OK] 完成")


if __name__ == "__main__":
    main()
