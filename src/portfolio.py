"""
策略组合优化 (v6.1) — 相关性、仓位分配、组合净值、动态调仓
"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd, numpy as np

from src.collector import load_data
from src.strategies import detect_market_regime, buy_consecutive_decline, sell_gain_pct
from src.state_strategies import train_state_strategies, run_state_adaptive_backtest, StateStrategyConfig
from src.backtest import CostConfig

OUTPUT = Path(__file__).parent.parent / 'output'
df = load_data(); cost = CostConfig(enabled=True)

# Walk-Forward 窗口
BIG_WF = [
    ('2019-2021', '2015-01-05','2018-12-31','2019-01-02','2021-12-31'),
    ('2021-2023', '2017-01-03','2020-12-31','2021-01-04','2023-12-29'),
    ('2023-2026', '2019-01-02','2022-12-30','2023-01-03','2026-07-17'),
]

INDICES = ['沪深300', '中证500', '中证1000']
RISK_FREE = 0.02

# ═══════════════════════════════════════════════
# 1. 获取各指数 Walk-Forward 样本外净值曲线
# ═══════════════════════════════════════════════

print('=' * 70)
print('  策略组合优化分析')
print('=' * 70)

all_eq = {}   # idx_name -> list of daily equity
all_ret = {}  # idx_name -> list of daily returns
all_dates = {}

for idx_name in INDICES:
    prices = df[idx_name].dropna()
    regime = detect_market_regime(prices)

    combined_eq = []
    combined_ret = []
    combined_dates = []

    for wname, ts, te, tss, tse in BIG_WF:
        train_p = prices.loc[ts:te]
        test_p = prices.loc[tss:tse]
        train_r = regime.loc[ts:te]
        test_r = regime.loc[tss:tse]

        cfgs_w = train_state_strategies(train_p, train_r, cost, quick=True)
        for s in ['bull','bear','sideways']:
            if s not in cfgs_w:
                cfgs_w[s] = StateStrategyConfig(state=s, buy_func=buy_consecutive_decline,
                    buy_params={'days':3}, sell_func=sell_gain_pct, sell_params={'pct':0.1})

        r = run_state_adaptive_backtest(test_p, idx_name, test_r, cfgs_w, cost_config=cost)
        eq = pd.Series(r.equity_curve, index=test_p.index)

        combined_eq.extend(eq.values.tolist())
        combined_dates.extend(test_p.index.tolist())

    all_eq[idx_name] = np.array(combined_eq)
    all_dates[idx_name] = combined_dates

    # 日收益率
    rets = np.diff(combined_eq) / combined_eq[:-1]
    all_ret[idx_name] = rets

    compound = combined_eq[-1] / combined_eq[0] - 1
    vol = np.std(rets) * np.sqrt(252)
    sharpe = (np.mean(rets) * 252 - RISK_FREE) / vol if vol > 0 else 0
    max_dd = 0.0
    peak = combined_eq[0]
    for v in combined_eq:
        peak = max(peak, v)
        dd = (peak - v) / peak
        max_dd = max(max_dd, dd)

    print(f'\n{idx_name}: 复利={compound:+.1%}  年化波动={vol:.1%}  夏普={sharpe:+.2f}  最大回撤={max_dd:.1%}')

# ═══════════════════════════════════════════════
# 2. 相关性分析
# ═══════════════════════════════════════════════

# 对齐收益率（取最短长度）
min_len = min(len(all_ret[i]) for i in INDICES)
aligned = {}
for i in INDICES:
    aligned[i] = all_ret[i][:min_len]

corr_matrix = np.zeros((3, 3))
for ii, i1 in enumerate(INDICES):
    for jj, i2 in enumerate(INDICES):
        corr_matrix[ii, jj] = np.corrcoef(aligned[i1], aligned[i2])[0, 1]

print(f'\n{"─"*50}')
print('  日收益率相关性矩阵')
print(f'{"─"*50}')
print(f'           {"":>8}{INDICES[0]:>8}{INDICES[1]:>8}{INDICES[2]:>8}')
for ii, i1 in enumerate(INDICES):
    row = f'  {i1:>8}'
    for jj in range(3):
        row += f'{corr_matrix[ii, jj]:>8.3f}'
    print(row)

avg_corr = (corr_matrix.sum() - 3) / 6  # off-diagonal average
print(f'\n  平均相关系数: {avg_corr:.3f} {"⚠ 高度相关" if avg_corr > 0.7 else "✓ 可以分散"}')

# ═══════════════════════════════════════════════
# 3. 仓位分配优化
# ═══════════════════════════════════════════════

ret_matrix = np.column_stack([aligned[i] for i in INDICES])
n_assets = 3

# 3a. 等权
w_eq = np.array([1/3, 1/3, 1/3])

# 3b/c/d. 网格搜索最优权重 (步长 5%)
w_eq = np.array([1/3, 1/3, 1/3])

best_sharpe_w = w_eq.copy(); best_sharpe = -999
best_rp_w = w_eq.copy(); best_rp_score = 999
best_mv_w = w_eq.copy(); best_mv_vol = 999

for w1 in np.arange(0, 1.01, 0.05):
    for w2 in np.arange(0, 1.01 - w1, 0.05):
        w3 = 1.0 - w1 - w2
        if w3 < -0.001:
            continue
        w = np.array([w1, w2, w3])
        w = w / w.sum()
        port_ret = ret_matrix @ w
        mu = np.mean(port_ret) * 252
        sigma = np.std(port_ret) * np.sqrt(252) + 1e-10

        # 最大夏普
        sharpe = (mu - RISK_FREE) / sigma
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_sharpe_w = w.copy()

        # 风险平价: 各资产风险贡献越接近越好
        if sigma > 1e-8:
            cov = np.cov(ret_matrix.T) * 252
            marginal = cov @ w
            rc = w * marginal
            target_rc = sigma / n_assets
            rp_score = np.sum((rc - target_rc) ** 2)
            if rp_score < best_rp_score:
                best_rp_score = rp_score
                best_rp_w = w.copy()

        # 最小方差
        if sigma < best_mv_vol:
            best_mv_vol = sigma
            best_mv_w = w.copy()

w_sharpe = best_sharpe_w
w_rp = best_rp_w
w_mv = best_mv_w

# ═══════════════════════════════════════════════
# 4. 各方案组合表现
# ═══════════════════════════════════════════════

schemes = {
    '等权 1/3': w_eq,
    '最大夏普': w_sharpe,
    '风险平价': w_rp,
    '最小方差': w_mv,
}

print(f'\n{"─"*70}')
print('  仓位分配方案')
print(f'{"─"*70}')
print(f'  {"方案":>10}  {"沪深300":>8}  {"中证500":>8}  {"中证1000":>8}')
for name, w in schemes.items():
    print(f'  {name:>10}  {w[0]:>7.1%}  {w[1]:>7.1%}  {w[2]:>7.1%}')

print(f'\n{"─"*70}')
print('  各方案组合表现 (样本外 Walk-Forward)')
print(f'{"─"*70}')
print(f'  {"方案":>10}  {"复利":>8}  {"年化波动":>8}  {"夏普":>6}  {"最大回撤":>8}')

for name, w in schemes.items():
    port_ret = ret_matrix @ w
    compound = np.prod(1 + port_ret) - 1
    vol = np.std(port_ret) * np.sqrt(252)
    sharpe = (np.mean(port_ret) * 252 - RISK_FREE) / vol if vol > 0 else 0

    # 组合净值
    eq = 100000 * np.cumprod(1 + port_ret)
    max_dd = 0.0
    peak = eq[0]
    for v in eq:
        peak = max(peak, v)
        dd = (peak - v) / peak
        max_dd = max(max_dd, dd)

    print(f'  {name:>10}  {compound:>7.1%}  {vol:>7.1%}  {sharpe:>6.2f}  {max_dd:>7.1%}')

# ═══════════════════════════════════════════════
# 5. 动态调仓规则 (回撤减仓)
# ═══════════════════════════════════════════════

print(f'\n{"─"*70}')
print('  动态调仓: 某策略回撤 > 20% (rolling 60d) → 权重减半 → 转移至其他')
print(f'{"─"*70}')

DD_THRESHOLD = 0.20
LOOKBACK = 60
base_w = w_sharpe.copy()
current_w = base_w.copy()
eq = 100000.0
asset_eq = np.ones(n_assets) * (100000 * base_w)  # 各策略独立净值（用于计算回撤）
eq_history = [eq]

for t in range(len(port_ret)):
    # 更新各策略独立净值
    for j in range(n_assets):
        asset_eq[j] *= (1 + ret_matrix[t, j])

    # 每 20 天检查一次是否需要调仓
    if t > LOOKBACK and t % 20 == 0:
        new_w = base_w.copy()
        needs_rebalance = False
        for j in range(n_assets):
            # 滚动 60 天回撤
            start_val = np.max(asset_eq * 1.0)  # simplified
            # 更简单的方法：看最近60天收益
            if t >= LOOKBACK:
                recent_ret = np.prod(1 + ret_matrix[t-LOOKBACK:t, j]) - 1
                if recent_ret < -DD_THRESHOLD:
                    # 该策略减半
                    new_w[j] = base_w[j] * 0.5
                    needs_rebalance = True

        if needs_rebalance:
            # 归一化，剩余权重分配给其他策略
            new_w = new_w / new_w.sum()
            current_w = new_w

    # 组合收益
    port_ret_t = np.dot(current_w, ret_matrix[t])
    eq *= (1 + port_ret_t)
    eq_history.append(eq)

eq_dynamic = np.array(eq_history)
compound_dyn = eq_dynamic[-1] / eq_dynamic[0] - 1
dyn_ret = np.diff(eq_dynamic) / eq_dynamic[:-1]
vol_dyn = np.std(dyn_ret) * np.sqrt(252)
sharpe_dyn = (np.mean(dyn_ret) * 252 - RISK_FREE) / vol_dyn if vol_dyn > 0 else 0

max_dd_dyn = 0.0
peak = eq_dynamic[0]
for v in eq_dynamic:
    peak = max(peak, v)
    dd = (peak - v) / peak
    max_dd_dyn = max(max_dd_dyn, dd)

print(f'  动态调仓: 复利={compound_dyn:+.1%}  波动={vol_dyn:.1%}  夏普={sharpe_dyn:.2f}  回撤={max_dd_dyn:.1%}')

# ═══════════════════════════════════════════════
# 6. 结论
# ═══════════════════════════════════════════════

print(f'\n{"="*70}')
print('  组合优化结论')
print(f'{"="*70}')

# 推荐权重
best_name = max(schemes, key=lambda n: np.mean(ret_matrix @ schemes[n]) * 252 / (np.std(ret_matrix @ schemes[n]) * np.sqrt(252) + 1e-10))
best_w = schemes[best_name]

print(f'  推荐方案: {best_name}')
print(f'  推荐权重: 沪深300={best_w[0]:.0%}  中证500={best_w[1]:.0%}  中证1000={best_w[2]:.0%}')

combined_rets = ret_matrix @ best_w
compound = np.prod(1 + combined_rets) - 1
vol = np.std(combined_rets) * np.sqrt(252)
print(f'  组合复利: {compound:+.1%}')
print(f'  组合夏普: {(np.mean(combined_rets)*252 - RISK_FREE)/vol:.2f}' if vol > 0 else 'N/A')

# 对比单策略
print(f'\n  单策略 vs 组合:')
for j, idx in enumerate(INDICES):
    s_ret = aligned[idx]
    s_compound = np.prod(1 + s_ret) - 1
    print(f'    {idx}: 复利={s_compound:+.1%}  权重建议={best_w[j]:.0%}')

if avg_corr > 0.8:
    print(f'\n  ⚠ 策略间高度相关 (r={avg_corr:.2f})，分散效果有限。')
    print(f'  建议: 集中投资夏普最高的单一策略，而非等权分配。')
else:
    print(f'\n  ✓ 策略间相关性适中 (r={avg_corr:.2f})，组合可有效降低波动。')
