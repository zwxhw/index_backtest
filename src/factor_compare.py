"""
因子对比可视化 — 每次加新因子跑一次

用法:
    python -m src.factor_compare                  # 默认五组对比
    python -m src.factor_compare --save output/对比图.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd, numpy as np
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from typing import Optional

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from src.collector import load_data
from src.strategies import detect_market_regime
from src.state_strategies import train_state_strategies, run_state_adaptive_backtest
from src.backtest import CostConfig, RiskConfig
from src.valuation import (
    get_ep_filter, get_volume_filter, get_panic_reversal_signal, get_vol_target_position,
)

# v6.1 风控放宽
RISK = {
    '沪深300':  RiskConfig(stop_loss_pct=0.10, max_consecutive_losses=5, pause_trading_days=5, trend_break_ma=0),
    '中证500':  RiskConfig(stop_loss_pct=0.12, max_consecutive_losses=5, pause_trading_days=5, trend_break_ma=0),
    '中证1000': RiskConfig(stop_loss_pct=0.07, max_consecutive_losses=3, pause_trading_days=15, trend_break_ma=60),
}

# ═══════════════════════════════════════════════
# 对照组定义
# ═══════════════════════════════════════════════
GROUPS = [
    {
        'label': 'v5.0 (基准)',
        'risk': None, 'val': None, 'pos': None,
        'color': '#9e9e9e', 'ls': '-', 'lw': 1.0,
    },
    {
        'label': 'v5.2 (+风控+EP)',
        'risk': RISK, 'val': 'ep', 'pos': None,
        'color': '#1a73e8', 'ls': '-', 'lw': 1.5,
    },
    {
        'label': '+量比过滤',
        'risk': RISK, 'val': 'volume', 'pos': None,
        'color': '#e37400', 'ls': '--', 'lw': 1.2,
    },
    {
        'label': '+情绪反转',
        'risk': RISK, 'val': 'panic', 'pos': None,
        'color': '#0d904f', 'ls': '--', 'lw': 1.2,
    },
    {
        'label': '+波动率仓位',
        'risk': RISK, 'val': 'ep', 'pos': 'vol_target',
        'color': '#c62828', 'ls': '-.', 'lw': 1.5,
    },
]

WINDOWS = [
    ('W1 19-21', '2015-01-05','2018-12-31','2019-01-02','2021-12-31'),
    ('W2 21-23', '2017-01-03','2020-12-31','2021-01-04','2023-12-29'),
    ('W3 23-26', '2019-01-02','2022-12-30','2023-01-03','2026-07-15'),
]


def _build_filter(df, idx_name, val_type):
    """根据类型构建过滤器"""
    if val_type == 'ep':
        return get_ep_filter(df[idx_name].dropna(), idx_name)
    elif val_type == 'volume':
        return get_volume_filter(df, idx_name)
    elif val_type == 'panic':
        return get_panic_reversal_signal(df, idx_name)
    return None


def _build_positioner(df, idx_name, pos_type):
    if pos_type == 'vol_target':
        return get_vol_target_position(df, idx_name)
    return None


def _get_risk(risk_cfg, idx_name):
    if risk_cfg is None:
        return None
    if isinstance(risk_cfg, dict):
        return risk_cfg.get(idx_name)
    return risk_cfg


def run_comparison(show_plots=True, save_path=None):
    df = load_data(); cost = CostConfig(enabled=True)
    indices = ['沪深300', '中证500', '中证1000']

    # ── 全期回测 ──
    full_results = []
    for idx_name in indices:
        prices = df[idx_name].dropna()
        regime = detect_market_regime(prices)
        cfgs = train_state_strategies(prices, regime, cost, quick=True)

        for g in GROUPS:
            risk = _get_risk(g['risk'], idx_name)
            val = _build_filter(df, idx_name, g['val'])
            pos = _build_positioner(df, idx_name, g['pos'])

            # 如果同时有 val 和 pos, val 只过滤、pos 控制仓位
            r = run_state_adaptive_backtest(prices, idx_name, regime, cfgs, cost_config=cost,
                                             risk_config=risk, val_filter=val)

            full_results.append({
                'index': idx_name, 'group': g['label'],
                'ret': r.total_return, 'dd': r.max_drawdown,
                'sharpe': r.sharpe, 'calmar': r.calmar,
                'eq': r.equity_curve, 'trades': r.num_trades,
            })

    df_full = pd.DataFrame(full_results)

    # ── Walk-Forward ──
    wf_results = []
    for idx_name in indices:
        prices = df[idx_name].dropna()
        regime = detect_market_regime(prices)

        for wname, ts, te, tss, tse in WINDOWS:
            train_p = prices.loc[ts:te]; test_p = prices.loc[tss:tse]
            if len(train_p) < 200 or len(test_p) < 60: continue
            train_r = regime.loc[ts:te]; test_r = regime.loc[tss:tse]
            cfgs_w = train_state_strategies(train_p, train_r, cost, quick=True)
            if len(cfgs_w) < 2: continue

            for g in GROUPS:
                risk = _get_risk(g['risk'], idx_name)
                val_full = _build_filter(df, idx_name, g['val'])
                pos_full = _build_positioner(df, idx_name, g['pos'])
                val_w = val_full.loc[tss:tse] if val_full is not None else None
                pos_w = pos_full.loc[tss:tse] if pos_full is not None else None

                r = run_state_adaptive_backtest(test_p, idx_name, test_r, cfgs_w, cost_config=cost,
                                                 risk_config=risk, val_filter=val_w)

                wf_results.append({
                    'index': idx_name, 'window': wname, 'group': g['label'],
                    'ret': r.total_return, 'dd': r.max_drawdown,
                })

    df_wf = pd.DataFrame(wf_results)

    # ═══════════════════════════════════════════
    # 图表: 3行(指数) x 3列(净值/回撤/WF)
    # ═══════════════════════════════════════════
    fig = plt.figure(figsize=(20, 13))
    fig.suptitle('多因子对比: v5.0 ~ v5.3', fontsize=16, fontweight='bold', y=0.99)

    for i, idx_name in enumerate(indices):
        prices = df[idx_name].dropna()

        # 净值曲线
        ax = fig.add_subplot(3, 3, i * 3 + 1)
        bh = 100000 * (prices / prices.iloc[0])
        ax.plot(bh.index, bh.values / 10000, linewidth=0.5, color='#ff8f00', alpha=0.4, linestyle=':', label='买入持有')
        ax.axhline(y=10, color='#555', linestyle=':', linewidth=0.5)

        for g in GROUPS:
            row = df_full[(df_full['index'] == idx_name) & (df_full['group'] == g['label'])]
            if row.empty: continue
            eq = pd.Series(row.iloc[0]['eq'], index=prices.index)
            ax.plot(eq.index, eq.values / 10000, linewidth=g['lw'], color=g['color'],
                    linestyle=g['ls'], alpha=0.85, label=g['label'])

        ax.set_title(f'{idx_name} 净值曲线', fontsize=12, fontweight='bold')
        ax.legend(fontsize=6, loc='upper left', ncol=2)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax.xaxis.set_major_locator(mdates.YearLocator())

        # 回撤
        ax = fig.add_subplot(3, 3, i * 3 + 2)
        for g in GROUPS:
            row = df_full[(df_full['index'] == idx_name) & (df_full['group'] == g['label'])]
            if row.empty: continue
            eq = pd.Series(row.iloc[0]['eq'], index=prices.index)
            dd = (eq - eq.cummax()) / eq.cummax() * 100
            label = f"{g['label']} max={dd.min():.0f}%"
            ax.fill_between(dd.index, 0, dd.values, color=g['color'], alpha=0.15)
            ax.plot(dd.index, dd.values, linewidth=0.5, color=g['color'], alpha=0.5, label=label)

        ax.set_title(f'{idx_name} 回撤', fontsize=12, fontweight='bold')
        ax.legend(fontsize=6, loc='lower left', ncol=2)
        ax.grid(True, alpha=0.3); ax.invert_yaxis()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax.xaxis.set_major_locator(mdates.YearLocator())

        # Walk-Forward
        ax = fig.add_subplot(3, 3, i * 3 + 3)
        sub = df_wf[df_wf['index'] == idx_name]
        if sub.empty: continue
        wnames = sub['window'].unique()
        n_grp = len(GROUPS)
        x = np.arange(len(wnames))
        bar_w = 0.8 / n_grp

        for gi, g in enumerate(GROUPS):
            vals = []
            for w in wnames:
                r = sub[(sub['window'] == w) & (sub['group'] == g['label'])]
                vals.append(r.iloc[0]['ret'] * 100 if not r.empty else 0)
            ax.bar(x + gi * bar_w, vals, bar_w, color=g['color'], alpha=0.85, label=g['label'], edgecolor='white', linewidth=0.3)

        ax.set_xticks(x + bar_w * (n_grp - 1) / 2)
        ax.set_xticklabels(wnames, fontsize=8)
        ax.set_title(f'{idx_name} Walk-Forward 窗口收益', fontsize=12, fontweight='bold')
        ax.legend(fontsize=6, loc='lower left', ncol=2)
        ax.axhline(y=0, color='#555', linewidth=0.5)
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # ── 终端摘要表 ──
    print(f"\n{'='*90}")
    print(f"多因子对比: v5.0 ~ v5.3")
    print(f"{'='*90}")
    for idx_name in indices:
        print(f"\n{'─'*80}")
        print(f"  [{idx_name}]")
        print(f"  {'配置':<22} {'收益':>8} {'回撤':>7} {'夏普':>6} {'Calmar':>6} {'交易':>5}")
        print(f"  {'─'*54}")

        baseline_dd = None
        for g in GROUPS:
            row = df_full[(df_full['index'] == idx_name) & (df_full['group'] == g['label'])]
            if row.empty: continue
            r = row.iloc[0]
            if baseline_dd is None: baseline_dd = r['dd']
            dd_chg = f"{(1 - r['dd']/baseline_dd)*100:+.0f}%" if baseline_dd > 0 else '-'
            print(f"  {g['label']:<22} {r['ret']:>+7.1%} {r['dd']:>6.1%} {r['sharpe']:>6.2f} {r['calmar']:>6.2f} {r['trades']:>5}  dd{d if (d:=f'{dd_chg}') else ''} {dd_chg}")

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"\n图表已保存: {save_path}")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    return df_full, df_wf


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', type=str, default=None)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    save = args.save or str(Path(__file__).parent.parent / 'output' / 'factor_comparison.png')
    run_comparison(show_plots=not args.no_show, save_path=save)
