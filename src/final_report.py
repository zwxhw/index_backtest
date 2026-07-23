"""v8.0 — 训练驱动 + 统一配置 + 成交量过滤 + Walk-Forward"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from src.collector import load_data
from src.strategies import detect_market_regime, buy_consecutive_decline, sell_gain_pct
from src.state_strategies import train_state_strategies, run_state_adaptive_backtest, StateStrategyConfig
from src.backtest import CostConfig, RiskConfig
from src.valuation import get_ep_filter, get_panic_reversal_signal, get_pe_percentile_position
from src.factors import load_volume, vr_oversold_filter, stability_filter

OUTPUT = Path(__file__).parent.parent / 'output'
df = load_data(); cost = CostConfig(enabled=True)
vol_df = load_volume()

# 统一风控: 所有指数同参数
RISK = RiskConfig(stop_loss_pct=0.12, max_consecutive_losses=5, pause_trading_days=5,
                   trend_break_ma=0, rolling_loss_window=30, tiered_pause=True,
                   use_position_sizing=False, use_loss_scoring=True)

FILTERS = {'沪深300': 'ep', '中证500': 'panic', '中证1000': None}
FILTER_EXEMPT = {'中证1000', '沪深300'}  # 中证1000豁免, 沪深300全趋势不需要

# v8.1: 指数校准风控 — 中证1000波动大, 止损放宽
RISK_BASE = RiskConfig(stop_loss_pct=0.12, max_consecutive_losses=5, pause_trading_days=5,
                        trend_break_ma=0, rolling_loss_window=30, tiered_pause=True,
                        use_position_sizing=False, use_loss_scoring=True, cash_yield=0.02)
RISK_1000 = RiskConfig(stop_loss_pct=0.22, max_consecutive_losses=10, pause_trading_days=2,
                        trend_break_ma=0, rolling_loss_window=30, tiered_pause=True,
                        use_position_sizing=False, use_loss_scoring=True, cash_yield=0.02)
RISK_MAP = {'沪深300': RISK_BASE, '中证500': RISK_BASE, '中证1000': RISK_1000}

STATE_CN = {'bull': '牛市', 'bear': '熊市', 'sideways': '震荡'}
BIG_WF = [
    ('窗口1 19-21', '2015-01-05','2018-12-31','2019-01-02','2021-12-31'),
    ('窗口2 21-23', '2017-01-03','2020-12-31','2021-01-04','2023-12-29'),
    ('窗口3 23-26', '2019-01-02','2022-12-30','2023-01-03','2026-07-17'),
]
INDICES = ['沪深300','中证500','中证1000']
C = {'s': '#1a73e8', 'f': '#c62828', 'bh': '#9e9e9e'}

def get_filter(idx_name, prices, volume, regime=None):
    """v8.2: 估值 + VR + 稳定性, 市况感知 (熊市AND/牛市OR)"""
    filters = []
    ft = FILTERS[idx_name]

    # 估值层
    if ft == 'ep':
        if idx_name == '沪深300':
            # v8.2: PE分位数仓位缩放替代二元EP过滤
            pe_pos = get_pe_percentile_position(prices, idx_name)
            filters.append(pe_pos > 0.3)
        else:
            f = get_ep_filter(prices, idx_name)
            if f is not None: filters.append(f)
    elif ft == 'panic':
        f = get_panic_reversal_signal(df, idx_name)
        if f is not None: filters.append(f)

    # VR + 稳定性
    filters.append(stability_filter(prices))
    filters.append(vr_oversold_filter(volume))

    if len(filters) == 1:
        return filters[0]

    # v8.2: 市况感知 — 熊市AND(防御), 牛/震荡OR(参与)
    if len(filters) == 1:
        return filters[0]

    # 对齐所有过滤器
    idx = filters[0].index
    for f in filters[1:]:
        idx = idx.intersection(f.index)
    aligned = [f[idx] for f in filters]

    # 计算 AND 和 OR 结果
    result_and = aligned[0]
    result_or = aligned[0]
    for f in aligned[1:]:
        result_and = result_and & f
        result_or = result_or | f

    # 按日期: 熊市→AND, 牛/震荡→OR (中证500专属)
    if idx_name == '中证500' and regime is not None:
        common = result_and.index.intersection(regime.index)
        bear_mask = regime[common] == 'bear'
        result = result_and[common].where(bear_mask, result_or[common])
    else:
        result = result_and

    return result

# ═══════════════════ 全周期 ═══════════════════
print('全周期回测...')
full_data = []
for idx_name in INDICES:
    prices = df[idx_name].dropna()
    volume = vol_df[idx_name].dropna()
    idx = prices.index.intersection(volume.index)
    prices = prices[idx]; volume = volume[idx]
    regime = detect_market_regime(prices)
    factor_f = get_filter(idx_name, prices, volume, regime)
    cfgs = train_state_strategies(prices, regime, cost, quick=True)
    for s in ['bull','bear','sideways']:
        if s not in cfgs:
            cfgs[s] = StateStrategyConfig(s, buy_consecutive_decline, {'days':3},
                                           sell_gain_pct, {'pct':0.1})

    # v8.6: 中证1000简单 | 沪深300全趋势 | 中证500混合
    from src.strategies import buy_n_day_high, sell_trailing_stop
    if idx_name == '中证1000':
        for s in ['bull', 'bear', 'sideways']:
            cfgs[s] = StateStrategyConfig(s, buy_consecutive_decline, {'days': 3},
                                           sell_gain_pct, {'pct': 0.08})
    elif idx_name == '沪深300':
        # 沪深300: 全状态趋势跟踪 (大盘趋势性强, 不适合均值回归)
        for s in ['bull', 'bear', 'sideways']:
            cfgs[s] = StateStrategyConfig(s, buy_n_day_high, {'days': 40},
                                           sell_trailing_stop, {'pct': 0.08})
    elif idx_name != '中证1000':
        # 中证500: 牛市趋势 + 熊震训练
        bull_buy = cfgs['bull'].buy_func.__name__
        is_mr_bull = any(kw in bull_buy for kw in ['consecutive_decline','sharp_drop','rsi','pullback','ma_deviation'])
        if is_mr_bull:
            cfgs['bull'] = StateStrategyConfig('bull', buy_n_day_high, {'days': 40},
                                                sell_trailing_stop, {'pct': 0.08})
        if 'gain_pct' in cfgs['bear'].sell_func.__name__:
            cfgs['bear'].sell_params = {'pct': 0.05}
        if 'gain_pct' in cfgs['sideways'].sell_func.__name__:
            cfgs['sideways'].sell_params = {'pct': 0.08}

    use_risk = RISK_MAP[idx_name]
    use_filter = None if idx_name in FILTER_EXEMPT else factor_f
    r0 = run_state_adaptive_backtest(prices, idx_name, regime, cfgs, cost_config=cost, volume=volume)
    r1 = run_state_adaptive_backtest(prices, idx_name, regime, cfgs, cost_config=cost, risk_config=use_risk, val_filter=use_filter, volume=volume)

    bh = (prices.iloc[-1]-prices.iloc[0])/prices.iloc[0]
    bh_eq = 100000*(prices/prices.iloc[0])
    bh_dd = ((bh_eq-bh_eq.cummax())/bh_eq.cummax()).min()

    full_data.append(dict(index=idx_name, days=len(prices),
        start=str(prices.index[0])[:10], end=str(prices.index[-1])[:10],
        r0_ret=r0.total_return, r0_dd=r0.max_drawdown, r0_sh=r0.sharpe,
        r1_ret=r1.total_return, r1_dd=r1.max_drawdown, r1_sh=r1.sharpe, r1_tr=r1.num_trades,
        bh_ret=bh, bh_dd=bh_dd, eq0=r0.equity_curve, eq1=r1.equity_curve,
        states={s:c.buy_func.__name__+'+'+c.sell_func.__name__ for s,c in cfgs.items()}))

# ═══════════════════ Walk-Forward ═══════════════════
print('Walk-Forward...')
wf_data = []
for idx_name in INDICES:
    prices = df[idx_name].dropna()
    volume = vol_df[idx_name].dropna()
    idx = prices.index.intersection(volume.index)
    prices = prices[idx]; volume = volume[idx]
    regime = detect_market_regime(prices)

    for wname, ts, te, tss, tse in BIG_WF:
        train_p = prices.loc[ts:te]; test_p = prices.loc[tss:tse]
        train_r = regime.loc[ts:te]; test_r = regime.loc[tss:tse]
        cfgs_w = train_state_strategies(train_p, train_r, cost, quick=True)
        for s in ['bull','bear','sideways']:
            if s not in cfgs_w:
                cfgs_w[s] = StateStrategyConfig(s, buy_consecutive_decline, {'days':3},
                                                 sell_gain_pct, {'pct':0.1})
        # v8.6: 中证1000简单策略 | 沪深300全趋势 | 中证500牛市趋势
        from src.strategies import buy_n_day_high, sell_trailing_stop
        if idx_name == '中证1000':
            for s in ['bull', 'bear', 'sideways']:
                cfgs_w[s] = StateStrategyConfig(s, buy_consecutive_decline, {'days': 3},
                                                 sell_gain_pct, {'pct': 0.08})
        elif idx_name == '沪深300':
            for s in ['bull', 'bear', 'sideways']:
                cfgs_w[s] = StateStrategyConfig(s, buy_n_day_high, {'days': 40},
                                                 sell_trailing_stop, {'pct': 0.08})
        elif idx_name != '中证1000':
            bull_buy_w = cfgs_w['bull'].buy_func.__name__
            is_mr_bull_w = any(kw in bull_buy_w for kw in ['consecutive_decline','sharp_drop','rsi','pullback','ma_deviation'])
            if is_mr_bull_w:
                cfgs_w['bull'] = StateStrategyConfig('bull', buy_n_day_high, {'days': 40},
                                                      sell_trailing_stop, {'pct': 0.08})
            if 'gain_pct' in cfgs_w['bear'].sell_func.__name__:
                cfgs_w['bear'].sell_params = {'pct': 0.05}
            if 'gain_pct' in cfgs_w['sideways'].sell_func.__name__:
                cfgs_w['sideways'].sell_params = {'pct': 0.08}
        use_risk_w = RISK_MAP[idx_name]
        factor_w = get_filter(idx_name, test_p, volume, test_r).loc[tss:tse]
        r = run_state_adaptive_backtest(test_p, idx_name, test_r, cfgs_w,
                                        cost_config=cost, risk_config=use_risk_w, val_filter=factor_w, volume=volume)
        bh_w = (test_p.iloc[-1]-test_p.iloc[0])/test_p.iloc[0]
        wf_states = {s: c.buy_func.__name__ + '+' + c.sell_func.__name__ for s, c in cfgs_w.items()}
        wf_data.append(dict(index=idx_name, window=wname, ret=r.total_return, dd=r.max_drawdown, sh=r.sharpe, bh=bh_w, states=wf_states))

# ═══════════════════ 图表 ═══════════════════
print('图表...')
fig = plt.figure(figsize=(20,14))
fig.suptitle('A股指数策略回测 v8.0', fontsize=18, fontweight='bold', y=0.98)

for i, idx_name in enumerate(INDICES):
    fd = full_data[i]
    prices = df[idx_name].dropna()
    eq_s = pd.Series(fd['eq0'], index=prices.index[:len(fd['eq0'])])
    eq_f = pd.Series(fd['eq1'], index=prices.index[:len(fd['eq1'])])
    bh_v = 100000*(prices/prices.iloc[0])

    ax = fig.add_subplot(3,4,i*4+1)
    ax.plot(bh_v.index, bh_v.values/10000, lw=0.8, color=C['bh'], alpha=0.5, ls=':', label='B&H '+format(fd['bh_ret'],'+.1%'))
    ax.plot(eq_s.index, eq_s.values/10000, lw=1.0, color=C['s'], alpha=0.7, label='训练 '+format(fd['r0_ret'],'+.1%'))
    ax.plot(eq_f.index, eq_f.values/10000, lw=1.5, color=C['f'], label='+风控 '+format(fd['r1_ret'],'+.1%'))
    ax.axhline(y=10, color='#555', ls=':', lw=0.5)
    ax.set_title(idx_name+' 净值', fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='upper left'); ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    ax = fig.add_subplot(3,4,i*4+2)
    dd_s = (eq_s-eq_s.cummax())/eq_s.cummax()*100
    dd_f = (eq_f-eq_f.cummax())/eq_f.cummax()*100
    dd_bh = (bh_v-bh_v.cummax())/bh_v.cummax()*100
    ax.fill_between(dd_bh.index, 0, dd_bh.values, color=C['bh'], alpha=0.12, label='B&H max='+format(dd_bh.min(),'.0f')+'%')
    ax.fill_between(dd_s.index, 0, dd_s.values, color=C['s'], alpha=0.2, label='训练 max='+format(dd_s.min(),'.0f')+'%')
    ax.fill_between(dd_f.index, 0, dd_f.values, color=C['f'], alpha=0.3, label='+风控 max='+format(dd_f.min(),'.0f')+'%')
    ax.set_title(idx_name+' 回撤', fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='lower left'); ax.grid(True, alpha=0.3); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

    ax = fig.add_subplot(3,4,i*4+3)
    sub = [w for w in wf_data if w['index']==idx_name]
    x = np.arange(len(sub)); w = 0.35
    rets=[w_['ret']*100 for w_ in sub]; bhs=[w_['bh']*100 for w_ in sub]
    ax.bar(x-w/2, rets, w, color=C['f'], alpha=0.85, label='策略', edgecolor='white', lw=0.5)
    ax.bar(x+w/2, bhs, w, color=C['bh'], alpha=0.6, label='B&H', edgecolor='white', lw=0.5)
    for j,(r,b) in enumerate(zip(rets,bhs)):
        diff=r-b; clr='#2e7d32' if diff>0 else '#c62828'
        ax.annotate(format(diff,'+.0f')+'%', (x[j],max(r,b)), textcoords='offset points', xytext=(0,5), fontsize=7, color=clr, ha='center')
    ax.set_xticks(x); ax.set_xticklabels([w_['window'] for w_ in sub], fontsize=7)
    ax.set_title(idx_name+' WF', fontsize=12, fontweight='bold')
    ax.legend(fontsize=8); ax.axhline(y=0, color='#555', lw=0.5); ax.grid(True, alpha=0.3, axis='y')

ax = fig.add_subplot(3,4,4); ax.axis('off')
rows = [['指数','训练收益','+风控','回撤','B&H','超额']]
for fd in full_data:
    vs=fd['r1_ret']-fd['bh_ret']
    rows.append([fd['index'], format(fd['r0_ret'],'+.1%'), format(fd['r1_ret'],'+.1%'),
                 format(fd['r1_dd'],'.0%'), format(fd['bh_ret'],'+.1%'), format(vs,'+.1%')])
tbl=ax.table(cellText=rows, cellLoc='center', loc='center', colWidths=[0.14,0.16,0.16,0.13,0.16,0.14])
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.0,1.5)
for key,cell in tbl.get_celld().items():
    if key[0]==0: cell.set_facecolor('#1565c0'); cell.set_text_props(color='white', fontweight='bold')

ax=fig.add_subplot(3,4,8); ax.axis('off'); yp=1.0
ax.text(0.05,yp,'v8.0 配置', fontsize=12, fontweight='bold', transform=ax.transAxes); yp-=0.07
for idx_name in INDICES:
    fd=full_data[INDICES.index(idx_name)]
    ax.text(0.05,yp,idx_name,fontsize=10,fontweight='bold',transform=ax.transAxes,color=C['f']); yp-=0.04
    for s in ['bull','bear','sideways']:
        ax.text(0.08,yp,STATE_CN[s]+': '+fd['states'].get(s,'N/A'),fontsize=8,transform=ax.transAxes,color='#555'); yp-=0.03

ax=fig.add_subplot(3,4,12); ax.axis('off'); yp=1.0
ax.text(0.05,yp,'WF验证',fontsize=12,fontweight='bold',transform=ax.transAxes); yp-=0.07
for idx_name in INDICES:
    sub=[w for w in wf_data if w['index']==idx_name]
    rets=[w['ret'] for w in sub]
    compound=np.prod([1+r for r in rets])-1
    wins=sum(1 for r in rets if r>0)
    v='[通过]' if wins>=2 and compound>0 else '[未通过]'
    clr='#2e7d32' if wins>=2 and compound>0 else '#c62828'
    ax.text(0.05,yp,idx_name+': '+v,fontsize=10,fontweight='bold',transform=ax.transAxes,color=clr); yp-=0.04
    ax.text(0.08,yp,f'{wins}/3 复利{format(compound,"+.1%")}',fontsize=8,transform=ax.transAxes,color='#555'); yp-=0.05

plt.tight_layout(rect=[0,0,1,0.96])
save_path=OUTPUT/'final_report.png'; save_path.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
print('图表: '+str(save_path))

print('\n'+'='*80)
print('  v8.0 — 训练驱动 + 统一风控 + 量价过滤')
print('='*80)
for fd in full_data:
    print(f'\n{fd["index"]} ({fd["start"]}~{fd["end"]}, {fd["days"]}天)')
    for s in ['bull','bear','sideways']:
        print(f'  {STATE_CN[s]}: {fd["states"][s]}')
    print(f'  训练:  {format(fd["r0_ret"],"+.1%")}  回撤{format(fd["r0_dd"],".0%")}  夏普{fd["r0_sh"]:.2f}')
    print(f'  +风控: {format(fd["r1_ret"],"+.1%")}  回撤{format(fd["r1_dd"],".0%")}  夏普{fd["r1_sh"]:.2f}  交易{fd["r1_tr"]}')
    print(f'  B&H:   {format(fd["bh_ret"],"+.1%")}  回撤{format(fd["bh_dd"],".0%")}')
    sub=[w for w in wf_data if w['index']==fd['index']]
    for w_ in sub:
        st = w_.get('states', {})
        st_str = ' | '.join(f'{STATE_CN.get(s,s)}:{st.get(s,"?")}' for s in ['bull','bear','sideways'])
        print(f'  {w_["window"]}: {st_str}')
        print(f'    策略{format(w_["ret"],"+.1%")}  B&H{format(w_["bh"],"+.1%")}  回撤{format(w_["dd"],".0%")}')
    rets=[w['ret'] for w in sub]; compound=np.prod([1+r for r in rets])-1
    print(f'  WF: {sum(1 for r in rets if r>0)}/3 复利{format(compound,"+.1%")}')
