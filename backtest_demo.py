"""
指数策略回测 v5.0 — PyCharm 直接运行版
用法: PyCharm 里右键 Run 或 Shift+F10
"""
import sys; sys.path.insert(0, '.')
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

from src.collector import load_data
from src.strategies import *
from src.backtest import *

# ═══════════════════════════════════════════════
# 调参区
# ═══════════════════════════════════════════════
INDEX_NAME = '中证500'
BUY_FUNC   = buy_consecutive_decline
BUY_PARAMS = {'days': 2}
SELL_FUNC  = sell_n_day_low
SELL_PARAMS= {'days': 15}
ENABLE_COST   = True
ENABLE_MA200  = True
# ═══════════════════════════════════════════════

df = load_data()
print(f'数据: {df.index[0].strftime("%Y-%m-%d")} ~ {df.index[-1].strftime("%Y-%m-%d")} 共{len(df)}天')

prices = df[INDEX_NAME].dropna()
cost = CostConfig(enabled=ENABLE_COST)
ma   = 200 if ENABLE_MA200 else 0

result = run_backtest(prices, INDEX_NAME, BUY_FUNC, BUY_PARAMS, SELL_FUNC, SELL_PARAMS,
                       cost_config=cost, ma_timing_period=ma)

# ── 终端输出 ──
print(f'\n{INDEX_NAME} | {BUY_FUNC.__name__}({BUY_PARAMS}) + {SELL_FUNC.__name__}({SELL_PARAMS})')
print(f'  总收益={result.total_return:+.2%}  年化={result.cagr:+.2%}  回撤={result.max_drawdown:.2%}')
print(f'  夏普={result.sharpe:.2f}  Calmar={result.calmar:.2f}  Sortino={result.sortino:.2f}')
print(f'  胜率={result.win_rate:.1%}  交易={result.num_trades}次  盈亏比={result.profit_factor:.2f}')
print(f'  买入持有={result.buy_hold_return:+.2%}  超额={result.total_return - result.buy_hold_return:+.2%}')

# ── 图表 1: 净值曲线 + 回撤 ──
equity = pd.Series(result.equity_curve, index=prices.index)
buy_hold = 100000 * (prices / prices.iloc[0])
dd = (equity - equity.cummax()) / equity.cummax()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [3,1]}, sharex=True)

ax1.plot(equity.index, equity.values/10000, linewidth=1.2, color='#1a73e8', label='策略净值')
ax1.plot(buy_hold.index, buy_hold.values/10000, linewidth=0.8, color='#9e9e9e', alpha=0.7, label='买入持有')
ax1.fill_between(equity.index, 10, equity.values/10000, alpha=0.05, color='#1a73e8')
ax1.axhline(y=10, color='#555', linestyle='--', linewidth=0.5)
ax1.set_ylabel('资产 (万元)'); ax1.legend(loc='upper left'); ax1.grid(True, alpha=0.3)
ax1.set_title(f'{INDEX_NAME} | {BUY_FUNC.__name__}({BUY_PARAMS}) + {SELL_FUNC.__name__}({SELL_PARAMS})', fontweight='bold')

ax2.fill_between(dd.index, 0, dd.values*100, color='#d32f2f', alpha=0.3)
ax2.plot(dd.index, dd.values*100, linewidth=0.5, color='#d32f2f')
ax2.set_ylabel('回撤 %'); ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y')); ax2.xaxis.set_major_locator(mdates.YearLocator())
ax2.invert_yaxis()
plt.tight_layout(); plt.show()

# ── 图表 2: 交易标记 ──
trades = result.trades
if trades:
    recent = prices.index[-500] if len(prices) > 500 else prices.index[0]
    rp = prices.loc[recent:]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(rp.index, rp.values, linewidth=0.8, color='#333', alpha=0.5)
    for t in trades:
        try:
            bd, sd = pd.Timestamp(t.buy_date), pd.Timestamp(t.sell_date)
            if bd >= recent or sd >= recent:
                c = '#2e7d32' if t.return_pct > 0 else '#c62828'
                ax.scatter(max(bd,recent), t.buy_price, marker='^', color=c, s=60, zorder=5)
                ax.scatter(max(sd,recent), t.sell_price, marker='v', color=c, s=60, zorder=5)
                ax.plot([max(bd,recent), max(sd,recent)], [t.buy_price, t.sell_price], linewidth=0.6, color=c, alpha=0.4)
        except: pass
    ax.set_ylabel(INDEX_NAME); ax.grid(True, alpha=0.3)
    ax.set_title(f'交易标记 (▲买 ▼卖 | 绿盈红亏) | {len(trades)}笔 | 胜率{result.win_rate:.1%}')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    plt.tight_layout(); plt.show()

    # 盈亏直方图
    rets = [t.return_pct*100 for t in trades]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.hist(rets, bins=30, color='#1a73e8', alpha=0.7, edgecolor='white')
    ax.axvline(x=0, color='#d32f2f', linestyle='--')
    ax.set_xlabel('收益率 %'); ax.set_ylabel('次数')
    ax.set_title(f'盈亏分布 | 均值{np.mean(rets):+.2f}%'); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.show()
