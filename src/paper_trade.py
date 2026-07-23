"""v8.6 纸盘交易 — 中证500 + 沪深300 双指数"""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd, numpy as np, json
from datetime import datetime

from src.collector import load_data, IndexDataCollector
from src.strategies import detect_market_regime, buy_consecutive_decline, sell_gain_pct, buy_n_day_high, sell_trailing_stop
from src.state_strategies import train_state_strategies, run_state_adaptive_backtest, StateStrategyConfig
from src.backtest import CostConfig, RiskConfig

OUTPUT = Path(__file__).parent.parent / 'output'
INITIAL = 100_000

INDICES = {
    '中证500': RiskConfig(stop_loss_pct=0.12, max_consecutive_losses=5, pause_trading_days=5,
                           trend_break_ma=0, rolling_loss_window=30, tiered_pause=True,
                           use_loss_scoring=True),
    '沪深300': RiskConfig(stop_loss_pct=0.12, max_consecutive_losses=5, pause_trading_days=5,
                           trend_break_ma=0, rolling_loss_window=30, tiered_pause=True,
                           use_loss_scoring=True),
    '中证1000': RiskConfig(stop_loss_pct=0.22, max_consecutive_losses=10, pause_trading_days=2,
                           trend_break_ma=0, rolling_loss_window=30, tiered_pause=True,
                           use_loss_scoring=True),
}

_paper_state = {}  # {index: {cash, shares, entry_price, buy_date, losses, pause_until}}


def _state_file(idx): return OUTPUT / f'paper_state_{idx}.json'
def _log_file(idx): return OUTPUT / f'paper_log_{idx}.csv'


def run():
    collector = IndexDataCollector()
    collector.update()
    df = load_data()

    for idx_name, risk_cfg in INDICES.items():
        _run_one(df, idx_name, risk_cfg)


def _run_one(df, idx_name, risk_cfg):
    prices = df[idx_name].dropna()
    regime = detect_market_regime(prices)

    # 训练
    cutoff = prices.index[-1] - pd.DateOffset(years=4)
    train_p = prices[prices.index >= cutoff]
    train_r = regime[regime.index >= cutoff]
    cfgs = train_state_strategies(train_p, train_r, CostConfig(enabled=True), quick=True)
    for s in ['bull','bear','sideways']:
        if s not in cfgs:
            cfgs[s] = StateStrategyConfig(s, buy_consecutive_decline, {'days':3}, sell_gain_pct, {'pct':0.1})

    # v8.6: 策略覆盖
    if idx_name == '中证1000':
        for s in ['bull', 'bear', 'sideways']:
            cfgs[s] = StateStrategyConfig(s, buy_consecutive_decline, {'days': 3},
                                           sell_gain_pct, {'pct': 0.08})
    elif idx_name == '沪深300':
        for s in ['bull','bear','sideways']:
            cfgs[s] = StateStrategyConfig(s, buy_n_day_high, {'days':40}, sell_trailing_stop, {'pct':0.08})
    else:
        bull_buy = cfgs['bull'].buy_func.__name__
        if any(kw in bull_buy for kw in ['consecutive_decline','sharp_drop','rsi','pullback']):
            cfgs['bull'] = StateStrategyConfig('bull', buy_n_day_high, {'days':40}, sell_trailing_stop, {'pct':0.08})

    # 加载状态
    st = _load_state(idx_name)
    cash = st['cash']; shares = st['shares']; entry_price = st['entry_price']
    buy_date = st['buy_date']; losses = st['losses']; pause_until = st['pause_until']

    today = prices.index[-1]
    today_close = prices.iloc[-1]

    # 信号判断
    is_buy = shares == 0 and _should_buy(prices, cfgs, regime)
    is_sell = shares > 0 and _should_sell(prices, cfgs, regime, entry_price, idx_name, risk_cfg, losses, pause_until, today)

    slip_buy = today_close * 1.0005
    slip_sell = today_close * 0.9995
    action = 'hold'; fill_price = today_close

    if is_buy and cash > 0:
        fill_price = slip_buy
        invest = cash * 0.95
        shares = invest / fill_price
        entry_price = fill_price
        cash -= invest
        buy_date = str(today.date())
        action = 'buy'
    elif is_sell and shares > 0:
        fill_price = slip_sell
        cash += shares * fill_price
        pnl = (fill_price - entry_price) / entry_price
        if pnl <= 0:
            losses.append(str(today.date()))
            recent = [d for d in losses if pd.Timestamp(d) >= today - pd.DateOffset(days=30)]
            if len(recent) >= risk_cfg.max_consecutive_losses:
                pause_until = str((today + pd.DateOffset(days=risk_cfg.pause_trading_days)).date())
                losses.clear()
        else:
            losses.clear()
            pause_until = None
        shares = 0; entry_price = 0; buy_date = None
        action = 'sell'

    total_value = cash + shares * today_close
    pnl_pct = (total_value - INITIAL) / INITIAL

    # 日志
    log_entry = {
        'date': str(today.date()), 'index': idx_name, 'action': action,
        'fill_price': round(fill_price,2), 'shares': round(shares,4),
        'cash': round(cash,2), 'total_value': round(total_value,2),
        'pnl_pct': round(pnl_pct,6),
    }
    _append_log(idx_name, log_entry)
    _save_state(idx_name, cash, shares, entry_price, buy_date, losses, pause_until)

    # 输出
    cn = {'bull':'牛市','bear':'熊市','sideways':'震荡'}
    print(f"\n{'='*50}")
    print(f"  {idx_name} 纸盘 v8.6 — {today.date()}")
    print(f"{'='*50}")
    print(f"  收盘: {today_close:.2f}")
    emoji = '📈 买入' if action=='buy' else '📉 卖出' if action=='sell' else '⏸️ 持仓' if shares>0 else '⏸️ 空仓'
    print(f"  信号: {emoji}")
    if action in ('buy','sell'):
        print(f"  成交价: {fill_price:.2f}")
    print(f"  持仓: {shares:.0f}股  现金: ¥{cash:,.0f}")
    print(f"  总资产: ¥{total_value:,.0f}  ({pnl_pct*100:+.2f}%)")
    print(f"  状态: {cn.get(str(regime.iloc[-1]), str(regime.iloc[-1]))}")
    if pause_until:
        print(f"  ⚠️ 暂停至 {pause_until}")


def _should_buy(prices, cfgs, regime):
    today_state = regime.iloc[-1]
    cfg = cfgs.get(today_state)
    if cfg is None: return False
    try:
        signal = cfg.buy_func(prices, **cfg.buy_params)
        return bool(signal.iloc[-1])
    except: return False


def _should_sell(prices, cfgs, regime, entry_price, idx_name, risk_cfg, losses, pause_until, today):
    if pause_until and pd.Timestamp(today) <= pd.Timestamp(pause_until):
        return False
    if entry_price > 0:
        today_close = prices.iloc[-1]
        if (entry_price - today_close) / entry_price >= risk_cfg.stop_loss_pct:
            return True
        if (today_close - entry_price) / entry_price >= 0.10:
            return True
    today_state = regime.iloc[-1]
    cfg = cfgs.get(today_state)
    if cfg is None: return True
    try:
        signal = cfg.sell_func(prices, **cfg.sell_params)
        return bool(signal.iloc[-1])
    except: return False


def _load_state(idx):
    f = _state_file(idx)
    if f.exists():
        return json.loads(f.read_text())
    return {'cash': INITIAL, 'shares': 0, 'entry_price': 0, 'buy_date': None, 'losses': [], 'pause_until': None}


def _save_state(idx, cash, shares, entry_price, buy_date, losses, pause_until):
    _state_file(idx).write_text(json.dumps({
        'cash': cash, 'shares': shares, 'entry_price': entry_price,
        'buy_date': buy_date, 'losses': losses, 'pause_until': pause_until
    }, indent=2, ensure_ascii=False))


def _append_log(idx, entry):
    f = _log_file(idx)
    pd.DataFrame([entry]).to_csv(f, mode='a', header=not f.exists(), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    run()
