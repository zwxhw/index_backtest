"""
策略调试工具 — 自由修改参数，实时看回测结果

用法：
    1. 修改下方 CONFIG 区域的参数
    2. 运行: PYTHONIOENCODING=utf-8 python debug.py
    3. 观察输出，反复调整直到满意
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from src.collector import load_data
from src.strategies import (
    buy_consecutive_decline,
    buy_yesterday_up,
    buy_integer_breakdown,
    sell_gain_pct,
    sell_integer_breakup,
)
from src.backtest import run_backtest

# ╔══════════════════════════════════════════════════════════╗
# ║          修 改 这 些 参 数 来 调 试 策 略               ║
# ╚══════════════════════════════════════════════════════════╝

# ── 选择指数 ──
INDEX = "中证500"          # 可选: "沪深300" | "中证500" | "中证1000"

# ── 选择买入策略 ──
BUY_STRATEGY = buy_consecutive_decline   # 可选: buy_consecutive_decline | buy_yesterday_up | buy_integer_breakdown
BUY_PARAMS = {"days": 3}                 # 参数说明见下方

# ── 选择卖出策略 ──
SELL_STRATEGY = sell_gain_pct            # 可选: sell_gain_pct | sell_integer_breakup
SELL_PARAMS = {"pct": 0.02}              # 参数说明见下方

# ── 初始资金 ──
INITIAL_CAPITAL = 100_000

# ── 显示设置 ──
SHOW_ALL_TRADES = False    # True=显示全部交易明细, False=只显示前10和后10笔
SHOW_EQUITY_CURVE = False  # True=打印每日净值曲线 (会很长)

# ╔══════════════════════════════════════════════════════════╗
# ║  买入策略参数说明:                                       ║
# ║  buy_consecutive_decline: days=2/3/4/5 (连跌N天买入)    ║
# ║  buy_yesterday_up:       无参数                         ║
# ║  buy_integer_breakdown:  round_to=50/100/200 (跌破整数)  ║
# ║                                                         ║
# ║  卖出策略参数说明:                                       ║
# ║  sell_gain_pct:          pct=0.01/0.02/0.03/0.05/0.10  ║
# ║  sell_integer_breakup:   round_to=50/100/200 (突破整数)  ║
# ╚══════════════════════════════════════════════════════════╝


def main():
    # 加载数据
    df = load_data()
    prices = df[INDEX].dropna()

    print("=" * 70)
    print(f"  策略回测: {INDEX}")
    print(f"  时间范围: {prices.index[0].strftime('%Y-%m-%d')} → {prices.index[-1].strftime('%Y-%m-%d')}")
    print(f"  交易日数: {len(prices)}")
    print(f"  买入策略: {BUY_STRATEGY.__name__}({BUY_PARAMS})")
    print(f"  卖出策略: {SELL_STRATEGY.__name__}({SELL_PARAMS})")
    print(f"  初始资金: {INITIAL_CAPITAL:,} 元")
    print("=" * 70)

    # 运行回测
    result = run_backtest(
        prices=prices,
        index_name=INDEX,
        buy_signal_func=BUY_STRATEGY,
        buy_params=BUY_PARAMS,
        sell_signal_func=SELL_STRATEGY,
        sell_params=SELL_PARAMS,
        initial_capital=INITIAL_CAPITAL,
    )

    # ── 绩效总览 ────────────────────────────────────────
    buy_hold_value = INITIAL_CAPITAL * (1 + result.buy_hold_return)
    final_value = INITIAL_CAPITAL * (1 + result.total_return)

    print(f"\n{'═' * 70}")
    print(f"  📈 绩效总览")
    print(f"{'═' * 70}")
    print(f"  最终资产:       {final_value:>15,.0f} 元  (初始 {INITIAL_CAPITAL:,})")
    print(f"  总收益率:       {result.total_return:>+15.2%}")
    print(f"  年化收益率:     {result.cagr:>+15.2%}")
    print(f"  买入持有基准:   {result.buy_hold_return:>+15.2%}  (同期 buy & hold)")
    print(f"  超额收益:       {result.total_return - result.buy_hold_return:>+15.2%}")
    print(f"  ─────────────────────────────────")
    print(f"  最大回撤:       {result.max_drawdown:>15.2%}")
    print(f"  夏普比率:       {result.sharpe:>15.2f}")
    print(f"  胜率:           {result.win_rate:>15.1%}")
    print(f"  交易次数:       {result.num_trades:>15} 次")

    # ── 交易明细 ────────────────────────────────────────
    trades = result.trades
    print(f"\n{'═' * 70}")
    print(f"  📋 交易明细 ({len(trades)} 笔)")
    print(f"{'═' * 70}")

    if len(trades) == 0:
        print("  无交易记录（策略全程未触发买入信号）")
    else:
        # 盈亏统计
        wins = [t for t in trades if t.return_pct > 0]
        losses = [t for t in trades if t.return_pct <= 0]
        avg_win = sum(t.return_pct for t in wins) / len(wins) if wins else 0
        avg_loss = sum(t.return_pct for t in losses) / len(losses) if losses else 0
        avg_hold = sum(t.hold_days for t in trades) / len(trades)

        print(f"  盈利交易: {len(wins)} 笔, 平均盈利 {avg_win:+.2%}")
        print(f"  亏损交易: {len(losses)} 笔, 平均亏损 {avg_loss:+.2%}")
        print(f"  平均持仓: {avg_hold:.0f} 天")
        print()

        # 显示交易列表
        show = trades if SHOW_ALL_TRADES else (
            trades[:10] + (["..."] if len(trades) > 20 else []) + trades[-10:]
            if len(trades) > 20 else trades
        )

        header = f"  {'买入日期':<12} {'买入价':>8} {'卖出日期':<12} {'卖出价':>8} {'收益':>8} {'持仓':>5}"
        print(header)
        print("  " + "-" * (len(header) - 2))

        for t in show:
            if isinstance(t, str):
                print(f"  ... 省略 {len(trades) - 20} 笔 ...")
            else:
                emoji = "✅" if t.return_pct > 0 else "❌"
                print(f"  {t.buy_date:<12} {t.buy_price:>8.2f} "
                      f"{t.sell_date:<12} {t.sell_price:>8.2f} "
                      f"{t.return_pct:>+7.2%} {t.hold_days:>4}d {emoji}")

    # ── 单笔最大盈亏 ────────────────────────────────────
    if trades:
        best = max(trades, key=lambda t: t.return_pct)
        worst = min(trades, key=lambda t: t.return_pct)
        print(f"\n  最佳单笔: {best.buy_date} → {best.sell_date}  {best.return_pct:+.2%} ({best.hold_days}d)")
        print(f"  最差单笔: {worst.buy_date} → {worst.sell_date}  {worst.return_pct:+.2%} ({worst.hold_days}d)")

    # ── 净值曲线（可选）────────────────────────────────
    if SHOW_EQUITY_CURVE:
        import pandas as pd
        eq = pd.Series(result.equity_curve, index=prices.index)
        print(f"\n{'═' * 70}")
        print(f"  📊 每日净值 (前20天 + 后20天)")
        print(f"{'═' * 70}")
        print(eq.head(20).to_string())
        print("  ...")
        print(eq.tail(20).to_string())

    # ── 对比基准 ────────────────────────────────────────
    print(f"\n{'═' * 70}")
    print(f"  ⚖️  vs 买入持有策略")
    print(f"{'═' * 70}")

    bh_final = buy_hold_value
    strat_final = final_value
    print(f"  策略最终资产:   {strat_final:>15,.0f} 元")
    print(f"  买入持有资产:   {bh_final:>15,.0f} 元")
    print(f"  策略超额:       {strat_final - bh_final:>+15,.0f} 元")

    if result.num_trades > 0:
        print(f"\n  💡 提示:")
        print(f"  - 修改脚本顶部的 INDEX/BUY_STRATEGY/BUY_PARAMS/SELL_STRATEGY/SELL_PARAMS")
        print(f"  - 然后重新运行: PYTHONIOENCODING=utf-8 python debug.py")
        print(f"  - 设 SHOW_ALL_TRADES=True 可查看全部{len(trades)}笔交易明细")


if __name__ == "__main__":
    main()
