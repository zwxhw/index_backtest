"""
保存器 — 将回测细节（交易明细 + 净值曲线）导出为 Excel

用法:
    python main.py save               全量回测 + 保存详细 Excel
    python main.py save --quick       快速模式
    python main.py save --top 50      保存前 50 名策略的明细（默认 20）
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from .collector import load_data
from .backtest import BacktestResult
from .analyzer import run_all_backtests, rank_and_save, generate_strategy_combos

OUTPUT_DIR = Path(__file__).parent.parent / "output"


def _strategy_label(r: BacktestResult) -> str:
    """生成策略组合的简短标识，如 "沪深300 | 连跌买入(days:3) + 移动止损(pct:0.05)" """
    # 找策略的中文名（从 BacktestResult 中推断）
    buy_name = r.buy_strategy.replace("buy_", "").replace("_", "")
    sell_name = r.sell_strategy.replace("sell_", "").replace("_", "")
    bp = str(r.buy_params) if r.buy_params else ""
    sp = str(r.sell_params) if r.sell_params else ""
    return f"{r.index_name} | {buy_name}({bp}) + {sell_name}({sp})"


def save_detailed_results(quick: bool = False, top_n: int = 20) -> str:
    """
    全量回测 → 提取 TOP N 的明细 → 保存 Excel

    Excel 包含 3 个 Sheet:
      ① 策略排名 — 所有策略的统计指标（类似 CSV）
      ② 交易明细 — TOP N 策略的每笔买卖交易
      ③ 净值曲线 — TOP N 策略的每日账户净值
    """
    # ── 1. 加载数据 ──
    df = load_data()

    # ── 2. 全量回测 ──
    results = run_all_backtests(df, quick=quick)

    # ── 3. 按总收益率从高到低排序 ──
    sorted_results = sorted(results, key=lambda r: r.total_return, reverse=True)
    top_results = sorted_results[:top_n]

    # ═══════════════════════════════════════════════════════════
    #  Sheet 1: 策略排名（所有策略）
    # ═══════════════════════════════════════════════════════════
    summary_rows = []
    for i, r in enumerate(sorted_results, 1):
        summary_rows.append({
            "排名": i,
            "指数": r.index_name,
            "买入策略": r.buy_strategy,
            "买入参数": str(r.buy_params) if r.buy_params else "",
            "卖出策略": r.sell_strategy,
            "卖出参数": str(r.sell_params) if r.sell_params else "",
            "总收益率": r.total_return,
            "年化收益率": r.cagr,
            "最大回撤": r.max_drawdown,
            "胜率": r.win_rate,
            "交易次数": r.num_trades,
            "夏普比率": r.sharpe,
            "买入持有基准": r.buy_hold_return,
            "超额收益": r.total_return - r.buy_hold_return,
        })
    df_summary = pd.DataFrame(summary_rows)

    # ═══════════════════════════════════════════════════════════
    #  Sheet 2: 交易明细（TOP N）
    # ═══════════════════════════════════════════════════════════
    trade_rows = []
    for r in top_results:
        label = _strategy_label(r)
        for t in r.trades:
            # 记录这笔交易「属于哪个策略组合」
            trade_rows.append({
                "策略组合": label,
                "指数": r.index_name,
                "买入策略": r.buy_strategy,
                "卖出策略": r.sell_strategy,
                "买入日期": t.buy_date,
                "买入价格": t.buy_price,
                "卖出日期": t.sell_date,
                "卖出价格": t.sell_price,
                "单笔收益率": t.return_pct,
                "持仓天数": t.hold_days,
                "盈亏": "盈利" if t.return_pct > 0 else "亏损",
            })

    df_trades = pd.DataFrame(trade_rows) if trade_rows else pd.DataFrame(
        {"提示": ["无交易记录（所有策略均未触发买入信号）"]}
    )

    # ═══════════════════════════════════════════════════════════
    #  Sheet 3: 净值曲线（TOP N）
    # ═══════════════════════════════════════════════════════════
    #  每个策略的净值 = 每日账户总资产（现金+持仓市值）
    #  同一指数下，不同策略的净值长度相同，可以并列比较
    # ═══════════════════════════════════════════════════════════
    equity_data = {}
    for r in top_results:
        label = _strategy_label(r)
        if not r.equity_curve:
            continue
        # 用该指数对应的日期重建 Series
        idx_prices = df[r.index_name].dropna()
        if len(r.equity_curve) == len(idx_prices):
            equity_data[label] = pd.Series(
                r.equity_curve,
                index=idx_prices.index,
                dtype=float,
            )

    # 合并所有策略净值 → 一个大表，每列 = 一个策略
    df_equity = pd.DataFrame(equity_data) if equity_data else pd.DataFrame()

    # ═══════════════════════════════════════════════════════════
    #  写入 Excel
    # ═══════════════════════════════════════════════════════════
    suffix = "_quick" if quick else ""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = OUTPUT_DIR / f"detailed_results{suffix}_{timestamp}.xlsx"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        # Sheet 1: 策略排名
        df_summary.to_excel(writer, sheet_name="策略排名", index=False)

        # Sheet 2: 交易明细
        df_trades.to_excel(writer, sheet_name="交易明细", index=False)

        # Sheet 3: 净值曲线
        if not df_equity.empty:
            # 把日期索引单独写成一列，方便 Excel 识别
            df_eq_out = df_equity.reset_index()
            # 索引默认叫 "date"，改成中文列名
            if "date" in df_eq_out.columns:
                df_eq_out = df_eq_out.rename(columns={"date": "日期"})
            df_eq_out.to_excel(writer, sheet_name="净值曲线", index=False)

    # ── 打印摘要 ──
    print(f"\n{'=' * 60}")
    print(f"  [saver] 详细结果已保存: {file_path.name}")
    print(f"{'=' * 60}")
    print(f"  Sheet 1 [策略排名]: {len(df_summary)} 行（所有策略）")
    print(f"  Sheet 2 [交易明细]: {len(trade_rows)} 行（TOP {top_n}）")
    print(f"  Sheet 3 [净值曲线]: {len(df_equity.columns)} 条策略曲线")
    print()

    # 打印 TOP 5 简要
    print(f"  TOP 5 策略（按总收益）:")
    for i, r in enumerate(top_results[:5], 1):
        print(f"    #{i}  {_strategy_label(r)}")
        print(f"       收益={r.total_return:+.2%}  年化={r.cagr:+.2%}  "
              f"回撤={r.max_drawdown:.2%}  交易={r.num_trades}次")

    return str(file_path)
