"""
指数策略回测系统 — CLI 入口  v6.0

用法:
    python main.py collect              全量拉取数据
    python main.py update               增量更新数据
    python main.py state                市场动力学诊断 + 推荐策略 (v6.0)
    python main.py backtest             运行全部策略回测（含交易成本）
    python main.py backtest --quick     快速回测（减少参数网格）
    python main.py backtest --split     样本内外对比测试
    python main.py backtest --no-cost   不加交易成本（对比用）
    python main.py backtest --ensemble  集成策略（多策略分仓）
    python main.py backtest --regime    按市场状态分析
    python main.py walkforward          Walk-Forward 滚动验证
    python main.py best                 查看最优策略
    python main.py daily                生成今日日报
    python main.py daily --auto         自动模式（静默输出 Markdown 文件）
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.collector import IndexDataCollector, load_data
from src.analyzer import run_all_backtests, rank_and_save, best_per_index, best_overall, run_split_backtest, run_backtests_by_regime
from src.backtest import CostConfig, EnsembleConfig, run_ensemble_backtest, run_backtest
from src.daily_runner import run_daily
from src.saver import save_detailed_results
from src.walkforward import run_walkforward, run_walkforward_state_adaptive


# ── 通用参数 ──────────────────────────────────────────

def _build_cost_config(args) -> CostConfig:
    """根据 CLI 参数构建 CostConfig"""
    if getattr(args, "no_cost", False):
        return CostConfig(enabled=False)
    return CostConfig(enabled=True)


def _print_top_strategies(df_rank, top_n: int = 10):
    """打印 Top N 策略"""
    print("\n" + "=" * 70)
    print(f">> TOP {top_n} 策略组合（按总收益率）")
    print("=" * 70)
    for i, (_, row) in enumerate(df_rank.head(top_n).iterrows()):
        print(f"  #{i+1} {row['指数']}: {row['买入策略']}({row['买入参数']}) + "
              f"{row['卖出策略']}({row['卖出参数']})")
        print(f"      收益={row['总收益率']:+.2%}  年化={row['年化收益率']:+.2%}  "
              f"回撤={row['最大回撤']:.2%}  胜率={row['胜率']:.1%}  "
              f"交易={int(row['交易次数'])}次  夏普={row['夏普比率']:.2f}  "
              f"Calmar={row['Calmar比率']:.2f}")

    print("\n>> 各指数最优策略:")
    print("-" * 70)
    best = best_per_index(df_rank)
    for _, row in best.iterrows():
        print(f"  {row['指数']}: {row['买入策略']}({row['买入参数']}) + "
              f"{row['卖出策略']}({row['卖出参数']}) → "
              f"收益={row['总收益率']:+.2%}  年化={row['年化收益率']:+.2%}  "
              f"回撤={row['最大回撤']:.2%}  Calmar={row['Calmar比率']:.2f}")


# ── 命令函数 ──────────────────────────────────────────

def cmd_collect():
    """全量拉取数据"""
    collector = IndexDataCollector()
    collector.fetch_all()


def cmd_update():
    """增量更新数据"""
    collector = IndexDataCollector()
    collector.update()


def cmd_backtest(args):
    """运行回测"""
    df = load_data()

    if getattr(args, "split", False):
        # 样本外测试模式
        cost_config = _build_cost_config(args)
        vol_filter = getattr(args, "vol_filter", False)
        run_split_backtest(df, cost_config=cost_config, vol_filter=vol_filter)
        return

    cost_config = _build_cost_config(args)
    vol_filter = getattr(args, "vol_filter", False)
    quick = getattr(args, "quick", False)

    mode_parts = []
    if quick:
        mode_parts.append("快速")
    else:
        mode_parts.append("全量")
    if cost_config.enabled:
        mode_parts.append("含成本")
    if vol_filter:
        mode_parts.append("波动率过滤")

    mode = "+".join(mode_parts)
    print(f"[backtest] 开始{mode}回测...\n")

    results = run_all_backtests(
        df, quick=quick,
        cost_config=cost_config,
        vol_filter=vol_filter,
    )
    df_rank = rank_and_save(results, quick=quick)

    top_n = getattr(args, "top", 10)
    _print_top_strategies(df_rank, top_n=top_n)
    return df_rank


def cmd_best():
    """查看最优策略"""
    results_csv = Path(__file__).parent / "output" / "backtest_results.csv"
    if not results_csv.exists():
        print("请先运行 python main.py backtest 生成回测结果")
        return

    import pandas as pd
    df_rank = pd.read_csv(results_csv, encoding="utf-8-sig")

    print(">> 各指数最优策略:")
    print("=" * 70)
    best = best_per_index(df_rank)
    for _, row in best.iterrows():
        print(f"  {row['指数']}: {row['买入策略']}({row['买入参数']}) + "
              f"{row['卖出策略']}({row['卖出参数']})")
        print(f"    收益={row['总收益率']:+.2%}  年化={row['年化收益率']:+.2%}  "
              f"回撤={row['最大回撤']:.2%}  胜率={row['胜率']:.1%}  "
              f"交易={int(row['交易次数'])}次  夏普={row['夏普比率']:.2f}  "
              f"Calmar={row['Calmar比率']:.2f}")
        print(f"    vs买入持有={row['超额收益']:+.2%}")


def cmd_save(args):
    """保存详细回测结果到 Excel"""
    quick = getattr(args, "quick", False)
    top_n = getattr(args, "top", 20)
    save_detailed_results(quick=quick, top_n=top_n)


def cmd_daily(args):
    """生成日报"""
    df = load_data()
    auto = getattr(args, "auto", False)
    run_daily(df, auto=auto)


def cmd_walkforward(args):
    """Walk-Forward 验证"""
    df = load_data()
    cost_config = _build_cost_config(args)
    if getattr(args, "state", False):
        run_walkforward_state_adaptive(
            df,
            window_years=getattr(args, "window", 4),
            step_years=getattr(args, "step", 1),
            cost_config=cost_config,
            quick=getattr(args, "quick", True),
        )
    else:
        run_walkforward(
            df,
            window_years=getattr(args, "window", 4),
            step_years=getattr(args, "step", 1),
            cost_config=cost_config,
            quick=getattr(args, "quick", False),
        )


def cmd_ensemble(args):
    """集成策略回测（多策略分仓）"""
    df = load_data()
    cost_config = _build_cost_config(args)

    # 先跑快速回测找 Top 3 策略
    print("[ensemble] 找最优策略...")
    results = run_all_backtests(df, quick=True, cost_config=cost_config)
    df_rank = rank_and_save(results, quick=True)
    best = best_per_index(df_rank)

    from src.strategies import BUY_STRATEGIES, SELL_STRATEGIES

    combo_map = {}
    for buy_def in BUY_STRATEGIES:
        for sell_def in SELL_STRATEGIES:
            for buy_p in (buy_def.params_grid or [{}]):
                for sell_p in (sell_def.params_grid or [{}]):
                    key = (buy_def.func.__name__, str(buy_p), sell_def.func.__name__, str(sell_p))
                    combo_map[key] = (buy_def, buy_p, sell_def, sell_p)

    indices = ["沪深300", "中证500", "中证1000"]
    for _, row in best.iterrows():
        idx_name = row["指数"]
        prices = df[idx_name].dropna()

        # 取该指数 Top 3 策略构建集成
        sub = df_rank[df_rank["指数"] == idx_name].head(3)
        strategies = []
        for _, sr in sub.iterrows():
            key = (sr["买入策略"], sr["买入参数"], sr["卖出策略"], sr["卖出参数"])
            match = combo_map.get(key)
            if match:
                buy_def, buy_p, sell_def, sell_p = match
                strategies.append(EnsembleConfig(
                    buy_func=buy_def.func,
                    buy_params=buy_p,
                    sell_func=sell_def.func,
                    sell_params=sell_p,
                    weight=1.0,
                    name=f"{buy_def.name}+{sell_def.name}",
                ))

        if len(strategies) < 2:
            continue

        print(f"\n{'=' * 60}")
        print(f"  [{idx_name}] 集成 {len(strategies)} 策略, 各 1/{len(strategies)} 仓位")
        print(f"{'=' * 60}")

        er = run_ensemble_backtest(prices, idx_name, strategies, cost_config=cost_config)

        # 同时跑单个策略对比
        print(f"\n  集成策略: 收益={er.total_return:+.2%} 回撤={er.max_drawdown:.2%} "
              f"夏普={er.sharpe:.2f} Calmar={er.calmar:.2f}")

        for si, strat in enumerate(strategies):
            r = run_backtest(prices, idx_name, strat.buy_func, strat.buy_params,
                             strat.sell_func, strat.sell_params, cost_config=cost_config)
            print(f"  子策略{si+1} {strat.name}: 收益={r.total_return:+.2%} 回撤={r.max_drawdown:.2%} "
                  f"夏普={r.sharpe:.2f} 交易={r.num_trades}次")


def cmd_regime(args):
    """按市场状态分析策略"""
    df = load_data()
    cost_config = _build_cost_config(args)
    run_backtests_by_regime(df, cost_config=cost_config, top_n=getattr(args, "top", 5))


def cmd_state(args):
    """
    v6.0: 显示当前市场动力学状态和推荐策略。

    基于深度分析报告（Hurst, LAM, DET, 排列熵, RQA 等），
    给出每只指数的最优买卖策略和仓位建议。
    """
    df = load_data()
    try:
        from src.market_state import get_market_state
    except ImportError:
        print("[state] 错误: src/market_state.py 未找到")
        return

    state = get_market_state(df, force_refresh=getattr(args, "refresh", False), verbose=True)

    print("\n" + "=" * 64)
    print("  当前市场状态诊断")
    print("=" * 64)

    risk_icons = {"GREEN": "[正常]", "YELLOW": "[关注]", "RED": "[危险]"}
    global_risk = state.get("global_risk", "GREEN")
    print(f"\n  全局风险: {risk_icons.get(global_risk, '?')} {global_risk}")

    for name in ["沪深300", "中证500", "中证1000"]:
        s = state.get(name, {})
        r = state.get("recommendations", {}).get(name, {})
        regime = state.get("regime", {}).get(name, "?")
        mult = s.get("position_multiplier", 1.0)

        print(f"\n  ── {name} ──")
        print(f"  Hurst={s.get('hurst', '?'):.3f}  "
              f"DET={s.get('det', '?'):.3f}  "
              f"LAM={s.get('lam', '?'):.3f}  "
              f"PE={s.get('pe', '?'):.3f}")
        print(f"  风险: {risk_icons.get(s.get('risk_level', 'GREEN'), '?')} "
              f"仓位乘数: ×{mult:.1f} ({mult:.0%})  "
              f"市场状态: {regime}")

        warnings = s.get("warnings", [])
        if warnings:
            for w in warnings:
                print(f"    ⚠ {w}")

        if r:
            print(f"  推荐策略: {r.get('buy', '?')} + {r.get('sell', '?')}")

    # 汇总建议
    print(f"\n  ── 仓位建议 ──")
    total_pos = 0
    for name in ["沪深300", "中证500", "中证1000"]:
        mult = state.get(name, {}).get("position_multiplier", 1.0)
        weight = {"沪深300": 0.25, "中证500": 0.35, "中证1000": 0.40}[name]
        pos = weight * mult * 0.9  # 90% 总仓位上限
        total_pos += pos
        print(f"    {name}: {pos:.0%}")
    print(f"    总仓位: {total_pos:.0%}")
    if global_risk == "RED":
        print(f"    ⚠ 全局风险 RED — 建议减仓至 ≤ 50%")
    print()


# ── 主入口 ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="指数策略回测系统 v2.0")
    sub = parser.add_subparsers(dest="command", help="可用命令")

    sub.add_parser("collect", help="全量拉取数据")
    sub.add_parser("update", help="增量更新数据")

    p_bt = sub.add_parser("backtest", help="运行策略回测")
    p_bt.add_argument("--quick", action="store_true", help="快速模式（减少组合数）")
    p_bt.add_argument("--split", action="store_true", help="样本内外对比测试")
    p_bt.add_argument("--no-cost", action="store_true", help="不加交易成本（对比用）")
    p_bt.add_argument("--vol-filter", action="store_true", help="启用波动率过滤")
    p_bt.add_argument("--top", type=int, default=10, help="显示 Top N 策略（默认 10）")

    sub.add_parser("best", help="查看最优策略")

    p_save = sub.add_parser("save", help="保存详细回测结果到 Excel（含交易明细和净值曲线）")
    p_save.add_argument("--quick", action="store_true", help="快速模式")
    p_save.add_argument("--top", type=int, default=20, help="保存前 N 个策略的明细（默认 20）")

    p_daily = sub.add_parser("daily", help="生成日报")
    p_daily.add_argument("--auto", action="store_true", help="自动模式（静默保存文件）")

    # v6.0 新命令: 市场状态诊断
    p_state = sub.add_parser("state", help="显示当前市场动力学状态和推荐策略")
    p_state.add_argument("--refresh", action="store_true", help="强制重新计算（不使用缓存）")

    # v3.0 新命令
    p_wf = sub.add_parser("walkforward", help="Walk-Forward 滚动验证")
    p_wf.add_argument("--no-cost", action="store_true", help="不加交易成本")
    p_wf.add_argument("--window", type=int, default=4, help="窗口年数（默认4）")
    p_wf.add_argument("--step", type=int, default=1, help="滑动步长年数（默认1）")
    p_wf.add_argument("--quick", action="store_true", help="快速模式（减少策略组合数）")
    p_wf.add_argument("--state", action="store_true", help="状态自适应模式 (v4.0)")

    p_ens = sub.add_parser("ensemble", help="集成策略回测（多策略分仓）")
    p_ens.add_argument("--no-cost", action="store_true", help="不加交易成本")

    p_reg = sub.add_parser("regime", help="按市场状态分析策略表现")
    p_reg.add_argument("--no-cost", action="store_true", help="不加交易成本")
    p_reg.add_argument("--top", type=int, default=5, help="每指数分析 Top N 策略（默认5）")

    # v2.0 backtest 增强参数
    p_bt.add_argument("--ensemble", action="store_true", help="集成策略模式")
    p_bt.add_argument("--regime", action="store_true", help="按市场状态分析")

    args = parser.parse_args()

    if args.command == "collect":
        cmd_collect()
    elif args.command == "update":
        cmd_update()
    elif args.command == "state":
        cmd_state(args)
    elif args.command == "backtest":
        if getattr(args, "ensemble", False):
            cmd_ensemble(args)
        elif getattr(args, "regime", False):
            cmd_regime(args)
        else:
            cmd_backtest(args)
    elif args.command == "best":
        cmd_best()
    elif args.command == "save":
        cmd_save(args)
    elif args.command == "daily":
        cmd_daily(args)
    elif args.command == "walkforward":
        cmd_walkforward(args)
    elif args.command == "ensemble":
        cmd_ensemble(args)
    elif args.command == "regime":
        cmd_regime(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
