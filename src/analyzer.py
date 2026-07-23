"""
分析器 — 遍历所有策略组合执行回测，排名并找出最优策略

v2.0 新增:
  - 样本外测试 (train/test split)
  - 交易成本 + 波动率过滤参数传递
"""
import pandas as pd
import itertools
from pathlib import Path
from datetime import datetime
from typing import Callable, Optional

from .strategies import BUY_STRATEGIES, SELL_STRATEGIES, StrategyDef
from .backtest import run_backtest, BacktestResult, CostConfig

OUTPUT_DIR = Path(__file__).parent.parent / "output"


def generate_strategy_combos() -> list[dict]:
    """生成所有买入×卖出策略组合（展开参数网格）"""
    combos = []

    for buy_def in BUY_STRATEGIES:
        for sell_def in SELL_STRATEGIES:
            for buy_p in (buy_def.params_grid or [{}]):
                for sell_p in (sell_def.params_grid or [{}]):
                    combos.append({
                        "buy_name": buy_def.name,
                        "buy_func": buy_def.func,
                        "buy_params": buy_p,
                        "sell_name": sell_def.name,
                        "sell_func": sell_def.func,
                        "sell_params": sell_p,
                    })
    return combos


def run_all_backtests(
    df: pd.DataFrame,
    quick: bool = False,
    cost_config: Optional[CostConfig] = None,
    vol_filter: bool = False,
    vol_window: int = 20,
    vol_threshold: float = 0.03,
) -> list[BacktestResult]:
    """
    遍历所有策略组合 × 三只指数，执行回测。

    参数:
        df: 含沪深300/中证500/中证1000 三列的 DataFrame
        quick: 快速模式，仅测试部分组合
        cost_config: 交易成本配置 (None = 无成本)
        vol_filter: 启用波动率过滤
    """
    indices = ["沪深300", "中证500", "中证1000"]
    combos = generate_strategy_combos()

    if quick:
        seen_buy = set()
        seen_sell = set()
        quick_combos = []
        for c in combos:
            bk = c["buy_name"]
            sk = c["sell_name"]
            if bk not in seen_buy or sk not in seen_sell:
                quick_combos.append(c)
                seen_buy.add(bk)
                seen_sell.add(sk)
        combos = quick_combos[:20]

    total = len(combos) * len(indices)
    cost_tag = " [含成本]" if (cost_config and cost_config.enabled) else ""
    vol_tag = " [波动率过滤]" if vol_filter else ""
    print(f"[analyzer] 开始回测: {len(combos)} 种策略组合 × {len(indices)} 只指数 = {total} 组{cost_tag}{vol_tag}\n")

    results: list[BacktestResult] = []
    count = 0

    for idx_name in indices:
        prices = df[idx_name].dropna()
        for combo in combos:
            count += 1
            result = run_backtest(
                prices=prices,
                index_name=idx_name,
                buy_signal_func=combo["buy_func"],
                buy_params=combo["buy_params"],
                sell_signal_func=combo["sell_func"],
                sell_params=combo["sell_params"],
                cost_config=cost_config,
                vol_filter=vol_filter,
                vol_window=vol_window,
                vol_threshold=vol_threshold,
            )
            results.append(result)

            if count % 50 == 0 or count == total:
                print(f"  [{count}/{total}] {result.index_name} "
                      f"{result.buy_strategy}({result.buy_params}) + "
                      f"{result.sell_strategy}({result.sell_params}) → "
                      f"收益={result.total_return:+.2%}  "
                      f"回撤={result.max_drawdown:.2%}  "
                      f"Calmar={result.calmar:.2f}")

    print(f"\n[analyzer] 回测完成，共 {len(results)} 组结果\n")
    return results


def rank_and_save(results: list[BacktestResult], quick: bool = False,
                  suffix: str = "") -> pd.DataFrame:
    """排名并保存结果到 CSV"""
    rows = []
    for r in results:
        rows.append({
            "指数": r.index_name,
            "买入策略": r.buy_strategy,
            "买入参数": str(r.buy_params),
            "卖出策略": r.sell_strategy,
            "卖出参数": str(r.sell_params),
            "总收益率": r.total_return,
            "年化收益率": r.cagr,
            "最大回撤": r.max_drawdown,
            "胜率": r.win_rate,
            "交易次数": r.num_trades,
            "夏普比率": r.sharpe,
            "Calmar比率": r.calmar,
            "Sortino比率": r.sortino,
            "盈亏比": r.profit_factor,
            "买入持有基准": r.buy_hold_return,
            "超额收益": r.total_return - r.buy_hold_return,
        })

    df_rank = pd.DataFrame(rows)
    df_rank = df_rank.sort_values("总收益率", ascending=False).reset_index(drop=True)

    _suffix = suffix or ("_quick" if quick else "")
    csv_path = OUTPUT_DIR / f"backtest_results{_suffix}.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_rank.to_csv(csv_path, encoding="utf-8-sig", index=False, float_format="%.4f")
    print(f"[analyzer] 结果已保存: {csv_path}")

    return df_rank


def best_per_index(df_rank: pd.DataFrame) -> pd.DataFrame:
    """每只指数的最佳策略"""
    idx = df_rank.groupby("指数")["总收益率"].idxmax()
    return df_rank.loc[idx].sort_values("总收益率", ascending=False)


def best_overall(df_rank: pd.DataFrame) -> pd.Series:
    """按三只指数平均收益最高的策略组合"""
    grouped = df_rank.groupby(["买入策略", "买入参数", "卖出策略", "卖出参数"])["总收益率"].mean()
    best_idx = grouped.idxmax()
    return grouped.loc[best_idx]


# ═══════════════════════════════════════════════════════════════
# 样本外测试 (Train / Test Split)
# ═══════════════════════════════════════════════════════════════

DEFAULT_SPLIT_DATE = "2023-01-01"


def run_split_backtest(
    df: pd.DataFrame,
    split_date: str = DEFAULT_SPLIT_DATE,
    cost_config: Optional[CostConfig] = None,
    vol_filter: bool = False,
) -> dict:
    """
    样本内外对比回测。

    流程:
      1. 训练期 (split_date 之前) 网格搜索最优策略
      2. 测试期 (split_date 之后) 用最优参数独立回测
      3. 对比训练期 vs 测试期收益，判断过拟合程度

    返回:
      {
        "split_date": str,
        "train_results": BacktestResult 列表,
        "test_results": BacktestResult 列表 (仅最优策略),
        "overfit_ratio": float  (测试收益/训练收益, <0.5 = 严重过拟合)
      }
    """
    train_df = df[df.index < pd.Timestamp(split_date)]
    test_df = df[df.index >= pd.Timestamp(split_date)]

    print(f"{'=' * 60}")
    print(f"样本外测试模式")
    print(f"{'=' * 60}")
    print(f"  训练期: {train_df.index[0].strftime('%Y-%m-%d')} → {train_df.index[-1].strftime('%Y-%m-%d')} "
          f"({len(train_df)} 天)")
    print(f"  测试期: {test_df.index[0].strftime('%Y-%m-%d')} → {test_df.index[-1].strftime('%Y-%m-%d')} "
          f"({len(test_df)} 天)")
    print()

    # ── 训练期：网格搜索 ──
    print("[Phase 1] 训练期网格搜索...")
    train_results = run_all_backtests(
        train_df, quick=False,
        cost_config=cost_config,
        vol_filter=vol_filter,
    )
    train_rank = rank_and_save(train_results, suffix="_train")

    # ── 每只指数取最优策略 ──
    best_per_idx = best_per_index(train_rank)

    # ── 测试期：仅用最优策略回测 ──
    print("[Phase 2] 测试期验证 (仅最优策略)...")
    test_results: list[BacktestResult] = []

    indices = ["沪深300", "中证500", "中证1000"]
    combos = generate_strategy_combos()
    # 构建 (buy_func_name, sell_func_name) → combo 的映射，方便查找
    combo_map = {}
    for c in combos:
        key = (c["buy_func"].__name__, str(c["buy_params"]),
               c["sell_func"].__name__, str(c["sell_params"]))
        combo_map[key] = c

    for _, row in best_per_idx.iterrows():
        idx_name = row["指数"]
        buy_key = row["买入策略"]
        buy_params_str = row["买入参数"]
        sell_key = row["卖出策略"]
        sell_params_str = row["卖出参数"]

        key = (buy_key, buy_params_str, sell_key, sell_params_str)
        combo = combo_map.get(key)
        if combo is None:
            continue

        prices = test_df[idx_name].dropna()
        if len(prices) < 3:
            continue

        result = run_backtest(
            prices=prices,
            index_name=idx_name,
            buy_signal_func=combo["buy_func"],
            buy_params=combo["buy_params"],
            sell_signal_func=combo["sell_func"],
            sell_params=combo["sell_params"],
            cost_config=cost_config,
            vol_filter=vol_filter,
        )
        test_results.append(result)

    test_rank = rank_and_save(test_results, suffix="_test")

    # ── 对比报告 ──
    print(f"\n{'=' * 60}")
    print(f"样本内外对比报告")
    print(f"{'=' * 60}")

    overfit_ratios = []
    for tr, te in zip(
        best_per_idx.sort_values("指数").iterrows(),
        test_rank.sort_values("指数").iterrows(),
    ):
        _, train_row = tr
        _, test_row = te
        train_ret = train_row["总收益率"]
        test_ret = test_row["总收益率"]
        ratio = test_ret / train_ret if train_ret != 0 else 0
        overfit_ratios.append(ratio)

        status = "✅ 稳健" if ratio > 0.5 else ("⚠️ 过拟合" if ratio > 0 else "❌ 失效")
        print(f"\n  {train_row['指数']}")
        print(f"    策略: {train_row['买入策略']}({train_row['买入参数']}) + "
              f"{train_row['卖出策略']}({train_row['卖出参数']})")
        print(f"    训练期收益: {train_ret:+.2%}  测试期收益: {test_ret:+.2%}")
        print(f"    测试/训练比: {ratio:.2f}  {status}")
        print(f"    训练回撤: {train_row['最大回撤']:.2%}  测试回撤: {test_row['最大回撤']:.2%}")
        print(f"    训练Calmar: {train_row['Calmar比率']:.2f}  测试Calmar: {test_row['Calmar比率']:.2f}")

    avg_ratio = sum(overfit_ratios) / len(overfit_ratios) if overfit_ratios else 0
    print(f"\n  平均测试/训练比: {avg_ratio:.2f}")
    print(f"  (1.0=完全一致, 0.5~1.0=可接受, <0.5=严重过拟合, <0=策略失效)")
    print()

    return {
        "split_date": split_date,
        "train_results": train_results,
        "test_results": test_results,
        "train_rank": train_rank,
        "test_rank": test_rank,
        "overfit_ratios": overfit_ratios,
        "avg_overfit_ratio": avg_ratio,
    }


# ═══════════════════════════════════════════════════════════════
# 市场状态分析 (v3.0)
# ═══════════════════════════════════════════════════════════════

def run_backtests_by_regime(
    df: pd.DataFrame,
    cost_config: Optional[CostConfig] = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    按市场状态(牛/熊/震荡)分别评估各策略表现。

    找出每只指数的 Top N 策略，然后分别展示它们在牛市、熊市、震荡市中的表现。

    返回: DataFrame，每行 = 策略组合 + 市场状态 → 绩效指标
    """
    from .strategies import detect_market_regime, regime_stats

    indices = ["沪深300", "中证500", "中证1000"]
    cost = cost_config or CostConfig(enabled=True)

    # 先跑全量回测找 Top N
    print("[regime] Phase 1: 全量回测找最优策略...")
    all_results = run_all_backtests(df, quick=False, cost_config=cost)
    df_rank = rank_and_save(all_results, suffix="_regime_full")

    # 每指数取 Top N（按 Calmar 排名，因为我们要考虑回撤）
    df_rank_sorted = df_rank.sort_values("Calmar比率", ascending=False)

    rows = []
    indices_processed = set()

    for _, row in df_rank_sorted.iterrows():
        idx_name = row["指数"]
        if idx_name in indices_processed:
            continue
        if len(indices_processed) >= 3:
            break
        indices_processed.add(idx_name)

        prices = df[idx_name].dropna()
        regime = detect_market_regime(prices)
        stats = regime_stats(prices, regime)

        print(f"\n[regime] {idx_name} 市场状态分布:")
        for state in ["bull", "bear", "sideways"]:
            s = stats[state]
            print(f"  {state}: {s['days']}天 ({s['pct']:.0%}), 日均收益={s['avg_daily_return']:+.4%}")

        # 取该指数的 Top N 策略，在子区间运行
        top_idx = df_rank_sorted[df_rank_sorted["指数"] == idx_name].head(top_n)
        combos = generate_strategy_combos()
        combo_map = {}
        for c in combos:
            key = (c["buy_func"].__name__, str(c["buy_params"]),
                   c["sell_func"].__name__, str(c["sell_params"]))
            combo_map[key] = c

        for _, tr in top_idx.iterrows():
            key = (tr["买入策略"], tr["买入参数"], tr["卖出策略"], tr["卖出参数"])
            combo = combo_map.get(key)
            if combo is None:
                continue

            # 在每个市场状态下独立回测
            for state in ["bull", "bear", "sideways"]:
                state_mask = regime == state
                if state_mask.sum() < 30:
                    continue

                # 提取该状态的连续子区间（用 mask 过滤）
                sub_prices = prices[state_mask]
                if len(sub_prices) < 5:
                    continue

                r = run_backtest(
                    prices=sub_prices,
                    index_name=f"{idx_name}({state})",
                    buy_signal_func=combo["buy_func"],
                    buy_params=combo["buy_params"],
                    sell_signal_func=combo["sell_func"],
                    sell_params=combo["sell_params"],
                    cost_config=cost,
                )

                rows.append({
                    "指数": idx_name,
                    "策略": f"{combo['buy_name']}+{combo['sell_name']}",
                    "市场状态": state,
                    "状态天数": int(state_mask.sum()),
                    "总收益": r.total_return,
                    "年化": r.cagr,
                    "回撤": r.max_drawdown,
                    "夏普": r.sharpe,
                    "Calmar": r.calmar,
                    "交易": r.num_trades,
                    "胜率": r.win_rate,
                })

    df_regime = pd.DataFrame(rows)
    if not df_regime.empty:
        path = OUTPUT_DIR / "regime_analysis.csv"
        df_regime.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.4f")
        print(f"\n[regime] 结果已保存: {path}")

        # 打印亮点
        print(f"\n{'=' * 60}")
        print("市场状态分析亮点")
        print(f"{'=' * 60}")
        for state in ["bull", "bear", "sideways"]:
            sub = df_regime[df_regime["市场状态"] == state]
            if sub.empty:
                continue
            best = sub.loc[sub["总收益"].idxmax()]
            print(f"\n  [{state}] {int(sub['状态天数'].iloc[0])}天")
            print(f"    最优: {best['策略']} → 收益={best['总收益']:+.2%} "
                  f"回撤={best['回撤']:.2%} Calmar={best['Calmar']:.2f}")
            print(f"    平均收益: {sub['总收益'].mean():+.2%}")

    return df_regime
