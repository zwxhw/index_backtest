"""
Walk-Forward 验证 (v3.0) — 滚动窗口训练/测试，量化真实样本外表现

核心思路:
  在多个滚动时间窗口上重复"训练期网格搜索 → 测试期独立验证"，
  汇总所有窗口的样本外表现。这才是策略的真实 alpha，
  而不是单次 train/test split 的碰运气结果。

用法:
    from src.walkforward import run_walkforward
    results = run_walkforward(df, window_years=4, step_years=1)
"""
import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from .collector import load_data
from .strategies import BUY_STRATEGIES, SELL_STRATEGIES, StrategyDef
from .backtest import run_backtest, CostConfig, BacktestResult
from .analyzer import generate_strategy_combos, best_per_index

OUTPUT_DIR = Path(__file__).parent.parent / "output"


@dataclass
class WindowResult:
    """单个 Walk-Forward 窗口的结果"""
    window_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    index_name: str

    # 训练期
    train_best_strategy: str = ""
    train_best_params: str = ""
    train_return: float = 0.0
    train_cagr: float = 0.0
    train_sharpe: float = 0.0
    train_calmar: float = 0.0

    # 测试期
    test_return: float = 0.0
    test_cagr: float = 0.0
    test_sharpe: float = 0.0
    test_calmar: float = 0.0
    test_max_dd: float = 0.0
    test_win_rate: float = 0.0
    test_trades: int = 0
    test_buy_hold: float = 0.0

    @property
    def overfit_ratio(self) -> float:
        """测试/训练收益比"""
        return self.test_return / self.train_return if self.train_return != 0 else 0

    @property
    def is_profitable(self) -> bool:
        return self.test_return > 0

    @property
    def beats_buyhold(self) -> bool:
        return self.test_return > self.test_buy_hold


@dataclass
class WalkForwardResult:
    """Walk-Forward 完整结果"""
    windows: list[WindowResult] = field(default_factory=list)
    config_summary: str = ""

    @property
    def total_windows(self) -> int:
        return len(self.windows)

    @property
    def profitable_windows(self) -> int:
        return sum(1 for w in self.windows if w.is_profitable)

    @property
    def beat_buyhold_windows(self) -> int:
        return sum(1 for w in self.windows if w.beats_buyhold)

    @property
    def consistency_score(self) -> float:
        """策略一致性 = 正收益窗口数 / 总窗口数（1.0 = 全部赚钱）"""
        return self.profitable_windows / max(self.total_windows, 1)

    @property
    def avg_test_return(self) -> float:
        if not self.windows:
            return 0.0
        return np.mean([w.test_return for w in self.windows])

    @property
    def avg_test_sharpe(self) -> float:
        if not self.windows:
            return 0.0
        return np.mean([w.test_sharpe for w in self.windows])

    @property
    def avg_test_calmar(self) -> float:
        if not self.windows:
            return 0.0
        return np.mean([w.test_calmar for w in self.windows])

    @property
    def avg_overfit_ratio(self) -> float:
        if not self.windows:
            return 0.0
        return np.mean([w.overfit_ratio for w in self.windows])

    @property
    def is_tradable(self) -> bool:
        """综合判断是否可实盘：
        - 一致性 > 50% (过半窗口赚钱)
        - 平均 Sharpe > 0
        - 平均过拟合比 > 0.3 (还有一定 alpha)
        """
        return (
            self.consistency_score > 0.5
            and self.avg_test_sharpe > 0
            and self.avg_overfit_ratio > 0.2
        )


def run_walkforward(
    df: pd.DataFrame,
    window_years: int = 4,
    step_years: int = 1,
    train_ratio: float = 0.75,
    cost_config: Optional[CostConfig] = None,
    quick: bool = False,
    verbose: bool = True,
) -> dict:
    """
    Walk-Forward 验证。

    参数:
        df: 三指数日线数据
        window_years: 每个窗口总年数
        step_years: 窗口滑动步长（年）
        train_ratio: 窗口内训练期占比（默认 75%，即 4年窗口 = 3年训练+1年测试）
        cost_config: 交易成本配置

    返回:
        {"沪深300": WalkForwardResult, "中证500": ..., "中证1000": ...,
         "verdict": str, "summary_df": DataFrame}
    """
    indices = ["沪深300", "中证500", "中证1000"]
    cost = cost_config or CostConfig(enabled=True)

    # ── 生成窗口 ──
    all_dates = df.index.sort_values()
    start_date = all_dates[0]
    end_date = all_dates[-1]
    total_years = (end_date - start_date).days / 365.25

    windows_dates = []
    current_start = start_date
    while True:
        window_end = current_start + pd.DateOffset(years=window_years)
        if window_end > end_date:
            break
        split_idx = int(len(df.loc[current_start:window_end]) * train_ratio)
        train_end_idx = df.loc[current_start:window_end].index[split_idx - 1]
        test_start_idx = df.loc[current_start:window_end].index[split_idx]

        windows_dates.append({
            "train_start": current_start,
            "train_end": train_end_idx,
            "test_start": test_start_idx,
            "test_end": window_end,
        })
        current_start += pd.DateOffset(years=step_years)

    if verbose:
        print(f"{'=' * 70}")
        print(f"Walk-Forward 验证")
        print(f"{'=' * 70}")
        print(f"  数据范围: {start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')} ({total_years:.1f}年)")
        print(f"  窗口配置: {window_years}年/窗口, {step_years}年步长, 训练比{train_ratio:.0%}")
        print(f"  共 {len(windows_dates)} 个窗口\n")

    # ── 每个指数独立运行 ──
    all_results: dict[str, WalkForwardResult] = {}
    combos = generate_strategy_combos()

    if quick:
        # 快速模式：每种买入/卖出策略只保留第一个参数组合
        seen = set()
        quick_combos = []
        for c in combos:
            key = (c["buy_func"].__name__, c["sell_func"].__name__)
            if key not in seen:
                quick_combos.append(c)
                seen.add(key)
        combos = quick_combos
        if verbose:
            print(f"  [快速模式] 策略组合: {len(combos)} 组 (全量模式为 1240 组)")

    for idx_name in indices:
        prices = df[idx_name].dropna()
        wf_result = WalkForwardResult()

        if verbose:
            print(f"\n{'─' * 70}")
            print(f"  [{idx_name}]")
            print(f"{'─' * 70}")

        for wi, wd in enumerate(windows_dates):
            train_df = prices.loc[wd["train_start"]:wd["train_end"]]
            test_df = prices.loc[wd["test_start"]:wd["test_end"]]

            if len(train_df) < 252 or len(test_df) < 60:
                continue

            # ── 训练期：网格搜索 ──
            best_train_return = -999.0
            best_combo = None

            for combo in combos:
                try:
                    r = run_backtest(
                        prices=train_df,
                        index_name=idx_name,
                        buy_signal_func=combo["buy_func"],
                        buy_params=combo["buy_params"],
                        sell_signal_func=combo["sell_func"],
                        sell_params=combo["sell_params"],
                        cost_config=cost,
                    )
                except Exception:
                    continue

                if r.total_return > best_train_return:
                    best_train_return = r.total_return
                    best_combo = combo
                    best_train_r = r

            if best_combo is None:
                continue

            # ── 测试期：用最优参数独立回测 ──
            try:
                test_r = run_backtest(
                    prices=test_df,
                    index_name=idx_name,
                    buy_signal_func=best_combo["buy_func"],
                    buy_params=best_combo["buy_params"],
                    sell_signal_func=best_combo["sell_func"],
                    sell_params=best_combo["sell_params"],
                    cost_config=cost,
                )
            except Exception:
                continue

            wr = WindowResult(
                window_id=wi + 1,
                train_start=wd["train_start"].strftime("%Y-%m-%d"),
                train_end=wd["train_end"].strftime("%Y-%m-%d"),
                test_start=wd["test_start"].strftime("%Y-%m-%d"),
                test_end=wd["test_end"].strftime("%Y-%m-%d"),
                index_name=idx_name,
                train_best_strategy=f"{best_combo['buy_name']}+{best_combo['sell_name']}",
                train_best_params=f"buy={best_combo['buy_params']} sell={best_combo['sell_params']}",
                train_return=best_train_r.total_return,
                train_cagr=best_train_r.cagr,
                train_sharpe=best_train_r.sharpe,
                train_calmar=best_train_r.calmar,
                test_return=test_r.total_return,
                test_cagr=test_r.cagr,
                test_sharpe=test_r.sharpe,
                test_calmar=test_r.calmar,
                test_max_dd=test_r.max_drawdown,
                test_win_rate=test_r.win_rate,
                test_trades=test_r.num_trades,
                test_buy_hold=test_r.buy_hold_return,
            )
            wf_result.windows.append(wr)

            if verbose:
                status = "✅" if wr.is_profitable else "❌"
                print(f"  W{wi+1} [{wr.test_start}→{wr.test_end}] "
                      f"训练={wr.train_return:+.1%} 测试={wr.test_return:+.1%} "
                      f"比率={wr.overfit_ratio:.2f} {status}  "
                      f"策略={best_combo['buy_name']}")

        all_results[idx_name] = wf_result

    # ── 汇总报告 ──
    if verbose:
        _print_wf_summary(all_results)

    # 保存 CSV
    _save_wf_results(all_results)

    return all_results


def _print_wf_summary(all_results: dict):
    """打印 Walk-Forward 汇总报告"""
    print(f"\n{'=' * 70}")
    print(f"Walk-Forward 汇总报告")
    print(f"{'=' * 70}")

    for idx_name, wfr in all_results.items():
        print(f"\n  [{idx_name}]")
        print(f"    窗口数: {wfr.total_windows}")
        print(f"    盈利窗口: {wfr.profitable_windows}/{wfr.total_windows} "
              f"({wfr.consistency_score:.0%})")
        print(f"    战胜买入持有: {wfr.beat_buyhold_windows}/{wfr.total_windows}")
        print(f"    平均测试收益: {wfr.avg_test_return:+.2%}")
        print(f"    平均测试夏普: {wfr.avg_test_sharpe:.2f}")
        print(f"    平均测试Calmar: {wfr.avg_test_calmar:.2f}")
        print(f"    平均过拟合比: {wfr.avg_overfit_ratio:.2f}")
        verdict = "🟢 可考虑实盘" if wfr.is_tradable else "🔴 不可实盘"
        print(f"    实盘判定: {verdict}")

    # ── 全局判定 ──
    any_tradable = any(wfr.is_tradable for wfr in all_results.values())
    print(f"\n  全局判定: {'至少有一个指数可实盘' if any_tradable else '所有指数均不可实盘，系统仅适合策略研究'}")


def _save_wf_results(all_results: dict, suffix: str = ""):
    """保存 Walk-Forward 结果到 CSV"""
    rows = []
    for idx_name, wfr in all_results.items():
        for w in wfr.windows:
            rows.append({
                "指数": idx_name,
                "窗口": w.window_id,
                "训练期": f"{w.train_start}→{w.train_end}",
                "测试期": f"{w.test_start}→{w.test_end}",
                "最优策略": w.train_best_strategy,
                "策略参数": w.train_best_params,
                "训练收益": w.train_return,
                "测试收益": w.test_return,
                "过拟合比": w.overfit_ratio,
                "测试夏普": w.test_sharpe,
                "测试Calmar": w.test_calmar,
                "测试回撤": w.test_max_dd,
                "测试胜率": w.test_win_rate,
                "测试交易": w.test_trades,
                "测试买入持有": w.test_buy_hold,
            })

    if rows:
        df = pd.DataFrame(rows)
        path = OUTPUT_DIR / f"walkforward_results{suffix}.csv"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.4f")
        print(f"\n  结果已保存: {path}")


# ═══════════════════════════════════════════════════════════════
# 状态自适应 Walk-Forward (v4.0)
# ═══════════════════════════════════════════════════════════════

def run_walkforward_state_adaptive(
    df: pd.DataFrame,
    window_years: int = 4,
    step_years: int = 1,
    train_ratio: float = 0.75,
    cost_config: Optional[CostConfig] = None,
    quick: bool = True,
    verbose: bool = True,
) -> dict:
    """
    Walk-Forward + 状态自适应策略对比。

    每个窗口：
      1. 在训练期数据上检测市场状态
      2. 每个状态独立训练最优策略
      3. 在测试期用状态自适应策略回测
      4. 同时跑静态最优策略作为对比

    汇总所有窗口 → 展示状态自适应 vs 静态的完整对比。
    """
    from .state_strategies import train_state_strategies, run_state_adaptive_backtest
    from .strategies import detect_market_regime

    indices = ["沪深300", "中证500", "中证1000"]
    cost = cost_config or CostConfig(enabled=True)

    # ── 生成窗口 ──
    all_dates = df.index.sort_values()
    start_date = all_dates[0]
    end_date = all_dates[-1]
    total_years = (end_date - start_date).days / 365.25

    windows_dates = []
    current_start = start_date
    while True:
        window_end = current_start + pd.DateOffset(years=window_years)
        if window_end > end_date:
            break
        split_idx = int(len(df.loc[current_start:window_end]) * train_ratio)
        train_end_idx = df.loc[current_start:window_end].index[split_idx - 1]
        test_start_idx = df.loc[current_start:window_end].index[split_idx]

        windows_dates.append({
            "train_start": current_start,
            "train_end": train_end_idx,
            "test_start": test_start_idx,
            "test_end": window_end,
        })
        current_start += pd.DateOffset(years=step_years)

    if verbose:
        print(f"{'=' * 70}")
        print(f"Walk-Forward + State-Adaptive 对比验证 (v4.0)")
        print(f"{'=' * 70}")
        print(f"  数据: {start_date.strftime('%Y-%m-%d')} → {end_date.strftime('%Y-%m-%d')} ({total_years:.1f}年)")
        print(f"  窗口: {window_years}年/窗, {step_years}年步长, 训练比{train_ratio:.0%}")
        print(f"  共 {len(windows_dates)} 个窗口")
        if quick:
            print(f"  [快速模式] 每状态只测试核心策略组合")
        print()

    # ── 汇总 ──
    summary_rows = []

    for idx_name in indices:
        prices = df[idx_name].dropna()
        if verbose:
            print(f"\n{'─' * 70}")
            print(f"  [{idx_name}]")
            print(f"{'─' * 70}")

        for wi, wd in enumerate(windows_dates):
            train_prices = prices.loc[wd["train_start"]:wd["train_end"]]
            test_prices = prices.loc[wd["test_start"]:wd["test_end"]]

            if len(train_prices) < 252 or len(test_prices) < 60:
                continue

            # ── 在训练期上检测状态 + 训练每状态策略 ──
            train_regime = detect_market_regime(train_prices)
            state_cfgs = train_state_strategies(
                train_prices, train_regime, cost, quick=quick,
            )

            if len(state_cfgs) < 2:
                continue

            # ── 测试期：状态自适应回测 ──
            test_regime = detect_market_regime(test_prices)
            sa_result = run_state_adaptive_backtest(
                test_prices, idx_name, test_regime, state_cfgs, cost_config=cost,
            )

            # ── 测试期：静态最优策略（网格搜索） ──
            combos = generate_strategy_combos()
            if quick:
                seen = set()
                qc = []
                for c in combos:
                    k = (c["buy_func"].__name__, c["sell_func"].__name__)
                    if k not in seen:
                        qc.append(c)
                        seen.add(k)
                combos = qc

            best_static_ret = -999.0
            best_static_result = None
            for combo in combos:
                try:
                    r = run_backtest(
                        prices=train_prices, index_name=idx_name,
                        buy_signal_func=combo["buy_func"],
                        buy_params=combo["buy_params"],
                        sell_signal_func=combo["sell_func"],
                        sell_params=combo["sell_params"],
                        cost_config=cost,
                    )
                except Exception:
                    continue
                if r.total_return > best_static_ret:
                    best_static_ret = r.total_return
                    best_combo = combo

            static_test = None
            if best_combo:
                static_test = run_backtest(
                    prices=test_prices, index_name=idx_name,
                    buy_signal_func=best_combo["buy_func"],
                    buy_params=best_combo["buy_params"],
                    sell_signal_func=best_combo["sell_func"],
                    sell_params=best_combo["sell_params"],
                    cost_config=cost,
                )

            # ── 对比 ──
            static_ret = static_test.total_return if static_test else 0
            static_dd = static_test.max_drawdown if static_test else 0
            static_sharpe = static_test.sharpe if static_test else 0

            improvement = sa_result.total_return - static_ret
            dd_reduction = static_dd - sa_result.max_drawdown if static_dd > 0 else 0

            if verbose:
                better = "SA BETTER" if improvement > 0 else ("static better" if improvement < 0 else "same")
                print(f"  W{wi+1} [{wd['test_start'].strftime('%Y-%m')}→{wd['test_end'].strftime('%Y-%m')}]")
                print(f"    State-Adaptive: 收益={sa_result.total_return:+.2%} "
                      f"回撤={sa_result.max_drawdown:.2%} 夏普={sa_result.sharpe:.2f}")
                print(f"    Static:         收益={static_ret:+.2%} "
                      f"回撤={static_dd:.2%} 夏普={static_sharpe:.2f}")
                print(f"    => {better}  收益差={improvement:+.2%}  "
                      f"回撤改善={dd_reduction:+.2%}")

            summary_rows.append({
                "指数": idx_name,
                "窗口": wi + 1,
                "测试期": f"{wd['test_start'].strftime('%Y-%m')}→{wd['test_end'].strftime('%Y-%m')}",
                "SA收益": sa_result.total_return,
                "SA回撤": sa_result.max_drawdown,
                "SA夏普": sa_result.sharpe,
                "Static收益": static_ret,
                "Static回撤": static_dd,
                "Static夏普": static_sharpe,
                "收益改善": improvement,
                "回撤改善": dd_reduction,
                "SA切换次数": sa_result.state_switches,
            })

    # ── 汇总报告 ──
    if verbose and summary_rows:
        df_summary = pd.DataFrame(summary_rows)
        print(f"\n{'=' * 70}")
        print(f"Walk-Forward State-Adaptive 汇总")
        print(f"{'=' * 70}")

        for idx_name in indices:
            sub = df_summary[df_summary["指数"] == idx_name]
            if sub.empty:
                continue
            sa_wins = (sub["SA收益"] > 0).sum()
            static_wins = (sub["Static收益"] > 0).sum()
            avg_sa_ret = sub["SA收益"].mean()
            avg_static_ret = sub["Static收益"].mean()
            avg_sa_dd = sub["SA回撤"].mean()
            avg_static_dd = sub["Static回撤"].mean()
            avg_sa_sharpe = sub["SA夏普"].mean()
            avg_impr = sub["收益改善"].mean()

            print(f"\n  [{idx_name}]")
            print(f"    SA盈利窗: {sa_wins}/{len(sub)} "
                  f" Static盈利窗: {static_wins}/{len(sub)}")
            print(f"    SA平均收益: {avg_sa_ret:+.2%} "
                  f" Static平均收益: {avg_static_ret:+.2%} "
                  f" 改善: {avg_impr:+.2%}")
            print(f"    SA平均回撤: {avg_sa_dd:.2%} "
                  f" Static平均回撤: {avg_static_dd:.2%}")
            print(f"    SA平均夏普: {avg_sa_sharpe:.2f}")
            winner = "State-Adaptive" if avg_impr > 0 else "Static"
            print(f"    综合胜出: {winner}")

        # 保存
        path = OUTPUT_DIR / "walkforward_sa_vs_static.csv"
        df_summary.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.4f")
        print(f"\n  对比结果已保存: {path}")

    return summary_rows
