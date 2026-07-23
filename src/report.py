"""
报告生成器 — 控制台 + Markdown 格式的日报
"""
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

OUTPUT_DIR = Path(__file__).parent.parent / "output"
REPORTS_DIR = OUTPUT_DIR / "reports"


def _fmt_pct(v: float) -> str:
    if pd.isna(v):
        return "—"
    return f"{v:+.2%}"


def _fmt_signal(sig: str) -> str:
    mapping = {"buy": "📈 买入", "sell": "📉 卖出", "hold": "⏸️ 观望"}
    return mapping.get(sig, sig)


def _fmt_direction(sig: str) -> str:
    mapping = {"buy": "↑", "sell": "↓", "hold": "—"}
    return mapping.get(sig, sig)


def _fmt_result(signal: str, actual_ret: float) -> str:
    if signal == "hold":
        return "—"
    if signal == "buy":
        return "✅" if actual_ret > 0 else "❌"
    if signal == "sell":
        return "✅" if actual_ret < 0 else "❌"
    return "—"


def generate_daily_report(
    df: pd.DataFrame,
    best_params: dict,
    signals_today: dict,
    signals_yesterday: Optional[dict] = None,
    predictions: Optional[dict] = None,
    extra_info: Optional[dict] = None,
    perf_summary: Optional[pd.DataFrame] = None,
    market_state: Optional[dict] = None,
) -> str:
    """生成日报 Markdown"""
    today = datetime.now()
    yesterday = today - timedelta(days=1)
    today_str = today.strftime("%Y-%m-%d")
    yesterday_str = yesterday.strftime("%Y-%m-%d")

    lines = []
    lines.append(f"# 📊 指数策略日报 — {today_str}")
    lines.append("")

    # ── 昨日复盘 ────────────────────────────────
    lines.append(f"## 🔍 昨日复盘 ({yesterday_str})")
    lines.append("")
    lines.append("| 指数 | 昨日信号 | 预测方向 | 最新收盘 | 实际涨跌 | 结果 |")
    lines.append("|------|---------|---------|---------|---------|------|")

    indices = ["沪深300", "中证500", "中证1000"]
    for name in indices:
        if df[name].dropna().empty:
            continue
        latest = df[name].dropna()
        if len(latest) < 2:
            continue
        today_close = latest.iloc[-1]
        yesterday_close = latest.iloc[-2]
        actual_ret = (today_close - yesterday_close) / yesterday_close

        sig = (signals_yesterday or {}).get(name, "hold")
        # map yesterday signal to "actual" direction
        if latest.index[-1].strftime("%Y-%m-%d") == today_str:
            # today's close is today's data
            pass
        lines.append(
            f"| {name} | {_fmt_signal(sig)} | {_fmt_direction(sig)} "
            f"| {today_close:.2f} | {_fmt_pct(actual_ret)} | {_fmt_result(sig, actual_ret)} |"
        )
    lines.append("")

    # ── 今日信号 + 操作建议 ────────────────────
    lines.append(f"## 🎯 今日操作信号 ({today_str})")
    lines.append("")
    lines.append("| 指数 | 信号 | 策略 | 最新价 | 状态详情 |")
    lines.append("|------|------|------|--------|---------|")

    for name in indices:
        if name not in signals_today:
            continue
        sig = signals_today[name]
        latest_price = df[name].dropna().iloc[-1] if not df[name].dropna().empty else 0
        params = best_params.get(name, {})
        strat_desc = params.get("description", "—")
        extra = (extra_info or {}).get(name, {})
        sig_desc = extra.get("sig_desc", "—")
        lines.append(f"| {name} | {_fmt_signal(sig)} | {strat_desc} | {latest_price:.2f} | {sig_desc} |")
    lines.append("")

    # ── 持仓明细 ────────────────────────────────
    holding = {n: e for n, e in (extra_info or {}).items()
               if e.get("entry_price", 0) > 0}
    if holding:
        lines.append("### 📋 当前持仓")
        lines.append("")
        lines.append("| 指数 | 持仓成本 | 最新价 | 浮盈 | 持有天数 | 最高价 |")
        lines.append("|------|---------|--------|------|---------|--------|")
        for name in indices:
            e = (extra_info or {}).get(name, {})
            if e.get("entry_price", 0) <= 0:
                continue
            price = df[name].dropna().iloc[-1]
            entry = e["entry_price"]
            gain = (price - entry) / entry
            lines.append(
                f"| {name} | {entry:.2f} | {price:.2f} | {gain:+.2%} "
                f"| {e.get('days_held', 0)}天 | {e.get('highest', price):.2f} |"
            )
        lines.append("")

    # ── 明日预测 ────────────────────────────────
    if predictions:
        lines.append("## 🔮 明日走势预测")
        lines.append("")
        lines.append("| 指数 | 预测方向 | 置信度 | 依据 |")
        lines.append("|------|---------|--------|------|")
        for name in indices:
            p = predictions.get(name, {})
            if not p:
                continue
            dir_icon = {"↑": "📈", "↓": "📉", "—": "➡️"}.get(p["direction"], p["direction"])
            conf_bar = {"高": "🟢", "中": "🟡", "低": "🔴"}.get(p["confidence"], "")
            lines.append(
                f"| {name} | {dir_icon} {p['direction']} | {conf_bar} {p['confidence']} "
                f"| {p.get('reason', '—')} |"
            )
        lines.append("")

    # ── 累计表现 ─────────────────────────────────
    if perf_summary is not None and not perf_summary.empty:
        lines.append("## 📈 累计表现（最优策略）")
        lines.append("")
        lines.append("| 指数 | 最优策略 | 累计收益 | 年化 | 最大回撤 | 胜率 | 交易 | vs基准 |")
        lines.append("|------|---------|---------|------|---------|------|------|--------|")

        for _, row in perf_summary.iterrows():
            name = row.get("指数", "")
            buy = row.get("买入策略", "")
            sell = row.get("卖出策略", "")
            lines.append(
                f"| {name} | {buy}+{sell} "
                f"| {_fmt_pct(row.get('总收益率', 0))} "
                f"| {_fmt_pct(row.get('年化收益率', 0))} "
                f"| {_fmt_pct(row.get('最大回撤', 0))} "
                f"| {row.get('胜率', 0):.1%} "
                f"| {int(row.get('交易次数', 0))}次 "
                f"| {_fmt_pct(row.get('超额收益', 0))} |"
            )
        lines.append("")

    # ── v6.0: 市场动力学诊断 ─────────────────────
    if market_state and market_state.get("沪深300"):
        lines.append("## 🩺 市场动力学诊断")
        lines.append("")
        risk_icons = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴"}
        global_risk = market_state.get("global_risk", "GREEN")
        lines.append(f"**全局风险等级: {risk_icons.get(global_risk, '?')} {global_risk}**")
        lines.append("")
        lines.append("| 指标 | 沪深300 | 中证500 | 中证1000 | 说明 |")
        lines.append("|------|---------|---------|---------|------|")
        for key, label in [("lam", "LAM 层流性"), ("det", "DET 确定性"),
                            ("hurst", "Hurst 记忆"), ("pe", "排列熵")]:
            vals = []
            for name in ["沪深300", "中证500", "中证1000"]:
                s = market_state.get(name, {})
                v = s.get(key, "—")
                if isinstance(v, float):
                    vals.append(f"{v:.3f}")
                else:
                    vals.append(str(v))
            desc = {
                "lam": ">0.95=趋势极稳",
                "det": ">0.5=高可预测",
                "hurst": ">0.55=趋势持续",
                "pe": "<0.95=有序；≈1=随机",
            }.get(key, "")
            lines.append(f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} | {desc} |")

        # 风险等级行
        risk_vals = [risk_icons.get(market_state.get(n, {}).get("risk_level", "GREEN"), "?")
                     for n in ["沪深300", "中证500", "中证1000"]]
        lines.append(f"| 风险等级 | {risk_vals[0]} | {risk_vals[1]} | {risk_vals[2]} | 综合判断 |")
        lines.append("")

        # 警告
        all_warnings = []
        for name in ["沪深300", "中证500", "中证1000"]:
            s = market_state.get(name, {})
            for w in s.get("warnings", []):
                all_warnings.append(f"- **{name}**: {w}")
        if all_warnings:
            lines.append("### ⚠️ 风险预警")
            lines.extend(all_warnings)
            lines.append("")

        # 仓位建议
        if market_state.get("recommendations"):
            lines.append("### 💡 仓位与策略建议")
            lines.append("")
            for name in ["沪深300", "中证500", "中证1000"]:
                s = market_state.get(name, {})
                rec = market_state.get("recommendations", {}).get(name, {})
                mult = s.get("position_multiplier", 1.0)
                pos_pct = f"{mult:.0%}"
                lines.append(f"- **{name}**: 仓位×{mult:.1f} ({pos_pct}) | "
                             f"{rec.get('buy', '?')} + {rec.get('sell', '?')} "
                             f"({rec.get('regime', '?')})")
            lines.append("")

    # ── 关键点位 ────────────────────────────────
    lines.append("## 📏 关键点位")
    lines.append("")
    lines.append("| 指数 | 最新价 | MA5 | MA10 | MA20 | 5日涨跌 |")
    lines.append("|------|--------|-----|------|------|---------|")

    for name in indices:
        s = df[name].dropna()
        if len(s) < 20:
            continue
        price = s.iloc[-1]
        ma5 = s.iloc[-5:].mean()
        ma10 = s.iloc[-10:].mean() if len(s) >= 10 else ma5
        ma20 = s.iloc[-20:].mean() if len(s) >= 20 else ma10
        ret5 = (price - s.iloc[-5]) / s.iloc[-5] if len(s) >= 5 else 0
        lines.append(
            f"| {name} | {price:.2f} | {ma5:.2f} | {ma10:.2f} | {ma20:.2f} | {ret5:+.2%} |"
        )
    lines.append("")

    # ── 说明 ────────────────────────────────────
    lines.append("---")
    lines.append(f"> 🤖 自动生成于 {today_str} · 数据截至最新交易日 · 仅作参考不构成投资建议")

    report = "\n".join(lines)

    # 保存到文件
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{today_str}.md"
    report_path.write_text(report, encoding="utf-8")

    return report
