# index_backtest — A股指数量化回测系统

> 从 +399% 过拟合幻觉到 Walk-Forward 严谨验证的完整量化研究框架

## 🎯 核心功能

- **Walk-Forward 样本外验证** — 训练集/测试集严格分离，拒绝过拟合
- **三指数三策略** — 沪深300全趋势 / 中证500混合 / 中证1000均值回归
- **多层风控** — 硬止损 + 连亏积分 + 分级暂停 + 现金生息
- **纸盘模拟** — 每日自动运行，模拟实盘滑点
- **可视化报告** — 净值曲线 + 回撤图 + WF 柱状图 + 汇总表

## 📊 最终结果 (v8.6)

| 指数 | 策略 | WF 复利 | 过拟合比 | 纸盘 |
|------|------|------|------|------|
| 沪深300 | 全趋势跟踪 | +17.3% | 1.5x | ✅ |
| 中证500 | 牛市趋势+熊震均值回归 | +121.3% | 低 | ✅ |
| 中证1000 | 简单均值回归 | +30.3% | 0.6x | ✅ |

## 🚀 快速开始

```bash
# 安装依赖
pip install akshare pandas numpy matplotlib

# 更新数据
python main.py update

# 快速回测
python main.py backtest --quick

# 生成最终报告（含 Walk-Forward 图表）
python src/final_report.py

# 纸盘交易（每日自动）
python src/paper_trade.py
```

## 📁 项目结构

```
index_backtest/
├── main.py                    # CLI 入口
├── data/
│   ├── index_daily.csv        # 日线数据 2015-2026
│   └── index_volume.csv       # 成交量
├── output/
│   ├── final_report.png       # 可视化报告
│   └── final_summary.md       # 完整数据表
└── src/
    ├── collector.py           # 数据采集 (akshare)
    ├── strategies.py          # 11买入+14卖出策略
    ├── state_strategies.py    # 状态自适应训练+回测
    ├── backtest.py            # 回测引擎+多层风控
    ├── valuation.py           # PE分位数估值
    ├── factors.py             # VR量比+低波稳定
    ├── final_report.py        # 最终报告生成
    └── paper_trade.py         # 纸盘交易
```

## 🔬 方法论

1. **Walk-Forward 是照妖镜** — 全样本回测不可信
2. **训练集/测试集严格分离** — 偷看未来的代价是过拟合
3. **简单 > 复杂** — 中证1000 去掉训练后过拟合比从 40x 降到 0.6x
4. **不同指数需要不同策略** — 不做一刀切

## ⚠️ 免责声明

本项目仅用于量化研究学习，不构成任何投资建议。Walk-Forward 验证显示纯多头 A 股指数择时存在天花板。实盘前需要充分的纸盘验证。

## 📄 License

MIT
