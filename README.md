# stock_solution_aiegroup1

## ?? 项目简介

这是一个基于**四因子系统（Four-Factor System）**的股票批量回测与参数优化Web应用。该系统结合多源证据（趋势、资金流、行业板块、量价关系）来生成交易信号，相比单一因子或机械基准策略具有更强的鲁棒性。

## ?? 核心功能

### 1. 批量回测 (Batch Backtest)
- 支持选择多个CSV文件或整个文件夹进行批量回测
- 自动计算各股票的信号、准确率和预估收益率

### 2. 参数优化 (Parameter Optimization)
- 基于 **Optuna** 的自动化参数搜索
- 优化的9个可调参数：
  - 2个窗口参数：zw_choppy、zw_trend
  - 4个百分位截断：q_trend、q_money、q_sector、q_vp
  - 3个交易过滤器：chase_ret5_max、	ake_profit_ret1、stop_loss_ret1

### 3. 验证协议
- 固定70/30股票分割（训练/测试）
- 滚动前向窗口验证
- 严格的非前瞻信号时序（使用t-1之前的数据，在t开盘时执行）
- 多维度评估指标：得分/收益/回撤/准确率/交易次数

## ?? 性能表现

在100只股票的批量比较中，四因子系统表现优异：

| 策略 | 平均总收益 | 平均最大回撤 | 平均交易次数 |
|------|-----------|-------------|-------------|
| **四因子系统** | **10.85%** | **17.41%** | 155 |
| 懒人定投 (DCA) | 6.39% | 41.47% | 1 |
| 网格交易 | 6.54% | 27.67% | 6 |
| 均线突破 | 2.61% | 30.69% | 83 |
| 买入持有 | 7.22% | 41.49% | 1 |

### 优势特点
- ? **最高平均收益** (10.85%)
- ? **最低最大回撤** (17.41%)
- ? 多源证据组合提高鲁棒性
- ? 保守的交易过滤器降低风险

## ??? 技术栈

- **前端**: HTML/CSS/JavaScript
- **后端**: Python
- **优化框架**: Optuna
- **数据格式**: CSV

## ?? 快速开始

### 1. 下载数据
`ash
python download_stock_data.py
`

### 2. 运行参数优化
`ash
python parameter_optimization.py
`

### 3. 打开Web应用
直接在浏览器中打开 index.html 文件，或部署到Web服务器。

## ?? 文件结构

`
├── index.html                    # Web应用主页面
├── download_stock_data.py        # 股票数据下载脚本
├── parameter_optimization.py     # Optuna参数优化脚本
├── optimized_parameters.docx     # 优化参数文档
├── set/                          # 相关设置文件
└── README.md                     # 本文件
`

## ?? 参考资料

1. Jegadeesh, N., & Titman, S. (1993). Returns to Buying Winners and Selling Losers. *The Journal of Finance*, 48(1), 65-91.
2. Karpoff, J. M. (1987). The Relation between Price Changes and Trading Volume. *Journal of Financial and Quantitative Analysis*, 22(1), 109-126.
3. Moskowitz, T. J., & Grinblatt, M. (1999). Do Industries Explain Momentum? *The Journal of Finance*, 54(4), 1249-1290.
4. Murphy, J. J. (1999). *Technical Analysis of the Financial Markets*.

## ?? 相关链接

- 仓库地址: https://github.com/aliaecho0-cmyk/stock_solution_aiegroup1
- 在线演示: https://github.com/aliaecho0-cmyk/stock_solution_aiegroup1/blob/main/index.html

---

*?? 免责声明：本工具仅供学习和研究使用，不构成投资建议。股票投资有风险，请谨慎决策。*
