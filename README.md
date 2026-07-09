# 客户细分分析系统

基于 UCI `Online Retail` 数据集的客户细分项目，使用 `RFM` 特征工程结合 `K-Means` 与 `DBSCAN` 聚类，并提供 `tkinter` 图形界面用于分步分析与结果展示。

## 项目特点

- 基于真实零售交易数据进行客户细分
- 包含数据探索、清洗、RFM 建模、聚类、PCA 降维和结果汇总
- 提供桌面 GUI，可分步骤运行，也可用于教学展示
- 已产出结果图、结果表和课程报告材料

## 运行环境

- Python 3.10+
- Windows

说明：
- 本项目使用 `tkinter` + `matplotlib TkAgg` 后端，推荐在本地桌面环境运行
- `tkinter` 一般随 Windows 版 Python 一起安装，无需单独写入 `requirements.txt`

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行项目

```bash
python customer_seg.py
```

程序启动后会打开图形界面，可按步骤执行：

1. 数据探索
2. 数据清洗
3. RFM 特征工程
4. K 值选择
5. K-Means 聚类
6. DBSCAN 聚类
7. PCA 可视化
8. 结果汇总

## 数据文件

默认数据文件名为 `Online_Retail.csv`。

脚本现在支持两种放置方式：

- 直接放在项目根目录
- 放在 `data/Online_Retail.csv`

优先读取 `data/` 下的数据文件，以便后续项目结构整理。

## 当前目录说明

```text
customer_seg.py                  主程序入口
Online_Retail.csv                原始数据
customer_segmentation_result.csv 分析结果
*.png                            可视化结果图
*.docx / *.pdf                   实训报告与说明材料
data/                            约定的数据目录
outputs/                         建议存放运行输出
docs/                            建议存放项目文档
```

## 建议的后续优化

- 将单文件脚本拆分为 `ui`、`analysis`、`plotting` 等模块
- 将运行生成的图表与结果表统一输出到 `outputs/`
- 增加异常提示和日志文件
- 增加 `Git` 版本管理与提交记录

## 数据来源

UCI Machine Learning Repository:

- [Online Retail Data Set](https://archive.ics.uci.edu/ml/datasets/online+retail)
