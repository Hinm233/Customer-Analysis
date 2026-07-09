"""
客户细分 - 基于 UCI Online Retail 数据集
数据来源: https://archive.ics.uci.edu/ml/datasets/online+retail
方法: RFM 模型 + K-Means / DBSCAN 聚类
GUI: tkinter 界面，支持分步执行或一键运行
"""
import threading
import queue
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.font_manager as fm
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score,
    davies_bouldin_score, silhouette_samples,
    adjusted_rand_score, normalized_mutual_info_score,
    fowlkes_mallows_score, homogeneity_score,
    completeness_score, v_measure_score
)
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist, cdist
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

import os
# 强制注册中文字体
_CN_FONT_PATH = None
_windir = os.environ.get('WINDIR', r'C:\Windows')
for _candidate in [r'Fonts\msyh.ttc', r'Fonts\msyhbd.ttc', r'Fonts\simhei.ttf']:
    _fpath = os.path.join(_windir, _candidate)
    if os.path.exists(_fpath):
        _CN_FONT_PATH = _fpath
        break

if _CN_FONT_PATH:
    # 将字体文件加入 font manager 并设为默认
    fm.fontManager.addfont(_CN_FONT_PATH)
    _cn_prop = fm.FontProperties(fname=_CN_FONT_PATH)
    _CN_FONT_NAME = _cn_prop.get_name()
else:
    _CN_FONT_NAME = 'Microsoft YaHei'

plt.rcParams['font.sans-serif'] = [_CN_FONT_NAME, 'Microsoft YaHei', 'SimHei', 'STHeiti']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
# 防止 seaborn 覆盖字体设置
plt.rcParams['font.sans-serif'] = [_CN_FONT_NAME, 'Microsoft YaHei', 'SimHei', 'STHeiti']

# ==================== 颜色主题 ====================
COLORS = {
    'primary': '#2563EB',
    'primary_dark': '#1D4ED8',
    'success': '#16A34A',
    'warning': '#F59E0B',
    'danger': '#DC2626',
    'bg': '#F8FAFC',
    'sidebar': '#1E293B',
    'sidebar_text': '#F1F5F9',
    'sidebar_active': '#334155',
    'card': '#FFFFFF',
    'text': '#1E293B',
    'text_muted': '#64748B',
    'border': '#E2E8F0',
}

CLUSTER_PALETTE = ['#3B82F6', '#EF4444', '#10B981', '#F59E0B',
                   '#8B5CF6', '#EC4899', '#06B6D4', '#F97316']

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = PROJECT_ROOT / 'outputs'
DOCS_DIR = PROJECT_ROOT / 'docs'


def resolve_project_file(filename, *preferred_dirs):
    """优先从约定目录读取文件，兼容历史上直接放在项目根目录的文件。"""
    candidates = []
    for dirname in preferred_dirs:
        candidates.append(PROJECT_ROOT / dirname / filename)
    candidates.append(PROJECT_ROOT / filename)

    for path in candidates:
        if path.exists():
            return path

    searched = '\n'.join(f'  - {path}' for path in candidates)
    raise FileNotFoundError(f"未找到文件 {filename}，已检查以下位置:\n{searched}")


# 函数
def dunn_index(X, labels):
    """Dunn Index = 簇间最小距离 / 簇内最大直径"""
    unique_labels = sorted(set(labels))
    if -1 in unique_labels:
        unique_labels.remove(-1)
    if len(unique_labels) < 2:
        return float('nan')
    clusters = [X[labels == k] for k in unique_labels]
    max_intra = 0
    for c in clusters:
        if len(c) > 1:
            diam = pdist(c).max()
            max_intra = max(max_intra, diam)
    if max_intra == 0:
        return float('nan')
    min_inter = float('inf')
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = cdist(clusters[i], clusters[j]).min()
            min_inter = min(min_inter, d)
    return min_inter / max_intra


def ball_hall_index(X, labels):
    """Ball-Hall Index: 簇内平均偏差均值 (越大越好)"""
    unique_labels = sorted(set(labels))
    if -1 in unique_labels:
        unique_labels.remove(-1)
    k = len(unique_labels)
    if k < 2:
        return float('nan')
    total = 0
    for lbl in unique_labels:
        pts = X[labels == lbl]
        if len(pts) == 0:
            continue
        centroid = pts.mean(axis=0)
        total += np.sum((pts - centroid) ** 2) / len(pts)
    return total / k


def log_cohesion_index(X, labels):
    """Log Cohesion Index (越小越好)"""
    unique_labels = sorted(set(labels))
    if -1 in unique_labels:
        unique_labels.remove(-1)
    total = 0
    for lbl in unique_labels:
        pts = X[labels == lbl]
        if len(pts) < 2:
            continue
        total += np.sum(pdist(pts))
    if total <= 0:
        return float('nan')
    return np.log(total)


def purity_score(y_true, y_pred):
    """聚类纯度：每个簇中最多类别的样本占比 (越大越好, [0,1])"""
    contingency = pd.crosstab(y_pred, y_true)
    return np.sum(np.max(contingency.values, axis=1)) / np.sum(contingency.values)


class TextRedirector:
    """将 print 输出重定向到 tkinter Text 控件"""
    def __init__(self, text_widget, msg_queue):
        self.text_widget = text_widget
        self.msg_queue = msg_queue

    def write(self, s):
        if s.strip():
            self.msg_queue.put(s)

    def flush(self):
        pass


# ==================== 分析核心 ====================
class CustomerAnalysis:
    def __init__(self, gui):
        self.gui = gui
        self.df = None
        self.rfm = None
        self.X_scaled = None
        self.scaler = None
        self.best_k = None
        self.km_final = None
        self.dbscan_labels = None
        self.pca_model = None
        self.X_pca = None
        self.K_range = range(2, 11)
        self.inertias = []
        self.sil_scores = []
        self.ch_scores = []
        self.db_scores = []
        self.dunn_scores = []
        self.step_done = {i: False for i in range(1, 9)}

    def _require(self, *steps):
        for s in steps:
            if not self.step_done[s]:
                raise RuntimeError(f"请先执行步骤 {s}")

    def step1_explore(self):
        self._require()
        print("=" * 55)
        print("  步骤 1 / 数据探索")
        print("=" * 55)

        data_file = resolve_project_file('Online_Retail.csv', 'data')
        self.df = pd.read_csv(data_file, encoding='latin-1')
        rows, cols = self.df.shape
        print(f"  数据形状: {rows} 行 x {cols} 列")
        print(f"\n  前 5 行:")
        print(self.df.head().to_string(index=False))
        print(f"\n  数据类型:")
        for c in self.df.columns:
            print(f"    {c:15s}  {self.df[c].dtype}")
        print(f"\n  缺失值统计:")
        for c in self.df.columns:
            n = self.df[c].isnull().sum()
            if n > 0:
                pct = n / len(self.df) * 100
                print(f"    {c:15s}  {n:>7,} ({pct:.2f}%)")
        print(f"\n  国家分布 (Top 5):")
        for country, cnt in self.df['Country'].value_counts().head().items():
            print(f"    {country:20s}  {cnt:>7,}")

        # 图表
        fig = Figure(figsize=(12, 4.5), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        ax1 = fig.add_subplot(121)
        null_pct = self.df.isnull().mean() * 100
        null_pct = null_pct[null_pct > 0]
        if len(null_pct) > 0:
            bars = ax1.barh(null_pct.index, null_pct.values, color='#EF4444', edgecolor='white', linewidth=0.5)
            for bar, v in zip(bars, null_pct.values):
                ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                         f'{v:.1f}%', va='center', fontsize=9)
        ax1.set_title('各列缺失值比例', fontsize=11, fontweight='bold')
        ax1.set_xlabel('%')

        ax2 = fig.add_subplot(122)
        top10 = self.df['Country'].value_counts().head(10)
        bars2 = ax2.barh(top10.index[::-1], top10.values[::-1],
                         color=CLUSTER_PALETTE[0], edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars2, top10.values[::-1]):
            ax2.text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2,
                     f'{v:,}', va='center', fontsize=9)
        ax2.set_title('国家分布 Top 10', fontsize=11, fontweight='bold')
        ax2.set_xlabel('订单数')

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)
        self.step_done[1] = True

    def step2_clean(self):
        self._require(1)
        print("\n" + "=" * 55)
        print("  步骤 2 / 数据清洗")
        print("=" * 55)

        n0 = len(self.df)
        print(f"  清洗前: {n0:,} 条")

        self.df = self.df.dropna(subset=['CustomerID'])
        print(f"  -> 删除 CustomerID 缺失: {len(self.df):,} 条 (-{n0 - len(self.df):,})")

        self.df['Description'] = self.df['Description'].fillna('Unknown')
        self.df['InvoiceNo'] = self.df['InvoiceNo'].astype(str)

        n1 = len(self.df)
        self.df = self.df[~self.df['InvoiceNo'].str.startswith('C')]
        print(f"  -> 删除退货订单:     {len(self.df):,} 条 (-{n1 - len(self.df):,})")

        n2 = len(self.df)
        self.df = self.df[(self.df['Quantity'] > 0) & (self.df['UnitPrice'] > 0)]
        print(f"  -> 删除异常值:       {len(self.df):,} 条 (-{n2 - len(self.df):,})")

        n3 = len(self.df)
        dup_count = self.df.duplicated().sum()
        self.df = self.df.drop_duplicates().reset_index(drop=True)
        print(f"  -> 删除重复行:       {len(self.df):,} 条 (-{dup_count:,})")

        self.df['TotalAmount'] = self.df['Quantity'] * self.df['UnitPrice']
        self.df['InvoiceDate'] = pd.to_datetime(self.df['InvoiceDate'])

        print(f"\n  清洗后: {len(self.df):,} 条 (保留 {len(self.df) / n0 * 100:.1f}%)")
        print(f"  客户数: {self.df['CustomerID'].nunique():,}")
        print(f"  交易时间: {self.df['InvoiceDate'].min().date()} ~ {self.df['InvoiceDate'].max().date()}")
        print(f"  总销售额: {self.df['TotalAmount'].sum():,.2f} 英镑")

        # 清洗前后对比图
        fig = Figure(figsize=(12, 4), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        ax1 = fig.add_subplot(121)
        stages = ['原始数据', '去缺失ID', '去退货', '去异常值', '去重复']
        counts = [n0, len(self.df) + (n0 - len(self.df)) * 0.6, n1 - (n1 - len(self.df)),
                  len(self.df) + dup_count, len(self.df)]
        # 重新计算每步的数量
        counts_real = []
        d = self.df.copy()
        # 逆推不精确，用已知数据
        counts_real = [n0]
        data_file = resolve_project_file('Online_Retail.csv', 'data')
        d2 = pd.read_csv(data_file, encoding='latin-1')
        d2 = d2.dropna(subset=['CustomerID'])
        counts_real.append(len(d2))
        d2['InvoiceNo'] = d2['InvoiceNo'].astype(str)
        d2 = d2[~d2['InvoiceNo'].str.startswith('C')]
        counts_real.append(len(d2))
        d2 = d2[(d2['Quantity'] > 0) & (d2['UnitPrice'] > 0)]
        counts_real.append(len(d2))
        d2 = d2.drop_duplicates()
        counts_real.append(len(d2))

        colors_bar = ['#94A3B8', '#60A5FA', '#FBBF24', '#F87171', '#34D399']
        bars = ax1.bar(stages, counts_real, color=colors_bar, edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, counts_real):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                     f'{v:,}', ha='center', fontsize=9)
        ax1.set_title('数据清洗流程', fontsize=11, fontweight='bold')
        ax1.set_ylabel('记录数')
        ax1.tick_params(axis='x', rotation=15)

        ax2 = fig.add_subplot(122)
        monthly = self.df.groupby(self.df['InvoiceDate'].dt.to_period('M')).agg(
            orders=('InvoiceNo', 'nunique'),
            revenue=('TotalAmount', 'sum')
        )
        x = range(len(monthly))
        ax2.bar(x, monthly['orders'], color=CLUSTER_PALETTE[0], alpha=0.7, label='订单数')
        ax2.set_ylabel('订单数', color=CLUSTER_PALETTE[0])
        ax2.set_title('月度订单趋势', fontsize=11, fontweight='bold')
        ax2.set_xticks(x[::3])
        ax2.set_xticklabels([str(p) for p in monthly.index[::3]], rotation=30, fontsize=8)

        ax2b = ax2.twinx()
        ax2b.plot(x, monthly['revenue'] / 1000, color=CLUSTER_PALETTE[1], linewidth=2, label='销售额(k)')
        ax2b.set_ylabel('销售额 (千英镑)', color=CLUSTER_PALETTE[1])

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)
        self.step_done[2] = True

    def step3_rfm(self):
        self._require(2)
        print("\n" + "=" * 55)
        print("  步骤 3 / RFM 特征工程")
        print("=" * 55)

        ref_date = self.df['InvoiceDate'].max() + pd.Timedelta(days=1)
        rfm = self.df.groupby('CustomerID').agg({
            'InvoiceDate': lambda x: (ref_date - x.max()).days,
            'InvoiceNo': 'nunique',
            'TotalAmount': 'sum'
        }).reset_index()
        rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

        q99 = rfm['Monetary'].quantile(0.99)
        self.rfm = rfm[rfm['Monetary'] <= q99].reset_index(drop=True)

        print(f"  客户数: {len(self.rfm):,} (去除 Monetary Top 1% 后)")
        print(f"\n  RFM 统计描述:")
        desc = self.rfm[['Recency', 'Frequency', 'Monetary']].describe().round(2)
        print(desc.to_string())

        # 偏度/峰度
        print(f"\n  分布特征:")
        for col in ['Recency', 'Frequency', 'Monetary']:
            skew = self.rfm[col].skew()
            kurt = self.rfm[col].kurtosis()
            print(f"    {col:12s}  偏度={skew:.3f}, 峰度={kurt:.3f}")

        # RFM 分布 + 相关性
        fig = Figure(figsize=(16, 9), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        for i, col in enumerate(['Recency', 'Frequency', 'Monetary']):
            ax = fig.add_subplot(2, 3, i + 1)
            data = self.rfm[col]
            ax.hist(data, bins=50, color=CLUSTER_PALETTE[i], edgecolor='white',
                    linewidth=0.3, alpha=0.85)
            ax.axvline(data.mean(), color='#DC2626', linestyle='--', linewidth=1.5, label=f'均值={data.mean():.1f}')
            ax.axvline(data.median(), color='#F59E0B', linestyle='-.', linewidth=1.5, label=f'中位数={data.median():.1f}')
            ax.set_title(f'{col} 分布', fontsize=11, fontweight='bold')
            ax.set_xlabel(col)
            ax.set_ylabel('客户数')
            ax.legend(fontsize=8)

        # 相关性热力图
        ax4 = fig.add_subplot(2, 3, 4)
        corr = self.rfm[['Recency', 'Frequency', 'Monetary']].corr()
        im = ax4.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
        ax4.set_xticks(range(3))
        ax4.set_xticklabels(['R', 'F', 'M'])
        ax4.set_yticks(range(3))
        ax4.set_yticklabels(['R', 'F', 'M'])
        for i in range(3):
            for j in range(3):
                ax4.text(j, i, f'{corr.iloc[i, j]:.2f}', ha='center', va='center',
                         fontsize=12, fontweight='bold',
                         color='white' if abs(corr.iloc[i, j]) > 0.5 else 'black')
        ax4.set_title('RFM 相关性矩阵', fontsize=11, fontweight='bold')
        fig.colorbar(im, ax=ax4, fraction=0.046)

        # RFM 散点矩阵 (F vs M, R vs M)
        ax5 = fig.add_subplot(2, 3, 5)
        ax5.scatter(self.rfm['Frequency'], self.rfm['Monetary'],
                    s=8, alpha=0.4, color=CLUSTER_PALETTE[0])
        ax5.set_xlabel('Frequency')
        ax5.set_ylabel('Monetary')
        ax5.set_title('Frequency vs Monetary', fontsize=11, fontweight='bold')

        ax6 = fig.add_subplot(2, 3, 6)
        ax6.scatter(self.rfm['Recency'], self.rfm['Monetary'],
                    s=8, alpha=0.4, color=CLUSTER_PALETTE[1])
        ax6.set_xlabel('Recency')
        ax6.set_ylabel('Monetary')
        ax6.set_title('Recency vs Monetary', fontsize=11, fontweight='bold')

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)

        # 标准化
        X = self.rfm[['Recency', 'Frequency', 'Monetary']].values
        self.scaler = StandardScaler()
        self.X_scaled = self.scaler.fit_transform(X)
        self.step_done[3] = True

    def step4_select_k(self):
        self._require(3)
        print("\n" + "=" * 55)
        print("  步骤 4 / 穷举选择最佳聚类数 K")
        print("=" * 55)

        self.inertias, self.sil_scores = [], []
        self.ch_scores, self.db_scores = [], []
        self.dunn_scores = []
        self.bh_scores, self.lci_scores = [], []

        print(f"\n  K 范围: 2 ~ 10")
        print(f"  正在穷举计算各 K 值指标...")

        for k in self.K_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(self.X_scaled)
            self.inertias.append(km.inertia_)
            self.sil_scores.append(silhouette_score(self.X_scaled, labels))
            self.ch_scores.append(calinski_harabasz_score(self.X_scaled, labels))
            self.db_scores.append(davies_bouldin_score(self.X_scaled, labels))
            self.dunn_scores.append(dunn_index(self.X_scaled, labels))
            self.bh_scores.append(ball_hall_index(self.X_scaled, labels))
            self.lci_scores.append(log_cohesion_index(self.X_scaled, labels))

        # 表格输出
        print(f"\n  {'K':>3} | {'Silhouette':>10} | {'CH Index':>10} | {'DB Index':>10} | "
              f"{'Dunn':>8} | {'Ball-Hall':>10} | {'LogCoh':>10} | {'Inertia':>12}")
        print(f"  {'-' * 90}")
        for i, k in enumerate(self.K_range):
            marker = ''
            print(f"  {k:>3} | {self.sil_scores[i]:>10.4f} | {self.ch_scores[i]:>10.1f} | "
                  f"{self.db_scores[i]:>10.4f} | {self.dunn_scores[i]:>8.3f} | "
                  f"{self.bh_scores[i]:>10.4f} | {self.lci_scores[i]:>10.4f} | "
                  f"{self.inertias[i]:>12.1f}{marker}")

        # 肘部法：用二阶差分找拐点
        inertias = np.array(self.inertias)
        if len(inertias) >= 3:
            d1 = np.diff(inertias)       # 一阶差分
            d2 = np.diff(d1)             # 二阶差分
            elbow_idx = np.argmax(d2) + 2  # +2 因为两次 diff 缩短了长度
            elbow_k = list(self.K_range)[elbow_idx]
        else:
            elbow_k = 3

        # 各指标最优 K
        ks = list(self.K_range)
        best_k_sil = ks[self.sil_scores.index(max(self.sil_scores))]
        best_k_ch = ks[self.ch_scores.index(max(self.ch_scores))]
        best_k_db = ks[self.db_scores.index(min(self.db_scores))]
        best_k_dunn = ks[self.dunn_scores.index(max(self.dunn_scores))]
        best_k_bh = ks[self.bh_scores.index(max(self.bh_scores))]

        # 综合评分：归一化各指标后加权
        def normalize(arr, higher_better=True):
            arr = np.array(arr, dtype=float)
            mn, mx = arr.min(), arr.max()
            if mx == mn:
                return np.ones_like(arr) * 0.5
            norm = (arr - mn) / (mx - mn)
            return norm if higher_better else 1 - norm

        composite = (
            normalize(self.sil_scores) * 0.25 +
            normalize(self.ch_scores) * 0.25 +
            normalize(self.db_scores, False) * 0.15 +
            normalize(self.dunn_scores) * 0.10 +
            normalize(self.bh_scores) * 0.10 +
            normalize(self.lci_scores, False) * 0.05 +
            normalize(self.inertias, False) * 0.10
        )
        best_k_composite = ks[np.argmax(composite)]

        # 最终选择：优先综合评分
        self.best_k = best_k_composite if best_k_composite >= 3 else max(best_k_sil, 3)

        print(f"\n  肘部法拐点:       K={elbow_k}")
        print(f"  各指标最优 K:")
        print(f"    Silhouette Score  -> K={best_k_sil}  (值={max(self.sil_scores):.4f})")
        print(f"    CH Index          -> K={best_k_ch}  (值={max(self.ch_scores):.1f})")
        print(f"    DB Index          -> K={best_k_db}  (值={min(self.db_scores):.4f})")
        print(f"    Dunn Index        -> K={best_k_dunn}  (值={max(self.dunn_scores):.4f})")
        print(f"    Ball-Hall Index   -> K={best_k_bh}  (值={max(self.bh_scores):.4f})")
        print(f"  综合评分最优:     K={best_k_composite}  (加权得分={max(composite):.4f})")
        print(f"\n  >>> 最终选择 K = {self.best_k}")

        # 图表 (3x2 六宫格)
        fig = Figure(figsize=(14, 12), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')
        ks_list = list(self.K_range)

        # 1) 肘部法 (对数坐标 + 二阶差分双图)
        ax1 = fig.add_subplot(321)
        ax1.plot(ks_list, self.inertias, 'bo-', markersize=8, linewidth=2, label='Inertia')
        ax1.fill_between(ks_list, self.inertias, alpha=0.15, color=CLUSTER_PALETTE[0])
        ax1.axvline(elbow_k, color='red', linestyle='--', alpha=0.7, label=f'肘部拐点 K={elbow_k}')
        ax1.axvline(self.best_k, color='#16A34A', linestyle=':', alpha=0.7, label=f'最终选择 K={self.best_k}')
        ax1.set_yscale('log')
        ax1.set_title('肘部法则 (Inertia, 对数坐标)', fontsize=11, fontweight='bold')
        ax1.set_xlabel('K')
        ax1.set_ylabel('Inertia (log)')
        ax1.legend(fontsize=9)
        ax1.set_xticks(ks_list)

        # 1b) 二阶差分图 — 拐点越突出说明肘部越明显
        ax1b = fig.add_subplot(322)
        d1 = np.diff(self.inertias)
        d2 = np.diff(d1)
        d2_ks = ks_list[2:]  # 二阶差分对应的 K 值
        colors_d2 = ['#EF4444' if k == elbow_k else CLUSTER_PALETTE[0] for k in d2_ks]
        bars_d2 = ax1b.bar(d2_ks, d2, color=colors_d2, edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars_d2, d2):
            ax1b.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                      f'{v:.0f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
        ax1b.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
        ax1b.set_title('Inertia 二阶差分 (越大=拐点越明显)', fontsize=11, fontweight='bold')
        ax1b.set_xlabel('K')
        ax1b.set_ylabel('d²Inertia/dK²')
        ax1b.set_xticks(d2_ks)

        # 2) Silhouette
        ax2 = fig.add_subplot(323)
        ax2.plot(ks_list, self.sil_scores, 'go-', markersize=8, linewidth=2)
        ax2.fill_between(ks_list, self.sil_scores, alpha=0.15, color=CLUSTER_PALETTE[2])
        ax2.axvline(best_k_sil, color='red', linestyle='--', alpha=0.7, label=f'最优 K={best_k_sil}')
        ax2.axvline(self.best_k, color='#16A34A', linestyle=':', alpha=0.7, label=f'选择 K={self.best_k}')
        ax2.set_title('Silhouette Score (轮廓系数, 越大越好)', fontsize=11, fontweight='bold')
        ax2.set_xlabel('K')
        ax2.set_ylabel('Score')
        ax2.legend(fontsize=9)
        ax2.set_xticks(ks_list)

        # 3) CH Index
        ax3 = fig.add_subplot(324)
        ax3.plot(ks_list, self.ch_scores, 'ro-', markersize=8, linewidth=2)
        ax3.fill_between(ks_list, self.ch_scores, alpha=0.15, color=CLUSTER_PALETTE[1])
        ax3.axvline(best_k_ch, color='red', linestyle='--', alpha=0.7, label=f'最优 K={best_k_ch}')
        ax3.axvline(self.best_k, color='#16A34A', linestyle=':', alpha=0.7, label=f'选择 K={self.best_k}')
        ax3.set_title('Calinski-Harabasz Index (越大越好)', fontsize=11, fontweight='bold')
        ax3.set_xlabel('K')
        ax3.set_ylabel('Score')
        ax3.legend(fontsize=9)
        ax3.set_xticks(ks_list)

        # 4) DB Index
        ax4 = fig.add_subplot(325)
        ax4.plot(ks_list, self.db_scores, 'mo-', markersize=8, linewidth=2)
        ax4.fill_between(ks_list, self.db_scores, alpha=0.15, color=CLUSTER_PALETTE[3])
        ax4.axvline(best_k_db, color='red', linestyle='--', alpha=0.7, label=f'最优 K={best_k_db}')
        ax4.axvline(self.best_k, color='#16A34A', linestyle=':', alpha=0.7, label=f'选择 K={self.best_k}')
        ax4.set_title('Davies-Bouldin Index (越小越好)', fontsize=11, fontweight='bold')
        ax4.set_xlabel('K')
        ax4.set_ylabel('Score')
        ax4.legend(fontsize=9)
        ax4.set_xticks(ks_list)

        # 5) Dunn Index
        ax5 = fig.add_subplot(326)
        ax5.plot(ks_list, self.dunn_scores, 'co-', markersize=8, linewidth=2)
        ax5.fill_between(ks_list, self.dunn_scores, alpha=0.15, color='#06B6D4')
        ax5.axvline(best_k_dunn, color='red', linestyle='--', alpha=0.7, label=f'最优 K={best_k_dunn}')
        ax5.axvline(self.best_k, color='#16A34A', linestyle=':', alpha=0.7, label=f'选择 K={self.best_k}')
        ax5.set_title('Dunn Index (越大越好)', fontsize=11, fontweight='bold')
        ax5.set_xlabel('K')
        ax5.set_ylabel('Score')
        ax5.legend(fontsize=9)
        ax5.set_xticks(ks_list)

        fig.tight_layout(pad=2.5)
        self.gui.show_figure(fig)
        self.step_done[4] = True

    def step5_kmeans(self):
        self._require(4)
        print("\n" + "=" * 55)
        print(f"  步骤 5 / K-Means 聚类 (K={self.best_k})")
        print("=" * 55)

        self.km_final = KMeans(n_clusters=self.best_k, random_state=42, n_init=10)
        self.rfm['Cluster'] = self.km_final.fit_predict(self.X_scaled)

        sil = silhouette_score(self.X_scaled, self.rfm['Cluster'])
        ch = calinski_harabasz_score(self.X_scaled, self.rfm['Cluster'])
        db = davies_bouldin_score(self.X_scaled, self.rfm['Cluster'])
        dunn = dunn_index(self.X_scaled, self.rfm['Cluster'].values)
        bh = ball_hall_index(self.X_scaled, self.rfm['Cluster'].values)
        lci = log_cohesion_index(self.X_scaled, self.rfm['Cluster'].values)

        print(f"\n  聚类质量指标:")
        print(f"    Silhouette Score:       {sil:.4f}   (范围[-1,1], 越大越好)")
        print(f"    CH Index:               {ch:.1f}     (越大越好)")
        print(f"    DB Index:               {db:.4f}   (越小越好)")
        print(f"    Dunn Index:             {dunn:.4f}   (越大越好)")
        print(f"    Ball-Hall Index:        {bh:.4f}   (越大越好)")
        print(f"    Log Cohesion Index:     {lci:.4f}   (越小越好)")
        print(f"    Inertia (SSE):          {self.km_final.inertia_:.1f}")

        # 逐簇轮廓
        sample_sil = silhouette_samples(self.X_scaled, self.rfm['Cluster'])
        self.rfm['Silhouette'] = sample_sil

        print(f"\n  逐簇分析:")
        print(f"    {'簇':>4} | {'样本数':>8} | {'占比':>6} | {'轮廓均值':>8} | {'轮廓中位':>8} | {'R均值':>8} | {'F均值':>6} | {'M均值':>10}")
        print(f"    {'-' * 75}")
        for c in sorted(self.rfm['Cluster'].unique()):
            mask = self.rfm['Cluster'] == c
            g = self.rfm[mask]
            print(f"    {c:>4} | {mask.sum():>8,} | {mask.sum() / len(self.rfm) * 100:>5.1f}% | "
                  f"{sample_sil[mask].mean():>8.4f} | {np.median(sample_sil[mask]):>8.4f} | "
                  f"{g['Recency'].mean():>8.1f} | {g['Frequency'].mean():>6.1f} | {g['Monetary'].mean():>10.1f}")

        # 图表
        fig = Figure(figsize=(14, 10), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        # 各簇样本数
        ax1 = fig.add_subplot(221)
        cluster_counts = self.rfm['Cluster'].value_counts().sort_index()
        bars = ax1.bar(cluster_counts.index, cluster_counts.values,
                       color=[CLUSTER_PALETTE[i] for i in cluster_counts.index],
                       edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, cluster_counts.values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                     f'{v:,}', ha='center', fontsize=9, fontweight='bold')
        ax1.set_title('各簇样本数', fontsize=11, fontweight='bold')
        ax1.set_xlabel('簇')
        ax1.set_ylabel('客户数')

        # 逐簇轮廓
        ax2 = fig.add_subplot(222)
        cluster_sil = self.rfm.groupby('Cluster')['Silhouette'].mean().sort_index()
        colors_sil = ['#16A34A' if v > sil else '#EF4444' for v in cluster_sil.values]
        bars2 = ax2.bar(cluster_sil.index, cluster_sil.values, color=colors_sil,
                        edgecolor='white', linewidth=0.5)
        ax2.axhline(y=sil, color='#DC2626', linestyle='--', linewidth=1.5, label=f'全局均值={sil:.4f}')
        for bar, v in zip(bars2, cluster_sil.values):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f'{v:.3f}', ha='center', fontsize=9)
        ax2.set_title('各簇平均轮廓系数', fontsize=11, fontweight='bold')
        ax2.set_xlabel('簇')
        ax2.set_ylabel('轮廓系数')
        ax2.legend(fontsize=9)

        # 轮廓系数分布
        ax3 = fig.add_subplot(223)
        for c in sorted(self.rfm['Cluster'].unique()):
            mask = self.rfm['Cluster'] == c
            ax3.hist(sample_sil[mask], bins=30, alpha=0.5,
                     color=CLUSTER_PALETTE[c], label=f'簇{c}', edgecolor='white', linewidth=0.3)
        ax3.axvline(sil, color='red', linestyle='--', linewidth=1.5, label='全局均值')
        ax3.set_title('各簇轮廓系数分布', fontsize=11, fontweight='bold')
        ax3.set_xlabel('轮廓系数')
        ax3.set_ylabel('样本数')
        ax3.legend(fontsize=8)

        # 簇中心雷达 (用柱状图替代)
        ax4 = fig.add_subplot(224)
        centers = self.km_final.cluster_centers_
        x_pos = np.arange(3)
        width = 0.8 / self.best_k
        for i in range(self.best_k):
            ax4.bar(x_pos + i * width, centers[i], width,
                    color=CLUSTER_PALETTE[i], label=f'簇{i}', edgecolor='white', linewidth=0.5)
        ax4.set_xticks(x_pos + width * (self.best_k - 1) / 2)
        ax4.set_xticklabels(['Recency', 'Frequency', 'Monetary'])
        ax4.set_title('簇中心 (标准化值)', fontsize=11, fontweight='bold')
        ax4.legend(fontsize=8)

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)
        self.step_done[5] = True

    def run_kmeans_with_k(self, k):
        """用指定 K 值执行 K-Means，返回 (指标字典, Figure)"""
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        rfm_copy = self.rfm.copy()
        rfm_copy['Cluster'] = km.fit_predict(self.X_scaled)

        sil = silhouette_score(self.X_scaled, rfm_copy['Cluster'])
        ch = calinski_harabasz_score(self.X_scaled, rfm_copy['Cluster'])
        db = davies_bouldin_score(self.X_scaled, rfm_copy['Cluster'])
        dun = dunn_index(self.X_scaled, rfm_copy['Cluster'].values)
        bh = ball_hall_index(self.X_scaled, rfm_copy['Cluster'].values)
        lci = log_cohesion_index(self.X_scaled, rfm_copy['Cluster'].values)
        sample_sil = silhouette_samples(self.X_scaled, rfm_copy['Cluster'])
        rfm_copy['Silhouette'] = sample_sil

        metrics = {
            'k': k, 'silhouette': sil, 'ch': ch, 'db': db,
            'dunn': dun, 'ball_hall': bh, 'log_cohesion': lci,
            'inertia': km.inertia_,
        }

        fig = Figure(figsize=(14, 10), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        # 1) 各簇样本数
        ax1 = fig.add_subplot(221)
        counts = rfm_copy['Cluster'].value_counts().sort_index()
        bars = ax1.bar(counts.index, counts.values,
                       color=[CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i in counts.index],
                       edgecolor='white', linewidth=0.5)
        for bar, v in zip(bars, counts.values):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                     f'{v:,}', ha='center', fontsize=9, fontweight='bold')
        ax1.set_title(f'各簇样本数 (K={k})', fontsize=11, fontweight='bold')
        ax1.set_xlabel('簇')
        ax1.set_ylabel('客户数')

        # 2) 各簇轮廓系数
        ax2 = fig.add_subplot(222)
        cluster_sil = rfm_copy.groupby('Cluster')['Silhouette'].mean().sort_index()
        colors_sil = ['#16A34A' if v > sil else '#EF4444' for v in cluster_sil.values]
        bars2 = ax2.bar(cluster_sil.index, cluster_sil.values, color=colors_sil,
                        edgecolor='white', linewidth=0.5)
        ax2.axhline(y=sil, color='#DC2626', linestyle='--', linewidth=1.5, label=f'全局均值={sil:.4f}')
        for bar, v in zip(bars2, cluster_sil.values):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                     f'{v:.3f}', ha='center', fontsize=9)
        ax2.set_title('各簇平均轮廓系数', fontsize=11, fontweight='bold')
        ax2.set_xlabel('簇')
        ax2.set_ylabel('轮廓系数')
        ax2.legend(fontsize=9)

        # 3) PCA 2D 散点图
        ax3 = fig.add_subplot(223)
        pca2 = PCA(n_components=2).fit_transform(self.X_scaled)
        for c in sorted(rfm_copy['Cluster'].unique()):
            mask = rfm_copy['Cluster'] == c
            ax3.scatter(pca2[mask, 0], pca2[mask, 1],
                        s=12, alpha=0.6, color=CLUSTER_PALETTE[c % len(CLUSTER_PALETTE)],
                        label=f'簇{c}', edgecolors='white', linewidth=0.2)
        ax3.set_title(f'PCA 散点图 (K={k})', fontsize=11, fontweight='bold')
        ax3.set_xlabel('PC1')
        ax3.set_ylabel('PC2')
        ax3.legend(fontsize=8, markerscale=2)

        # 4) 簇中心柱状图
        ax4 = fig.add_subplot(224)
        centers = km.cluster_centers_
        x_pos = np.arange(3)
        width = 0.8 / k
        for i in range(k):
            ax4.bar(x_pos + i * width, centers[i], width,
                    color=CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)],
                    label=f'簇{i}', edgecolor='white', linewidth=0.5)
        ax4.set_xticks(x_pos + width * (k - 1) / 2)
        ax4.set_xticklabels(['Recency', 'Frequency', 'Monetary'])
        ax4.set_title('簇中心 (标准化值)', fontsize=11, fontweight='bold')
        ax4.legend(fontsize=8)

        fig.tight_layout(pad=2)
        return metrics, fig

    def step6_dbscan(self):
        self._require(5)
        print("\n" + "=" * 55)
        print("  步骤 6 / DBSCAN 聚类对比")
        print("=" * 55)

        # K-距离图选 eps
        nn = NearestNeighbors(n_neighbors=5)
        nn.fit(self.X_scaled)
        distances, _ = nn.kneighbors(self.X_scaled)
        k_dist = np.sort(distances[:, -1])

        # 自动选 eps：用 K-距离曲线的曲率最大点
        n_pts = len(k_dist)
        # 计算每个点到首尾连线的距离（曲率近似）
        line_start = np.array([0, k_dist[0]])
        line_end = np.array([n_pts - 1, k_dist[-1]])
        line_vec = line_end - line_start
        line_len = np.linalg.norm(line_vec)
        line_unit = line_vec / line_len if line_len > 0 else np.array([1, 0])

        max_dist = 0
        elbow_idx = n_pts // 3  # 默认在 1/3 处
        for i in range(n_pts):
            pt = np.array([i, k_dist[i]])
            vec = pt - line_start
            proj = np.dot(vec, line_unit)
            proj_pt = line_start + proj * line_unit
            dist = np.linalg.norm(pt - proj_pt)
            if dist > max_dist:
                max_dist = dist
                elbow_idx = i

        suggested_eps = k_dist[elbow_idx]

        # 尝试多个 eps 值，找到能产生 >=2 簇的参数
        min_samples = 5
        best_eps = suggested_eps
        best_labels = None
        best_n_clusters = 0

        for eps_candidate in [suggested_eps, suggested_eps * 0.8, suggested_eps * 1.2,
                              suggested_eps * 0.6, suggested_eps * 1.5, 0.5, 0.8, 1.0, 1.5]:
            labels = DBSCAN(eps=eps_candidate, min_samples=min_samples).fit_predict(self.X_scaled)
            n_c = len(set(labels)) - (1 if -1 in labels else 0)
            if n_c >= 2 and n_c > best_n_clusters:
                best_n_clusters = n_c
                best_eps = eps_candidate
                best_labels = labels

        # 如果始终找不到 2+ 簇，降低 min_samples 再试
        if best_labels is None or best_n_clusters < 2:
            for ms in [3, 2]:
                for eps_candidate in [suggested_eps, suggested_eps * 0.8, suggested_eps * 1.2, 0.5, 1.0]:
                    labels = DBSCAN(eps=eps_candidate, min_samples=ms).fit_predict(self.X_scaled)
                    n_c = len(set(labels)) - (1 if -1 in labels else 0)
                    if n_c >= 2:
                        best_n_clusters = n_c
                        best_eps = eps_candidate
                        best_labels = labels
                        min_samples = ms
                        break
                if best_n_clusters >= 2:
                    break

        if best_labels is None:
            best_labels = DBSCAN(eps=suggested_eps, min_samples=min_samples).fit_predict(self.X_scaled)

        self.dbscan_labels = best_labels
        self.rfm['DBSCAN'] = self.dbscan_labels

        n_clusters = len(set(self.dbscan_labels)) - (1 if -1 in self.dbscan_labels else 0)
        n_noise = (self.dbscan_labels == -1).sum()
        noise_pct = n_noise / len(self.dbscan_labels) * 100

        print(f"  参数: eps={best_eps:.2f}, min_samples={min_samples}")
        print(f"  K-距离自动拐点 eps={suggested_eps:.2f}")
        print(f"  簇数: {n_clusters}")
        print(f"  噪声点: {n_noise:,} ({noise_pct:.1f}%)")

        if n_clusters >= 2:
            mask = self.dbscan_labels != -1
            sil_db = silhouette_score(self.X_scaled[mask], self.dbscan_labels[mask])
            ch_db = calinski_harabasz_score(self.X_scaled[mask], self.dbscan_labels[mask])
            db_db = davies_bouldin_score(self.X_scaled[mask], self.dbscan_labels[mask])
            dunn_db = dunn_index(self.X_scaled[mask], self.dbscan_labels[mask])

            print(f"\n  DBSCAN 聚类质量指标 (去噪后):")
            print(f"    Silhouette Score:       {sil_db:.4f}")
            print(f"    CH Index:               {ch_db:.1f}")
            print(f"    DB Index:               {db_db:.4f}")
            print(f"    Dunn Index:             {dunn_db:.4f}")

            # 与 K-Means 对比
            if self.step_done[5]:
                sil_km = silhouette_score(self.X_scaled, self.rfm['Cluster'])
                ch_km = calinski_harabasz_score(self.X_scaled, self.rfm['Cluster'])
                db_km = davies_bouldin_score(self.X_scaled, self.rfm['Cluster'])
                dunn_km = dunn_index(self.X_scaled, self.rfm['Cluster'].values)

                # 以 K-Means 标签为参考，计算 DBSCAN 的外部验证指标
                km_labels = self.rfm['Cluster'].values
                db_labels_masked = self.dbscan_labels.copy()
                ari = adjusted_rand_score(km_labels, db_labels_masked)
                nmi = normalized_mutual_info_score(km_labels, db_labels_masked)
                fmi = fowlkes_mallows_score(km_labels, db_labels_masked)
                homo = homogeneity_score(km_labels, db_labels_masked)
                comp = completeness_score(km_labels, db_labels_masked)
                v_meas = v_measure_score(km_labels, db_labels_masked)
                pur = purity_score(km_labels, db_labels_masked)

                print(f"\n  K-Means vs DBSCAN 对比:")
                print(f"    {'指标':>18} | {'K-Means':>10} | {'DBSCAN':>10} | {'优胜':>8}")
                print(f"    {'-' * 55}")
                pairs = [
                    ('Silhouette', sil_km, sil_db, True),
                    ('CH Index', ch_km, ch_db, True),
                    ('DB Index', db_km, db_db, False),
                    ('Dunn Index', dunn_km, dunn_db, True),
                ]
                for name, v1, v2, higher_better in pairs:
                    winner = 'K-Means' if (v1 > v2) == higher_better else 'DBSCAN'
                    print(f"    {name:>18} | {v1:>10.4f} | {v2:>10.4f} | {winner:>8}")

                print(f"\n  外部验证指标 (以 K-Means 为参考):")
                print(f"    {'指标':>18} | {'值':>10} | {'范围':>12} | {'说明':>14}")
                print(f"    {'-' * 62}")
                ext_metrics = [
                    ('Accuracy (Purity)', pur, '[0,1]', '越大越好'),
                    ('Precision (ARI)', ari, '[-1,1]', '越大越好'),
                    ('Recall (NMI)', nmi, '[0,1]', '越大越好'),
                    ('F1 (V-measure)', v_meas, '[0,1]', '越大越好'),
                    ('Homogeneity', homo, '[0,1]', '越大越好'),
                    ('Completeness', comp, '[0,1]', '越大越好'),
                    ('Fowlkes-Mallows', fmi, '[0,1]', '越大越好'),
                ]
                for name, val, rng, note in ext_metrics:
                    print(f"    {name:>18} | {val:>10.4f} | {rng:>12} | {note:>14}")

                # 交叉表
                print(f"\n  K-Means vs DBSCAN 交叉表:")
                ct = pd.crosstab(
                    pd.Series(km_labels, name='K-Means'),
                    pd.Series(db_labels_masked, name='DBSCAN')
                )
                print(ct.to_string())
        else:
            print("  簇数不足，无法计算指标")

        # 图表
        fig = Figure(figsize=(14, 5), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        ax1 = fig.add_subplot(121)
        ax1.plot(k_dist, color=CLUSTER_PALETTE[0], linewidth=1.5)
        ax1.axhline(y=best_eps, color='red', linestyle='--', label=f'eps={best_eps:.2f}')
        ax1.axhline(y=suggested_eps, color='#F59E0B', linestyle=':', alpha=0.7, label=f'拐点={suggested_eps:.2f}')
        ax1.set_title('K-距离图 (K=5)', fontsize=11, fontweight='bold')
        ax1.set_xlabel('样本排序')
        ax1.set_ylabel('距离')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2 = fig.add_subplot(122)
        X_pca2 = PCA(n_components=2).fit_transform(self.X_scaled)
        unique_labels = sorted(set(self.dbscan_labels))
        for lbl in unique_labels:
            mask = self.dbscan_labels == lbl
            color = '#94A3B8' if lbl == -1 else CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)]
            label = f'噪声 (n={mask.sum()})' if lbl == -1 else f'簇{lbl} (n={mask.sum()})'
            ax2.scatter(X_pca2[mask, 0], X_pca2[mask, 1],
                        s=10, alpha=0.6, color=color, label=label)
        ax2.set_title(f'DBSCAN 结果 (K={n_clusters})', fontsize=11, fontweight='bold')
        ax2.set_xlabel('PC1')
        ax2.set_ylabel('PC2')
        ax2.legend(fontsize=8, markerscale=2)

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)
        self.step_done[6] = True

    def step7_pca(self):
        self._require(5)
        print("\n" + "=" * 55)
        print("  步骤 7 / PCA 降维可视化")
        print("=" * 55)

        self.pca_model = PCA(n_components=3)
        X_pca3 = self.pca_model.fit_transform(self.X_scaled)
        self.X_pca = X_pca3[:, :2]

        print(f"  PCA 方差解释比:")
        for i, (var, cum) in enumerate(zip(
                self.pca_model.explained_variance_ratio_,
                np.cumsum(self.pca_model.explained_variance_ratio_))):
            print(f"    PC{i + 1}: {var:.4f} (累计: {cum:.4f})")

        # 特征载荷
        print(f"\n  主成分载荷 (PC1, PC2):")
        loadings = self.pca_model.components_[:2]
        features = ['Recency', 'Frequency', 'Monetary']
        for i, feat in enumerate(features):
            print(f"    {feat:12s}  PC1={loadings[0, i]:>+.4f}, PC2={loadings[1, i]:>+.4f}")

        fig = Figure(figsize=(16, 5), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        # 2D K-Means
        ax1 = fig.add_subplot(131)
        for c in sorted(self.rfm['Cluster'].unique()):
            mask = self.rfm['Cluster'] == c
            ax1.scatter(self.X_pca[mask, 0], self.X_pca[mask, 1],
                        s=12, alpha=0.6, color=CLUSTER_PALETTE[c % len(CLUSTER_PALETTE)],
                        label=f'簇{c}', edgecolors='white', linewidth=0.2)
        ax1.set_title(f'K-Means (K={self.best_k})', fontsize=11, fontweight='bold')
        ax1.set_xlabel(f'PC1 ({self.pca_model.explained_variance_ratio_[0]:.1%})')
        ax1.set_ylabel(f'PC2 ({self.pca_model.explained_variance_ratio_[1]:.1%})')
        ax1.legend(fontsize=8, markerscale=2)

        # 2D DBSCAN
        ax2 = fig.add_subplot(132)
        unique_labels = sorted(set(self.rfm['DBSCAN']))
        for lbl in unique_labels:
            mask = self.rfm['DBSCAN'] == lbl
            color = '#94A3B8' if lbl == -1 else CLUSTER_PALETTE[lbl % len(CLUSTER_PALETTE)]
            label = '噪声' if lbl == -1 else f'簇{lbl}'
            ax2.scatter(self.X_pca[mask, 0], self.X_pca[mask, 1],
                        s=12, alpha=0.6, color=color, label=label, edgecolors='white', linewidth=0.2)
        ax2.set_title('DBSCAN', fontsize=11, fontweight='bold')
        ax2.set_xlabel(f'PC1 ({self.pca_model.explained_variance_ratio_[0]:.1%})')
        ax2.set_ylabel(f'PC2 ({self.pca_model.explained_variance_ratio_[1]:.1%})')
        ax2.legend(fontsize=8, markerscale=2)

        # 方差解释比
        ax3 = fig.add_subplot(133)
        n_comp = len(self.pca_model.explained_variance_ratio_)
        x = range(1, n_comp + 1)
        ax3.bar(x, self.pca_model.explained_variance_ratio_, color=CLUSTER_PALETTE[0],
                edgecolor='white', label='单独')
        ax3.plot(x, np.cumsum(self.pca_model.explained_variance_ratio_), 'ro-',
                 linewidth=2, label='累计')
        ax3.set_title('PCA 方差解释比', fontsize=11, fontweight='bold')
        ax3.set_xlabel('主成分')
        ax3.set_ylabel('方差解释比')
        ax3.legend(fontsize=9)

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)
        self.step_done[7] = True

    def step8_summary(self):
        self._require(5)
        print("\n" + "=" * 55)
        print("  步骤 8 / 性能指标汇总报告")
        print("=" * 55)

        # K-Means 指标
        sil_km = silhouette_score(self.X_scaled, self.rfm['Cluster'])
        ch_km = calinski_harabasz_score(self.X_scaled, self.rfm['Cluster'])
        db_km = davies_bouldin_score(self.X_scaled, self.rfm['Cluster'])
        dunn_km = dunn_index(self.X_scaled, self.rfm['Cluster'].values)
        bh_km = ball_hall_index(self.X_scaled, self.rfm['Cluster'].values)
        lci_km = log_cohesion_index(self.X_scaled, self.rfm['Cluster'].values)
        ari_km = adjusted_rand_score(self.rfm['Cluster'], self.rfm['Cluster'])  # 自身=1
        sample_sil = silhouette_samples(self.X_scaled, self.rfm['Cluster'])

        print(f"\n  ┌─────────────────────────────────────────────────────┐")
        print(f"  │           K-Means 聚类指标汇总 (K={self.best_k})            │")
        print(f"  ├─────────────────────────────────────────────────────┤")
        print(f"  │  Silhouette Score        {sil_km:>10.4f}    [-1,1] 越大越好  │")
        print(f"  │  CH Index                {ch_km:>10.1f}         越大越好  │")
        print(f"  │  DB Index                {db_km:>10.4f}          越小越好  │")
        print(f"  │  Dunn Index              {dunn_km:>10.4f}          越大越好  │")
        print(f"  │  Ball-Hall Index         {bh_km:>10.4f}          越大越好  │")
        print(f"  │  Log Cohesion Index      {lci_km:>10.4f}          越小越好  │")
        print(f"  │  Inertia (SSE)           {self.km_final.inertia_:>10.1f}          越小越好  │")
        if self.pca_model is not None:
            cum_var = np.cumsum(self.pca_model.explained_variance_ratio_)
            print(f"  │  PCA 累计方差解释比       {cum_var[-1]:>10.4f}          越大越好  │")
        print(f"  └─────────────────────────────────────────────────────┘")

        print(f"\n  逐簇轮廓系数:")
        for c in sorted(self.rfm['Cluster'].unique()):
            mask = self.rfm['Cluster'] == c
            avg_sil = sample_sil[mask].mean()
            std_sil = sample_sil[mask].std()
            neg_pct = (sample_sil[mask] < 0).mean() * 100
            print(f"    簇{c}: 均值={avg_sil:.4f}, 标准差={std_sil:.4f}, "
                  f"负值占比={neg_pct:.1f}%, 样本数={mask.sum():,}")

        # DBSCAN 指标
        if self.step_done[6]:
            n_db = len(set(self.dbscan_labels)) - (1 if -1 in self.dbscan_labels else 0)
            if n_db >= 2:
                mask = self.dbscan_labels != -1
                sil_db = silhouette_score(self.X_scaled[mask], self.dbscan_labels[mask])
                ch_db = calinski_harabasz_score(self.X_scaled[mask], self.dbscan_labels[mask])
                db_db = davies_bouldin_score(self.X_scaled[mask], self.dbscan_labels[mask])
                dunn_db = dunn_index(self.X_scaled[mask], self.dbscan_labels[mask])

                print(f"\n  ┌─────────────────────────────────────────────────────┐")
                print(f"  │              DBSCAN 聚类指标 (去噪后)               │")
                print(f"  ├─────────────────────────────────────────────────────┤")
                print(f"  │  Silhouette Score        {sil_db:>10.4f}                 │")
                print(f"  │  CH Index                {ch_db:>10.1f}                 │")
                print(f"  │  DB Index                {db_db:>10.4f}                 │")
                print(f"  │  Dunn Index              {dunn_db:>10.4f}                 │")
                print(f"  │  噪声点                  {self.dbscan_labels[mask].shape[0]:>10,}                 │")
                print(f"  └─────────────────────────────────────────────────────┘")

                print(f"\n  K-Means vs DBSCAN 对比:")
                print(f"    {'指标':>18} | {'K-Means':>12} | {'DBSCAN':>12} | {'优胜':>8}")
                print(f"    {'-' * 58}")
                comparisons = [
                    ('Silhouette', sil_km, sil_db, 'max'),
                    ('CH Index', ch_km, ch_db, 'max'),
                    ('DB Index', db_km, db_db, 'min'),
                    ('Dunn Index', dunn_km, dunn_db, 'max'),
                ]
                for name, v1, v2, direction in comparisons:
                    if direction == 'max':
                        winner = 'K-Means' if v1 >= v2 else 'DBSCAN'
                    else:
                        winner = 'K-Means' if v1 <= v2 else 'DBSCAN'
                    print(f"    {name:>18} | {v1:>12.4f} | {v2:>12.4f} | {winner:>8}")

                # 外部验证指标 (以 K-Means 为参考)
                km_labels = self.rfm['Cluster'].values
                db_labels_all = self.dbscan_labels.copy()
                ari = adjusted_rand_score(km_labels, db_labels_all)
                nmi = normalized_mutual_info_score(km_labels, db_labels_all)
                fmi = fowlkes_mallows_score(km_labels, db_labels_all)
                homo = homogeneity_score(km_labels, db_labels_all)
                comp = completeness_score(km_labels, db_labels_all)
                v_meas = v_measure_score(km_labels, db_labels_all)
                pur = purity_score(km_labels, db_labels_all)

                print(f"\n  ┌──────────────────────────────────────────────────────────┐")
                print(f"  │       外部验证指标 (以 K-Means 标签为参考)               │")
                print(f"  ├──────────────────────────────────────────────────────────┤")
                print(f"  │  Accuracy (Purity)       {pur:>10.4f}    [0,1] 越大越好   │")
                print(f"  │  Precision (ARI)         {ari:>10.4f}   [-1,1] 越大越好   │")
                print(f"  │  Recall (NMI)            {nmi:>10.4f}    [0,1] 越大越好   │")
                print(f"  │  F1 (V-measure)          {v_meas:>10.4f}    [0,1] 越大越好   │")
                print(f"  │  Homogeneity             {homo:>10.4f}    [0,1] 越大越好   │")
                print(f"  │  Completeness            {comp:>10.4f}    [0,1] 越大越好   │")
                print(f"  │  Fowlkes-Mallows         {fmi:>10.4f}    [0,1] 越大越好   │")
                print(f"  └──────────────────────────────────────────────────────────┘")

                # 交叉表
                print(f"\n  K-Means vs DBSCAN 交叉表:")
                ct = pd.crosstab(
                    pd.Series(km_labels, name='K-Means'),
                    pd.Series(db_labels_all, name='DBSCAN')
                )
                print(ct.to_string())

        # K 值选择各指标最优
        if self.sil_scores:
            ks = list(self.K_range)
            print(f"\n  K 值选择各指标最优:")
            print(f"    Silhouette  -> K={ks[self.sil_scores.index(max(self.sil_scores))]} ({max(self.sil_scores):.4f})")
            ch_from3 = self.ch_scores[1:]
            print(f"    CH Index    -> K={list(range(3, 11))[ch_from3.index(max(ch_from3))]} ({max(ch_from3):.1f})")
            print(f"    DB Index    -> K={ks[self.db_scores.index(min(self.db_scores))]} ({min(self.db_scores):.4f})")

        # 总结图
        has_dbscan = self.step_done[6] and len(set(self.dbscan_labels)) - (1 if -1 in self.dbscan_labels else 0) >= 2
        fig = Figure(figsize=(14, 10) if has_dbscan else (14, 5), dpi=100)
        fig.patch.set_facecolor('#FAFAFA')

        ax1 = fig.add_subplot(221 if has_dbscan else 121)
        metrics_names = ['Silhouette\n(max)', 'CH Index\n(max)', 'DB Index\n(min)', 'Dunn\n(max)']
        km_vals = [sil_km, ch_km / 1000, db_km, dunn_km]  # CH 缩放
        ax1.bar(range(4), km_vals, color=CLUSTER_PALETTE[:4], edgecolor='white', tick_label=metrics_names)
        for i, v in enumerate(km_vals):
            ax1.text(i, v, f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        ax1.set_title('K-Means 内部指标概览', fontsize=11, fontweight='bold')

        ax2 = fig.add_subplot(222 if has_dbscan else 122)
        ax2.axis('off')
        summary_text = (
            f"聚类结果总结\n"
            f"{'─' * 35}\n"
            f"数据集: UCI Online Retail\n"
            f"客户数: {len(self.rfm):,}\n"
            f"K-Means K={self.best_k}\n"
            f"Silhouette={sil_km:.4f}\n"
            f"CH={ch_km:.0f}\n"
            f"DB={db_km:.4f}\n"
            f"Dunn={dunn_km:.4f}\n"
            f"{'─' * 35}\n"
            f"各簇分布:\n"
        )
        for c in sorted(self.rfm['Cluster'].unique()):
            cnt = (self.rfm['Cluster'] == c).sum()
            summary_text += f"  簇{c}: {cnt:,}人 ({cnt / len(self.rfm) * 100:.1f}%)\n"
        ax2.text(0.1, 0.9, summary_text, transform=ax2.transAxes, fontsize=11,
                 verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#F1F5F9', edgecolor='#CBD5E1'))

        if has_dbscan:
            # 外部验证指标雷达图
            ax3 = fig.add_subplot(223)
            km_labels = self.rfm['Cluster'].values
            db_labels_all = self.dbscan_labels.copy()
            ext_names = ['Purity', 'ARI', 'NMI', 'V-measure', 'Homogeneity', 'Completeness', 'FMI']
            ext_vals = [
                purity_score(km_labels, db_labels_all),
                adjusted_rand_score(km_labels, db_labels_all),
                normalized_mutual_info_score(km_labels, db_labels_all),
                v_measure_score(km_labels, db_labels_all),
                homogeneity_score(km_labels, db_labels_all),
                completeness_score(km_labels, db_labels_all),
                fowlkes_mallows_score(km_labels, db_labels_all),
            ]
            colors_ext = CLUSTER_PALETTE[:len(ext_names)]
            bars_ext = ax3.barh(range(len(ext_names)), ext_vals, color=colors_ext,
                                edgecolor='white', linewidth=0.5)
            ax3.set_yticks(range(len(ext_names)))
            ax3.set_yticklabels(ext_names, fontsize=9)
            ax3.set_xlim(0, 1)
            ax3.axvline(x=0.5, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
            for bar, v in zip(bars_ext, ext_vals):
                ax3.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                         f'{v:.3f}', va='center', fontsize=9, fontweight='bold')
            ax3.set_title('外部验证指标 (K-Means vs DBSCAN)', fontsize=11, fontweight='bold')
            ax3.set_xlabel('得分')

            # K-Means vs DBSCAN 内部指标对比
            ax4 = fig.add_subplot(224)
            mask_db = self.dbscan_labels != -1
            sil_db = silhouette_score(self.X_scaled[mask_db], self.dbscan_labels[mask_db])
            ch_db = calinski_harabasz_score(self.X_scaled[mask_db], self.dbscan_labels[mask_db])
            comp_names = ['Silhouette', 'CH/1000', 'DB']
            km_comp = [sil_km, ch_km / 1000, db_km]
            db_comp = [sil_db, ch_db / 1000, davies_bouldin_score(self.X_scaled[mask_db], self.dbscan_labels[mask_db])]
            x_comp = np.arange(len(comp_names))
            w = 0.35
            ax4.bar(x_comp - w / 2, km_comp, w, color=CLUSTER_PALETTE[0], label='K-Means', edgecolor='white')
            ax4.bar(x_comp + w / 2, db_comp, w, color=CLUSTER_PALETTE[1], label='DBSCAN', edgecolor='white')
            ax4.set_xticks(x_comp)
            ax4.set_xticklabels(comp_names)
            ax4.set_title('K-Means vs DBSCAN 内部指标', fontsize=11, fontweight='bold')
            ax4.legend(fontsize=9)

        fig.tight_layout(pad=2)
        self.gui.show_figure(fig)
        self.step_done[8] = True


# ==================== GUI ====================
class CustomerSegGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("客户细分分析系统 v2.0")
        self.root.geometry("1300x850")
        self.root.minsize(1000, 700)
        self.root.configure(bg=COLORS['bg'])

        self.analysis = CustomerAnalysis(self)
        self.msg_queue = queue.Queue()

        self._build_gui()
        self._redirect_print()
        self._poll_queue()

    def _build_gui(self):
        style = ttk.Style()
        style.theme_use('clam')

        # ---- 左侧边栏 ----
        sidebar = tk.Frame(self.root, bg=COLORS['sidebar'], width=220)
        sidebar.pack(side=tk.LEFT, fill=tk.Y)
        sidebar.pack_propagate(False)

        # 标题
        title_frame = tk.Frame(sidebar, bg=COLORS['sidebar'])
        title_frame.pack(fill=tk.X, pady=(15, 20), padx=15)
        tk.Label(title_frame, text="客户细分系统", font=('Microsoft YaHei', 16, 'bold'),
                 bg=COLORS['sidebar'], fg=COLORS['sidebar_text']).pack()
        tk.Label(title_frame, text="RFM + K-Means / DBSCAN",
                 font=('Microsoft YaHei', 9), bg=COLORS['sidebar'],
                 fg='#94A3B8').pack()

        # 按钮
        btn_config = [
            ("1  数据探索", self.analysis.step1_explore, '#3B82F6'),
            ("2  数据清洗", self.analysis.step2_clean, '#3B82F6'),
            ("3  RFM 特征", self.analysis.step3_rfm, '#3B82F6'),
            ("4  穷举选择K", self.analysis.step4_select_k, '#8B5CF6'),
            ("5  K-Means", self.analysis.step5_kmeans, '#10B981'),
            ("6  DBSCAN", self.analysis.step6_dbscan, '#F59E0B'),
            ("7  PCA 可视化", self.analysis.step7_pca, '#EC4899'),
            ("8  指标汇总", self.analysis.step8_summary, '#EF4444'),
        ]

        self.btn_widgets = []
        for text, cmd, color in btn_config:
            btn = tk.Button(sidebar, text=text, font=('Microsoft YaHei', 10),
                            fg=COLORS['sidebar_text'], bg=COLORS['sidebar'],
                            activebackground=COLORS['sidebar_active'],
                            activeforeground='white', relief=tk.FLAT,
                            anchor='w', padx=20, pady=8, cursor='hand2',
                            command=lambda c=cmd: self._run_step(c))
            btn.pack(fill=tk.X, padx=8, pady=1)
            btn.bind('<Enter>', lambda e, b=btn, c=color: b.configure(bg=c))
            btn.bind('<Leave>', lambda e, b=btn: b.configure(bg=COLORS['sidebar']))
            self.btn_widgets.append(btn)

        # 分隔线
        tk.Frame(sidebar, bg='#475569', height=1).pack(fill=tk.X, padx=15, pady=12)

        # 一键运行
        run_btn = tk.Button(sidebar, text="  一键运行全部", font=('Microsoft YaHei', 11, 'bold'),
                            fg='white', bg='#16A34A', activebackground='#15803D',
                            relief=tk.FLAT, anchor='w', padx=20, pady=10, cursor='hand2',
                            command=self._run_all)
        run_btn.pack(fill=tk.X, padx=8, pady=3)

        # 清空
        clear_btn = tk.Button(sidebar, text="  清空输出", font=('Microsoft YaHei', 10),
                              fg='#94A3B8', bg=COLORS['sidebar'],
                              activebackground=COLORS['sidebar_active'],
                              relief=tk.FLAT, anchor='w', padx=20, pady=8, cursor='hand2',
                              command=self._clear_output)
        clear_btn.pack(fill=tk.X, padx=8, pady=1)

        # ---- 右侧主区域 ----
        main_frame = tk.Frame(self.root, bg=COLORS['bg'])
        main_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # K 值滑动条控制面板
        k_ctrl_frame = tk.Frame(main_frame, bg=COLORS['card'], relief=tk.GROOVE, bd=1)
        k_ctrl_frame.pack(fill=tk.X, padx=10, pady=(10, 0))

        tk.Label(k_ctrl_frame, text="K 值调节:", font=('Microsoft YaHei', 10, 'bold'),
                 bg=COLORS['card'], fg=COLORS['text']).pack(side=tk.LEFT, padx=(15, 5), pady=8)

        self.k_var = tk.IntVar(value=3)
        self.k_label = tk.Label(k_ctrl_frame, text="K = 3", font=('Microsoft YaHei', 12, 'bold'),
                                bg=COLORS['card'], fg=COLORS['primary'], width=6)
        self.k_label.pack(side=tk.LEFT, padx=5, pady=8)

        self.k_slider = tk.Scale(k_ctrl_frame, from_=2, to=10, orient=tk.HORIZONTAL,
                                 variable=self.k_var, showvalue=False, length=300,
                                 bg=COLORS['card'], fg=COLORS['text'],
                                 highlightthickness=0, troughcolor='#E2E8F0',
                                 command=self._on_k_slider_change,
                                 state='disabled')
        self.k_slider.pack(side=tk.LEFT, padx=10, pady=8, fill=tk.X, expand=True)

        self.apply_k_btn = tk.Button(k_ctrl_frame, text="应用此 K 值", font=('Microsoft YaHei', 10),
                                     fg='white', bg=COLORS['primary'],
                                     activebackground=COLORS['primary_dark'],
                                     relief=tk.FLAT, padx=15, pady=4, cursor='hand2',
                                     command=self._apply_k_value, state='disabled')
        self.apply_k_btn.pack(side=tk.LEFT, padx=(5, 15), pady=8)

        # 右侧上下分割
        right_pane = ttk.PanedWindow(main_frame, orient=tk.VERTICAL)
        right_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 上方: 文本输出
        text_frame = ttk.LabelFrame(right_pane, text="  分析输出  ", style='TLabelframe')
        right_pane.add(text_frame, weight=1)

        self.text_output = scrolledtext.ScrolledText(
            text_frame, wrap=tk.WORD, font=('Consolas', 10),
            state='disabled', bg='#1E1E2E', fg='#CDD6F4',
            insertbackground='white', selectbackground='#45475A')
        self.text_output.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 配置 tag
        self.text_output.tag_configure('title', foreground='#89B4FA', font=('Consolas', 10, 'bold'))
        self.text_output.tag_configure('success', foreground='#A6E3A1')
        self.text_output.tag_configure('error', foreground='#F38BA8')

        # 下方: 图表
        chart_frame = ttk.LabelFrame(right_pane, text="  可视化图表  ", style='TLabelframe')
        right_pane.add(chart_frame, weight=2)
        self.chart_frame = chart_frame

        # ---- 底部状态栏 ----
        status_frame = tk.Frame(self.root, bg='#E2E8F0', height=30)
        status_frame.pack(side=tk.BOTTOM, fill=tk.X)
        status_frame.pack_propagate(False)

        self.status_var = tk.StringVar(value="就绪 - 请按步骤 1-8 顺序点击按钮")
        self.status_label = tk.Label(status_frame, textvariable=self.status_var,
                                     font=('Microsoft YaHei', 9), bg='#E2E8F0',
                                     fg=COLORS['text'], anchor='w', padx=10)
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(status_frame, variable=self.progress_var,
                                             maximum=8, length=150)
        self.progress_bar.pack(side=tk.RIGHT, padx=10, pady=5)

    def _redirect_print(self):
        import sys
        sys.stdout = TextRedirector(self.text_output, self.msg_queue)

    def _poll_queue(self):
        while not self.msg_queue.empty():
            msg = self.msg_queue.get_nowait()
            self.text_output.configure(state='normal')
            self.text_output.insert(tk.END, msg + '\n')
            self.text_output.see(tk.END)
            self.text_output.configure(state='disabled')
        self.root.after(50, self._poll_queue)

    def _run_step(self, func):
        def task():
            try:
                name = func.__doc__ or func.__name__
                self.root.after(0, lambda: self.status_var.set(f"正在运行: {name} ..."))
                func()
                done = sum(1 for v in self.analysis.step_done.values() if v)
                self.root.after(0, lambda: self.progress_var.set(done))
                self.root.after(0, lambda: self.status_var.set(f"完成 ({done}/8)"))
                if self.analysis.step_done.get(4):
                    self.root.after(0, self._enable_k_slider)
            except RuntimeError as e:
                print(f"\n[提示] {e}")
                self.root.after(0, lambda: self.status_var.set(str(e)))
            except Exception as e:
                print(f"\n[错误] {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()
                self.root.after(0, lambda: self.status_var.set(f"错误: {e}"))

        threading.Thread(target=task, daemon=True).start()

    def _run_all(self):
        steps = [
            self.analysis.step1_explore,
            self.analysis.step2_clean,
            self.analysis.step3_rfm,
            self.analysis.step4_select_k,
            self.analysis.step5_kmeans,
            self.analysis.step6_dbscan,
            self.analysis.step7_pca,
            self.analysis.step8_summary,
        ]

        def task():
            for i, step in enumerate(steps, 1):
                try:
                    name = step.__doc__ or step.__name__
                    self.root.after(0, lambda n=name, idx=i: self.status_var.set(f"一键运行 [{idx}/8]: {n} ..."))
                    self.root.after(0, lambda idx=i: self.progress_var.set(idx - 0.5))
                    step()
                    self.root.after(0, lambda idx=i: self.progress_var.set(idx))
                    if i == 4:
                        self.root.after(0, self._enable_k_slider)
                except Exception as e:
                    print(f"\n[错误] 步骤 {i} 失败: {e}")
                    import traceback
                    traceback.print_exc()
                    self.root.after(0, lambda: self.status_var.set(f"步骤 {i} 出错"))
                    return
            self.root.after(0, lambda: self.status_var.set("全部分析完成!"))
            print("\n" + "=" * 55)
            print("  全部分析完成!")
            print("=" * 55)

        threading.Thread(target=task, daemon=True).start()

    def show_figure(self, fig):
        def _show():
            for widget in self.chart_frame.winfo_children():
                widget.destroy()
            # 强制对图上所有文字元素设置中文字体
            for ax in fig.get_axes():
                items = [ax.title, ax.xaxis.label, ax.yaxis.label]
                items += ax.get_xticklabels() + ax.get_yticklabels()
                items += ax.texts  # ax.text() 创建的文字
                leg = ax.get_legend()
                if leg:
                    items += leg.get_texts()
                # 表格单元格文字
                for table in ax.tables:
                    for cell in table.get_celld().values():
                        items.append(cell.get_text())
                for item in items:
                    try:
                        item.set_fontfamily(_CN_FONT_NAME)
                    except Exception:
                        pass
            canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, self.chart_frame)
            toolbar.update()
            toolbar.pack(side=tk.TOP, fill=tk.X)
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            plt.close(fig)
        self.root.after(0, _show)

    def _clear_output(self):
        self.text_output.configure(state='normal')
        self.text_output.delete(1.0, tk.END)
        self.text_output.configure(state='disabled')
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        self.status_var.set("已清空")
        self.progress_var.set(0)

    def _on_k_slider_change(self, val):
        self.k_label.config(text=f"K = {int(float(val))}")

    def _apply_k_value(self):
        k = self.k_var.get()
        def task():
            try:
                self.root.after(0, lambda: self.status_var.set(f"正在用 K={k} 执行 K-Means ..."))
                metrics, fig = self.analysis.run_kmeans_with_k(k)
                # 更新实际聚类结果，使后续步骤使用新 K
                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                self.analysis.rfm['Cluster'] = km.fit_predict(self.analysis.X_scaled)
                self.analysis.best_k = k
                self.analysis.km_final = km
                self.show_figure(fig)
                info = (f"K={k} | Silhouette={metrics['silhouette']:.4f} | "
                        f"CH={metrics['ch']:.0f} | DB={metrics['db']:.4f} | "
                        f"Inertia={metrics['inertia']:.0f}")
                print(f"\n  [滑动条] {info}")
                self.root.after(0, lambda: self.status_var.set(info))
            except Exception as e:
                print(f"\n[错误] K={k} 聚类失败: {e}")
                self.root.after(0, lambda: self.status_var.set(f"错误: {e}"))
        threading.Thread(target=task, daemon=True).start()

    def _enable_k_slider(self):
        self.k_slider.configure(state='normal')
        self.apply_k_btn.configure(state='normal')


# ==================== 主入口 ====================
if __name__ == '__main__':
    root = tk.Tk()
    app = CustomerSegGUI(root)
    root.mainloop()
