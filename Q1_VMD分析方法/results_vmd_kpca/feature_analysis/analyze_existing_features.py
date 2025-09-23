#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接读取现有特征数据进行VMD-KPCA分析
无需重新提取特征，直接使用results_vmd_kpca/bearing_features.csv
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class ExistingFeatureAnalyzer:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.features_df = None
        self.results_dir = os.path.dirname(csv_path)

        # 创建新的分析结果目录
        self.analysis_dir = os.path.join(self.results_dir, "feature_analysis")
        if not os.path.exists(self.analysis_dir):
            os.makedirs(self.analysis_dir)
            print(f"创建分析结果目录: {self.analysis_dir}")

    def load_existing_features(self):
        """加载现有的特征数据"""
        print("加载现有特征数据...")

        try:
            # 读取CSV文件
            self.features_df = pd.read_csv(self.csv_path, encoding='utf-8-sig')

            print(f"成功加载特征数据！")
            print(f"- 样本数量: {len(self.features_df)}")
            print(f"- 特征数量: {len(self.features_df.columns) - 5}")  # 减去元信息列

            # 显示标签分布
            if 'label' in self.features_df.columns:
                label_counts = self.features_df['label'].value_counts()
                print(f"- 标签分布:")
                label_names = {'N': '正常', 'B': '滚动体故障', 'IR': '内圈故障', 'OR': '外圈故障'}
                for label, count in label_counts.items():
                    print(f"  - {label_names.get(label, label)}: {count}")

            return True

        except Exception as e:
            print(f"加载特征数据失败: {e}")
            return False

    def select_features_for_analysis(self):
        """选择用于分析的特征"""
        # 排除元信息列
        exclude_cols = ['filename', 'label', 'rpm', 'sampling_rate', 'bearing_type', 'signal_length']

        # 获取数值特征列
        feature_cols = [col for col in self.features_df.columns if col not in exclude_cols]

        # 移除包含NaN或Inf的列
        valid_cols = []
        for col in feature_cols:
            if not (self.features_df[col].isna().any() or
                   np.isinf(self.features_df[col]).any()):
                valid_cols.append(col)

        print(f"选择了 {len(valid_cols)} 个有效特征进行分析")
        return valid_cols

    def plot_vmd_feature_analysis(self):
        """分析VMD相关特征"""
        # 提取VMD相关特征
        vmd_cols = [col for col in self.features_df.columns if 'vmd' in col.lower()]

        if not vmd_cols:
            print("未找到VMD特征")
            return

        print(f"找到 {len(vmd_cols)} 个VMD相关特征")

        # 创建VMD特征分析图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('VMD特征分析', fontsize=16, fontweight='bold')

        # 1. VMD能量特征对比
        ax1 = axes[0, 0]
        energy_cols = [col for col in vmd_cols if 'energy' in col and 'imf' in col][:5]
        if energy_cols:
            for label in self.features_df['label'].unique():
                label_data = self.features_df[self.features_df['label'] == label]
                energy_means = [label_data[col].mean() for col in energy_cols]
                ax1.plot(range(1, len(energy_cols)+1), energy_means, 'o-',
                        label=f'{label}', linewidth=2, markersize=8)

            ax1.set_title('VMD IMF能量特征对比')
            ax1.set_xlabel('IMF分量')
            ax1.set_ylabel('平均能量')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

        # 2. VMD中心频率分布
        ax2 = axes[0, 1]
        center_freq_cols = [col for col in vmd_cols if 'center_freq' in col][:5]
        if center_freq_cols:
            freq_data = []
            freq_labels = []
            for col in center_freq_cols:
                freq_data.append(self.features_df[col].values)
                freq_labels.append(col.replace('vmd_imf', 'IMF').replace('_center_freq', ''))

            ax2.boxplot(freq_data, labels=freq_labels)
            ax2.set_title('VMD中心频率分布')
            ax2.set_xlabel('IMF分量')
            ax2.set_ylabel('中心频率')
            ax2.grid(True, alpha=0.3)

        # 3. VMD特征的故障分类能力
        ax3 = axes[1, 0]
        if len(vmd_cols) >= 2:
            # 选择前两个VMD特征进行可视化
            x_col, y_col = vmd_cols[0], vmd_cols[1]

            colors = {'N': 'blue', 'B': 'red', 'IR': 'green', 'OR': 'orange'}
            for label in self.features_df['label'].unique():
                label_data = self.features_df[self.features_df['label'] == label]
                ax3.scatter(label_data[x_col], label_data[y_col],
                           c=colors.get(label, 'gray'), label=label, alpha=0.6)

            ax3.set_title('VMD特征空间分布')
            ax3.set_xlabel(x_col.replace('vmd_', '').replace('_', ' '))
            ax3.set_ylabel(y_col.replace('vmd_', '').replace('_', ' '))
            ax3.legend()
            ax3.grid(True, alpha=0.3)

        # 4. VMD特征重要性
        ax4 = axes[1, 1]
        if len(vmd_cols) >= 5:
            # 计算每个VMD特征的方差（作为重要性指标）
            feature_importance = []
            feature_names = []
            for col in vmd_cols[:10]:  # 取前10个特征
                feature_importance.append(self.features_df[col].var())
                feature_names.append(col.replace('vmd_', '').replace('_', ' '))

            y_pos = np.arange(len(feature_names))
            ax4.barh(y_pos, feature_importance, alpha=0.7)
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels(feature_names, fontsize=8)
            ax4.set_title('VMD特征方差（重要性指标）')
            ax4.set_xlabel('方差值')
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.analysis_dir}/vmd_feature_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_comprehensive_analysis(self):
        """综合特征分析"""
        valid_cols = self.select_features_for_analysis()

        if len(valid_cols) < 5:
            print("有效特征太少，无法进行综合分析")
            return

        # 准备数据
        X = self.features_df[valid_cols]
        y = self.features_df['label']

        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 创建综合分析图
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('基于现有特征的综合分析', fontsize=16, fontweight='bold')

        # 1. PCA分析
        ax1 = axes[0, 0]
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)

        colors = {'N': 'blue', 'B': 'red', 'IR': 'green', 'OR': 'orange'}
        for label in y.unique():
            mask = y == label
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                       c=colors.get(label, 'gray'), label=label, alpha=0.6)

        ax1.set_title(f'PCA分析\n(解释方差: {pca.explained_variance_ratio_.sum():.3f})')
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.3f})')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.3f})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. KPCA分析
        ax2 = axes[0, 1]
        kpca = KernelPCA(n_components=2, kernel='rbf', gamma=0.1)
        X_kpca = kpca.fit_transform(X_scaled)

        for label in y.unique():
            mask = y == label
            ax2.scatter(X_kpca[mask, 0], X_kpca[mask, 1],
                       c=colors.get(label, 'gray'), label=label, alpha=0.6)

        ax2.set_title('KPCA分析 (RBF核)')
        ax2.set_xlabel('KPCA Component 1')
        ax2.set_ylabel('KPCA Component 2')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. t-SNE分析
        ax3 = axes[0, 2]
        # 使用较少的特征进行t-SNE以避免计算时间过长
        tsne_features = min(50, len(valid_cols))
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_tsne = tsne.fit_transform(X_scaled[:, :tsne_features])

        for label in y.unique():
            mask = y == label
            ax3.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                       c=colors.get(label, 'gray'), label=label, alpha=0.6)

        ax3.set_title('t-SNE分析')
        ax3.set_xlabel('t-SNE 1')
        ax3.set_ylabel('t-SNE 2')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 特征重要性（随机森林）
        ax4 = axes[1, 0]
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_scaled, y)

        # 获取最重要的10个特征
        feature_importance = rf.feature_importances_
        important_indices = np.argsort(feature_importance)[-10:]
        important_features = [valid_cols[i] for i in important_indices]
        important_scores = feature_importance[important_indices]

        y_pos = np.arange(len(important_features))
        ax4.barh(y_pos, important_scores, alpha=0.7)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels([f.replace('_', ' ')[:20] for f in important_features], fontsize=8)
        ax4.set_title('Top 10 特征重要性\n(随机森林)')
        ax4.set_xlabel('重要性分数')
        ax4.grid(True, alpha=0.3)

        # 5. 聚类分析
        ax5 = axes[1, 1]
        kmeans = KMeans(n_clusters=4, random_state=42)
        cluster_labels = kmeans.fit_predict(X_scaled)

        ax5.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.6)
        ax5.set_title('K-means聚类 (k=4)\n在PCA空间中的分布')
        ax5.set_xlabel('PC1')
        ax5.set_ylabel('PC2')
        ax5.grid(True, alpha=0.3)

        # 6. 特征分布对比
        ax6 = axes[1, 2]

        # 选择一个重要特征进行分布对比
        if len(important_features) > 0:
            selected_feature = important_features[-1]  # 最重要的特征

            for label in y.unique():
                label_data = self.features_df[self.features_df['label'] == label][selected_feature]
                ax6.hist(label_data, alpha=0.5, label=label, bins=20)

            ax6.set_title(f'特征分布对比\n{selected_feature.replace("_", " ")}')
            ax6.set_xlabel('特征值')
            ax6.set_ylabel('频次')
            ax6.legend()
            ax6.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.analysis_dir}/comprehensive_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

    def evaluate_classification_performance(self):
        """评估分类性能"""
        print("\n评估基于现有特征的分类性能...")

        valid_cols = self.select_features_for_analysis()

        # 准备数据
        X = self.features_df[valid_cols]
        y = self.features_df['label']

        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.3, random_state=42, stratify=y)

        # 训练随机森林分类器
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)

        # 预测
        y_pred = rf.predict(X_test)

        # 生成报告
        print("\n分类报告:")
        print(classification_report(y_test, y_pred))

        # 混淆矩阵
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=rf.classes_, yticklabels=rf.classes_)
        plt.title('混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.tight_layout()
        plt.savefig(f'{self.analysis_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 计算准确率
        accuracy = rf.score(X_test, y_test)
        print(f"\n分类准确率: {accuracy:.4f}")

        return accuracy

    def run_complete_analysis(self):
        """运行完整的分析流程"""
        print("=== 开始基于现有特征的完整分析 ===")

        # 1. 加载数据
        if not self.load_existing_features():
            return None

        # 2. VMD特征分析
        print("\n生成VMD特征分析图...")
        self.plot_vmd_feature_analysis()

        # 3. 综合分析
        print("\n进行综合特征分析...")
        self.plot_comprehensive_analysis()

        # 4. 分类性能评估
        accuracy = self.evaluate_classification_performance()

        print(f"\n=== 分析完成！所有结果已保存到 {self.analysis_dir} ===")
        print(f"主要结果:")
        print(f"- 样本数量: {len(self.features_df)}")
        print(f"- 有效特征数量: {len(self.select_features_for_analysis())}")
        print(f"- 分类准确率: {accuracy:.4f}")

        return self.features_df

def main():
    """主函数"""
    # CSV文件路径
    csv_path = r"E:\Forest\Desktop\数学建模E题\results_vmd_kpca\bearing_features.csv"

    # 检查文件是否存在
    if not os.path.exists(csv_path):
        print(f"特征文件不存在: {csv_path}")
        print("请先运行特征提取程序生成CSV文件")
        return None, None

    print("=== 基于现有特征数据的VMD-KPCA分析系统 ===")
    print("直接使用已提取的特征数据，无需重新处理原始信号")
    print("=" * 60)

    try:
        # 创建分析器
        analyzer = ExistingFeatureAnalyzer(csv_path)

        # 运行完整分析
        features_df = analyzer.run_complete_analysis()

        return analyzer, features_df

    except Exception as e:
        print(f"分析失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None

if __name__ == "__main__":
    analyzer, features_df = main()