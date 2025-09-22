import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import glob
import os
import json

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class TransferLearningClassifier:
    def __init__(self):
        self.source_model = None
        self.target_features = None
        self.target_predictions = None
        self.scaler = None
        self.feature_selector = None
        self.label_encoder = None

    def load_pretrained_models(self):
        """加载预训练的源域模型"""
        print("正在加载预训练模型...")

        self.source_model = joblib.load(r'E:\Forest\Desktop\数学建模E题\best_source_model.pkl')
        self.scaler = joblib.load(r'E:\Forest\Desktop\数学建模E题\feature_scaler.pkl')
        self.feature_selector = joblib.load(r'E:\Forest\Desktop\数学建模E题\feature_selector.pkl')
        self.label_encoder = joblib.load(r'E:\Forest\Desktop\数学建模E题\label_encoder.pkl')

        with open(r'E:\Forest\Desktop\数学建模E题\model_info.json', 'r', encoding='utf-8') as f:
            self.model_info = json.load(f)

        print("模型加载完成！")

    def extract_target_features(self, signal_data, fs=32000):
        """为目标域数据提取特征（适配不同采样频率）"""
        features = {}

        # 时域特征
        features['mean'] = np.mean(signal_data)
        features['std'] = np.std(signal_data)
        features['rms'] = np.sqrt(np.mean(signal_data**2))
        features['max'] = np.max(signal_data)
        features['min'] = np.min(signal_data)

        from scipy.stats import kurtosis, skew
        features['skewness'] = skew(signal_data)
        features['kurtosis'] = kurtosis(signal_data)

        # 冲击特征
        if features['rms'] != 0:
            features['crest_factor'] = features['max'] / features['rms']
        else:
            features['crest_factor'] = 0

        # 频域特征（适配32kHz采样频率）
        from scipy.fft import fft, fftfreq
        n = len(signal_data)
        fft_values = np.abs(fft(signal_data))
        freqs = fftfreq(n, 1/fs)

        positive_freq_idx = freqs > 0
        fft_positive = fft_values[positive_freq_idx]
        freqs_positive = freqs[positive_freq_idx]

        features['max_freq_amplitude'] = np.max(fft_positive)
        features['dominant_freq'] = freqs_positive[np.argmax(fft_positive)]

        # 频带能量（调整频带范围适应32kHz）
        total_energy = np.sum(fft_positive**2)
        low_freq_mask = freqs_positive < 2000  # 调整低频范围
        features['low_freq_energy_ratio'] = np.sum(fft_positive[low_freq_mask]**2) / total_energy if total_energy > 0 else 0

        return features

    def load_target_data(self):
        """加载目标域数据"""
        print("正在加载目标域数据...")

        target_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\目标域数据集"
        csv_files = glob.glob(os.path.join(target_path, "*.csv"))

        target_data = []
        file_names = []

        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                if len(df) > 1000:
                    target_data.append(df)
                    file_names.append(os.path.basename(file_path))
            except Exception as e:
                print(f"读取文件 {file_path} 时出错: {e}")
                continue

        print(f"成功加载 {len(target_data)} 个目标域文件")
        return target_data, file_names

    def process_target_data(self, target_data):
        """处理目标域数据并提取特征"""
        print("正在处理目标域数据...")

        features_list = []

        for i, df in enumerate(target_data):
            try:
                # 提取特征（假设第一列是信号数据）
                signal_column = df.columns[0]
                signal_data = df[signal_column].values[:10000]  # 取前10000个点

                # 创建伪特征（与源域特征结构匹配）
                all_features = {}

                # 为每个可能的信号通道创建特征（匹配源域结构）
                for channel in ['X118_DE_time', 'X118_FE_time']:
                    features = self.extract_target_features(signal_data, fs=32000)

                    for key, value in features.items():
                        all_features[f'{channel}_{key}'] = value

                features_list.append(all_features)

            except Exception as e:
                print(f"处理第 {i} 个目标域文件时出错: {e}")
                continue

        # 转换为DataFrame
        target_features_df = pd.DataFrame(features_list)

        # 确保特征列与源域一致
        source_features = self.model_info['selected_features']
        for col in source_features:
            if col not in target_features_df.columns:
                target_features_df[col] = 0

        # 重新排序列以匹配源域
        target_features_df = target_features_df.reindex(columns=source_features, fill_value=0)

        print(f"目标域特征提取完成，特征维度: {target_features_df.shape}")
        return target_features_df

    def domain_adaptation(self, source_features, target_features):
        """域适应：减少源域和目标域之间的分布差异"""
        print("正在进行域适应...")

        # 1. 特征对齐
        aligned_target = self.feature_selector.transform(target_features)

        # 2. 特征标准化
        scaled_target = self.scaler.transform(aligned_target)

        # 3. 统计特征对齐（一阶和二阶矩匹配）
        # 计算源域特征的统计信息
        source_scaled = self.scaler.transform(self.feature_selector.transform(source_features))

        source_mean = np.mean(source_scaled, axis=0)
        source_std = np.std(source_scaled, axis=0)
        target_mean = np.mean(scaled_target, axis=0)
        target_std = np.std(scaled_target, axis=0)

        # 统计对齐
        adapted_target = np.zeros_like(scaled_target)
        for i in range(scaled_target.shape[1]):
            if target_std[i] > 0:
                adapted_target[:, i] = (scaled_target[:, i] - target_mean[i]) / target_std[i] * source_std[i] + source_mean[i]
            else:
                adapted_target[:, i] = scaled_target[:, i]

        print("域适应完成！")
        return adapted_target

    def pseudo_labeling(self, adapted_target_features, confidence_threshold=0.7):
        """伪标签生成：为目标域数据生成高置信度的伪标签"""
        print("正在生成伪标签...")

        # 获取预测概率
        pred_proba = self.source_model.predict_proba(adapted_target_features)
        max_proba = np.max(pred_proba, axis=1)
        predictions = self.source_model.predict(adapted_target_features)

        # 选择高置信度样本
        high_confidence_mask = max_proba >= confidence_threshold
        high_confidence_samples = adapted_target_features[high_confidence_mask]
        high_confidence_labels = predictions[high_confidence_mask]

        print(f"生成了 {len(high_confidence_samples)} 个高置信度伪标签")
        print(f"置信度阈值: {confidence_threshold}")

        return high_confidence_samples, high_confidence_labels, predictions, max_proba

    def fine_tune_model(self, source_features, source_labels, pseudo_samples, pseudo_labels):
        """使用伪标签微调模型"""
        print("正在微调模型...")

        # 合并源域数据和高置信度伪标签数据
        if len(pseudo_samples) > 0:
            combined_features = np.vstack([source_features, pseudo_samples])
            combined_labels = np.hstack([source_labels, pseudo_labels])

            # 创建新的模型（使用随机森林，更适合小样本）
            fine_tuned_model = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            )

            fine_tuned_model.fit(combined_features, combined_labels)

            print("模型微调完成！")
            return fine_tuned_model
        else:
            print("没有足够的高置信度样本，使用原始模型")
            return self.source_model

    def cluster_analysis(self, adapted_features, predictions):
        """聚类分析目标域数据"""
        print("正在进行聚类分析...")

        # K-means聚类
        kmeans = KMeans(n_clusters=3, random_state=42)
        cluster_labels = kmeans.fit_predict(adapted_features)

        # 计算轮廓系数
        silhouette_avg = silhouette_score(adapted_features, cluster_labels)
        print(f"聚类轮廓系数: {silhouette_avg:.3f}")

        return cluster_labels, silhouette_avg

    def visualize_transfer_results(self, source_features, target_features, adapted_features,
                                 predictions, confidence_scores, file_names):
        """可视化迁移学习结果"""
        print("正在生成可视化结果...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. 域适应前后的特征分布对比（PCA）
        ax1 = axes[0, 0]
        pca = PCA(n_components=2)

        # 合并源域和目标域数据进行PCA
        all_features = np.vstack([source_features, target_features])
        pca_result = pca.fit_transform(all_features)

        source_pca = pca_result[:len(source_features)]
        target_pca = pca_result[len(source_features):]

        ax1.scatter(source_pca[:, 0], source_pca[:, 1], alpha=0.6, label='源域', s=30)
        ax1.scatter(target_pca[:, 0], target_pca[:, 1], alpha=0.6, label='目标域', s=30)
        ax1.set_title('域适应前的特征分布')
        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax1.legend()

        # 2. 域适应后的特征分布
        ax2 = axes[0, 1]
        adapted_pca = pca.transform(adapted_features)
        ax2.scatter(source_pca[:, 0], source_pca[:, 1], alpha=0.6, label='源域', s=30)
        ax2.scatter(adapted_pca[:, 0], adapted_pca[:, 1], alpha=0.6, label='适应后目标域', s=30)
        ax2.set_title('域适应后的特征分布')
        ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax2.legend()

        # 3. 预测结果分布
        ax3 = axes[0, 2]
        pred_counts = pd.Series(predictions).value_counts()
        fault_types = [self.label_encoder.classes_[i] for i in pred_counts.index]

        bars = ax3.bar(fault_types, pred_counts.values, color=['skyblue', 'lightgreen', 'lightcoral'])
        ax3.set_title('目标域预测结果分布')
        ax3.set_xlabel('故障类型')
        ax3.set_ylabel('样本数量')

        # 在柱状图上显示数值
        for bar, count in zip(bars, pred_counts.values):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom')

        # 4. 预测置信度分布
        ax4 = axes[1, 0]
        ax4.hist(confidence_scores, bins=15, alpha=0.7, edgecolor='black')
        ax4.axvline(np.mean(confidence_scores), color='red', linestyle='--',
                   label=f'均值: {np.mean(confidence_scores):.3f}')
        ax4.set_xlabel('预测置信度')
        ax4.set_ylabel('样本数量')
        ax4.set_title('预测置信度分布')
        ax4.legend()

        # 5. 各文件的预测结果热图
        ax5 = axes[1, 1]
        result_matrix = np.zeros((len(file_names), len(self.label_encoder.classes_)))

        for i, pred in enumerate(predictions):
            result_matrix[i, pred] = 1

        im = ax5.imshow(result_matrix, cmap='Blues', aspect='auto')
        ax5.set_title('各文件预测结果')
        ax5.set_xlabel('故障类型')
        ax5.set_ylabel('文件')
        ax5.set_xticks(range(len(self.label_encoder.classes_)))
        ax5.set_xticklabels(self.label_encoder.classes_)
        ax5.set_yticks(range(len(file_names)))
        ax5.set_yticklabels([name.replace('.csv', '') for name in file_names])

        # 6. 置信度与文件的关系
        ax6 = axes[1, 2]
        colors = ['red' if pred == 0 else 'blue' if pred == 1 else 'green' for pred in predictions]
        ax6.scatter(range(len(confidence_scores)), confidence_scores, c=colors, alpha=0.7)
        ax6.set_xlabel('文件索引')
        ax6.set_ylabel('预测置信度')
        ax6.set_title('各文件预测置信度')
        ax6.axhline(0.7, color='orange', linestyle='--', label='置信度阈值')
        ax6.legend()

        plt.tight_layout()
        plt.savefig(r'E:\Forest\Desktop\数学建模E题\迁移学习结果.png', dpi=300, bbox_inches='tight')
        plt.show()

    def generate_final_predictions(self, file_names, predictions, confidence_scores):
        """生成最终的预测结果"""
        results_df = pd.DataFrame({
            '文件名': file_names,
            '预测标签': [self.label_encoder.classes_[pred] for pred in predictions],
            '预测置信度': confidence_scores,
            '标签编码': predictions
        })

        # 按置信度排序
        results_df = results_df.sort_values('预测置信度', ascending=False).reset_index(drop=True)

        print("\n目标域预测结果:")
        print(results_df)

        # 保存结果
        results_df.to_csv(r'E:\Forest\Desktop\数学建模E题\目标域预测结果.csv', index=False, encoding='utf-8-sig')

        return results_df

def main():
    print("开始迁移学习分析...")

    # 创建迁移学习分类器
    transfer_classifier = TransferLearningClassifier()

    # 加载预训练模型
    transfer_classifier.load_pretrained_models()

    # 加载目标域数据
    target_data, file_names = transfer_classifier.load_target_data()

    # 处理目标域数据
    target_features_df = transfer_classifier.process_target_data(target_data)

    # 加载源域特征用于域适应
    source_features_df = pd.read_csv(r'E:\Forest\Desktop\数学建模E题\简化特征数据.csv')

    # 域适应
    adapted_target_features = transfer_classifier.domain_adaptation(
        source_features_df, target_features_df)

    # 伪标签生成
    pseudo_samples, pseudo_labels, predictions, confidence_scores = transfer_classifier.pseudo_labeling(
        adapted_target_features, confidence_threshold=0.6)

    # 聚类分析
    cluster_labels, silhouette_score = transfer_classifier.cluster_analysis(
        adapted_target_features, predictions)

    # 可视化结果
    transfer_classifier.visualize_transfer_results(
        source_features_df.values, target_features_df.values, adapted_target_features,
        predictions, confidence_scores, file_names)

    # 生成最终预测结果
    results_df = transfer_classifier.generate_final_predictions(
        file_names, predictions, confidence_scores)

    print("\n迁移学习完成！")

    return transfer_classifier, results_df

if __name__ == "__main__":
    transfer_classifier, results = main()