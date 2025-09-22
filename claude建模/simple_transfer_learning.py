import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib
import glob
import os
import json

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def extract_simple_features(signal_data, fs=32000):
    """为目标域提取简单特征"""
    features = {}

    # 基本时域特征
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

    # 简单频域特征
    from scipy.fft import fft, fftfreq
    n = len(signal_data)
    fft_values = np.abs(fft(signal_data))
    freqs = fftfreq(n, 1/fs)

    positive_freq_idx = freqs > 0
    fft_positive = fft_values[positive_freq_idx]
    freqs_positive = freqs[positive_freq_idx]

    features['max_freq_amplitude'] = np.max(fft_positive)
    features['dominant_freq'] = freqs_positive[np.argmax(fft_positive)]

    # 频带能量
    total_energy = np.sum(fft_positive**2)
    low_freq_mask = freqs_positive < 2000
    features['low_freq_energy_ratio'] = np.sum(fft_positive[low_freq_mask]**2) / total_energy if total_energy > 0 else 0

    return features

def load_target_data():
    """加载目标域数据"""
    print("正在加载目标域数据...")

    target_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\目标域数据集"
    csv_files = glob.glob(os.path.join(target_path, "*.csv"))

    target_features = []
    file_names = []

    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            if len(df) > 1000:
                # 提取第一列作为信号数据
                signal_data = df.iloc[:, 0].values[:10000]

                # 提取特征
                features = extract_simple_features(signal_data, fs=32000)

                # 创建与源域匹配的特征结构
                full_features = {}
                for channel in ['X118_DE_time', 'X118_FE_time']:
                    for key, value in features.items():
                        full_features[f'{channel}_{key}'] = value

                target_features.append(full_features)
                file_names.append(os.path.basename(file_path))

        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue

    print(f"成功处理 {len(target_features)} 个目标域文件")
    return pd.DataFrame(target_features), file_names

def simple_domain_adaptation(source_features, target_features):
    """简单的域适应方法"""
    print("正在进行域适应...")

    # 确保特征列一致
    common_features = list(set(source_features.columns) & set(target_features.columns))
    print(f"共同特征数量: {len(common_features)}")

    source_aligned = source_features[common_features]
    target_aligned = target_features[common_features]

    # 标准化
    scaler = StandardScaler()
    source_scaled = scaler.fit_transform(source_aligned)
    target_scaled = scaler.transform(target_aligned)

    # 统计对齐
    source_mean = np.mean(source_scaled, axis=0)
    source_std = np.std(source_scaled, axis=0)
    target_mean = np.mean(target_scaled, axis=0)
    target_std = np.std(target_scaled, axis=0)

    adapted_target = np.zeros_like(target_scaled)
    for i in range(target_scaled.shape[1]):
        if target_std[i] > 0:
            adapted_target[:, i] = (target_scaled[:, i] - target_mean[i]) / target_std[i] * source_std[i] + source_mean[i]
        else:
            adapted_target[:, i] = target_scaled[:, i]

    return adapted_target, scaler, common_features

def predict_target_domain(adapted_features, source_labels):
    """对目标域进行预测"""
    print("正在预测目标域...")

    # 使用简单的聚类方法
    n_clusters = len(np.unique(source_labels))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_labels = kmeans.fit_predict(adapted_features)

    # 计算聚类质量
    silhouette_avg = silhouette_score(adapted_features, cluster_labels)
    print(f"聚类轮廓系数: {silhouette_avg:.3f}")

    # 映射聚类标签到故障类型
    # 这里使用简单的映射策略
    fault_mapping = {0: 'B', 1: 'IR', 2: 'OR'}
    if n_clusters == 2:
        fault_mapping = {0: 'B', 1: 'OR'}

    predicted_faults = [fault_mapping.get(label, 'Unknown') for label in cluster_labels]

    return predicted_faults, cluster_labels, silhouette_avg

def visualize_results(source_features, target_features, adapted_features,
                     predictions, file_names, source_labels):
    """可视化结果"""
    print("正在生成可视化结果...")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. PCA可视化源域和目标域
    ax1 = axes[0, 0]
    pca = PCA(n_components=2)

    # 合并数据进行PCA
    all_data = np.vstack([source_features, target_features])
    pca_result = pca.fit_transform(all_data)

    source_pca = pca_result[:len(source_features)]
    target_pca = pca_result[len(source_features):]

    # 绘制源域数据（按标签着色）
    colors = {'B': 'red', 'IR': 'blue', 'OR': 'green'}
    for fault_type in ['B', 'IR', 'OR']:
        mask = source_labels == fault_type
        if np.any(mask):
            ax1.scatter(source_pca[mask, 0], source_pca[mask, 1],
                       c=colors[fault_type], label=f'源域-{fault_type}', alpha=0.6, s=30)

    ax1.scatter(target_pca[:, 0], target_pca[:, 1],
               c='black', label='目标域', alpha=0.8, s=50, marker='x')

    ax1.set_title('域适应前的数据分布')
    ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
    ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
    ax1.legend()

    # 2. 域适应后的分布
    ax2 = axes[0, 1]
    adapted_pca = pca.transform(adapted_features)

    for fault_type in ['B', 'IR', 'OR']:
        mask = source_labels == fault_type
        if np.any(mask):
            ax2.scatter(source_pca[mask, 0], source_pca[mask, 1],
                       c=colors[fault_type], label=f'源域-{fault_type}', alpha=0.6, s=30)

    ax2.scatter(adapted_pca[:, 0], adapted_pca[:, 1],
               c='purple', label='适应后目标域', alpha=0.8, s=50, marker='x')

    ax2.set_title('域适应后的数据分布')
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
    ax2.legend()

    # 3. 预测结果分布
    ax3 = axes[0, 2]
    pred_counts = pd.Series(predictions).value_counts()
    bars = ax3.bar(pred_counts.index, pred_counts.values,
                   color=['skyblue', 'lightgreen', 'lightcoral'])
    ax3.set_title('目标域预测结果分布')
    ax3.set_xlabel('故障类型')
    ax3.set_ylabel('样本数量')

    for bar, count in zip(bars, pred_counts.values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom')

    # 4. 目标域预测结果详细图
    ax4 = axes[1, 0]
    pred_colors = [colors.get(pred, 'gray') for pred in predictions]
    ax4.scatter(adapted_pca[:, 0], adapted_pca[:, 1], c=pred_colors, s=100, alpha=0.8)
    ax4.set_title('目标域预测结果空间分布')
    ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
    ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')

    # 5. 各文件预测结果
    ax5 = axes[1, 1]
    file_indices = range(len(file_names))
    pred_numeric = [list(colors.keys()).index(pred) if pred in colors else -1 for pred in predictions]

    scatter = ax5.scatter(file_indices, pred_numeric, c=pred_colors, s=100, alpha=0.8)
    ax5.set_title('各文件预测结果')
    ax5.set_xlabel('文件索引')
    ax5.set_ylabel('预测故障类型')
    ax5.set_yticks([0, 1, 2])
    ax5.set_yticklabels(['B', 'IR', 'OR'])

    # 6. 特征重要性（使用方差分析）
    ax6 = axes[1, 2]
    feature_vars = np.var(adapted_features, axis=0)
    top_features_idx = np.argsort(feature_vars)[-10:]

    ax6.barh(range(len(top_features_idx)), feature_vars[top_features_idx])
    ax6.set_title('目标域特征方差分布（前10）')
    ax6.set_xlabel('方差')
    ax6.set_ylabel('特征索引')

    plt.tight_layout()
    plt.savefig(r'E:\Forest\Desktop\数学建模E题\简单迁移学习结果.png', dpi=300, bbox_inches='tight')
    plt.show()

def generate_predictions_table(file_names, predictions):
    """生成预测结果表"""
    results_df = pd.DataFrame({
        '文件名': file_names,
        '预测故障类型': predictions
    })

    # 添加文件标识符（去除.csv后缀）
    results_df['文件标识'] = [name.replace('.csv', '') for name in file_names]

    print("\n目标域预测结果:")
    print(results_df[['文件标识', '预测故障类型']])

    # 保存结果
    results_df.to_csv(r'E:\Forest\Desktop\数学建模E题\简单迁移预测结果.csv',
                     index=False, encoding='utf-8-sig')

    return results_df

def main():
    print("开始简单迁移学习分析...")

    # 加载源域数据
    source_features = pd.read_csv(r'E:\Forest\Desktop\数学建模E题\简化特征数据.csv')
    source_labels = np.load(r'E:\Forest\Desktop\数学建模E题\简化标签.npy')

    print(f"源域数据: {source_features.shape}")
    print(f"源域标签分布: {pd.Series(source_labels).value_counts().to_dict()}")

    # 加载目标域数据
    target_features, file_names = load_target_data()
    print(f"目标域数据: {target_features.shape}")

    # 域适应
    adapted_features, scaler, common_features = simple_domain_adaptation(
        source_features, target_features)

    # 预测
    predictions, cluster_labels, silhouette_score = predict_target_domain(
        adapted_features, source_labels)

    # 可视化
    source_aligned = source_features[common_features].values
    target_aligned = target_features[common_features].values

    visualize_results(source_aligned, target_aligned, adapted_features,
                     predictions, file_names, source_labels)

    # 生成预测表
    results_df = generate_predictions_table(file_names, predictions)

    print(f"\n迁移学习完成！")
    print(f"聚类质量（轮廓系数）: {silhouette_score:.3f}")
    print("预测结果已保存到文件。")

    return results_df

if __name__ == "__main__":
    results = main()