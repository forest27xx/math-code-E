import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import os
import glob

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def extract_basic_features(signal_data, fs=12000):
    """提取基本特征"""
    features = {}

    # 时域特征
    features['mean'] = np.mean(signal_data)
    features['std'] = np.std(signal_data)
    features['rms'] = np.sqrt(np.mean(signal_data**2))
    features['max'] = np.max(signal_data)
    features['min'] = np.min(signal_data)
    features['skewness'] = skew(signal_data)
    features['kurtosis'] = kurtosis(signal_data)

    # 冲击特征
    if features['rms'] != 0:
        features['crest_factor'] = features['max'] / features['rms']
    else:
        features['crest_factor'] = 0

    # 频域特征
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
    low_freq_mask = freqs_positive < 1000
    features['low_freq_energy_ratio'] = np.sum(fft_positive[low_freq_mask]**2) / total_energy if total_energy > 0 else 0

    return features

def load_and_process_source_data():
    """加载并处理源域数据"""
    source_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\源域数据集"
    csv_files = glob.glob(os.path.join(source_path, "**", "*.csv"), recursive=True)

    features_list = []
    labels = []

    print(f"找到 {len(csv_files)} 个CSV文件")

    for i, file_path in enumerate(csv_files[:50]):  # 只处理前50个文件以避免超时
        try:
            # 解析故障类型
            folder_path = os.path.dirname(file_path)
            if "\\B\\" in folder_path:
                fault_type = "B"
            elif "\\IR\\" in folder_path:
                fault_type = "IR"
            elif "\\OR\\" in folder_path:
                fault_type = "OR"
            else:
                continue

            # 读取数据
            df = pd.read_csv(file_path)
            if len(df) < 1000:
                continue

            # 提取特征
            all_features = {}
            signal_columns = [col for col in df.columns if 'time' in col.lower()]

            for col in signal_columns[:2]:  # 只处理前2个信号通道
                signal_data = df[col].values[:5000]  # 只取前5000个点
                features = extract_basic_features(signal_data)

                for key, value in features.items():
                    all_features[f'{col}_{key}'] = value

            features_list.append(all_features)
            labels.append(fault_type)

            if i % 10 == 0:
                print(f"已处理 {i+1} 个文件")

        except Exception as e:
            print(f"处理文件 {file_path} 时出错: {e}")
            continue

    # 转换为DataFrame
    features_df = pd.DataFrame(features_list)
    features_df = features_df.fillna(0)

    print(f"\n特征提取完成:")
    print(f"样本数量: {len(features_df)}")
    print(f"特征数量: {len(features_df.columns)}")
    print(f"故障类型分布: {pd.Series(labels).value_counts().to_dict()}")

    return features_df, np.array(labels)

def analyze_features(features_df, labels):
    """分析特征重要性"""
    print("\n正在分析特征重要性...")

    # 使用随机森林分析特征重要性
    rf = RandomForestClassifier(n_estimators=50, random_state=42)
    rf.fit(features_df, labels)

    # 获取重要特征
    feature_importance = pd.DataFrame({
        'feature': features_df.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n前15个重要特征:")
    print(feature_importance.head(15))

    # 简单可视化
    plt.figure(figsize=(12, 8))

    # 特征重要性
    plt.subplot(2, 2, 1)
    top_features = feature_importance.head(10)
    plt.barh(top_features['feature'], top_features['importance'])
    plt.title('前10个重要特征')
    plt.xlabel('重要性')

    # 故障类型分布
    plt.subplot(2, 2, 2)
    pd.Series(labels).value_counts().plot(kind='bar')
    plt.title('故障类型分布')
    plt.xlabel('故障类型')
    plt.ylabel('样本数量')

    # 重要特征的分布对比
    if len(features_df) > 0:
        important_feature = feature_importance.iloc[0]['feature']
        plt.subplot(2, 2, 3)

        for fault_type in ['B', 'IR', 'OR']:
            mask = labels == fault_type
            if np.any(mask):
                values = features_df.loc[mask, important_feature]
                plt.hist(values, alpha=0.6, label=fault_type, bins=20)

        plt.title(f'最重要特征分布: {important_feature}')
        plt.xlabel('特征值')
        plt.ylabel('频次')
        plt.legend()

    # 特征相关性
    plt.subplot(2, 2, 4)
    top_5_features = feature_importance.head(5)['feature'].tolist()
    if len(top_5_features) > 0:
        corr_matrix = features_df[top_5_features].corr()
        im = plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto')
        plt.colorbar(im)
        plt.title('前5个重要特征相关性')
        plt.xticks(range(len(top_5_features)), top_5_features, rotation=45)
        plt.yticks(range(len(top_5_features)), top_5_features)

    plt.tight_layout()
    plt.savefig(r'E:\Forest\Desktop\数学建模E题\简化特征分析.png', dpi=200, bbox_inches='tight')
    plt.show()

    return feature_importance

def main():
    print("开始轴承故障特征分析...")

    # 加载和处理数据
    features_df, labels = load_and_process_source_data()

    # 分析特征
    feature_importance = analyze_features(features_df, labels)

    # 保存结果
    features_df.to_csv(r'E:\Forest\Desktop\数学建模E题\简化特征数据.csv', index=False)
    np.save(r'E:\Forest\Desktop\数学建模E题\简化标签.npy', labels)
    feature_importance.to_csv(r'E:\Forest\Desktop\数学建模E题\特征重要性.csv', index=False)

    print("\n分析完成！结果已保存。")

if __name__ == "__main__":
    main()