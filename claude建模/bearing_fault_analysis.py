import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.stats import kurtosis, skew
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
import os
import glob
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class BearingFaultAnalysis:
    def __init__(self, source_data_path, target_data_path):
        self.source_data_path = source_data_path
        self.target_data_path = target_data_path
        self.source_features = None
        self.source_labels = None
        self.target_features = None
        self.feature_names = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def calculate_bearing_frequencies(self, rpm, n_balls=9, ball_diameter=0.2656, pitch_diameter=1.537):
        """计算轴承故障特征频率"""
        fr = rpm / 60  # 转频

        # 接触角假设为0度（深沟球轴承）
        contact_angle = 0

        # 特征频率计算
        frequencies = {
            'BPFO': (n_balls / 2) * fr * (1 - (ball_diameter / pitch_diameter) * np.cos(np.radians(contact_angle))),  # 外圈故障频率
            'BPFI': (n_balls / 2) * fr * (1 + (ball_diameter / pitch_diameter) * np.cos(np.radians(contact_angle))),  # 内圈故障频率
            'BSF': (pitch_diameter / (2 * ball_diameter)) * fr * (1 - (ball_diameter / pitch_diameter)**2 * np.cos(np.radians(contact_angle))**2),  # 滚动体故障频率
            'FTF': (1 / 2) * fr * (1 - (ball_diameter / pitch_diameter) * np.cos(np.radians(contact_angle)))  # 保持架故障频率
        }

        return frequencies

    def load_and_analyze_data(self):
        """加载并分析数据"""
        print("正在加载源域数据...")

        # 获取所有CSV文件
        csv_files = glob.glob(os.path.join(self.source_data_path, "**", "*.csv"), recursive=True)

        data_info = []
        data_list = []
        labels = []

        for file_path in csv_files:
            try:
                # 从文件路径提取故障信息
                file_name = os.path.basename(file_path)
                folder_path = os.path.dirname(file_path)

                # 解析故障类型
                if "\\B\\" in folder_path:
                    fault_type = "B"  # 滚动体故障
                elif "\\IR\\" in folder_path:
                    fault_type = "IR"  # 内圈故障
                elif "\\OR\\" in folder_path:
                    fault_type = "OR"  # 外圈故障
                else:
                    continue

                # 解析故障尺寸
                if "0007" in folder_path:
                    fault_size = "0.007"
                elif "0014" in folder_path:
                    fault_size = "0.014"
                elif "0021" in folder_path:
                    fault_size = "0.021"
                elif "0028" in folder_path:
                    fault_size = "0.028"
                else:
                    fault_size = "unknown"

                # 读取数据
                df = pd.read_csv(file_path)
                if len(df) > 1000:  # 确保有足够的数据点
                    data_list.append(df)
                    labels.append(fault_type)

                    # 获取转速信息
                    if 'X118RPM' in df.columns:
                        rpm = df['X118RPM'].iloc[0]
                    else:
                        rpm = 1797  # 默认转速

                    data_info.append({
                        'file_name': file_name,
                        'fault_type': fault_type,
                        'fault_size': fault_size,
                        'rpm': rpm,
                        'data_length': len(df)
                    })

            except Exception as e:
                print(f"读取文件 {file_path} 时出错: {e}")
                continue

        print(f"成功加载 {len(data_list)} 个源域数据文件")

        # 创建数据信息DataFrame
        self.data_info_df = pd.DataFrame(data_info)

        return data_list, labels, self.data_info_df

    def extract_advanced_features(self, signal_data, fs=12000, rpm=1797):
        """提取高级特征，包括故障机理相关特征"""
        features = {}

        # 基本时域特征
        features.update(self.extract_time_domain_features(signal_data))

        # 频域特征
        features.update(self.extract_frequency_domain_features(signal_data, fs))

        # 包络特征
        features.update(self.extract_envelope_features(signal_data, fs))

        # 小波特征
        features.update(self.extract_wavelet_features(signal_data))

        # 故障特征频率相关特征
        features.update(self.extract_fault_frequency_features(signal_data, fs, rpm))

        return features

    def extract_time_domain_features(self, signal_data):
        """提取时域特征"""
        features = {}

        # 基本统计特征
        features['mean'] = np.mean(signal_data)
        features['std'] = np.std(signal_data)
        features['var'] = np.var(signal_data)
        features['rms'] = np.sqrt(np.mean(signal_data**2))
        features['max'] = np.max(signal_data)
        features['min'] = np.min(signal_data)
        features['peak_to_peak'] = features['max'] - features['min']

        # 形态特征
        features['skewness'] = skew(signal_data)
        features['kurtosis'] = kurtosis(signal_data)

        # 冲击特征（轴承故障诊断的关键指标）
        features['crest_factor'] = features['max'] / features['rms'] if features['rms'] != 0 else 0
        features['impulse_factor'] = features['max'] / np.mean(np.abs(signal_data)) if np.mean(np.abs(signal_data)) != 0 else 0
        features['shape_factor'] = features['rms'] / np.mean(np.abs(signal_data)) if np.mean(np.abs(signal_data)) != 0 else 0
        features['clearance_factor'] = features['max'] / (np.mean(np.sqrt(np.abs(signal_data))))**2 if np.mean(np.sqrt(np.abs(signal_data))) != 0 else 0

        return features

    def extract_frequency_domain_features(self, signal_data, fs=12000):
        """提取频域特征"""
        features = {}

        # FFT分析
        n = len(signal_data)
        fft_values = np.abs(fft(signal_data))
        freqs = fftfreq(n, 1/fs)

        # 只取正频率部分
        positive_freq_idx = freqs > 0
        fft_positive = fft_values[positive_freq_idx]
        freqs_positive = freqs[positive_freq_idx]

        # 频域统计特征
        total_power = np.sum(fft_positive**2)
        features['freq_mean'] = np.sum(freqs_positive * fft_positive**2) / total_power if total_power > 0 else 0
        features['freq_std'] = np.sqrt(np.sum((freqs_positive - features['freq_mean'])**2 * fft_positive**2) / total_power) if total_power > 0 else 0

        # 频谱峰值特征
        features['max_freq_amplitude'] = np.max(fft_positive)
        max_freq_idx = np.argmax(fft_positive)
        features['dominant_freq'] = freqs_positive[max_freq_idx]

        # 频带能量分布
        low_freq_mask = freqs_positive < 1000
        mid_freq_mask = (freqs_positive >= 1000) & (freqs_positive < 3000)
        high_freq_mask = freqs_positive >= 3000

        features['low_freq_energy_ratio'] = np.sum(fft_positive[low_freq_mask]**2) / total_power if total_power > 0 else 0
        features['mid_freq_energy_ratio'] = np.sum(fft_positive[mid_freq_mask]**2) / total_power if total_power > 0 else 0
        features['high_freq_energy_ratio'] = np.sum(fft_positive[high_freq_mask]**2) / total_power if total_power > 0 else 0

        return features

    def extract_envelope_features(self, signal_data, fs=12000):
        """提取包络特征（轴承故障诊断的关键特征）"""
        features = {}

        # Hilbert变换提取包络
        analytic_signal = signal.hilbert(signal_data)
        envelope = np.abs(analytic_signal)

        # 包络统计特征
        features['env_mean'] = np.mean(envelope)
        features['env_std'] = np.std(envelope)
        features['env_kurtosis'] = kurtosis(envelope)
        features['env_skewness'] = skew(envelope)
        features['env_rms'] = np.sqrt(np.mean(envelope**2))

        # 包络频谱分析
        env_fft = np.abs(fft(envelope))
        env_freqs = fftfreq(len(envelope), 1/fs)
        positive_idx = env_freqs > 0
        env_fft_positive = env_fft[positive_idx]
        env_freqs_positive = env_freqs[positive_idx]

        # 包络谱峰值
        if len(env_fft_positive) > 0:
            features['env_dominant_freq'] = env_freqs_positive[np.argmax(env_fft_positive)]
            features['env_max_amplitude'] = np.max(env_fft_positive)
        else:
            features['env_dominant_freq'] = 0
            features['env_max_amplitude'] = 0

        return features

    def extract_wavelet_features(self, signal_data):
        """提取小波特征"""
        features = {}

        try:
            from scipy import signal as scipy_signal

            # 使用连续小波变换
            scales = np.arange(1, 128)
            coefficients, frequencies = scipy_signal.cwt(signal_data, scipy_signal.morlet, scales)

            # 小波能量特征
            wavelet_energy = np.sum(np.abs(coefficients)**2, axis=1)
            features['wavelet_energy_mean'] = np.mean(wavelet_energy)
            features['wavelet_energy_std'] = np.std(wavelet_energy)
            features['wavelet_energy_max'] = np.max(wavelet_energy)

            # 小波熵
            total_energy = np.sum(wavelet_energy)
            if total_energy > 0:
                prob = wavelet_energy / total_energy
                prob = prob[prob > 0]  # 避免log(0)
                features['wavelet_entropy'] = -np.sum(prob * np.log(prob))
            else:
                features['wavelet_entropy'] = 0

        except:
            # 如果小波变换失败，设置默认值
            features['wavelet_energy_mean'] = 0
            features['wavelet_energy_std'] = 0
            features['wavelet_energy_max'] = 0
            features['wavelet_entropy'] = 0

        return features

    def extract_fault_frequency_features(self, signal_data, fs=12000, rpm=1797):
        """提取故障特征频率相关特征"""
        features = {}

        # 计算理论故障频率
        fault_freqs = self.calculate_bearing_frequencies(rpm)

        # FFT分析
        n = len(signal_data)
        fft_values = np.abs(fft(signal_data))
        freqs = fftfreq(n, 1/fs)
        positive_freq_idx = freqs > 0
        fft_positive = fft_values[positive_freq_idx]
        freqs_positive = freqs[positive_freq_idx]

        # 在故障频率附近寻找峰值
        for fault_name, fault_freq in fault_freqs.items():
            # 寻找故障频率附近的能量
            freq_range = 5  # Hz
            mask = (freqs_positive >= fault_freq - freq_range) & (freqs_positive <= fault_freq + freq_range)

            if np.any(mask):
                features[f'{fault_name}_energy'] = np.sum(fft_positive[mask]**2)
                features[f'{fault_name}_max_amplitude'] = np.max(fft_positive[mask])
            else:
                features[f'{fault_name}_energy'] = 0
                features[f'{fault_name}_max_amplitude'] = 0

            # 寻找2倍和3倍谐波
            for harmonic in [2, 3]:
                harmonic_freq = fault_freq * harmonic
                mask = (freqs_positive >= harmonic_freq - freq_range) & (freqs_positive <= harmonic_freq + freq_range)

                if np.any(mask):
                    features[f'{fault_name}_{harmonic}H_energy'] = np.sum(fft_positive[mask]**2)
                else:
                    features[f'{fault_name}_{harmonic}H_energy'] = 0

        return features

    def process_all_data(self):
        """处理所有数据并提取特征"""
        # 加载数据
        data_list, labels, data_info = self.load_and_analyze_data()

        # 提取特征
        features_list = []
        valid_labels = []

        print("正在提取高级特征...")
        for i, df in enumerate(data_list):
            try:
                # 获取转速信息
                rpm = data_info.iloc[i]['rpm']

                # 对每个信号通道提取特征
                all_features = {}
                signal_columns = [col for col in df.columns if 'time' in col.lower()]

                for col in signal_columns:
                    signal_data = df[col].values
                    features = self.extract_advanced_features(signal_data, fs=12000, rpm=rpm)

                    # 添加通道前缀
                    for key, value in features.items():
                        all_features[f'{col}_{key}'] = value

                features_list.append(all_features)
                valid_labels.append(labels[i])

            except Exception as e:
                print(f"处理第 {i} 个文件时出错: {e}")
                continue

        # 转换为DataFrame
        features_df = pd.DataFrame(features_list)
        features_df = features_df.fillna(0)  # 填充NaN值

        self.source_features = features_df.values
        self.source_labels = np.array(valid_labels)
        self.feature_names = features_df.columns.tolist()

        print(f"特征提取完成，特征维度: {self.source_features.shape}")
        print(f"故障类型分布: {pd.Series(self.source_labels).value_counts().to_dict()}")

        return features_df, self.source_labels

    def visualize_features(self, features_df, labels):
        """可视化特征分析结果"""
        print("正在生成特征可视化...")

        # 设置图形参数
        plt.figure(figsize=(20, 15))

        # 1. 故障类型分布
        plt.subplot(3, 4, 1)
        pd.Series(labels).value_counts().plot(kind='bar')
        plt.title('故障类型分布')
        plt.xlabel('故障类型')
        plt.ylabel('样本数量')

        # 2. 特征重要性分析（使用随机森林）
        plt.subplot(3, 4, 2)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(features_df, labels)

        # 获取前20个重要特征
        feature_importance = pd.DataFrame({
            'feature': features_df.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False).head(20)

        sns.barplot(data=feature_importance.head(10), y='feature', x='importance')
        plt.title('前10个重要特征')
        plt.xlabel('重要性')

        # 3. PCA降维可视化
        plt.subplot(3, 4, 3)
        pca = PCA(n_components=2)
        features_pca = pca.fit_transform(StandardScaler().fit_transform(features_df))

        colors = {'B': 'red', 'IR': 'blue', 'OR': 'green'}
        for fault_type in ['B', 'IR', 'OR']:
            mask = labels == fault_type
            plt.scatter(features_pca[mask, 0], features_pca[mask, 1],
                       c=colors[fault_type], label=fault_type, alpha=0.6)

        plt.title('PCA降维可视化')
        plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        plt.legend()

        # 4. t-SNE可视化
        plt.subplot(3, 4, 4)
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        features_tsne = tsne.fit_transform(StandardScaler().fit_transform(features_df.iloc[:100]))  # 使用部分数据加速
        labels_subset = labels[:100]

        for fault_type in ['B', 'IR', 'OR']:
            mask = labels_subset == fault_type
            if np.any(mask):
                plt.scatter(features_tsne[mask, 0], features_tsne[mask, 1],
                           c=colors[fault_type], label=fault_type, alpha=0.6)

        plt.title('t-SNE可视化')
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.legend()

        # 5-8. 不同故障类型的特征对比
        important_features = feature_importance.head(4)['feature'].tolist()

        for i, feature in enumerate(important_features):
            plt.subplot(3, 4, 5 + i)

            feature_data = []
            fault_types = []

            for fault_type in ['B', 'IR', 'OR']:
                mask = labels == fault_type
                if np.any(mask):
                    feature_values = features_df.loc[mask, feature].values
                    feature_data.extend(feature_values)
                    fault_types.extend([fault_type] * len(feature_values))

            if feature_data:
                data_df = pd.DataFrame({'feature': feature_data, 'fault_type': fault_types})
                sns.boxplot(data=data_df, x='fault_type', y='feature')
                plt.title(f'{feature}')
                plt.xticks(rotation=45)

        # 9. 相关性矩阵（选择重要特征）
        plt.subplot(3, 4, 9)
        important_features_subset = feature_importance.head(10)['feature'].tolist()
        corr_matrix = features_df[important_features_subset].corr()
        sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
        plt.title('重要特征相关性')

        # 10. 故障特征频率能量分布
        plt.subplot(3, 4, 10)
        fault_freq_features = [col for col in features_df.columns if any(freq in col for freq in ['BPFO', 'BPFI', 'BSF'])]

        if fault_freq_features:
            fault_freq_data = features_df[fault_freq_features[:5]]  # 选择前5个
            fault_freq_mean = fault_freq_data.groupby(labels).mean()
            fault_freq_mean.T.plot(kind='bar')
            plt.title('故障频率特征对比')
            plt.xticks(rotation=45)
            plt.legend()

        # 11-12. 时域和频域特征对比
        time_features = [col for col in features_df.columns if any(feat in col for feat in ['mean', 'std', 'kurtosis', 'skewness'])]
        freq_features = [col for col in features_df.columns if any(feat in col for feat in ['freq_mean', 'freq_std', 'dominant_freq'])]

        if time_features:
            plt.subplot(3, 4, 11)
            time_data = features_df[time_features[:5]].groupby(labels).mean()
            time_data.T.plot(kind='bar')
            plt.title('时域特征对比')
            plt.xticks(rotation=45)
            plt.legend()

        if freq_features:
            plt.subplot(3, 4, 12)
            freq_data = features_df[freq_features[:5]].groupby(labels).mean()
            freq_data.T.plot(kind='bar')
            plt.title('频域特征对比')
            plt.xticks(rotation=45)
            plt.legend()

        plt.tight_layout()
        plt.savefig(r'E:\Forest\Desktop\数学建模E题\特征分析结果.png', dpi=300, bbox_inches='tight')
        plt.show()

        return feature_importance

def main():
    # 数据路径
    source_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\源域数据集"
    target_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\目标域数据集"

    # 创建分析系统
    analysis_system = BearingFaultAnalysis(source_path, target_path)

    # 处理数据并提取特征
    features_df, labels = analysis_system.process_all_data()

    # 可视化分析结果
    feature_importance = analysis_system.visualize_features(features_df, labels)

    print("\n特征分析完成！")
    print("前10个重要特征:")
    print(feature_importance.head(10))

    # 保存结果
    features_df.to_csv(r'E:\Forest\Desktop\数学建模E题\源域特征数据.csv', index=False)
    np.save(r'E:\Forest\Desktop\数学建模E题\源域标签.npy', labels)

    print("结果已保存到文件中。")

if __name__ == "__main__":
    main()