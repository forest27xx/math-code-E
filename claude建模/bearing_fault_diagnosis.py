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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import os
import glob
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class BearingFaultDiagnosis:
    def __init__(self, source_data_path, target_data_path):
        self.source_data_path = source_data_path
        self.target_data_path = target_data_path
        self.source_features = None
        self.source_labels = None
        self.target_features = None
        self.feature_names = None

    def load_source_data(self):
        """加载源域数据"""
        print("正在加载源域数据...")

        # 获取所有CSV文件
        csv_files = glob.glob(os.path.join(self.source_data_path, "**", "*.csv"), recursive=True)

        data_list = []
        labels = []

        for file_path in csv_files:
            try:
                # 从文件路径提取故障类型和参数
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

                # 读取数据
                df = pd.read_csv(file_path)
                if len(df) > 1000:  # 确保有足够的数据点
                    data_list.append(df)
                    labels.append(fault_type)

            except Exception as e:
                print(f"读取文件 {file_path} 时出错: {e}")
                continue

        print(f"成功加载 {len(data_list)} 个源域数据文件")
        print(f"故障类型分布: {pd.Series(labels).value_counts().to_dict()}")

        return data_list, labels

    def load_target_data(self):
        """加载目标域数据"""
        print("正在加载目标域数据...")

        csv_files = glob.glob(os.path.join(self.target_data_path, "*.csv"))
        data_list = []
        file_names = []

        for file_path in csv_files:
            try:
                df = pd.read_csv(file_path)
                if len(df) > 1000:
                    data_list.append(df)
                    file_names.append(os.path.basename(file_path))
            except Exception as e:
                print(f"读取文件 {file_path} 时出错: {e}")
                continue

        print(f"成功加载 {len(data_list)} 个目标域数据文件")
        return data_list, file_names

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

        # 冲击特征
        features['crest_factor'] = features['max'] / features['rms'] if features['rms'] != 0 else 0
        features['impulse_factor'] = features['max'] / np.mean(np.abs(signal_data)) if np.mean(np.abs(signal_data)) != 0 else 0
        features['shape_factor'] = features['rms'] / np.mean(np.abs(signal_data)) if np.mean(np.abs(signal_data)) != 0 else 0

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
        features['freq_mean'] = np.sum(freqs_positive * fft_positive) / np.sum(fft_positive)
        features['freq_std'] = np.sqrt(np.sum((freqs_positive - features['freq_mean'])**2 * fft_positive) / np.sum(fft_positive))

        # 频谱峰值特征
        features['max_freq_amplitude'] = np.max(fft_positive)
        max_freq_idx = np.argmax(fft_positive)
        features['dominant_freq'] = freqs_positive[max_freq_idx]

        # 频带能量分布
        low_freq_mask = freqs_positive < 1000
        mid_freq_mask = (freqs_positive >= 1000) & (freqs_positive < 3000)
        high_freq_mask = freqs_positive >= 3000

        total_energy = np.sum(fft_positive**2)
        features['low_freq_energy_ratio'] = np.sum(fft_positive[low_freq_mask]**2) / total_energy if total_energy > 0 else 0
        features['mid_freq_energy_ratio'] = np.sum(fft_positive[mid_freq_mask]**2) / total_energy if total_energy > 0 else 0
        features['high_freq_energy_ratio'] = np.sum(fft_positive[high_freq_mask]**2) / total_energy if total_energy > 0 else 0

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

        # 包络频谱分析
        env_fft = np.abs(fft(envelope))
        env_freqs = fftfreq(len(envelope), 1/fs)
        positive_idx = env_freqs > 0
        env_fft_positive = env_fft[positive_idx]
        env_freqs_positive = env_freqs[positive_idx]

        # 包络谱峰值
        features['env_dominant_freq'] = env_freqs_positive[np.argmax(env_fft_positive)]
        features['env_max_amplitude'] = np.max(env_fft_positive)

        return features

    def extract_features_from_dataframe(self, df):
        """从DataFrame提取特征"""
        features = {}

        # 对每个信号通道提取特征
        signal_columns = [col for col in df.columns if 'time' in col.lower()]

        for col in signal_columns:
            signal_data = df[col].values

            # 时域特征
            time_features = self.extract_time_domain_features(signal_data)
            for key, value in time_features.items():
                features[f'{col}_{key}'] = value

            # 频域特征
            freq_features = self.extract_frequency_domain_features(signal_data)
            for key, value in freq_features.items():
                features[f'{col}_{key}'] = value

            # 包络特征
            env_features = self.extract_envelope_features(signal_data)
            for key, value in env_features.items():
                features[f'{col}_{key}'] = value

        return features

    def process_source_data(self):
        """处理源域数据，提取特征"""
        data_list, labels = self.load_source_data()

        features_list = []
        valid_labels = []

        print("正在提取源域特征...")
        for i, df in enumerate(data_list):
            try:
                features = self.extract_features_from_dataframe(df)
                features_list.append(features)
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

        print(f"源域特征提取完成，特征维度: {self.source_features.shape}")
        return self.source_features, self.source_labels

    def process_target_data(self):
        """处理目标域数据，提取特征"""
        data_list, file_names = self.load_target_data()

        features_list = []
        valid_file_names = []

        print("正在提取目标域特征...")
        for i, df in enumerate(data_list):
            try:
                features = self.extract_features_from_dataframe(df)
                features_list.append(features)
                valid_file_names.append(file_names[i])
            except Exception as e:
                print(f"处理文件 {file_names[i]} 时出错: {e}")
                continue

        # 转换为DataFrame，确保特征列与源域一致
        features_df = pd.DataFrame(features_list)

        # 如果目标域缺少某些特征列，用0填充
        if self.feature_names is not None:
            for col in self.feature_names:
                if col not in features_df.columns:
                    features_df[col] = 0
            features_df = features_df[self.feature_names]  # 确保列顺序一致

        features_df = features_df.fillna(0)

        self.target_features = features_df.values
        self.target_file_names = valid_file_names

        print(f"目标域特征提取完成，特征维度: {self.target_features.shape}")
        return self.target_features, valid_file_names

def main():
    # 数据路径
    source_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\源域数据集"
    target_path = r"E:\Forest\Desktop\数学建模E题\数据集\csv数据集\目标域数据集"

    # 创建诊断系统
    diagnosis_system = BearingFaultDiagnosis(source_path, target_path)

    # 处理源域数据
    source_features, source_labels = diagnosis_system.process_source_data()

    # 处理目标域数据
    target_features, target_file_names = diagnosis_system.process_target_data()

    print("\n数据分析与特征提取完成！")
    print(f"源域数据: {source_features.shape[0]} 个样本, {source_features.shape[1]} 个特征")
    print(f"目标域数据: {target_features.shape[0]} 个样本, {target_features.shape[1]} 个特征")
    print(f"源域故障类型分布: {pd.Series(source_labels).value_counts().to_dict()}")

if __name__ == "__main__":
    main()