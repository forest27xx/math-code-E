import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.io import loadmat
from scipy.stats import kurtosis, skew, entropy
from scipy.fftpack import fft, fftfreq
from scipy.optimize import minimize
import os
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体和图表样式
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class EnhancedBearingFeatureAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.features_df = None
        self.raw_signals = {}
        self.bearing_params = {
            'SKF6205': {'n': 9, 'd': 0.3126, 'D': 1.537},  # 驱动端
            'SKF6203': {'n': 9, 'd': 0.2656, 'D': 1.122}  # 风扇端
        }

        # 创建结果文件夹
        self.results_dir = "results_vmd_kpca"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)
            print(f"创建结果文件夹: {self.results_dir}")

        # VMD-KPCA参数
        self.vmd_params = {
            'alpha': 2000,      # 数据保真度约束的惩罚因子
            'tau': 0,           # 时间步长（对偶上升）
            'K': 5,             # 模态数
            'DC': 0,            # 是否包含直流分量
            'init': 1,          # 初始化方法
            'tol': 1e-7         # 收敛容差
        }

        self.kpca_params = {
            'kernel': 'rbf',    # 核函数类型
            'gamma': 0.1,       # RBF核参数
            'n_components': 2   # 降维后维数
        }

    def calculate_fault_frequencies(self, rpm, bearing_type='SKF6205'):
        """计算轴承故障特征频率"""
        fr = rpm / 60  # 转频
        params = self.bearing_params[bearing_type]
        n, d, D = params['n'], params['d'], params['D']

        # 外圈故障特征频率 BPFO
        bpfo = fr * n / 2 * (1 - d / D)
        # 内圈故障特征频率 BPFI
        bpfi = fr * n / 2 * (1 + d / D)
        # 滚动体故障特征频率 BSF
        bsf = fr * D / d * (1 - (d / D) ** 2)
        # 保持架频率 FTF
        ftf = fr / 2 * (1 - d / D)

        return {'BPFO': bpfo, 'BPFI': bpfi, 'BSF': bsf, 'FTF': ftf, 'FR': fr}

    def vmd_decomposition(self, signal, alpha=2000, tau=0, K=5, DC=0, init=1, tol=1e-7):
        """
        改进的变分模态分解(VMD)算法
        参数:
            signal: 输入信号
            alpha: 数据保真度约束的惩罚因子
            tau: 时间步长（对偶上升）
            K: 模态数
            DC: 是否包含直流分量
            init: 初始化方法
            tol: 收敛容差
        返回:
            u: 分解的模态
            u_hat: 模态的频域表示
            omega: 模态的中心频率
        """
        try:
            # 保存原始信号长度
            save_T = len(signal)

            # 确保信号长度为偶数，便于处理
            if save_T % 2 != 0:
                signal = np.append(signal, signal[-1])

            T = len(signal)

            # 构建镜像扩展
            f_mirror = np.concatenate(
                [signal[T//2:0:-1], signal, signal[-2:-T//2-1:-1]])
            f = f_mirror
            T = len(f)

            # 频率域
            freqs = np.arange(1, T+1) / T
            freqs = freqs - 0.5 - 1/T

            # 初始化
            N = 500  # 最大迭代次数
            Alpha = alpha * np.ones(K)

            # 初始化模态
            u_hat = np.zeros((N, T, K), dtype=complex)
            omega_K = np.zeros((N, K))

            # 初始化中心频率
            if init == 1:
                for i in range(K):
                    omega_K[0, i] = (0.5/K) * i
            elif init == 2:
                omega_K[0, :] = np.sort(
                    np.exp(np.log(1) + (np.log(0.5) - np.log(1)) * np.random.rand(K)))
            else:
                omega_K[0, :] = 0

            # 如果包含DC分量
            if DC:
                omega_K[0, 0] = 0

            # 开始迭代
            lambda_hat = np.zeros(T, dtype=complex)
            uDiff = tol + 1e-6
            n = 0

            # 构造并且初始化
            sum_uk = np.zeros(T, dtype=complex)
            f_hat = np.fft.fft(f)
            f_hat_plus = f_hat.copy()
            f_hat_plus[:T//2] = 0

            # 主循环
            while uDiff > tol and n < N-1:
                # 更新模态
                for k in range(K):
                    # 计算sum of u_k
                    sum_uk = np.sum(u_hat[n, :, :], axis=1) - \
                        u_hat[n, :, k] + lambda_hat/2

                    # 更新模态
                    denominator = 1 + Alpha[k] * (freqs - omega_K[n, k])**2
                    u_hat[n+1, :, k] = (f_hat_plus - sum_uk) / denominator

                    # 更新中心频率
                    u_hat_abs_sq = np.abs(u_hat[n+1, :, k])**2
                    if np.sum(u_hat_abs_sq) > 0:
                        omega_K[n+1, k] = np.sum(freqs *
                                                 u_hat_abs_sq) / np.sum(u_hat_abs_sq)
                    else:
                        omega_K[n+1, k] = 0

                    # 限制中心频率在合理范围内
                    omega_K[n+1, k] = np.clip(omega_K[n+1, k], 0, 0.5)

                # 对偶上升
                lambda_hat = lambda_hat + tau * \
                    (np.sum(u_hat[n+1, :, :], axis=1) - f_hat_plus)

                # 计算收敛准则
                uDiff = np.sum(np.abs(u_hat[n+1, :, :] - u_hat[n, :, :])**2)
                n += 1

            # 信号重构
            omega = omega_K[n, :]
            idxs = np.argsort(omega)
            omega = omega[idxs]

            # 从频域转换到时域
            u = np.zeros((T, K))
            for k in range(K):
                u[:, k] = np.real(np.fft.ifft(u_hat[n, :, idxs[k]]))

            # 去除镜像部分
            u = u[T//4:3*T//4, :]

            # 确保输出长度与原始信号长度一致
            if u.shape[0] > save_T:
                u = u[:save_T, :]
            elif u.shape[0] < save_T:
                # 如果长度不足，通过插值或填充来匹配
                padding_length = save_T - u.shape[0]
                if padding_length > 0:
                    padding = np.zeros((padding_length, K))
                    u = np.vstack([u, padding])

            return u, u_hat[n, :, :], omega

        except Exception as e:
            print(f"VMD分解过程中出错: {e}")
            # 返回简单的分解结果
            T = len(signal)
            u = np.zeros((T, K))
            u[:, 0] = signal  # 将原信号作为第一个模态
            omega = np.zeros(K)
            u_hat = np.zeros((T, K), dtype=complex)
            return u, u_hat, omega

    def kpca_transform(self, features, kernel='rbf', gamma=0.1, n_components=2):
        """
        核主成分分析(KPCA)降维
        """
        try:
            kpca = KernelPCA(n_components=n_components, kernel=kernel, gamma=gamma,
                             fit_inverse_transform=True, alpha=0.1)
            features_kpca = kpca.fit_transform(features)
            return features_kpca, kpca
        except Exception as e:
            print(f"KPCA处理失败: {e}")
            # 使用标准PCA作为后备
            pca = PCA(n_components=n_components)
            features_pca = pca.fit_transform(features)
            return features_pca, pca

    def calculate_anomaly_score(self, signal, window_size=1000, overlap_ratio=0.5):
        """
        计算异常度分数
        """
        # 滑动窗口参数
        step_size = int(window_size * (1 - overlap_ratio))
        num_windows = (len(signal) - window_size) // step_size + 1

        anomaly_scores = []

        for i in range(num_windows):
            start_idx = i * step_size
            end_idx = start_idx + window_size
            window_signal = signal[start_idx:end_idx]

            # VMD分解
            try:
                u, u_hat, omega = self.vmd_decomposition(
                    window_signal,
                    alpha=self.vmd_params['alpha'],
                    K=self.vmd_params['K']
                )

                # 计算能量特征
                energies = []
                for k in range(u.shape[1]):
                    energy = np.sum(u[:, k]**2)
                    energies.append(energy)

                energies = np.array(energies)
                # 归一化能量
                if np.sum(energies) > 0:
                    energies = energies / np.sum(energies)

                # 计算异常分数（使用能量分布的熵）
                entropy_score = -np.sum(energies * np.log(energies + 1e-8))
                anomaly_scores.append(entropy_score)

            except Exception as e:
                print(f"窗口{i}处理失败: {e}")
                anomaly_scores.append(0)

        return np.array(anomaly_scores)

    def vmd_kpca_anomaly_detection(self, signal, threshold_percentile=90):
        """
        VMD-KPCA异常点检测和切除
        """
        print("开始VMD-KPCA异常检测...")

        # 计算异常度分数
        anomaly_scores = self.calculate_anomaly_score(signal)

        # 指数平滑处理
        alpha_smooth = 0.3
        smoothed_scores = np.zeros_like(anomaly_scores)
        smoothed_scores[0] = anomaly_scores[0]

        for i in range(1, len(anomaly_scores)):
            smoothed_scores[i] = alpha_smooth * anomaly_scores[i] + \
                (1 - alpha_smooth) * smoothed_scores[i-1]

        # 确定阈值
        threshold = np.percentile(smoothed_scores, threshold_percentile)

        # 识别异常段
        anomaly_mask = smoothed_scores > threshold

        # 找到连续异常段
        anomaly_segments = []
        in_anomaly = False
        start_idx = 0

        window_size = 1000
        overlap_ratio = 0.5
        step_size = int(window_size * (1 - overlap_ratio))

        for i, is_anomaly in enumerate(anomaly_mask):
            signal_idx = i * step_size

            if is_anomaly and not in_anomaly:
                start_idx = signal_idx
                in_anomaly = True
            elif not is_anomaly and in_anomaly:
                end_idx = signal_idx + window_size
                anomaly_segments.append((start_idx, min(end_idx, len(signal))))
                in_anomaly = False

        # 处理最后一个段
        if in_anomaly:
            end_idx = len(signal)
            anomaly_segments.append((start_idx, end_idx))

        # 切除异常段
        normal_signal = signal.copy()
        removed_length = 0

        for start, end in sorted(anomaly_segments, reverse=True):
            if end - start > 100:  # 只切除较长的异常段
                normal_signal = np.concatenate([normal_signal[:start-removed_length],
                                                normal_signal[end-removed_length:]])
                removed_length += end - start

        print(f"检测到{len(anomaly_segments)}个异常段，切除数据长度: {removed_length}")

        return normal_signal, anomaly_scores, smoothed_scores, threshold, anomaly_segments

    def sliding_window_segmentation(self, signal, window_length=2400, step_ratio=1.0):
        """
        滑动窗口数据切分
        参数:
            signal: 输入信号
            window_length: 窗口长度
            step_ratio: 步长比例（1.0表示无重叠）
        """
        step_size = int(window_length * step_ratio)
        segments = []

        for i in range(0, len(signal) - window_length + 1, step_size):
            segment = signal[i:i + window_length]
            segments.append(segment)

        return np.array(segments)

    def extract_comprehensive_features(self, signal_data, fs, rpm, bearing_type='SKF6205'):
        """提取全面的特征集合"""
        features = {}

        # 1. 基本时域特征
        features.update(self.extract_time_domain_features(signal_data))

        # 2. 频域特征
        freq_features, freqs, magnitude = self.extract_frequency_domain_features(
            signal_data, fs)
        features.update(freq_features)

        # 3. 时频域特征
        features.update(self.extract_time_frequency_features(signal_data, fs))

        # 4. 包络分析特征
        env_features, envelope = self.extract_envelope_features(
            signal_data, fs)
        features.update(env_features)

        # 5. 增强包络谱特征
        enhanced_env_features, env_freqs, env_magnitude = self.enhanced_envelope_spectrum_analysis(
            signal_data, fs, rpm, bearing_type)
        features.update(enhanced_env_features)

        # 6. VMD能量特征
        vmd_features = self.extract_vmd_energy_features(signal_data)
        features.update(vmd_features)

        # 7. 故障特征频率相关特征
        fault_freq_features = self.extract_fault_frequency_features(
            signal_data, fs, rpm, bearing_type)
        features.update(fault_freq_features)

        # 8. 高阶统计特征
        features.update(self.extract_higher_order_features(signal_data))

        # 9. 非线性特征
        features.update(self.extract_nonlinear_features(signal_data))

        # 10. 能量特征
        features.update(self.extract_energy_features(signal_data, fs))

        return features

    def extract_time_domain_features(self, signal_data):
        """提取时域特征"""
        features = {}

        # 基本统计特征
        features['mean'] = np.mean(signal_data)
        features['std'] = np.std(signal_data)
        features['var'] = np.var(signal_data)
        features['rms'] = np.sqrt(np.mean(signal_data ** 2))
        features['max'] = np.max(signal_data)
        features['min'] = np.min(signal_data)
        features['peak_to_peak'] = features['max'] - features['min']
        features['abs_mean'] = np.mean(np.abs(signal_data))

        # 高阶统计特征
        features['skewness'] = skew(signal_data)
        features['kurtosis'] = kurtosis(signal_data)

        # 形状因子
        if features['abs_mean'] != 0:
            features['shape_factor'] = features['rms'] / features['abs_mean']
            features['impulse_factor'] = features['max'] / features['abs_mean']
        else:
            features['shape_factor'] = 0
            features['impulse_factor'] = 0

        if features['rms'] != 0:
            features['crest_factor'] = features['max'] / features['rms']
            features['clearance_factor'] = features['max'] / \
                (np.mean(np.sqrt(np.abs(signal_data))) ** 2)
        else:
            features['crest_factor'] = 0
            features['clearance_factor'] = 0

        # 能量特征
        features['energy'] = np.sum(signal_data ** 2)
        features['log_energy'] = np.log(features['energy'] + 1e-8)

        # 零交叉率
        zero_crossings = np.where(np.diff(np.sign(signal_data)))[0]
        features['zero_crossing_rate'] = len(zero_crossings) / len(signal_data)

        # 波峰因子
        features['waveform_factor'] = features['rms'] / \
            features['abs_mean'] if features['abs_mean'] != 0 else 0

        return features

    def extract_frequency_domain_features(self, signal_data, fs):
        """提取频域特征"""
        # 计算FFT
        fft_data = np.fft.fft(signal_data)
        fft_magnitude = np.abs(fft_data)
        freqs = np.fft.fftfreq(len(signal_data), 1 / fs)

        # 只取正频率部分
        positive_freqs = freqs[:len(freqs) // 2]
        positive_magnitude = fft_magnitude[:len(fft_magnitude) // 2]

        features = {}

        # 基本频域统计特征
        features['freq_mean'] = np.mean(positive_magnitude)
        features['freq_std'] = np.std(positive_magnitude)
        features['freq_var'] = np.var(positive_magnitude)
        features['freq_max'] = np.max(positive_magnitude)
        features['freq_min'] = np.min(positive_magnitude)
        features['freq_rms'] = np.sqrt(np.mean(positive_magnitude ** 2))

        # 频谱重心和其他谱特征
        total_power = np.sum(positive_magnitude)
        if total_power > 0:
            features['spectral_centroid'] = np.sum(
                positive_freqs * positive_magnitude) / total_power
            features['spectral_spread'] = np.sqrt(
                np.sum(((positive_freqs - features['spectral_centroid']) ** 2) * positive_magnitude) / total_power)
            features['spectral_skewness'] = np.sum(
                ((positive_freqs - features['spectral_centroid']) ** 3) * positive_magnitude) / (
                total_power * features['spectral_spread'] ** 3)
            features['spectral_kurtosis'] = np.sum(
                ((positive_freqs - features['spectral_centroid']) ** 4) * positive_magnitude) / (
                total_power * features['spectral_spread'] ** 4)
        else:
            features['spectral_centroid'] = 0
            features['spectral_spread'] = 0
            features['spectral_skewness'] = 0
            features['spectral_kurtosis'] = 0

        # 频谱滚降点
        cumulative_energy = np.cumsum(positive_magnitude ** 2)
        total_energy = cumulative_energy[-1]
        rolloff_idx = np.where(cumulative_energy >= 0.85 * total_energy)[0]
        features['spectral_rolloff'] = positive_freqs[rolloff_idx[0]] if len(
            rolloff_idx) > 0 else fs / 2

        # 频谱熵
        power_spectrum = positive_magnitude ** 2
        power_spectrum_normalized = power_spectrum / np.sum(power_spectrum)
        features['spectral_entropy'] = entropy(
            power_spectrum_normalized + 1e-8)

        # 峰值频率
        peak_idx = np.argmax(positive_magnitude)
        features['peak_frequency'] = positive_freqs[peak_idx]
        features['peak_magnitude'] = positive_magnitude[peak_idx]

        # 频带能量分布
        total_energy = np.sum(positive_magnitude ** 2)
        freq_bands = [
            (0, fs / 16), (fs / 16, fs / 8), (fs / 8, fs / 4),
            (fs / 4, 3 * fs / 8), (3 * fs / 8, fs / 2), (fs / 2, 5 * fs / 8),
            (5 * fs / 8, 3 * fs / 4), (3 * fs / 4, 7 * fs / 8), (7 * fs / 8, fs)
        ]

        for i, (f_low, f_high) in enumerate(freq_bands):
            band_mask = (positive_freqs >= f_low) & (positive_freqs < f_high)
            band_energy = np.sum(positive_magnitude[band_mask] ** 2)
            features[f'band_{i + 1}_energy'] = band_energy
            features[f'band_{i + 1}_energy_ratio'] = band_energy / \
                total_energy if total_energy > 0 else 0

        return features, positive_freqs, positive_magnitude

    def extract_time_frequency_features(self, signal_data, fs):
        """提取时频域特征"""
        features = {}

        # 短时傅里叶变换
        nperseg = min(1024, len(signal_data) // 4)
        f, t, Zxx = signal.stft(signal_data, fs, nperseg=nperseg)

        # 时频谱的统计特征
        magnitude_spectrogram = np.abs(Zxx)
        features['stft_mean'] = np.mean(magnitude_spectrogram)
        features['stft_std'] = np.std(magnitude_spectrogram)
        features['stft_max'] = np.max(magnitude_spectrogram)
        features['stft_energy'] = np.sum(magnitude_spectrogram ** 2)

        # 瞬时频率特征
        instantaneous_freq = np.diff(
            np.unwrap(np.angle(Zxx)), axis=0) * fs / (2 * np.pi)
        features['inst_freq_mean'] = np.mean(instantaneous_freq)
        features['inst_freq_std'] = np.std(instantaneous_freq)

        return features

    def extract_envelope_features(self, signal_data, fs):
        """提取包络分析特征"""
        # Hilbert变换获取包络
        analytic_signal = signal.hilbert(signal_data)
        envelope = np.abs(analytic_signal)
        instantaneous_phase = np.angle(analytic_signal)
        instantaneous_frequency = np.diff(
            np.unwrap(instantaneous_phase)) * fs / (2 * np.pi)

        features = {}

        # 包络统计特征
        features['envelope_max'] = np.max(envelope)
        features['envelope_min'] = np.min(envelope)
        features['envelope_mean'] = np.mean(envelope)
        features['envelope_std'] = np.std(envelope)
        features['envelope_var'] = np.var(envelope)
        features['envelope_rms'] = np.sqrt(np.mean(envelope ** 2))
        features['envelope_skewness'] = skew(envelope)
        features['envelope_kurtosis'] = kurtosis(envelope)

        # 包络形状因子
        envelope_abs_mean = np.mean(np.abs(envelope))
        if envelope_abs_mean != 0:
            features['envelope_shape_factor'] = features['envelope_rms'] / \
                envelope_abs_mean
            features['envelope_crest_factor'] = features['envelope_max'] / \
                features['envelope_rms']
        else:
            features['envelope_shape_factor'] = 0
            features['envelope_crest_factor'] = 0

        # 包络FFT
        envelope_fft = np.fft.fft(envelope)
        envelope_magnitude = np.abs(envelope_fft)
        envelope_freqs = np.fft.fftfreq(len(envelope), 1 / fs)

        positive_env_freqs = envelope_freqs[:len(envelope_freqs) // 2]
        positive_env_magnitude = envelope_magnitude[:len(
            envelope_magnitude) // 2]

        # 增强的包络谱特征
        if len(positive_env_magnitude) > 0:
            env_peak_idx = np.argmax(positive_env_magnitude)
            features['envelope_peak_freq'] = positive_env_freqs[env_peak_idx]
            features['envelope_peak_magnitude'] = positive_env_magnitude[env_peak_idx]

            # 包络谱重心
            env_total_power = np.sum(positive_env_magnitude)
            if env_total_power > 0:
                features['envelope_spectral_centroid'] = np.sum(
                    positive_env_freqs * positive_env_magnitude) / env_total_power

                # 包络谱扩散
                features['envelope_spectral_spread'] = np.sqrt(
                    np.sum(((positive_env_freqs - features['envelope_spectral_centroid']) ** 2) *
                           positive_env_magnitude) / env_total_power)

                # 包络谱偏度和峰度
                if features['envelope_spectral_spread'] > 0:
                    features['envelope_spectral_skewness'] = np.sum(
                        ((positive_env_freqs - features['envelope_spectral_centroid']) ** 3) *
                        positive_env_magnitude) / (env_total_power * features['envelope_spectral_spread'] ** 3)
                    features['envelope_spectral_kurtosis'] = np.sum(
                        ((positive_env_freqs - features['envelope_spectral_centroid']) ** 4) *
                        positive_env_magnitude) / (env_total_power * features['envelope_spectral_spread'] ** 4)
                else:
                    features['envelope_spectral_skewness'] = 0
                    features['envelope_spectral_kurtosis'] = 0
            else:
                features['envelope_spectral_centroid'] = 0
                features['envelope_spectral_spread'] = 0
                features['envelope_spectral_skewness'] = 0
                features['envelope_spectral_kurtosis'] = 0

            # 包络谱滚降点
            cumulative_env_energy = np.cumsum(positive_env_magnitude ** 2)
            total_env_energy = cumulative_env_energy[-1]
            if total_env_energy > 0:
                rolloff_idx = np.where(
                    cumulative_env_energy >= 0.85 * total_env_energy)[0]
                features['envelope_spectral_rolloff'] = positive_env_freqs[rolloff_idx[0]] if len(
                    rolloff_idx) > 0 else fs / 2
            else:
                features['envelope_spectral_rolloff'] = 0

            # 包络谱熵
            env_power_spectrum = positive_env_magnitude ** 2
            if np.sum(env_power_spectrum) > 0:
                env_power_spectrum_normalized = env_power_spectrum / \
                    np.sum(env_power_spectrum)
                features['envelope_spectral_entropy'] = entropy(
                    env_power_spectrum_normalized + 1e-8)
            else:
                features['envelope_spectral_entropy'] = 0

            # 频带能量分布
            env_freq_bands = [(0, 50), (50, 100), (100, 200),
                              (200, 500), (500, 1000)]
            for i, (f_low, f_high) in enumerate(env_freq_bands):
                band_mask = (positive_env_freqs >= f_low) & (
                    positive_env_freqs < f_high)
                band_energy = np.sum(positive_env_magnitude[band_mask] ** 2)
                features[f'envelope_band_{i+1}_energy'] = band_energy
                features[f'envelope_band_{i+1}_energy_ratio'] = band_energy / \
                    env_total_power if env_total_power > 0 else 0

        else:
            features['envelope_peak_freq'] = 0
            features['envelope_peak_magnitude'] = 0
            features['envelope_spectral_centroid'] = 0
            features['envelope_spectral_spread'] = 0
            features['envelope_spectral_skewness'] = 0
            features['envelope_spectral_kurtosis'] = 0
            features['envelope_spectral_rolloff'] = 0
            features['envelope_spectral_entropy'] = 0

        # 瞬时频率特征
        if len(instantaneous_frequency) > 0:
            features['inst_freq_mean'] = np.mean(instantaneous_frequency)
            features['inst_freq_std'] = np.std(instantaneous_frequency)
            features['inst_freq_max'] = np.max(instantaneous_frequency)
            features['inst_freq_min'] = np.min(instantaneous_frequency)
            features['inst_freq_range'] = features['inst_freq_max'] - \
                features['inst_freq_min']
        else:
            features['inst_freq_mean'] = 0
            features['inst_freq_std'] = 0
            features['inst_freq_max'] = 0
            features['inst_freq_min'] = 0
            features['inst_freq_range'] = 0

        return features, envelope

    def enhanced_envelope_spectrum_analysis(self, signal_data, fs, rpm, bearing_type='SKF6205'):
        """增强的包络谱分析"""
        # 获取包络
        analytic_signal = signal.hilbert(signal_data)
        envelope = np.abs(analytic_signal)

        # 包络谱
        envelope_fft = np.fft.fft(envelope)
        envelope_magnitude = np.abs(envelope_fft)
        envelope_freqs = np.fft.fftfreq(len(envelope), 1 / fs)

        positive_env_freqs = envelope_freqs[:len(envelope_freqs) // 2]
        positive_env_magnitude = envelope_magnitude[:len(
            envelope_magnitude) // 2]

        # 计算故障特征频率
        fault_freqs = self.calculate_fault_frequencies(rpm, bearing_type)

        # 在包络谱中寻找故障特征频率
        fault_features = {}
        for fault_type, fault_freq in fault_freqs.items():
            # 基频及谐波分析
            for harmonic in range(1, 6):
                target_freq = fault_freq * harmonic
                freq_tolerance = 2  # Hz

                # 查找目标频率附近的峰值
                freq_mask = (positive_env_freqs >= target_freq - freq_tolerance) & \
                    (positive_env_freqs <= target_freq + freq_tolerance)

                if np.any(freq_mask):
                    peak_magnitude = np.max(positive_env_magnitude[freq_mask])
                    peak_freq_idx = np.argmax(
                        positive_env_magnitude[freq_mask])
                    actual_freq = positive_env_freqs[freq_mask][peak_freq_idx]

                    fault_features[f'{fault_type}_{harmonic}H_env_magnitude'] = peak_magnitude
                    fault_features[f'{fault_type}_{harmonic}H_env_freq'] = actual_freq
                    fault_features[f'{fault_type}_{harmonic}H_env_freq_error'] = abs(
                        actual_freq - target_freq)
                else:
                    fault_features[f'{fault_type}_{harmonic}H_env_magnitude'] = 0
                    fault_features[f'{fault_type}_{harmonic}H_env_freq'] = 0
                    fault_features[f'{fault_type}_{harmonic}H_env_freq_error'] = 0

        return fault_features, positive_env_freqs, positive_env_magnitude

    def extract_vmd_energy_features(self, signal_data):
        """提取VMD能量特征"""
        try:
            # VMD分解
            u, u_hat, omega = self.vmd_decomposition(
                signal_data,
                alpha=self.vmd_params['alpha'],
                K=self.vmd_params['K']
            )

            features = {}

            # 每个IMF分量的能量特征
            for k in range(u.shape[1]):
                imf = u[:, k]

                # 基本能量特征
                features[f'vmd_imf{k+1}_energy'] = np.sum(imf**2)
                features[f'vmd_imf{k+1}_rms'] = np.sqrt(np.mean(imf**2))
                features[f'vmd_imf{k+1}_var'] = np.var(imf)
                features[f'vmd_imf{k+1}_std'] = np.std(imf)
                features[f'vmd_imf{k+1}_max'] = np.max(np.abs(imf))
                features[f'vmd_imf{k+1}_kurtosis'] = kurtosis(imf)
                features[f'vmd_imf{k+1}_skewness'] = skew(imf)

                # 中心频率
                features[f'vmd_imf{k+1}_center_freq'] = omega[k]

                # 瞬时能量
                instant_energy = imf**2
                features[f'vmd_imf{k+1}_energy_mean'] = np.mean(instant_energy)
                features[f'vmd_imf{k+1}_energy_std'] = np.std(instant_energy)

            # 总体VMD特征
            total_energy = np.sum(
                [features[f'vmd_imf{k+1}_energy'] for k in range(u.shape[1])])

            # 能量分布比例
            for k in range(u.shape[1]):
                features[f'vmd_imf{k+1}_energy_ratio'] = features[f'vmd_imf{k+1}_energy'] / \
                    total_energy if total_energy > 0 else 0

            # 能量熵
            energy_ratios = [
                features[f'vmd_imf{k+1}_energy_ratio'] for k in range(u.shape[1])]
            energy_ratios = np.array(energy_ratios) + 1e-8
            features['vmd_energy_entropy'] = - \
                np.sum(energy_ratios * np.log(energy_ratios))

            # 主要分量识别
            dominant_imf = np.argmax(energy_ratios)
            features['vmd_dominant_imf'] = dominant_imf + 1
            features['vmd_dominant_energy_ratio'] = energy_ratios[dominant_imf]

            return features

        except Exception as e:
            print(f"VMD特征提取失败: {e}")
            return {}

    def extract_fault_frequency_features(self, signal_data, fs, rpm, bearing_type='SKF6205'):
        """提取故障特征频率相关特征"""
        features = {}

        # 计算故障特征频率
        fault_freqs = self.calculate_fault_frequencies(rpm, bearing_type)

        # 计算FFT
        fft_data = np.fft.fft(signal_data)
        fft_magnitude = np.abs(fft_data)
        freqs = np.fft.fftfreq(len(signal_data), 1 / fs)
        positive_freqs = freqs[:len(freqs) // 2]
        positive_magnitude = fft_magnitude[:len(fft_magnitude) // 2]

        # 在故障特征频率及其谐波处提取能量
        for fault_type, fault_freq in fault_freqs.items():
            # 基频及前5个谐波
            for harmonic in range(1, 6):
                target_freq = fault_freq * harmonic
                freq_tolerance = 5  # Hz

                # 查找目标频率附近的能量
                freq_mask = (positive_freqs >= target_freq - freq_tolerance) & (
                    positive_freqs <= target_freq + freq_tolerance)

                if np.any(freq_mask):
                    energy = np.sum(positive_magnitude[freq_mask] ** 2)
                    peak_magnitude = np.max(positive_magnitude[freq_mask])
                    features[f'{fault_type}_{harmonic}H_energy'] = energy
                    features[f'{fault_type}_{harmonic}H_peak'] = peak_magnitude
                else:
                    features[f'{fault_type}_{harmonic}H_energy'] = 0
                    features[f'{fault_type}_{harmonic}H_peak'] = 0

            # 总体故障频率能量（所有谐波之和）
            total_energy = sum(
                [features[f'{fault_type}_{h}H_energy'] for h in range(1, 6)])
            features[f'{fault_type}_total_energy'] = total_energy

        return features

    def extract_higher_order_features(self, signal_data):
        """提取高阶统计特征"""
        features = {}

        # 高阶矩
        for order in range(3, 7):
            moment = np.mean(signal_data ** order)
            features[f'moment_{order}'] = moment

            # 中心矩
            central_moment = np.mean(
                (signal_data - np.mean(signal_data)) ** order)
            features[f'central_moment_{order}'] = central_moment

        # 累积量
        mean_val = np.mean(signal_data)
        std_val = np.std(signal_data)

        if std_val > 0:
            # 标准化数据
            normalized_signal = (signal_data - mean_val) / std_val

            # 三阶和四阶累积量
            features['cumulant_3'] = np.mean(normalized_signal ** 3)
            features['cumulant_4'] = np.mean(normalized_signal ** 4) - 3
        else:
            features['cumulant_3'] = 0
            features['cumulant_4'] = 0

        return features

    def extract_nonlinear_features(self, signal_data):
        """提取非线性特征"""
        features = {}

        # 样本熵（简化版本）
        def sample_entropy(data, m=2, r=None):
            if r is None:
                r = 0.2 * np.std(data)

            def _maxdist(xi, xj, m):
                return max([abs(ua - va) for ua, va in zip(xi, xj)])

            def _phi(m):
                patterns = np.array([data[i:i + m]
                                    for i in range(len(data) - m + 1)])
                C = np.zeros(len(patterns))
                for i in range(len(patterns)):
                    template_i = patterns[i]
                    for j in range(len(patterns)):
                        if _maxdist(template_i, patterns[j], m) <= r:
                            C[i] += 1.0
                phi = np.mean(np.log(C / len(patterns)))
                return phi

            try:
                return _phi(m) - _phi(m + 1)
            except:
                return 0

        features['sample_entropy'] = sample_entropy(
            signal_data[:min(1000, len(signal_data))])

        # 近似熵
        def approximate_entropy(data, m=2, r=None):
            if r is None:
                r = 0.2 * np.std(data)

            def _patterns(m):
                return np.array([data[i:i + m] for i in range(len(data) - m + 1)])

            def _phi(m):
                patterns = _patterns(m)
                C = np.zeros(len(patterns))
                for i in range(len(patterns)):
                    template_i = patterns[i]
                    for j in range(len(patterns)):
                        if np.max(np.abs(template_i - patterns[j])) <= r:
                            C[i] += 1.0
                phi = np.mean(np.log(C / len(patterns)))
                return phi

            try:
                return _phi(m) - _phi(m + 1)
            except:
                return 0

        features['approximate_entropy'] = approximate_entropy(
            signal_data[:min(1000, len(signal_data))])

        # 分形维数（盒计数法简化版）
        def fractal_dimension(data, max_box_size=None):
            if max_box_size is None:
                max_box_size = len(data) // 10

            scales = np.logspace(0.5, np.log10(
                max_box_size), num=10, dtype=int)
            counts = []

            for scale in scales:
                if scale >= len(data):
                    continue
                boxes = len(data) // scale
                count = 0
                for i in range(boxes):
                    segment = data[i * scale:(i + 1) * scale]
                    if len(segment) > 1 and np.max(segment) - np.min(segment) > 0:
                        count += 1
                counts.append(count)

            if len(counts) > 1 and len(scales[:len(counts)]) > 1:
                scales = scales[:len(counts)]
                coeffs = np.polyfit(np.log(scales), np.log(counts), 1)
                return -coeffs[0]
            else:
                return 1.5

        features['fractal_dimension'] = fractal_dimension(
            signal_data[:min(2000, len(signal_data))])

        return features

    def extract_energy_features(self, signal_data, fs):
        """提取能量相关特征"""
        features = {}

        # 总能量
        total_energy = np.sum(signal_data ** 2)
        features['total_energy'] = total_energy
        features['normalized_energy'] = total_energy / len(signal_data)

        # 相对变异指数（RVI）
        rms_val = np.sqrt(np.mean(signal_data ** 2))
        features['relative_variance_index'] = np.var(
            signal_data) / (rms_val ** 2) if rms_val > 0 else 0

        # Teager-Kaiser能量算子
        def teager_kaiser_energy(x):
            if len(x) < 3:
                return 0
            tke = x[1:-1] ** 2 - x[:-2] * x[2:]
            return np.mean(tke)

        features['teager_kaiser_energy'] = teager_kaiser_energy(signal_data)

        # 小波能量（简化版）
        try:
            from scipy.signal import cwt, ricker
            scales = np.arange(1, 32)
            coefficients = cwt(
                signal_data[:min(1024, len(signal_data))], ricker, scales)
            features['wavelet_energy'] = np.sum(coefficients ** 2)
        except:
            features['wavelet_energy'] = 0

        return features

    def load_and_process_data(self, max_files_per_category=25):
        """加载并处理数据"""
        print("开始加载和处理源域数据...")

        all_features = []
        all_labels = []
        all_filenames = []
        self.raw_signals = {}

        file_count = 0
        category_counts = {'N': 0, 'B': 0, 'IR': 0, 'OR': 0}

        # 遍历各个数据文件夹
        for root, dirs, files in os.walk(self.data_path):
            for file in files:
                if file.endswith('.mat') and file_count < max_files_per_category * 4:
                    file_path = os.path.join(root, file)

                    try:
                        # 确定标签
                        if 'OR' in file or 'OR' in root:
                            label = 'OR'  # 外圈故障
                        elif 'IR' in file or 'IR' in root:
                            label = 'IR'  # 内圈故障
                        elif 'B' in file or ('B' in root and 'BA' not in root):
                            label = 'B'  # 滚动体故障
                        elif 'N' in file or 'Normal' in root:
                            label = 'N'  # 正常
                        else:
                            continue

                        # 检查该类别是否已达到上限
                        if category_counts[label] >= max_files_per_category:
                            continue

                        # 加载mat文件
                        mat_data = loadmat(file_path)

                        # 提取振动数据 - 优先使用DE数据
                        signal_data = None
                        rpm = 1797  # 默认转速

                        for key in mat_data.keys():
                            if 'DE_time' in key:
                                signal_data = mat_data[key].flatten()
                                break
                            elif 'FE_time' in key:
                                signal_data = mat_data[key].flatten()
                                break

                        # 获取RPM信息
                        for key in mat_data.keys():
                            if 'RPM' in key:
                                rpm = float(mat_data[key][0])
                                break

                        if signal_data is not None and len(signal_data) > 1000:
                            # 截取固定长度的信号
                            signal_length = min(
                                120000, len(signal_data))  # 约10秒数据
                            signal_data = signal_data[:signal_length]

                            # 采样频率判断
                            fs = 12000 if '12k' in root else 48000

                            # 确定轴承类型
                            bearing_type = 'SKF6205' if 'DE' in root else 'SKF6203'

                            # 综合特征提取
                            features = self.extract_comprehensive_features(
                                signal_data, fs, rpm, bearing_type)

                            # 添加元信息
                            features['rpm'] = rpm
                            features['filename'] = file
                            features['sampling_rate'] = fs
                            features['bearing_type'] = bearing_type
                            features['signal_length'] = len(signal_data)

                            all_features.append(features)
                            all_labels.append(label)
                            all_filenames.append(file)

                            # 保存原始信号用于可视化
                            self.raw_signals[file] = {
                                'signal': signal_data,
                                'fs': fs,
                                'label': label,
                                'rpm': rpm
                            }

                            category_counts[label] += 1
                            file_count += 1
                            print(
                                f"处理文件: {file}, 标签: {label}, 特征数: {len(features)}")

                    except Exception as e:
                        print(f"处理文件 {file} 时出错: {e}")
                        continue

        # 转换为DataFrame
        self.features_df = pd.DataFrame(all_features)
        self.features_df['label'] = all_labels
        self.features_df['filename'] = all_filenames

        print(f"\n数据加载完成！")
        print(f"总样本数: {len(self.features_df)}")
        print(f"标签分布:\n{pd.Series(all_labels).value_counts()}")

        # 保存特征数据
        self.features_df.to_csv(
            f'{self.results_dir}/bearing_features.csv', index=False, encoding='utf-8-sig')
        print(f"特征数据已保存到 {self.results_dir}/bearing_features.csv")

        return self.features_df

    def plot_waveform_comparison(self):
        """时域波形图对比分析"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('不同健康状态轴承信号时域波形对比分析', fontsize=16)

        labels = ['N', 'B', 'IR', 'OR']
        label_names = {'N': '正常', 'B': '滚动体故障', 'IR': '内圈故障', 'OR': '外圈故障'}
        colors = ['green', 'blue', 'red', 'orange']

        # 统计特征对比
        statistical_features = []

        for i, (label, color) in enumerate(zip(labels, colors)):
            ax = axes[i//2, i % 2]

            # 选择代表性样本
            label_files = [
                f for f, info in self.raw_signals.items() if info['label'] == label]
            if not label_files:
                continue

            filename = label_files[0]
            signal_info = self.raw_signals[filename]
            signal_data = signal_info['signal']
            fs = signal_info['fs']

            # 截取显示段
            display_length = min(8000, len(signal_data))
            signal_segment = signal_data[:display_length]
            time_axis = np.arange(len(signal_segment)) / fs

            # 绘制时域波形
            ax.plot(time_axis, signal_segment,
                    color=color, linewidth=0.8, alpha=0.8)
            ax.set_title(f'{label_names[label]} - 时域波形', fontsize=12)
            ax.set_xlabel('时间 (s)')
            ax.set_ylabel('幅值')
            ax.grid(True, alpha=0.3)

            # 计算统计特征
            rms = np.sqrt(np.mean(signal_segment**2))
            kurtosis_val = kurtosis(signal_segment)
            skewness_val = skew(signal_segment)
            crest_factor = np.max(np.abs(signal_segment)
                                  ) / rms if rms > 0 else 0

            statistical_features.append({
                'Label': label_names[label],
                'RMS': rms,
                'Kurtosis': kurtosis_val,
                'Skewness': skewness_val,
                'Crest Factor': crest_factor
            })

            # 在图上添加统计信息
            info_text = f'RMS: {rms:.3f}\\nKurtosis: {kurtosis_val:.2f}\\nSkewness: {skewness_val:.2f}\\nCF: {crest_factor:.2f}'
            ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/waveform_comparison.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

        # 统计特征对比表格
        stats_df = pd.DataFrame(statistical_features)
        print("\\n不同健康状态统计特征对比:")
        print(stats_df.round(4))
        stats_df.to_csv(f'{self.results_dir}/statistical_comparison.csv',
                        index=False, encoding='utf-8-sig')

        return stats_df

    def plot_vmd_kpca_analysis(self):
        """VMD-KPCA异常检测分析可视化"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('VMD-KPCA异常检测分析', fontsize=16)

        # 选择一个正常信号进行异常检测演示
        normal_files = [f for f, info in self.raw_signals.items()
                        if info['label'] == 'N']
        if not normal_files:
            print("没有找到正常信号数据")
            return

        filename = normal_files[0]
        signal_info = self.raw_signals[filename]
        signal_data = signal_info['signal'][:20000]  # 截取一段用于演示
        fs = signal_info['fs']

        # 进行VMD-KPCA异常检测
        normal_signal, anomaly_scores, smoothed_scores, threshold, anomaly_segments = self.vmd_kpca_anomaly_detection(
            signal_data)

        # 1. 原始信号和处理后信号对比
        ax1 = axes[0, 0]
        time_axis = np.arange(len(signal_data)) / fs
        ax1.plot(time_axis, signal_data, 'b-',
                 alpha=0.7, linewidth=0.8, label='原始信号')

        # 标记异常段
        for start, end in anomaly_segments:
            start_time = start / fs
            end_time = end / fs
            ax1.axvspan(start_time, end_time, alpha=0.3, color='red', label='异常段' if (
                start, end) == anomaly_segments[0] else "")

        ax1.set_title('原始信号及异常段标记')
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('幅值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 异常度分数曲线
        ax2 = axes[0, 1]
        window_indices = np.arange(len(anomaly_scores))
        ax2.plot(window_indices, anomaly_scores, 'g-',
                 alpha=0.7, linewidth=1, label='异常度分数')
        ax2.plot(window_indices, smoothed_scores,
                 'r-', linewidth=1.5, label='平滑异常度')
        ax2.axhline(y=threshold, color='orange', linestyle='--',
                    linewidth=2, label=f'阈值 ({threshold:.3f})')
        ax2.set_title('异常度分数曲线')
        ax2.set_xlabel('窗口索引')
        ax2.set_ylabel('异常度分数')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. VMD分解展示
        ax3 = axes[1, 0]
        try:
            u, u_hat, omega = self.vmd_decomposition(
                signal_data[:4000], K=self.vmd_params['K'])
            time_vmd = np.arange(u.shape[0]) / fs

            for k in range(min(3, u.shape[1])):  # 只显示前3个模态
                ax3.plot(time_vmd, u[:, k] + k*2,
                         label=f'IMF{k+1} (ω={omega[k]:.2f})')

            ax3.set_title('VMD分解结果')
            ax3.set_xlabel('时间 (s)')
            ax3.set_ylabel('幅值')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        except Exception as e:
            ax3.text(0.5, 0.5, f'VMD分解失败: {str(e)[:50]}...', transform=ax3.transAxes,
                     ha='center', va='center')
            ax3.set_title('VMD分解结果 (失败)')

        # 4. 处理效果对比
        ax4 = axes[1, 1]
        if len(normal_signal) > 0:
            time_normal = np.arange(len(normal_signal)) / fs
            ax4.plot(time_axis, signal_data, 'b-', alpha=0.5,
                     linewidth=0.8, label=f'原始信号 (长度: {len(signal_data)})')
            ax4.plot(time_normal, normal_signal, 'g-', linewidth=1,
                     label=f'处理后信号 (长度: {len(normal_signal)})')
        else:
            ax4.plot(time_axis, signal_data, 'b-', alpha=0.7,
                     linewidth=0.8, label='原始信号 (无异常段)')

        ax4.set_title('异常段切除效果')
        ax4.set_xlabel('时间 (s)')
        ax4.set_ylabel('幅值')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/vmd_kpca_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_signal_overview(self):
        """绘制信号概览"""
        fig = plt.figure(figsize=(20, 16))

        # 为每个类别选择代表性样本
        sample_files = {}
        for label in ['N', 'B', 'IR', 'OR']:
            label_files = [
                f for f, info in self.raw_signals.items() if info['label'] == label]
            if label_files:
                sample_files[label] = label_files[0]

        for i, (label, filename) in enumerate(sample_files.items()):
            if filename not in self.raw_signals:
                continue

            signal_info = self.raw_signals[filename]
            signal_data = signal_info['signal']
            fs = signal_info['fs']

            # 截取显示段
            display_length = min(4000, len(signal_data))
            signal_segment = signal_data[:display_length]
            time_axis = np.arange(len(signal_segment)) / fs

            # 时域信号
            ax1 = plt.subplot(4, 4, i * 4 + 1)
            plt.plot(time_axis, signal_segment, linewidth=0.8)
            plt.title(f'{label} - 时域信号', fontsize=10)
            plt.xlabel('时间 (s)')
            plt.ylabel('幅值')
            plt.grid(True, alpha=0.3)

            # 频域信号
            ax2 = plt.subplot(4, 4, i * 4 + 2)
            freqs = np.fft.fftfreq(len(signal_segment), 1 / fs)
            fft_magnitude = np.abs(np.fft.fft(signal_segment))
            positive_freqs = freqs[:len(freqs) // 2]
            positive_magnitude = fft_magnitude[:len(fft_magnitude) // 2]

            plt.semilogy(positive_freqs, positive_magnitude, linewidth=0.8)
            plt.title(f'{label} - 频域信号', fontsize=10)
            plt.xlabel('频率 (Hz)')
            plt.ylabel('幅值')
            plt.xlim(0, min(3000, fs / 2))
            plt.grid(True, alpha=0.3)

            # 包络信号
            ax3 = plt.subplot(4, 4, i * 4 + 3)
            analytic_signal = signal.hilbert(signal_segment)
            envelope = np.abs(analytic_signal)
            plt.plot(time_axis, signal_segment, alpha=0.5,
                     label='原信号', linewidth=0.6)
            plt.plot(time_axis, envelope, 'r-', label='包络', linewidth=1.2)
            plt.plot(time_axis, -envelope, 'r-', linewidth=1.2)
            plt.title(f'{label} - 包络分析', fontsize=10)
            plt.xlabel('时间 (s)')
            plt.ylabel('幅值')
            plt.legend(fontsize=8)
            plt.grid(True, alpha=0.3)

            # 时频图
            ax4 = plt.subplot(4, 4, i * 4 + 4)
            nperseg = min(256, len(signal_segment) // 4)
            f, t, Zxx = signal.stft(signal_segment, fs, nperseg=nperseg)
            plt.pcolormesh(t, f, np.abs(
                Zxx), shading='gouraud', cmap='viridis')
            plt.title(f'{label} - 时频图', fontsize=10)
            plt.xlabel('时间 (s)')
            plt.ylabel('频率 (Hz)')
            plt.ylim(0, min(2000, fs / 2))
            plt.colorbar(label='幅值')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/signal_overview.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_fault_frequency_analysis(self):
        """故障特征频率分析"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('轴承故障特征频率分析', fontsize=16)

        # 理论故障频率计算
        rpm_range = np.linspace(1000, 2000, 100)
        fault_freqs = {fault_type: []
                       for fault_type in ['BPFO', 'BPFI', 'BSF', 'FTF']}

        for rpm in rpm_range:
            freqs = self.calculate_fault_frequencies(rpm)
            for fault_type in fault_freqs.keys():
                fault_freqs[fault_type].append(freqs[fault_type])

        # 绘制故障频率随转速变化
        ax = axes[0, 0]
        colors = ['blue', 'red', 'green', 'orange']
        for i, (fault_type, freq_list) in enumerate(fault_freqs.items()):
            ax.plot(rpm_range, freq_list,
                    color=colors[i], label=fault_type, linewidth=2)

        ax.set_xlabel('转速 (RPM)')
        ax.set_ylabel('故障特征频率 (Hz)')
        ax.set_title('故障特征频率随转速变化')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 实际信号中的故障频率检测
        for idx, (label, ax) in enumerate(zip(['B', 'IR', 'OR'], axes.flat[1:])):
            label_files = [
                f for f, info in self.raw_signals.items() if info['label'] == label]
            if not label_files:
                continue

            filename = label_files[0]
            signal_info = self.raw_signals[filename]
            signal_data = signal_info['signal']
            fs = signal_info['fs']
            rpm = signal_info['rpm']

            # 计算理论故障频率
            theoretical_freqs = self.calculate_fault_frequencies(rpm)

            # 计算频谱
            freqs = np.fft.fftfreq(len(signal_data), 1 / fs)
            fft_magnitude = np.abs(np.fft.fft(signal_data))
            positive_freqs = freqs[:len(freqs) // 2]
            positive_magnitude = fft_magnitude[:len(fft_magnitude) // 2]

            # 绘制频谱
            ax.semilogy(positive_freqs, positive_magnitude,
                        alpha=0.7, linewidth=0.8)

            # 标记理论故障频率
            fault_type_map = {'B': 'BSF', 'IR': 'BPFI', 'OR': 'BPFO'}
            target_fault = fault_type_map.get(label)

            if target_fault:
                target_freq = theoretical_freqs[target_fault]
                for harmonic in range(1, 4):
                    harmonic_freq = target_freq * harmonic
                    if harmonic_freq < max(positive_freqs):
                        ax.axvline(x=harmonic_freq, color='red', linestyle='--',
                                   alpha=0.8, label=f'{target_fault} {harmonic}H' if harmonic == 1 else None)

            ax.set_xlabel('频率 (Hz)')
            ax.set_ylabel('幅值')
            ax.set_title(f'{label}类故障频谱分析 (RPM={rpm})')
            ax.set_xlim(0, min(1000, fs / 2))
            ax.grid(True, alpha=0.3)
            if target_fault:
                ax.legend()

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/fault_frequency_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_envelope_analysis(self):
        """包络分析可视化"""
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        fig.suptitle('轴承故障包络分析', fontsize=16)

        labels = ['N', 'B', 'IR', 'OR']
        for i, label in enumerate(labels):
            label_files = [
                f for f, info in self.raw_signals.items() if info['label'] == label]
            if not label_files:
                continue

            filename = label_files[0]
            signal_info = self.raw_signals[filename]
            signal_data = signal_info['signal'][:8000]
            fs = signal_info['fs']
            time_axis = np.arange(len(signal_data)) / fs

            # 原始信号和包络
            ax1 = axes[0, i]
            analytic_signal = signal.hilbert(signal_data)
            envelope = np.abs(analytic_signal)

            ax1.plot(time_axis, signal_data, alpha=0.6,
                     linewidth=0.8, label='原信号')
            ax1.plot(time_axis, envelope, 'r-', linewidth=1.5, label='包络')
            ax1.plot(time_axis, -envelope, 'r-', linewidth=1.5)
            ax1.set_title(f'{label} - 原信号与包络')
            ax1.set_xlabel('时间 (s)')
            ax1.set_ylabel('幅值')
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            # 包络频谱
            ax2 = axes[1, i]
            envelope_fft = np.fft.fft(envelope)
            envelope_freqs = np.fft.fftfreq(len(envelope), 1 / fs)
            envelope_magnitude = np.abs(envelope_fft)

            positive_env_freqs = envelope_freqs[:len(envelope_freqs) // 2]
            positive_env_magnitude = envelope_magnitude[:len(
                envelope_magnitude) // 2]

            ax2.semilogy(positive_env_freqs,
                         positive_env_magnitude, linewidth=1.0)
            ax2.set_title(f'{label} - 包络频谱')
            ax2.set_xlabel('频率 (Hz)')
            ax2.set_ylabel('幅值')
            ax2.set_xlim(0, min(500, fs / 2))
            ax2.grid(True, alpha=0.3)

            # 包络统计特征
            ax3 = axes[2, i]
            env_stats = {
                'RMS': np.sqrt(np.mean(envelope ** 2)),
                '峰度': kurtosis(envelope),
                '偏度': skew(envelope),
                '峰值因子': np.max(envelope) / np.sqrt(np.mean(envelope ** 2)) if np.sqrt(
                    np.mean(envelope ** 2)) > 0 else 0
            }

            features = list(env_stats.keys())
            values = list(env_stats.values())

            bars = ax3.bar(features, values, alpha=0.7)
            ax3.set_title(f'{label} - 包络统计特征')
            ax3.set_ylabel('数值')
            ax3.tick_params(axis='x', rotation=45)

            for bar, value in zip(bars, values):
                ax3.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                         f'{value:.2f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/envelope_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_distributions(self):
        """特征分布分析"""
        statistical_features = ['mean', 'std',
                                'skewness', 'kurtosis', 'rms', 'crest_factor']

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        fig.suptitle('轴承信号统计特性分析', fontsize=16)

        for i, feature in enumerate(statistical_features):
            if feature in self.features_df.columns:
                data_by_label = []
                labels = []

                for label in ['N', 'B', 'IR', 'OR']:
                    feature_data = self.features_df[self.features_df['label']
                                                    == label][feature]
                    if len(feature_data) > 0:
                        data_by_label.append(feature_data)
                        labels.append(label)

                if data_by_label:
                    box_plot = axes[i].boxplot(
                        data_by_label, labels=labels, patch_artist=True)

                    colors = ['green', 'blue', 'red', 'orange']
                    for patch, color in zip(box_plot['boxes'], colors[:len(labels)]):
                        patch.set_facecolor(color)
                        patch.set_alpha(0.7)

                    axes[i].set_title(f'{feature} 分布对比')
                    axes[i].set_ylabel(feature)
                    axes[i].grid(True, alpha=0.3)

                    means = [np.mean(data) for data in data_by_label]
                    axes[i].scatter(range(1, len(means) + 1), means, color='red',
                                    marker='D', s=50, zorder=3, label='均值')
                    axes[i].legend()

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/feature_distributions.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_correlation_analysis(self):
        """相关性分析"""
        correlation_features = ['mean', 'std', 'skewness', 'kurtosis', 'rms', 'crest_factor',
                                'spectral_centroid', 'envelope_max', 'BPFO_total_energy',
                                'BPFI_total_energy', 'BSF_total_energy']
        available_features = [
            f for f in correlation_features if f in self.features_df.columns]

        if len(available_features) > 1:
            plt.figure(figsize=(14, 10))
            correlation_matrix = self.features_df[available_features].corr()

            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                        square=True, fmt='.2f', cbar_kws={"shrink": .8})
            plt.title('特征相关性分析', fontsize=16)
            plt.tight_layout()
            plt.savefig(f'{self.results_dir}/correlation_analysis.png',
                        dpi=300, bbox_inches='tight')
            plt.show()

    def plot_feature_space_analysis(self):
        """多维特征空间分析"""
        main_features = [col for col in self.features_df.columns
                         if col not in ['label', 'filename', 'rpm', 'sampling_rate', 'bearing_type', 'signal_length']]

        if len(main_features) < 2:
            print("特征数量不足，跳过特征空间分析")
            return

        # 数据预处理
        feature_data = self.features_df[main_features].fillna(0)
        feature_data = feature_data.replace(
            [np.inf, -np.inf], np.nan).fillna(0)

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(feature_data)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('多维特征空间分析', fontsize=16)

        # PCA分析
        pca = PCA(n_components=min(10, len(main_features)))
        pca_result = pca.fit_transform(scaled_features)

        ax1 = axes[0, 0]
        colors = {'N': 'green', 'B': 'blue', 'IR': 'red', 'OR': 'orange'}

        for label, color in colors.items():
            mask = self.features_df['label'] == label
            if np.any(mask):
                ax1.scatter(pca_result[mask, 0], pca_result[mask, 1],
                            c=color, label=label, alpha=0.7, s=30)

        ax1.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax1.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax1.set_title('PCA特征空间分布')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # PCA贡献度分析
        ax2 = axes[0, 1]
        explained_variance = pca.explained_variance_ratio_[
            :min(10, len(pca.explained_variance_ratio_))]
        component_names = [
            f'PC{i + 1}' for i in range(len(explained_variance))]

        bars = ax2.bar(component_names, explained_variance, alpha=0.7)
        ax2.set_title('主成分贡献度')
        ax2.set_ylabel('解释方差比')
        ax2.tick_params(axis='x', rotation=45)

        cumulative_variance = np.cumsum(explained_variance)
        ax2_twin = ax2.twinx()
        ax2_twin.plot(component_names, cumulative_variance,
                      'ro-', color='red', linewidth=2)
        ax2_twin.set_ylabel('累积贡献度', color='red')
        ax2_twin.tick_params(axis='y', labelcolor='red')

        for bar, value in zip(bars, explained_variance):
            ax2.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.005,
                     f'{value:.3f}', ha='center', va='bottom')

        # t-SNE分析
        ax3 = axes[1, 0]

        if len(scaled_features) > 500:
            sample_indices = np.random.choice(
                len(scaled_features), 500, replace=False)
            sample_features = scaled_features[sample_indices]
            sample_labels = self.features_df.iloc[sample_indices]['label'].values
        else:
            sample_features = scaled_features
            sample_labels = self.features_df['label'].values

        tsne = TSNE(n_components=2, random_state=42,
                    perplexity=min(30, len(sample_features) // 4))
        tsne_result = tsne.fit_transform(sample_features)

        for label, color in colors.items():
            mask = sample_labels == label
            if np.any(mask):
                ax3.scatter(tsne_result[mask, 0], tsne_result[mask, 1],
                            c=color, label=label, alpha=0.7, s=30)

        ax3.set_xlabel('t-SNE 第一维')
        ax3.set_ylabel('t-SNE 第二维')
        ax3.set_title('t-SNE特征空间分布')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 聚类分析
        ax4 = axes[1, 1]

        kmeans = KMeans(n_clusters=4, random_state=42)
        cluster_labels = kmeans.fit_predict(pca_result[:, :2])

        scatter = ax4.scatter(pca_result[:, 0], pca_result[:, 1],
                              c=cluster_labels, cmap='viridis', alpha=0.7, s=30)

        centers_2d = kmeans.cluster_centers_
        ax4.scatter(centers_2d[:, 0], centers_2d[:, 1],
                    c='red', marker='x', s=200, linewidths=3, label='聚类中心')

        ax4.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
        ax4.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
        ax4.set_title('K-means聚类结果')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax4, label='聚类标签')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/feature_space_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance(self):
        """特征重要性分析"""
        main_features = [col for col in self.features_df.columns
                         if col not in ['label', 'filename', 'rpm', 'sampling_rate', 'bearing_type', 'signal_length']]

        feature_data = self.features_df[main_features].fillna(0)
        feature_data = feature_data.replace(
            [np.inf, -np.inf], np.nan).fillna(0)

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(feature_data)

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('特征重要性分析', fontsize=16)

        # 基于方差的特征重要性
        feature_variances = np.var(scaled_features, axis=0)
        variance_importance = feature_variances / np.sum(feature_variances)

        top_indices = np.argsort(variance_importance)[::-1][:20]
        top_features = [main_features[i] for i in top_indices]
        top_importance = variance_importance[top_indices]

        ax1 = axes[0]
        bars = ax1.barh(range(len(top_features)), top_importance)
        ax1.set_yticks(range(len(top_features)))
        ax1.set_yticklabels(top_features, fontsize=8)
        ax1.set_xlabel('归一化方差')
        ax1.set_title('基于方差的特征重要性')
        ax1.invert_yaxis()

        # 基于类别分离度的特征重要性
        class_separation_scores = []
        labels = self.features_df['label'].values

        for i, feature_name in enumerate(main_features):
            feature_values = scaled_features[:, i]

            between_class_var = 0
            within_class_var = 0

            unique_labels = np.unique(labels)
            overall_mean = np.mean(feature_values)

            for label in unique_labels:
                class_mask = labels == label
                class_values = feature_values[class_mask]

                if len(class_values) > 0:
                    class_mean = np.mean(class_values)
                    class_var = np.var(class_values)
                    class_size = len(class_values)

                    between_class_var += class_size * \
                        (class_mean - overall_mean) ** 2
                    within_class_var += class_size * class_var

            separation_score = between_class_var / (within_class_var + 1e-8)
            class_separation_scores.append(separation_score)

        top_sep_indices = np.argsort(class_separation_scores)[::-1][:20]
        top_sep_features = [main_features[i] for i in top_sep_indices]
        top_sep_scores = [class_separation_scores[i] for i in top_sep_indices]

        ax2 = axes[1]
        bars = ax2.barh(range(len(top_sep_features)), top_sep_scores)
        ax2.set_yticks(range(len(top_sep_features)))
        ax2.set_yticklabels(top_sep_features, fontsize=8)
        ax2.set_xlabel('类别分离度')
        ax2.set_title('基于类别分离度的特征重要性')
        ax2.invert_yaxis()

        # 组合重要性评分
        norm_variance = (variance_importance - np.min(variance_importance)) / (
            np.max(variance_importance) - np.min(variance_importance) + 1e-8)
        norm_separation = (np.array(class_separation_scores) - np.min(class_separation_scores)) / (
            np.max(class_separation_scores) - np.min(class_separation_scores) + 1e-8)

        combined_scores = 0.5 * norm_variance + 0.5 * norm_separation

        top_combined_indices = np.argsort(combined_scores)[::-1][:20]
        top_combined_features = [main_features[i]
                                 for i in top_combined_indices]
        top_combined_scores = combined_scores[top_combined_indices]

        ax3 = axes[2]
        bars = ax3.barh(range(len(top_combined_features)), top_combined_scores)
        ax3.set_yticks(range(len(top_combined_features)))
        ax3.set_yticklabels(top_combined_features, fontsize=8)
        ax3.set_xlabel('组合重要性评分')
        ax3.set_title('组合特征重要性排序')
        ax3.invert_yaxis()

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/feature_importance.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def run_complete_analysis(self):
        """运行完整分析"""
        print("=== 开始完整特征分析 ===")

        # 1. 加载和处理数据
        self.load_and_process_data()

        # 2. 信号概览
        print("\n绘制信号概览...")
        self.plot_signal_overview()

        # 3. 故障频率分析
        print("\n进行故障频率分析...")
        self.plot_fault_frequency_analysis()

        # 4. 包络分析
        print("\n进行包络分析...")
        self.plot_envelope_analysis()

        # 5. 特征分布分析
        print("\n分析特征分布...")
        self.plot_feature_distributions()

        # 6. 相关性分析
        print("\n进行相关性分析...")
        self.plot_correlation_analysis()

        # 7. 特征空间分析
        print("\n分析特征空间...")
        self.plot_feature_space_analysis()

        # 8. 特征重要性分析
        print("\n分析特征重要性...")
        self.plot_feature_importance()

        print(f"\n=== 分析完成！所有结果已保存到 {self.results_dir} 文件夹 ===")

        return self.features_df


def main():
    # 设置数据路径

    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"

    # 创建分析器
    analyzer = EnhancedBearingFeatureAnalyzer(data_path)

    # 运行完整分析
    features_df = analyzer.run_complete_analysis()

    return analyzer, features_df


if __name__ == "__main__":
    analyzer, features_df = main()
