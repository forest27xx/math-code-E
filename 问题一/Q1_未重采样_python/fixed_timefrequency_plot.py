import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import loadmat
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def fixed_plot_signal_overview(data_path, max_files_per_category=5):
    """修复后的信号概览绘制函数，确保显示4个时频图"""

    print("=== 修复版时频图绘制 ===")

    # 数据存储
    raw_signals = {}
    category_counts = {'N': 0, 'B': 0, 'IR': 0, 'OR': 0}

    print("正在加载数据...")

    # 遍历数据文件
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith('.mat'):
                file_path = os.path.join(root, file)

                try:
                    # 确定标签 - 优化识别逻辑
                    label = None

                    # 更精确的标签识别
                    if 'Normal' in root or file.startswith('N_'):
                        label = 'N'  # 正常
                    elif 'OR' in file or 'OR' in root:
                        label = 'OR'  # 外圈故障
                    elif 'IR' in file or 'IR' in root:
                        label = 'IR'  # 内圈故障
                    elif 'B' in file or ('B' in root and 'BA' not in root):
                        label = 'B'  # 滚动体故障

                    if label is None:
                        continue

                    # 检查该类别是否已达到上限
                    if category_counts[label] >= max_files_per_category:
                        continue

                    # 加载mat文件
                    mat_data = loadmat(file_path)

                    # 提取振动数据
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
                        signal_length = min(120000, len(signal_data))
                        signal_data = signal_data[:signal_length]

                        # 采样频率判断
                        fs = 12000 if '12k' in root else 48000

                        # 保存原始信号
                        raw_signals[f"{label}_{category_counts[label]}"] = {
                            'signal': signal_data,
                            'fs': fs,
                            'label': label,
                            'rpm': rpm,
                            'filename': file
                        }

                        category_counts[label] += 1
                        print(f"加载文件: {file}, 标签: {label}, 总数: {category_counts[label]}")

                        # 如果每个类别都有数据了，可以提前结束
                        if all(count > 0 for count in category_counts.values()):
                            if all(count >= max_files_per_category for count in category_counts.values()):
                                break

                except Exception as e:
                    print(f"处理文件 {file} 时出错: {e}")
                    continue

    print(f"\n数据加载完成！各类别文件数: {category_counts}")

    # 绘制信号概览
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle('轴承故障信号时频分析（修复版）', fontsize=16)

    all_labels = ['N', 'B', 'IR', 'OR']
    label_names = {'N': '正常', 'B': '滚珠故障', 'IR': '内圈故障', 'OR': '外圈故障'}

    for i, label in enumerate(all_labels):
        print(f"\n处理 {label} 类别...")

        # 查找该类别的文件
        label_files = [key for key, info in raw_signals.items() if info['label'] == label]

        if not label_files:
            print(f"警告: {label} 类别无数据，创建占位图")
            # 创建空白图像占位
            for j in range(4):
                ax = plt.subplot(4, 4, i * 4 + j + 1)
                ax.text(0.5, 0.5, f'{label_names[label]}\n数据缺失',
                       ha='center', va='center', transform=ax.transAxes, fontsize=12)
                ax.set_title(f'{label_names[label]} - 无数据')
            continue

        # 选择第一个文件
        selected_file = label_files[0]
        signal_info = raw_signals[selected_file]
        signal_data = signal_info['signal']
        fs = signal_info['fs']
        filename = signal_info['filename']

        print(f"  选中文件: {filename}")
        print(f"  采样频率: {fs} Hz")
        print(f"  信号长度: {len(signal_data)}")

        # 截取显示段
        display_length = min(4000, len(signal_data))
        signal_segment = signal_data[:display_length]
        time_axis = np.arange(len(signal_segment)) / fs

        # 1. 时域信号
        ax1 = plt.subplot(4, 4, i * 4 + 1)
        plt.plot(time_axis, signal_segment, linewidth=0.8, color='blue')
        plt.title(f'{label_names[label]} - 时域信号', fontsize=11)
        plt.xlabel('时间 (s)')
        plt.ylabel('幅值')
        plt.grid(True, alpha=0.3)

        # 2. 频域信号
        ax2 = plt.subplot(4, 4, i * 4 + 2)
        freqs = np.fft.fftfreq(len(signal_segment), 1 / fs)
        fft_magnitude = np.abs(np.fft.fft(signal_segment))
        positive_freqs = freqs[:len(freqs) // 2]
        positive_magnitude = fft_magnitude[:len(fft_magnitude) // 2]

        plt.semilogy(positive_freqs, positive_magnitude, linewidth=0.8, color='green')
        plt.title(f'{label_names[label]} - 频域信号', fontsize=11)
        plt.xlabel('频率 (Hz)')
        plt.ylabel('幅值')
        plt.xlim(0, min(3000, fs / 2))
        plt.grid(True, alpha=0.3)

        # 3. 包络信号
        ax3 = plt.subplot(4, 4, i * 4 + 3)
        analytic_signal = signal.hilbert(signal_segment)
        envelope = np.abs(analytic_signal)
        plt.plot(time_axis, signal_segment, alpha=0.5, label='原信号', linewidth=0.6, color='blue')
        plt.plot(time_axis, envelope, 'r-', label='包络', linewidth=1.2)
        plt.plot(time_axis, -envelope, 'r-', linewidth=1.2)
        plt.title(f'{label_names[label]} - 包络分析', fontsize=11)
        plt.xlabel('时间 (s)')
        plt.ylabel('幅值')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)

        # 4. 时频图
        ax4 = plt.subplot(4, 4, i * 4 + 4)
        try:
            nperseg = min(256, len(signal_segment) // 4)
            if nperseg < 8:  # 确保窗口长度足够
                nperseg = min(64, len(signal_segment) // 2)

            f, t, Zxx = signal.stft(signal_segment, fs, nperseg=nperseg)

            print(f"  {label} 时频图: f.shape={f.shape}, t.shape={t.shape}, Zxx.shape={Zxx.shape}")

            # 绘制时频图
            im = ax4.pcolormesh(t, f, np.abs(Zxx), shading='gouraud', cmap='viridis')
            ax4.set_title(f'{label_names[label]} - 时频图', fontsize=11)
            ax4.set_xlabel('时间 (s)')
            ax4.set_ylabel('频率 (Hz)')
            ax4.set_ylim(0, min(2000, fs / 2))

            # 添加colorbar
            cbar = plt.colorbar(im, ax=ax4)
            cbar.set_label('幅值', fontsize=8)

            print(f"  {label} 时频图绘制成功")

        except Exception as e:
            print(f"  错误: 绘制{label}时频图时出错: {e}")
            ax4.text(0.5, 0.5, f'时频图\n生成失败\n{str(e)}',
                    ha='center', va='center', transform=ax4.transAxes, fontsize=10)
            ax4.set_title(f'{label_names[label]} - 时频图(失败)', fontsize=11)

    plt.tight_layout()

    # 保存图像
    results_dir = "results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    save_path = f'{results_dir}/signal_overview_fixed.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n图像已保存到: {save_path}")

    plt.show()

    return raw_signals

def main():
    """主函数"""
    # 设置数据路径
    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"

    if not os.path.exists(data_path):
        print(f"错误: 数据路径不存在 - {data_path}")
        return

    # 运行修复版时频图绘制
    raw_signals = fixed_plot_signal_overview(data_path, max_files_per_category=2)

    print(f"\n=== 完成！成功绘制了 {len(set(info['label'] for info in raw_signals.values()))} 个类别的时频图 ===")

    return raw_signals

if __name__ == "__main__":
    raw_signals = main()