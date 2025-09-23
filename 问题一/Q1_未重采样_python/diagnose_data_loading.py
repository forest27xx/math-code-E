import os
import numpy as np
from scipy.io import loadmat

def diagnose_data_loading(data_path):
    """诊断数据加载情况"""
    print("=== 数据加载诊断 ===")
    print(f"数据路径: {data_path}")

    if not os.path.exists(data_path):
        print("❌ 数据路径不存在！")
        return

    # 统计各类别文件
    category_files = {'N': [], 'B': [], 'IR': [], 'OR': [], 'Unknown': []}
    total_files = 0

    print("\n遍历数据文件...")

    for root, dirs, files in os.walk(data_path):
        print(f"\n当前目录: {root}")

        mat_files = [f for f in files if f.endswith('.mat')]
        print(f"  MAT文件数量: {len(mat_files)}")

        for file in mat_files:
            total_files += 1
            file_path = os.path.join(root, file)

            # 分析文件名和路径中的标签
            label = 'Unknown'

            if 'OR' in file or 'OR' in root:
                label = 'OR'
            elif 'IR' in file or 'IR' in root:
                label = 'IR'
            elif 'B' in file or ('B' in root and 'BA' not in root):
                label = 'B'
            elif 'N' in file or 'Normal' in root:
                label = 'N'

            category_files[label].append(file)
            print(f"    {file} -> {label}")

    # 统计结果
    print(f"\n文件统计结果:")
    print(f"总文件数: {total_files}")

    for category, files in category_files.items():
        print(f"{category}: {len(files)} 个文件")
        if files:
            print(f"  示例文件: {files[0]}")

    # 检查缺失的类别
    missing_categories = [cat for cat, files in category_files.items()
                         if len(files) == 0 and cat != 'Unknown']

    if missing_categories:
        print(f"\n警告 - 缺失的类别: {missing_categories}")
    else:
        print(f"\n好消息 - 所有4个类别都有数据文件")

    # 测试加载几个文件
    print(f"\n测试文件加载...")

    test_count = 0
    for category, files in category_files.items():
        if files and category != 'Unknown' and test_count < 4:
            test_file = files[0]
            # 寻找完整路径
            for root, dirs, file_list in os.walk(data_path):
                if test_file in file_list:
                    test_path = os.path.join(root, test_file)
                    break

            try:
                mat_data = loadmat(test_path)

                # 查找振动数据
                signal_keys = []
                for key in mat_data.keys():
                    if 'DE_time' in key or 'FE_time' in key:
                        signal_keys.append(key)

                print(f"  {category} ({test_file}):")
                print(f"    所有键: {[k for k in mat_data.keys() if not k.startswith('__')]}")
                print(f"    振动数据键: {signal_keys}")

                if signal_keys:
                    signal_data = mat_data[signal_keys[0]].flatten()
                    print(f"    信号长度: {len(signal_data)}")
                    print(f"    信号范围: [{np.min(signal_data):.3f}, {np.max(signal_data):.3f}]")
                else:
                    print(f"    错误 - 未找到振动数据")

                test_count += 1

            except Exception as e:
                print(f"  错误 - {category} 文件加载失败: {e}")

    return category_files

def fix_time_frequency_plot():
    """修复时频图显示问题的代码"""

    code_fix = '''
def plot_signal_overview_fixed(self):
    """修复后的信号概览绘制"""
    fig = plt.figure(figsize=(20, 16))

    # 为每个类别选择代表性样本
    sample_files = {}
    all_labels = ['N', 'B', 'IR', 'OR']

    print("\\n检查各类别数据:")
    for label in all_labels:
        label_files = [
            f for f, info in self.raw_signals.items() if info['label'] == label]
        print(f"{label}: {len(label_files)} 个文件")

        if label_files:
            sample_files[label] = label_files[0]
            print(f"  选中文件: {label_files[0]}")
        else:
            print(f"  警告 - {label} 类别无数据文件")

    print(f"\\n将绘制 {len(sample_files)} 个类别的图像")

    # 确保有4个位置，即使某些类别缺失
    for i, label in enumerate(all_labels):
        if label not in sample_files:
            # 创建空白图像占位
            for j in range(4):  # 4个子图
                ax = plt.subplot(4, 4, i * 4 + j + 1)
                ax.text(0.5, 0.5, f'{label}\\n数据缺失',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{label} - 无数据')
            continue

        filename = sample_files[label]
        if filename not in self.raw_signals:
            continue

        signal_info = self.raw_signals[filename]
        signal_data = signal_info['signal']
        fs = signal_info['fs']

        # 截取显示段
        display_length = min(4000, len(signal_data))
        signal_segment = signal_data[:display_length]
        time_axis = np.arange(len(signal_segment)) / fs

        # 1. 时域信号
        ax1 = plt.subplot(4, 4, i * 4 + 1)
        plt.plot(time_axis, signal_segment, linewidth=0.8)
        plt.title(f'{label} - 时域信号', fontsize=10)
        plt.xlabel('时间 (s)')
        plt.ylabel('幅值')
        plt.grid(True, alpha=0.3)

        # 2. 频域信号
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

        # 3. 包络信号
        ax3 = plt.subplot(4, 4, i * 4 + 3)
        analytic_signal = signal.hilbert(signal_segment)
        envelope = np.abs(analytic_signal)
        plt.plot(time_axis, signal_segment, alpha=0.5, label='原信号', linewidth=0.6)
        plt.plot(time_axis, envelope, 'r-', label='包络', linewidth=1.2)
        plt.plot(time_axis, -envelope, 'r-', linewidth=1.2)
        plt.title(f'{label} - 包络分析', fontsize=10)
        plt.xlabel('时间 (s)')
        plt.ylabel('幅值')
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.3)

        # 4. 时频图
        ax4 = plt.subplot(4, 4, i * 4 + 4)
        try:
            nperseg = min(256, len(signal_segment) // 4)
            f, t, Zxx = signal.stft(signal_segment, fs, nperseg=nperseg)

            # 检查STFT结果
            print(f"{label} 时频图: f.shape={f.shape}, t.shape={t.shape}, Zxx.shape={Zxx.shape}")

            im = plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud', cmap='viridis')
            plt.title(f'{label} - 时频图', fontsize=10)
            plt.xlabel('时间 (s)')
            plt.ylabel('频率 (Hz)')
            plt.ylim(0, min(2000, fs / 2))

            # 为每个时频图单独添加colorbar
            plt.colorbar(im, ax=ax4, label='幅值')

        except Exception as e:
            print(f"绘制{label}时频图时出错: {e}")
            ax4.text(0.5, 0.5, f'时频图\\n生成失败', ha='center', va='center',
                    transform=ax4.transAxes)
            ax4.set_title(f'{label} - 时频图(失败)')

    plt.tight_layout()
    plt.savefig(f'{self.results_dir}/signal_overview_fixed.png', dpi=300, bbox_inches='tight')
    plt.show()
    '''

    print("修复代码:")
    print(code_fix)

if __name__ == "__main__":
    # 设置数据路径
    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"

    # 运行诊断
    category_files = diagnose_data_loading(data_path)

    print("\n" + "="*60)
    fix_time_frequency_plot()