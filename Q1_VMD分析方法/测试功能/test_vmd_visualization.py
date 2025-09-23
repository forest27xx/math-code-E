#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VMD分解可视化测试
"""

import numpy as np
import matplotlib.pyplot as plt
from Q1_claude_改进 import VMDKPCABearingAnalyzer
import os
from scipy.io import loadmat

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def test_vmd_visualization():
    """专门测试VMD分解的可视化"""
    print("=== VMD分解可视化测试 ===")

    # 设置数据路径
    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"

    try:
        # 创建分析器
        analyzer = VMDKPCABearingAnalyzer(data_path)

        # 寻找一个真实的轴承数据文件
        mat_file = None
        for root, dirs, files in os.walk(data_path):
            for file in files:
                if file.endswith('.mat'):
                    mat_file = os.path.join(root, file)
                    break
            if mat_file:
                break

        if not mat_file:
            print("未找到.mat文件，使用合成信号进行演示")
            # 创建合成的轴承振动信号
            fs = 12000  # 采样频率
            t = np.arange(0, 2, 1/fs)  # 2秒数据

            # 合成包含多个频率成分的信号（模拟轴承故障）
            f1, f2, f3 = 30, 120, 500  # 不同频率成分
            signal_data = (np.sin(2*np.pi*f1*t) +
                          0.5*np.sin(2*np.pi*f2*t) +
                          0.3*np.sin(2*np.pi*f3*t) +
                          0.1*np.random.randn(len(t)))

            # 添加一些冲击成分（模拟故障特征）
            for i in range(0, len(t), len(t)//10):
                if i < len(t):
                    signal_data[i:i+10] += 2*np.exp(-np.arange(10)*0.5)

            print("使用合成轴承振动信号")
        else:
            print(f"加载真实轴承数据: {os.path.basename(mat_file)}")
            mat_data = loadmat(mat_file)

            # 提取振动数据
            signal_data = None
            for key in mat_data.keys():
                if 'DE_time' in key or 'FE_time' in key:
                    signal_data = mat_data[key].flatten()
                    break

            if signal_data is None:
                raise ValueError("未找到振动数据")

            # 截取合适长度的数据
            signal_length = min(20000, len(signal_data))
            signal_data = signal_data[:signal_length]
            fs = 12000

        # 执行VMD分解
        print("正在进行VMD分解...")
        imfs, omega = analyzer.vmd_decomposition(signal_data, K=6, alpha=2000)

        print(f"VMD分解完成！")
        print(f"- 原始信号长度: {len(signal_data)}")
        print(f"- IMF形状: {imfs.shape}")
        print(f"- 中心频率: {omega}")

        # 创建详细的VMD可视化图
        fig = plt.figure(figsize=(16, 12))

        # 创建子图布局
        gs = fig.add_gridspec(4, 2, hspace=0.3, wspace=0.3)

        # 时间轴
        t = np.arange(len(signal_data)) / fs

        # 1. 原始信号
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(t, signal_data, 'b-', linewidth=0.8)
        ax1.set_title('原始振动信号', fontsize=14, fontweight='bold')
        ax1.set_xlabel('时间 (s)')
        ax1.set_ylabel('幅值')
        ax1.grid(True, alpha=0.3)

        # 2-7. 各个VMD分量
        colors = ['red', 'green', 'orange', 'purple', 'brown', 'pink']

        for i in range(min(6, imfs.shape[1])):
            row = (i // 2) + 1
            col = i % 2

            ax = fig.add_subplot(gs[row, col])

            # VMD分量时域图
            ax.plot(t, imfs[:, i], color=colors[i], linewidth=0.8)
            ax.set_title(f'VMD分量 {i+1} (中心频率: {omega[i]:.3f})', fontsize=12)
            ax.set_xlabel('时间 (s)')
            ax.set_ylabel('幅值')
            ax.grid(True, alpha=0.3)

        plt.suptitle('VMD (变分模态分解) 结果展示', fontsize=16, fontweight='bold')
        plt.savefig('vmd_decomposition_detailed.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 创建VMD频域分析图
        fig2, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig2.suptitle('VMD分量频域特性分析', fontsize=16, fontweight='bold')

        # 计算频率
        freqs = np.fft.fftfreq(len(signal_data), 1/fs)
        positive_freqs = freqs[:len(freqs)//2]

        for i in range(min(6, imfs.shape[1])):
            row = i // 3
            col = i % 3

            if row < 2 and col < 3:
                ax = axes[row, col]

                # 计算该分量的频谱
                fft_imf = np.fft.fft(imfs[:, i])
                magnitude = np.abs(fft_imf)[:len(positive_freqs)]

                ax.semilogy(positive_freqs, magnitude, color=colors[i], linewidth=1.0)
                ax.axvline(x=omega[i]*fs/2, color='red', linestyle='--',
                          alpha=0.7, label=f'中心频率: {omega[i]*fs/2:.1f} Hz')
                ax.set_title(f'VMD分量 {i+1} 频谱')
                ax.set_xlabel('频率 (Hz)')
                ax.set_ylabel('幅值')
                ax.set_xlim(0, min(2000, fs/2))
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig('vmd_frequency_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

        # 创建VMD能量分布图
        fig3, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # 计算各分量的能量
        energies = []
        for i in range(imfs.shape[1]):
            energy = np.mean(imfs[:, i]**2)
            energies.append(energy)

        # 能量条形图
        bars = ax1.bar(range(1, len(energies)+1), energies,
                      color=colors[:len(energies)], alpha=0.7)
        ax1.set_title('VMD各分量能量分布')
        ax1.set_xlabel('VMD分量')
        ax1.set_ylabel('能量')
        ax1.grid(True, alpha=0.3)

        # 添加数值标签
        for bar, energy in zip(bars, energies):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(energies)*0.01,
                     f'{energy:.4f}', ha='center', va='bottom', fontsize=9)

        # 能量饼图
        ax2.pie(energies, labels=[f'分量{i+1}' for i in range(len(energies))],
               colors=colors[:len(energies)], autopct='%1.1f%%', startangle=90)
        ax2.set_title('VMD分量能量占比')

        plt.tight_layout()
        plt.savefig('vmd_energy_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("\nVMD可视化完成！生成了以下图片：")
        print("1. vmd_decomposition_detailed.png - VMD分解详细结果")
        print("2. vmd_frequency_analysis.png - VMD分量频域分析")
        print("3. vmd_energy_distribution.png - VMD能量分布图")

        return True

    except Exception as e:
        print(f"VMD可视化测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_vmd_visualization()
    if success:
        print("\n✓ VMD可视化测试成功！")
    else:
        print("\n✗ VMD可视化测试失败！")