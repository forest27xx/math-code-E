#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试包含VMD图表的完整分析
"""

import numpy as np
import matplotlib.pyplot as plt
from Q1_claude_改进 import VMDKPCABearingAnalyzer
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def test_complete_analysis_with_vmd():
    """测试包含VMD的完整分析（限制数据量）"""
    print("=== 测试完整VMD-KPCA分析系统 ===")

    # 设置数据路径
    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"

    if not os.path.exists(data_path):
        print(f"数据路径不存在: {data_path}")
        return False

    try:
        # 创建分析器
        analyzer = VMDKPCABearingAnalyzer(data_path)

        # 运行限制版本的完整分析
        print("开始有限数据量的完整分析...")

        # 手动加载少量数据进行测试
        mat_files = []
        for root, dirs, files in os.walk(data_path):
            for file in files:
                if file.endswith('.mat'):
                    mat_files.append(os.path.join(root, file))
                    if len(mat_files) >= 2:  # 只加载2个文件
                        break
            if len(mat_files) >= 2:
                break

        if len(mat_files) == 0:
            print("未找到.mat文件")
            return False

        # 手动处理少量文件
        from scipy.io import loadmat

        processed_count = 0
        for file_path in mat_files[:2]:
            try:
                print(f"处理文件: {os.path.basename(file_path)}")

                # 加载文件
                mat_data = loadmat(file_path)

                # 提取信号数据
                signal_data = None
                for key in mat_data.keys():
                    if 'DE_time' in key or 'FE_time' in key:
                        signal_data = mat_data[key].flatten()
                        break

                if signal_data is not None:
                    # 截取较小的信号长度
                    signal_length = min(15000, len(signal_data))
                    signal_data = signal_data[:signal_length]

                    # 确定标签
                    if 'OR' in file_path or 'OR' in os.path.basename(file_path):
                        label = 'OR'
                    elif 'IR' in file_path or 'IR' in os.path.basename(file_path):
                        label = 'IR'
                    elif 'B' in file_path or ('B' in os.path.basename(file_path) and 'BA' not in file_path):
                        label = 'B'
                    else:
                        label = 'N'

                    # 保存到analyzer
                    fs = 12000
                    rpm = 1797
                    filename = os.path.basename(file_path)

                    analyzer.raw_signals[filename] = {
                        'signal': signal_data,
                        'fs': fs,
                        'label': label,
                        'rpm': rpm
                    }

                    processed_count += 1

            except Exception as e:
                print(f"处理文件失败: {e}")
                continue

        if processed_count == 0:
            print("没有成功处理任何文件")
            return False

        # 现在运行VMD详细分析
        print("\n运行VMD详细分析...")
        analyzer.plot_vmd_detailed_analysis()

        print("\n测试完成！")
        print(f"- 处理了 {processed_count} 个文件")
        print("- 生成了VMD详细分析图表")

        # 检查生成的文件
        vmd_files = [
            f'{analyzer.results_dir}/vmd_decomposition_detailed.png',
            f'{analyzer.results_dir}/vmd_frequency_analysis.png',
            f'{analyzer.results_dir}/vmd_energy_distribution.png'
        ]

        print("\n生成的VMD图表文件:")
        for vmd_file in vmd_files:
            if os.path.exists(vmd_file):
                size = os.path.getsize(vmd_file)
                print(f"✓ {os.path.basename(vmd_file)} ({size//1024}KB)")
            else:
                print(f"✗ {os.path.basename(vmd_file)} (未生成)")

        return True

    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_complete_analysis_with_vmd()
    if success:
        print("\n✓ 包含VMD的完整分析测试成功！")
    else:
        print("\n✗ 测试失败！")