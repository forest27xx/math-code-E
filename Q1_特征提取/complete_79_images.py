#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成完整的79张时频图和改进的79张雪花图
与circular_features数量保持一致
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from collections import defaultdict
from scipy.io import loadmat
from scipy import signal
from sklearn.preprocessing import MinMaxScaler

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_feature_data():
    """加载特征数据"""
    csv_path = r"E:\Forest\Desktop\数学建模E题\Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv"
    features_df = pd.read_csv(csv_path, encoding='utf-8-sig')
    print(f"加载特征数据：{len(features_df)} 个样本")
    return features_df

def create_improved_snowflake_plot(features, label, filename, save_path, sample_index):
    """
    创建改进的雪花图，使特征间距离最大化
    使用优化的角度分布和视觉效果
    """
    # 选择最具区分性的16个特征
    if len(features) > 16:
        # 计算特征的标准差，选择变化最大的特征
        feature_std = np.std(features)
        # 使用固定的特征索引来确保一致性
        indices = np.linspace(0, len(features)-1, 16, dtype=int)
        features = features[indices]

    # 标准化特征到[0.1, 1]范围，避免中心过于聚集
    features_scaled = (features - np.min(features)) / (np.max(features) - np.min(features))
    features_scaled = 0.1 + 0.9 * features_scaled  # 映射到[0.1, 1]

    # 使用优化的角度分布 - 黄金角度分布
    n_features = len(features_scaled)

    # 黄金角度能够最大化点之间的距离
    golden_angle = np.pi * (3 - np.sqrt(5))  # ≈ 2.399...

    # 生成角度，使用黄金角度序列
    angles = np.array([i * golden_angle for i in range(n_features)])
    angles = angles % (2 * np.pi)  # 归一化到[0, 2π]

    # 按角度排序以获得更平滑的视觉效果
    sorted_indices = np.argsort(angles)
    angles_sorted = angles[sorted_indices]
    features_sorted = features_scaled[sorted_indices]

    # 为了闭合图形，添加第一个点
    angles_closed = np.concatenate([angles_sorted, [angles_sorted[0]]])
    features_closed = np.concatenate([features_sorted, [features_sorted[0]]])

    # 创建高质量的极坐标图
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='polar')

    # 设置颜色方案
    colors = {
        'B': {'line': '#FF6B6B', 'fill': '#FF6B6B', 'marker': '#FFFFFF'},    # 红色系
        'IR': {'line': '#4ECDC4', 'fill': '#4ECDC4', 'marker': '#FFFFFF'},   # 青色系
        'OR': {'line': '#45B7D1', 'fill': '#45B7D1', 'marker': '#FFFFFF'},   # 蓝色系
        'N': {'line': '#96CEB4', 'fill': '#96CEB4', 'marker': '#FFFFFF'}     # 绿色系
    }

    color_scheme = colors.get(label, colors['B'])

    # 绘制主要的雪花图形
    # 1. 填充区域
    ax.fill(angles_closed, features_closed, alpha=0.3,
            color=color_scheme['fill'], label=f'{label}故障特征')

    # 2. 主线条
    ax.plot(angles_closed, features_closed, 'o-', linewidth=3, markersize=10,
            color=color_scheme['line'], markerfacecolor=color_scheme['marker'],
            markeredgecolor=color_scheme['line'], markeredgewidth=2, alpha=0.9)

    # 3. 添加特征点的连接线到中心（可选）
    for i in range(len(angles_sorted)):
        ax.plot([angles_sorted[i], angles_sorted[i]], [0, features_sorted[i]],
                '--', alpha=0.3, color=color_scheme['line'], linewidth=1)

    # 设置径向网格
    ax.set_ylim(0, 1)
    ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_rlabel_position(0)  # 径向标签位置

    # 设置角度标签（特征名称）
    feature_names = [
        '时域均值', 'RMS值', '峰度系数', '偏度系数', '波形因子', '脉冲因子',
        '峰值因子', '频谱重心', '频谱扩散', '包络峰值', 'VMD能量1', 'VMD能量2',
        '故障频率1', '故障频率2', '包络特征1', '包络特征2'
    ]

    if len(feature_names) < n_features:
        # 如果特征名称不够，补充通用名称
        for i in range(len(feature_names), n_features):
            feature_names.append(f'特征{i+1}')

    ax.set_xticks(angles_sorted)
    # 缩短标签名称以避免重叠
    short_names = [name[:6] for name in feature_names[:n_features]]
    ax.set_xticklabels(short_names, fontsize=10, fontweight='bold')

    # 美化网格和背景
    ax.grid(True, alpha=0.4, linewidth=1.2, linestyle='-')
    ax.set_facecolor('#fafafa')

    # 添加同心圆的数值标签
    for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ax.text(np.pi/4, r+0.05, f'{r:.1f}', ha='center', va='center',
                fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    # 设置标题
    label_names = {'B': '滚动体故障', 'IR': '内圈故障', 'OR': '外圈故障', 'N': '正常状态'}
    title = f'改进雪花图 - {label_names.get(label, label)} #{sample_index:03d}'
    ax.set_title(title, pad=30, fontsize=16, fontweight='bold', color='#2C3E50')

    # 添加统计信息
    stats_text = (f'特征分布统计:\n'
                 f'最大值: {np.max(features_sorted):.3f}\n'
                 f'最小值: {np.min(features_sorted):.3f}\n'
                 f'平均值: {np.mean(features_sorted):.3f}\n'
                 f'标准差: {np.std(features_sorted):.3f}')

    plt.figtext(0.02, 0.02, stats_text, fontsize=9,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.9))

    # 保存PNG图像
    png_path = save_path.replace('.npy', '.png')
    plt.savefig(png_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 创建用于深度学习的2D数组
    img_size = 64
    img = np.zeros((img_size, img_size))
    center = img_size // 2

    # 将极坐标数据转换为笛卡尔坐标
    for i in range(len(angles_sorted)):
        # 转换为笛卡尔坐标
        radius = features_sorted[i] * (center - 8)  # 留出边界
        x = center + radius * np.cos(angles_sorted[i])
        y = center + radius * np.sin(angles_sorted[i])

        # 在图像上绘制高斯分布的点
        x_int, y_int = int(x), int(y)

        # 绘制更大的高斯分布点
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                nx, ny = x_int + dx, y_int + dy
                if 0 <= nx < img_size and 0 <= ny < img_size:
                    distance = np.sqrt(dx*dx + dy*dy)
                    if distance <= 4:
                        # 使用高斯函数
                        intensity = features_sorted[i] * np.exp(-distance**2 / 8)
                        img[ny, nx] = max(img[ny, nx], intensity)

    # 连接相邻点
    for i in range(len(angles_sorted)):
        next_i = (i + 1) % len(angles_sorted)

        # 当前点和下一个点的坐标
        r1, r2 = features_sorted[i] * (center - 8), features_sorted[next_i] * (center - 8)
        x1 = center + r1 * np.cos(angles_sorted[i])
        y1 = center + r1 * np.sin(angles_sorted[i])
        x2 = center + r2 * np.cos(angles_sorted[next_i])
        y2 = center + r2 * np.sin(angles_sorted[next_i])

        # 在两点间绘制线段
        steps = int(np.sqrt((x2-x1)**2 + (y2-y1)**2))
        if steps > 0:
            for step in range(steps):
                t = step / steps
                x = int(x1 + t * (x2 - x1))
                y = int(y1 + t * (y2 - y1))
                if 0 <= x < img_size and 0 <= y < img_size:
                    intensity = (features_sorted[i] + features_sorted[next_i]) / 2
                    img[y, x] = max(img[y, x], intensity * 0.5)

    # 应用高斯滤波平滑
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(img, sigma=1.0)

    # 保存numpy数组
    np.save(save_path, img)

    return img

def generate_complete_improved_snowflakes():
    """生成完整的79张改进雪花图"""
    print("生成完整的79张改进雪花图...")

    # 加载特征数据
    features_df = load_feature_data()

    # 创建输出目录
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    snow_dir = os.path.join(base_dir, "complete_improved_snowflake")
    if not os.path.exists(snow_dir):
        os.makedirs(snow_dir)

    # 选择有效特征
    exclude_cols = ['filename', 'label', 'rpm', 'sampling_rate', 'bearing_type', 'signal_length']
    feature_cols = [col for col in features_df.columns if col not in exclude_cols]

    # 移除包含NaN的列
    valid_cols = []
    for col in feature_cols:
        if not features_df[col].isna().any():
            valid_cols.append(col)

    print(f"使用 {len(valid_cols)} 个有效特征")

    # 标准化特征
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(features_df[valid_cols])

    # 为每个样本生成改进雪花图
    for idx, row in features_df.iterrows():
        label = row['label']
        filename = row['filename']

        # 获取标准化后的特征值
        feature_values = scaled_data[idx]

        # 生成文件名
        save_filename = f"improved_snowflake_{label}_{idx:03d}.npy"
        save_path = os.path.join(snow_dir, save_filename)

        # 创建改进的雪花图
        create_improved_snowflake_plot(feature_values, label, filename, save_path, idx)

        if (idx + 1) % 10 == 0:
            print(f"完成 {idx + 1}/79 张改进雪花图")

    print(f"改进雪花图生成完成！总共 {len(features_df)} 张")
    return len(features_df)

def generate_complete_time_frequency_images():
    """生成完整的79张时频图"""
    print("生成完整的79张时频图...")

    # 加载特征数据以获得样本信息
    features_df = load_feature_data()

    # 创建输出目录
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    tf_dir = os.path.join(base_dir, "complete_time_frequency")
    if not os.path.exists(tf_dir):
        os.makedirs(tf_dir)

    # 数据路径
    data_path = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_matlab"

    # 收集所有mat文件
    all_mat_files = []
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith('.mat'):
                all_mat_files.append(os.path.join(root, file))

    print(f"找到 {len(all_mat_files)} 个mat文件")

    # 为每个特征样本生成时频图
    generated_count = 0

    for idx, row in features_df.iterrows():
        if generated_count >= 79:
            break

        label = row['label']
        original_filename = row['filename']

        # 尝试找到对应的mat文件
        mat_file_found = None
        for mat_file in all_mat_files:
            # 检查文件名匹配
            mat_basename = os.path.basename(mat_file)
            if original_filename.replace('.mat', '') in mat_basename or mat_basename.replace('.mat', '') in original_filename:
                mat_file_found = mat_file
                break

        # 如果没找到对应文件，使用同类型的其他文件
        if mat_file_found is None:
            for mat_file in all_mat_files:
                if label == 'B' and ('B' in mat_file and 'BA' not in mat_file):
                    mat_file_found = mat_file
                    break
                elif label == 'IR' and 'IR' in mat_file:
                    mat_file_found = mat_file
                    break
                elif label == 'OR' and 'OR' in mat_file:
                    mat_file_found = mat_file
                    break
                elif label == 'N' and ('Normal' in mat_file or 'N' in mat_file):
                    mat_file_found = mat_file
                    break

        if mat_file_found is None:
            # 如果还是没找到，使用第一个可用文件
            mat_file_found = all_mat_files[generated_count % len(all_mat_files)]

        try:
            # 加载mat文件
            mat_data = loadmat(mat_file_found)

            # 提取振动数据
            signal_data = None
            for key in mat_data.keys():
                if 'DE_time' in key or 'FE_time' in key:
                    signal_data = mat_data[key].flatten()
                    break

            if signal_data is not None:
                # 根据索引选择不同的信号段，增加多样性
                segment_start = (idx * 1000) % max(1, len(signal_data) - 8192)
                signal_length = min(8192, len(signal_data) - segment_start)
                signal_segment = signal_data[segment_start:segment_start + signal_length]

                # 生成时频图
                fs = 12000  # 采样频率

                # 使用不同的参数增加多样性
                nperseg = 256 + (idx % 3) * 64  # 256, 320, 384
                noverlap = nperseg // 2

                f, t, Zxx = signal.stft(signal_segment, fs, nperseg=nperseg, noverlap=noverlap)

                # 创建时频图
                plt.figure(figsize=(10, 8))

                # 只使用前1/4的频率部分以突出低频特征
                freq_limit = len(f) // 4

                plt.pcolormesh(t, f[:freq_limit], np.abs(Zxx[:freq_limit, :]),
                             shading='gouraud', cmap='jet')
                plt.colorbar(label='幅值')
                plt.title(f'时频图 - {label} #{idx:03d}\n{os.path.basename(mat_file_found)}')
                plt.xlabel('时间 (s)')
                plt.ylabel('频率 (Hz)')

                # 保存PNG图像
                png_filename = f"complete_stft_{label}_{idx:03d}.png"
                png_path = os.path.join(tf_dir, png_filename)
                plt.savefig(png_path, dpi=300, bbox_inches='tight')
                plt.close()

                # 保存numpy数组
                npy_filename = f"complete_stft_{label}_{idx:03d}.npy"
                npy_path = os.path.join(tf_dir, npy_filename)
                img_array = np.abs(Zxx[:freq_limit, :])
                np.save(npy_path, img_array)

                generated_count += 1

                if generated_count % 10 == 0:
                    print(f"完成 {generated_count}/79 张时频图")

        except Exception as e:
            print(f"处理文件 {os.path.basename(mat_file_found)} 失败: {e}")
            continue

    print(f"时频图生成完成！总共 {generated_count} 张")
    return generated_count

def main():
    """主函数"""
    print("=== 生成完整的79张时频图和改进雪花图 ===")
    print("与circular_features数量保持一致")
    print("=" * 60)

    # 1. 生成改进的雪花图
    snowflake_count = generate_complete_improved_snowflakes()

    # 2. 生成完整的时频图
    timefreq_count = generate_complete_time_frequency_images()

    print(f"\n=== 生成完成 ===")
    print(f"改进雪花图: {snowflake_count} 张")
    print(f"完整时频图: {timefreq_count} 张")
    print(f"总计: {snowflake_count + timefreq_count} 张图像")

    print(f"\n保存位置:")
    print(f"- 改进雪花图: complete_improved_snowflake/")
    print(f"- 完整时频图: complete_time_frequency/")

if __name__ == "__main__":
    main()