#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进和补全雪花图与时频图
1. 补全到16张图像
2. 改进雪花图布局，使特征之间距离最大化
3. 优化可视化效果
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict
from scipy.io import loadmat
from scipy import signal
from sklearn.preprocessing import MinMaxScaler

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def generate_additional_time_frequency_images():
    """生成更多时频图以补全到16张"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"
    tf_dir = os.path.join(base_dir, "time_frequency")

    if not os.path.exists(tf_dir):
        os.makedirs(tf_dir)

    print("生成更多时频图以补全到16张...")

    # 检查现有文件数量
    existing_files = [f for f in os.listdir(tf_dir) if f.endswith('.npy')]
    current_count = len(existing_files)
    print(f"当前时频图数量: {current_count}")

    if current_count >= 16:
        print("时频图已经足够，无需补充")
        return existing_files[:16]

    target_count = 16
    needed_count = target_count - current_count

    print(f"需要补充 {needed_count} 张时频图")

    # 收集更多数据文件
    all_files = []
    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.endswith('.mat'):
                all_files.append(os.path.join(root, file))

    # 跳过已处理的文件，生成新的时频图
    sample_count = current_count
    files_processed = 0

    for file_path in all_files:
        if files_processed >= needed_count:
            break

        try:
            # 确定标签
            if 'OR' in file_path or 'OR' in os.path.basename(file_path):
                label = 'OR'
            elif 'IR' in file_path or 'IR' in os.path.basename(file_path):
                label = 'IR'
            elif 'B' in file_path and 'BA' not in file_path:
                label = 'B'
            elif 'Normal' in file_path or 'N' in file_path:
                label = 'N'
            else:
                continue

            # 检查是否已存在该类型的文件
            filename_to_check = f"stft_{label}_{sample_count:03d}.npy"
            if os.path.exists(os.path.join(tf_dir, filename_to_check)):
                sample_count += 1
                continue

            # 加载mat文件
            mat_data = loadmat(file_path)

            # 提取振动数据
            signal_data = None
            for key in mat_data.keys():
                if 'DE_time' in key or 'FE_time' in key:
                    signal_data = mat_data[key].flatten()
                    break

            if signal_data is not None:
                # 截取信号
                signal_length = min(8192, len(signal_data))
                signal_data = signal_data[:signal_length]

                # 生成时频图
                fs = 12000  # 采样频率
                f, t, Zxx = signal.stft(signal_data, fs, nperseg=256, noverlap=128)

                # 创建时频图
                plt.figure(figsize=(8, 6))
                plt.pcolormesh(t, f[:len(f)//4], np.abs(Zxx[:len(f)//4, :]),
                             shading='gouraud', cmap='jet')
                plt.colorbar(label='幅值')
                plt.title(f'时频图 - {os.path.basename(file_path)} ({label})')
                plt.xlabel('时间 (s)')
                plt.ylabel('频率 (Hz)')

                # 保存为图像文件
                filename = f"stft_{label}_{sample_count:03d}.png"
                save_path = os.path.join(tf_dir, filename)
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()

                # 同时保存为numpy数组
                img_array = np.abs(Zxx[:len(f)//4, :])
                np.save(save_path.replace('.png', '.npy'), img_array)

                sample_count += 1
                files_processed += 1
                print(f"生成时频图 {sample_count}: {filename} ({label})")

        except Exception as e:
            print(f"处理文件 {os.path.basename(file_path)} 失败: {e}")
            continue

    print(f"时频图补充完成，总共 {sample_count} 张")

    # 返回所有时频图文件
    all_tf_files = [f for f in os.listdir(tf_dir) if f.endswith('.npy')]
    return all_tf_files[:16]

def create_improved_snowflake_plot(features, labels, filename, save_path):
    """
    创建改进的雪花图，优化特征间距离
    """
    # 选择关键特征，确保特征间具有明显区别
    feature_names = [
        '均值', 'RMS', '峰度', '偏度', '波形因子', '脉冲因子',
        '频谱重心', '包络峰值', 'VMD能量1', 'VMD能量2', 'VMD能量3', 'VMD能量4',
        '故障特征1', '故障特征2', '故障特征3', '故障特征4'
    ]

    # 如果特征数量超过16个，选择最重要的16个
    if len(features) > 16:
        # 计算特征的方差，选择方差最大的特征
        feature_vars = np.var(features.reshape(1, -1), axis=0)
        top_indices = np.argsort(feature_vars)[-16:]
        features = features[top_indices]
        feature_names = [feature_names[i] if i < len(feature_names) else f'特征{i+1}'
                        for i in top_indices]

    # 标准化特征到[0, 1]范围
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features.reshape(-1, 1)).flatten()

    # 优化角度分布，使相似特征分开
    n_features = len(features_scaled)

    # 使用黄金角度来优化特征分布，减少视觉聚集
    golden_angle = np.pi * (3 - np.sqrt(5))  # 黄金角度
    angles = np.array([i * golden_angle for i in range(n_features)])

    # 将角度映射到[0, 2π]范围
    angles = angles % (2 * np.pi)

    # 按角度排序以获得更好的视觉效果
    sorted_indices = np.argsort(angles)
    angles = angles[sorted_indices]
    features_scaled = features_scaled[sorted_indices]
    feature_names = [feature_names[i] for i in sorted_indices]

    # 为了闭合图形，添加第一个点
    angles = np.concatenate([angles, [angles[0]]])
    features_scaled = np.concatenate([features_scaled, [features_scaled[0]]])

    # 创建极坐标图
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='polar')

    # 绘制雪花图
    line_color = '#2E86AB'  # 蓝色
    fill_color = '#A23B72'  # 紫红色

    # 主线条
    ax.plot(angles, features_scaled, 'o-', linewidth=3, markersize=8,
            color=line_color, markerfacecolor='white', markeredgecolor=line_color,
            markeredgewidth=2, alpha=0.8)

    # 填充区域
    ax.fill(angles, features_scaled, alpha=0.3, color=fill_color)

    # 添加网格线和特殊效果
    ax.set_ylim(0, 1)
    ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_rlabel_position(45)  # 径向标签位置

    # 设置特征标签
    ax.set_xticks(angles[:-1])
    shortened_names = [name[:8] + '...' if len(name) > 8 else name for name in feature_names[:-1]]
    ax.set_xticklabels(shortened_names, fontsize=11, fontweight='bold')

    # 美化网格
    ax.grid(True, alpha=0.3, linewidth=1)
    ax.set_facecolor('#f8f9fa')

    # 添加同心圆标签
    for r in [0.2, 0.4, 0.6, 0.8, 1.0]:
        ax.text(0, r, f'{r:.1f}', ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.1', facecolor='white', alpha=0.8),
                fontsize=9)

    # 设置标题
    title = f'改进雪花图 - {labels}'
    ax.set_title(title, pad=30, fontsize=16, fontweight='bold', color='#2C3E50')

    # 添加特征值统计信息
    stats_text = f'特征统计:\n最大值: {np.max(features_scaled[:-1]):.3f}\n最小值: {np.min(features_scaled[:-1]):.3f}\n平均值: {np.mean(features_scaled[:-1]):.3f}'
    plt.figtext(0.02, 0.02, stats_text, fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

    # 保存图像
    plt.savefig(save_path.replace('.npy', '.png'), dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    # 创建用于深度学习的2D数组
    img_size = 64
    img = np.zeros((img_size, img_size))
    center = img_size // 2

    # 将极坐标数据转换为笛卡尔坐标并绘制到图像上
    for i in range(len(angles)-1):
        # 转换为笛卡尔坐标
        x = center + features_scaled[i] * (center-5) * np.cos(angles[i])
        y = center + features_scaled[i] * (center-5) * np.sin(angles[i])

        # 在图像上绘制点和连线
        x_int, y_int = int(x), int(y)
        if 0 <= x_int < img_size and 0 <= y_int < img_size:
            # 绘制点
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    nx, ny = x_int + dx, y_int + dy
                    if 0 <= nx < img_size and 0 <= ny < img_size:
                        distance = np.sqrt(dx*dx + dy*dy)
                        if distance <= 2:
                            intensity = features_scaled[i] * (1 - distance/2)
                            img[ny, nx] = max(img[ny, nx], intensity)

    # 应用高斯滤波平滑
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(img, sigma=1.5)

    # 保存numpy数组
    np.save(save_path, img)

def generate_improved_snowflake_images():
    """生成改进的雪花图"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    csv_path = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\bearing_features.csv"

    # 读取特征数据
    import pandas as pd
    features_df = pd.read_csv(csv_path, encoding='utf-8-sig')

    # 创建改进的雪花图目录
    improved_snow_dir = os.path.join(base_dir, "improved_snowflake")
    if not os.path.exists(improved_snow_dir):
        os.makedirs(improved_snow_dir)

    print("生成改进的雪花图...")

    # 选择特征
    exclude_cols = ['filename', 'label', 'rpm', 'sampling_rate', 'bearing_type', 'signal_length']
    feature_cols = [col for col in features_df.columns if col not in exclude_cols]

    # 移除包含NaN的列
    valid_cols = []
    for col in feature_cols:
        if not features_df[col].isna().any():
            valid_cols.append(col)

    # 选择前16个最重要的特征
    selected_features = valid_cols[:16]

    print(f"选择了 {len(selected_features)} 个特征用于改进雪花图")

    # 标准化特征
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(features_df[selected_features])

    # 生成改进的雪花图
    sample_count = 0
    target_samples = 16

    # 均匀选择样本，确保包含所有标签
    label_groups = defaultdict(list)
    for idx, row in features_df.iterrows():
        label = row['label']
        label_groups[label].append(idx)

    selected_indices = []
    labels = list(label_groups.keys())
    samples_per_label = target_samples // len(labels)

    for label in labels:
        indices_for_label = label_groups[label]
        step = max(1, len(indices_for_label) // samples_per_label)
        selected_for_label = indices_for_label[::step][:samples_per_label]
        selected_indices.extend(selected_for_label)

    # 补足到16个
    while len(selected_indices) < target_samples:
        for label in labels:
            if len(selected_indices) >= target_samples:
                break
            remaining_indices = [idx for idx in label_groups[label] if idx not in selected_indices]
            if remaining_indices:
                selected_indices.append(remaining_indices[0])

    selected_indices = selected_indices[:target_samples]

    for i, idx in enumerate(selected_indices):
        row = features_df.iloc[idx]
        label = row['label']
        filename = row['filename']

        # 获取标准化后的特征值
        feature_values = scaled_data[idx]

        # 生成改进的雪花图
        save_filename = f"improved_snowflake_{label}_{i:03d}.npy"
        save_path = os.path.join(improved_snow_dir, save_filename)

        create_improved_snowflake_plot(feature_values, f"{label}_{filename}",
                                     save_filename, save_path)

        sample_count += 1
        if sample_count % 4 == 0:
            print(f"生成改进雪花图 {sample_count}/{target_samples}")

    print(f"改进雪花图生成完成，共 {sample_count} 张")
    return selected_indices

def create_complete_grids():
    """创建完整的16张图像网格"""
    print("=== 创建完整的时频图和改进雪花图网格 ===")

    # 1. 补全时频图
    tf_files = generate_additional_time_frequency_images()

    # 2. 生成改进的雪花图
    snow_indices = generate_improved_snowflake_images()

    # 3. 创建时频图网格（16张）
    create_time_frequency_grid(tf_files)

    # 4. 创建改进雪花图网格（16张）
    create_improved_snowflake_grid()

    print("所有网格创建完成！")

def create_time_frequency_grid(tf_files):
    """创建完整的时频图网格"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    tf_dir = os.path.join(base_dir, "time_frequency")

    # 获取16个文件
    selected_files = tf_files[:16]

    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    fig.suptitle('完整时频图 (STFT) - 16张样本', fontsize=24, fontweight='bold', y=0.98)

    for i, filename in enumerate(selected_files):
        if i >= 16:
            break

        row = i // 4
        col = i % 4
        ax = axes[row, col]

        try:
            file_path = os.path.join(tf_dir, filename)
            img_data = np.load(file_path)

            im = ax.imshow(img_data, cmap='jet', aspect='auto', origin='lower')

            # 从文件名提取信息
            parts = filename.replace('.npy', '').split('_')
            label = parts[1] if len(parts) >= 2 else 'Unknown'
            index = parts[2] if len(parts) >= 3 else '0'

            ax.set_title(f'{label} #{index}\n形状: {img_data.shape}', fontsize=12, fontweight='bold')
            ax.set_xlabel('时间', fontsize=10)
            ax.set_ylabel('频率', fontsize=10)

            if row == 0:
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=9)

        except Exception as e:
            ax.text(0.5, 0.5, f'加载失败\n{filename}', ha='center', va='center',
                   transform=ax.transAxes, fontsize=10, color='red')
            ax.axis('off')

    # 填充空白位置
    for i in range(len(selected_files), 16):
        row = i // 4
        col = i % 4
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, bottom=0.05)

    output_path = os.path.join(base_dir, "complete_time_frequency_16_grid.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"完整时频图网格保存到: {output_path}")
    plt.show()

def create_improved_snowflake_grid():
    """创建改进雪花图网格"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    snow_dir = os.path.join(base_dir, "improved_snowflake")

    npy_files = [f for f in os.listdir(snow_dir) if f.endswith('.npy')]
    npy_files.sort()

    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    fig.suptitle('改进雪花图 (优化特征间距) - 16张样本', fontsize=24, fontweight='bold', y=0.98)

    for i, filename in enumerate(npy_files[:16]):
        row = i // 4
        col = i % 4
        ax = axes[row, col]

        try:
            file_path = os.path.join(snow_dir, filename)
            img_data = np.load(file_path)

            im = ax.imshow(img_data, cmap='plasma', aspect='equal', origin='lower')

            # 从文件名提取信息
            parts = filename.replace('.npy', '').split('_')
            label = parts[2] if len(parts) >= 3 else 'Unknown'
            index = parts[3] if len(parts) >= 4 else '0'

            ax.set_title(f'{label} #{index}\n形状: {img_data.shape}', fontsize=12, fontweight='bold')
            ax.axis('off')

        except Exception as e:
            ax.text(0.5, 0.5, f'加载失败\n{filename}', ha='center', va='center',
                   transform=ax.transAxes, fontsize=10, color='red')
            ax.axis('off')

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, bottom=0.05)

    output_path = os.path.join(base_dir, "improved_snowflake_16_grid.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"改进雪花图网格保存到: {output_path}")
    plt.show()

def main():
    """主函数"""
    print("=== 补全和改进时频图与雪花图 ===")
    print("1. 补全时频图到16张")
    print("2. 创建改进的雪花图（优化特征间距）")
    print("3. 生成完整的4x4网格展示图")
    print("=" * 50)

    create_complete_grids()

    print("\n✓ 所有图像补全和改进完成！")
    print("生成文件:")
    print("- complete_time_frequency_16_grid.png (完整时频图网格)")
    print("- improved_snowflake_16_grid.png (改进雪花图网格)")

if __name__ == "__main__":
    main()