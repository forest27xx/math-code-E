#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从每个图像类型中选出16张最具代表性的图像进行展示
确保包含所有故障类型的数据
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict
import random

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def select_balanced_samples(npy_files, target_count=16):
    """
    从文件列表中选择平衡的样本
    确保包含所有故障类型
    """
    # 按标签分组
    label_groups = defaultdict(list)
    for npy_file in npy_files:
        parts = npy_file.replace('.npy', '').split('_')
        if len(parts) >= 2:
            label = parts[1]  # B, IR, OR, N
            label_groups[label].append(npy_file)

    selected_files = []
    labels = list(label_groups.keys())

    print(f"  可用标签: {labels}")

    if len(labels) == 0:
        # 如果没有标签信息，随机选择
        selected_files = npy_files[:target_count]
    else:
        # 计算每个标签应该选择多少个样本
        samples_per_label = target_count // len(labels)
        remaining_samples = target_count % len(labels)

        print(f"  每个标签选择: {samples_per_label} 个样本")

        for i, label in enumerate(labels):
            files_for_label = label_groups[label]

            # 为前几个标签分配额外的样本
            count_for_this_label = samples_per_label
            if i < remaining_samples:
                count_for_this_label += 1

            # 从该标签中选择样本
            count_to_select = min(count_for_this_label, len(files_for_label))

            if count_to_select > 0:
                # 均匀分布选择
                if len(files_for_label) >= count_to_select:
                    step = len(files_for_label) // count_to_select
                    indices = [i * step for i in range(count_to_select)]
                    selected_for_label = [files_for_label[idx] for idx in indices]
                else:
                    selected_for_label = files_for_label

                selected_files.extend(selected_for_label)
                print(f"  {label}: 选择了 {len(selected_for_label)} 个样本")

    return selected_files[:target_count]

def create_image_grid_for_type(img_type, output_name):
    """为指定类型创建4x4图像网格"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    type_dir = os.path.join(base_dir, img_type)

    if not os.path.exists(type_dir):
        print(f"目录不存在: {type_dir}")
        return None

    # 获取所有NPY文件
    npy_files = [f for f in os.listdir(type_dir) if f.endswith('.npy')]
    npy_files.sort()  # 按文件名排序

    if len(npy_files) == 0:
        print(f"未找到NPY文件在: {type_dir}")
        return None

    print(f"\n=== 处理 {img_type} ===")
    print(f"总文件数: {len(npy_files)}")

    # 选择16个代表性样本
    selected_files = select_balanced_samples(npy_files, 16)

    print(f"最终选择: {len(selected_files)} 个文件")

    # 创建4x4网格
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))

    # 类型名称映射
    type_names = {
        'time_frequency': '时频图 (STFT)',
        'snowflake': '雪花图 (Radar)',
        'feature_matrix': '特征矩阵图',
        'circular_features': '圆形特征分布图'
    }

    fig.suptitle(f'{type_names.get(img_type, img_type)} - 16张代表性样本',
                 fontsize=24, fontweight='bold', y=0.98)

    # 标签颜色映射
    label_colors = {
        'B': '#FF6B6B',    # 红色 - 滚动体故障
        'IR': '#4ECDC4',   # 青色 - 内圈故障
        'OR': '#45B7D1',   # 蓝色 - 外圈故障
        'N': '#96CEB4'     # 绿色 - 正常状态
    }

    label_names = {
        'B': '滚动体故障',
        'IR': '内圈故障',
        'OR': '外圈故障',
        'N': '正常状态'
    }

    for i, filename in enumerate(selected_files):
        if i >= 16:
            break

        row = i // 4
        col = i % 4
        ax = axes[row, col]

        try:
            # 加载图像数据
            file_path = os.path.join(type_dir, filename)
            img_data = np.load(file_path)

            # 从文件名提取标签
            parts = filename.replace('.npy', '').split('_')
            label = parts[1] if len(parts) >= 2 else 'Unknown'
            index = parts[2] if len(parts) >= 3 else '0'

            # 根据图像类型选择合适的显示方式
            if img_type == 'time_frequency':
                im = ax.imshow(img_data, cmap='jet', aspect='auto', origin='lower')
                ax.set_xlabel('时间', fontsize=10)
                ax.set_ylabel('频率', fontsize=10)
            elif img_type == 'snowflake':
                im = ax.imshow(img_data, cmap='plasma', aspect='equal', origin='lower')
                ax.axis('off')  # 雪花图通常不需要坐标轴
            elif img_type == 'feature_matrix':
                im = ax.imshow(img_data, cmap='viridis', aspect='equal', origin='lower')
                ax.set_xlabel('特征列', fontsize=10)
                ax.set_ylabel('特征行', fontsize=10)
            else:  # circular_features
                im = ax.imshow(img_data, cmap='plasma', aspect='equal', origin='lower')
                ax.axis('off')

            # 设置标题
            title = f'{label_names.get(label, label)} #{index}\n形状: {img_data.shape}'
            ax.set_title(title, fontsize=12, fontweight='bold',
                        color=label_colors.get(label, 'black'), pad=10)

            # 添加数据范围信息
            data_range = f"范围: {img_data.min():.3f}~{img_data.max():.3f}"
            ax.text(0.02, 0.02, data_range, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            # 为第一行添加颜色条
            if row == 0:
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=9)

        except Exception as e:
            # 如果加载失败，显示错误信息
            ax.text(0.5, 0.5, f'加载失败\n{filename}\n{str(e)[:30]}...',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, color='red')
            ax.set_title(f'加载失败', fontsize=12, color='red')
            ax.axis('off')

    # 填充空白位置
    for i in range(len(selected_files), 16):
        row = i // 4
        col = i % 4
        axes[row, col].axis('off')

    # 添加图例
    legend_elements = []
    for label, color in label_colors.items():
        if label in [f.split('_')[1] for f in selected_files if len(f.split('_')) >= 2]:
            legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.7,
                                               label=label_names.get(label, label)))

    if legend_elements:
        fig.legend(handles=legend_elements, loc='lower center', ncol=len(legend_elements),
                  fontsize=14, bbox_to_anchor=(0.5, 0.02))

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, bottom=0.08)

    # 保存图像
    output_path = os.path.join(base_dir, f"{output_name}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"保存到: {output_path}")

    plt.show()
    return selected_files

def create_all_type_grids():
    """为所有类型创建图像网格"""
    print("=== 为每个图像类型创建16张代表性样本的4x4网格 ===")

    image_types = [
        ('time_frequency', 'time_frequency_16_grid'),
        ('snowflake', 'snowflake_16_grid'),
        ('feature_matrix', 'feature_matrix_16_grid'),
        ('circular_features', 'circular_features_16_grid')
    ]

    results = {}

    for img_type, output_name in image_types:
        print(f"\n{'='*50}")
        print(f"正在处理: {img_type}")
        print(f"{'='*50}")

        selected_files = create_image_grid_for_type(img_type, output_name)
        if selected_files:
            results[img_type] = selected_files
            print(f"✓ {img_type} 完成，生成了 {len(selected_files)} 张图像的网格")
        else:
            print(f"✗ {img_type} 失败")

    return results

def create_summary_report(results):
    """创建总结报告"""
    print(f"\n{'='*60}")
    print("=== 图像网格创建总结报告 ===")
    print(f"{'='*60}")

    total_images = 0
    for img_type, selected_files in results.items():
        print(f"\n{img_type}:")
        print(f"  生成图像数: {len(selected_files)}")

        # 统计标签分布
        label_count = defaultdict(int)
        for filename in selected_files:
            parts = filename.replace('.npy', '').split('_')
            if len(parts) >= 2:
                label = parts[1]
                label_count[label] += 1

        print(f"  标签分布:")
        label_names = {'B': '滚动体故障', 'IR': '内圈故障', 'OR': '外圈故障', 'N': '正常状态'}
        for label, count in label_count.items():
            label_name = label_names.get(label, label)
            print(f"    {label} ({label_name}): {count} 张")

        total_images += len(selected_files)

    print(f"\n总计生成: {len(results)} 个图像网格，包含 {total_images} 张独立图像")
    print(f"每个网格都是 4×4 布局，展示该类型最具代表性的样本")

    # 保存文件位置
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    print(f"\n生成的文件:")
    for img_type, _ in results.items():
        type_names = {
            'time_frequency': 'time_frequency_16_grid.png',
            'snowflake': 'snowflake_16_grid.png',
            'feature_matrix': 'feature_matrix_16_grid.png',
            'circular_features': 'circular_features_16_grid.png'
        }
        filename = type_names.get(img_type, f"{img_type}_16_grid.png")
        print(f"  {filename}")

def main():
    """主函数"""
    print("=== 创建每个类型的16张代表性图像网格 ===")
    print("将从每个图像类型中选择16张最具代表性的样本")
    print("确保包含所有可用的故障类型数据\n")

    # 创建所有类型的图像网格
    results = create_all_type_grids()

    # 创建总结报告
    create_summary_report(results)

    print(f"\n✓ 所有图像网格创建完成！")
    print(f"每个类型都有一个独立的4×4网格展示图")

if __name__ == "__main__":
    main()