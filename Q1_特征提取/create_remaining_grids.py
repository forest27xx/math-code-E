#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完成剩余类型的16张图像网格创建
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def select_balanced_samples(npy_files, target_count=16):
    """从文件列表中选择平衡的样本"""
    label_groups = defaultdict(list)
    for npy_file in npy_files:
        parts = npy_file.replace('.npy', '').split('_')
        if len(parts) >= 2:
            label = parts[1]
            label_groups[label].append(npy_file)

    selected_files = []
    labels = list(label_groups.keys())

    print(f"  可用标签: {labels}")

    if len(labels) == 0:
        selected_files = npy_files[:target_count]
    else:
        samples_per_label = target_count // len(labels)
        remaining_samples = target_count % len(labels)

        for i, label in enumerate(labels):
            files_for_label = label_groups[label]
            count_for_this_label = samples_per_label
            if i < remaining_samples:
                count_for_this_label += 1

            count_to_select = min(count_for_this_label, len(files_for_label))

            if count_to_select > 0:
                if len(files_for_label) >= count_to_select:
                    step = max(1, len(files_for_label) // count_to_select)
                    indices = [i * step for i in range(count_to_select)]
                    selected_for_label = [files_for_label[idx] for idx in indices[:count_to_select]]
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

    npy_files = [f for f in os.listdir(type_dir) if f.endswith('.npy')]
    npy_files.sort()

    if len(npy_files) == 0:
        print(f"未找到NPY文件在: {type_dir}")
        return None

    print(f"\n处理 {img_type}")
    print(f"总文件数: {len(npy_files)}")

    selected_files = select_balanced_samples(npy_files, 16)
    print(f"最终选择: {len(selected_files)} 个文件")

    # 创建4x4网格
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))

    type_names = {
        'snowflake': '雪花图 (Radar Chart)',
        'feature_matrix': '特征矩阵图 (Feature Matrix)',
        'circular_features': '圆形特征分布图 (Circular Features)'
    }

    fig.suptitle(f'{type_names.get(img_type, img_type)} - 16张代表性样本',
                 fontsize=24, fontweight='bold', y=0.98)

    label_colors = {
        'B': '#FF6B6B',
        'IR': '#4ECDC4',
        'OR': '#45B7D1',
        'N': '#96CEB4'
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
            file_path = os.path.join(type_dir, filename)
            img_data = np.load(file_path)

            parts = filename.replace('.npy', '').split('_')
            label = parts[1] if len(parts) >= 2 else 'Unknown'
            index = parts[2] if len(parts) >= 3 else '0'

            if img_type == 'snowflake':
                im = ax.imshow(img_data, cmap='plasma', aspect='equal', origin='lower')
                ax.axis('off')
            elif img_type == 'feature_matrix':
                im = ax.imshow(img_data, cmap='viridis', aspect='equal', origin='lower')
                ax.set_xlabel('特征列', fontsize=10)
                ax.set_ylabel('特征行', fontsize=10)
            else:  # circular_features
                im = ax.imshow(img_data, cmap='plasma', aspect='equal', origin='lower')
                ax.axis('off')

            title = f'{label_names.get(label, label)} #{index}\n形状: {img_data.shape}'
            ax.set_title(title, fontsize=12, fontweight='bold',
                        color=label_colors.get(label, 'black'), pad=10)

            data_range = f"范围: {img_data.min():.3f}~{img_data.max():.3f}"
            ax.text(0.02, 0.02, data_range, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            if row == 0:
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=9)

        except Exception as e:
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
    used_labels = set()
    for filename in selected_files:
        parts = filename.replace('.npy', '').split('_')
        if len(parts) >= 2:
            used_labels.add(parts[1])

    for label in used_labels:
        if label in label_colors:
            legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=label_colors[label], alpha=0.7,
                                               label=label_names.get(label, label)))

    if legend_elements:
        fig.legend(handles=legend_elements, loc='lower center', ncol=len(legend_elements),
                  fontsize=14, bbox_to_anchor=(0.5, 0.02))

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, bottom=0.08)

    output_path = os.path.join(base_dir, f"{output_name}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"保存到: {output_path}")

    plt.show()
    return selected_files

def main():
    """创建剩余的图像网格"""
    print("=== 创建剩余类型的16张图像网格 ===")

    remaining_types = [
        ('snowflake', 'snowflake_16_grid'),
        ('feature_matrix', 'feature_matrix_16_grid'),
        ('circular_features', 'circular_features_16_grid')
    ]

    results = {}

    for img_type, output_name in remaining_types:
        print(f"\n{'='*50}")
        print(f"正在处理: {img_type}")
        print(f"{'='*50}")

        selected_files = create_image_grid_for_type(img_type, output_name)
        if selected_files:
            results[img_type] = selected_files
            print(f"完成 {img_type}，生成了 {len(selected_files)} 张图像的网格")
        else:
            print(f"失败 {img_type}")

    print(f"\n所有剩余图像网格创建完成！")
    return results

if __name__ == "__main__":
    main()