#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为新生成的完整数据集创建4x4网格展示图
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

def create_complete_grid(data_dir, output_name, title_name, description):
    """为完整数据集创建4x4网格"""

    if not os.path.exists(data_dir):
        print(f"目录不存在: {data_dir}")
        return None

    npy_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    npy_files.sort()

    if len(npy_files) == 0:
        print(f"未找到NPY文件在: {data_dir}")
        return None

    print(f"\n处理 {title_name}")
    print(f"总文件数: {len(npy_files)}")

    selected_files = select_balanced_samples(npy_files, 16)
    print(f"最终选择: {len(selected_files)} 个文件")

    # 创建4x4网格
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    fig.suptitle(f'{title_name} - 16张代表性样本\n{description}',
                 fontsize=24, fontweight='bold', y=0.98)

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
            file_path = os.path.join(data_dir, filename)
            img_data = np.load(file_path)

            parts = filename.replace('.npy', '').split('_')
            label = parts[1] if len(parts) >= 2 else 'Unknown'
            index = parts[2] if len(parts) >= 3 else '0'

            # 根据数据类型选择不同的显示方式
            if 'snowflake' in data_dir.lower():
                im = ax.imshow(img_data, cmap='plasma', aspect='equal', origin='lower')
                ax.axis('off')
            elif 'time_frequency' in data_dir.lower():
                im = ax.imshow(img_data, cmap='jet', aspect='auto', origin='lower')
                ax.set_xlabel('时间', fontsize=10)
                ax.set_ylabel('频率', fontsize=10)
            else:
                im = ax.imshow(img_data, cmap='viridis', aspect='equal', origin='lower')
                ax.axis('off')

            title = f'{label_names.get(label, label)} #{index}\n形状: {img_data.shape}'
            ax.set_title(title, fontsize=12, fontweight='bold',
                        color=label_colors.get(label, 'black'), pad=10)

            data_range = f"范围: {img_data.min():.3f}~{img_data.max():.3f}"
            ax.text(0.02, 0.02, data_range, transform=ax.transAxes,
                   fontsize=9, verticalalignment='bottom',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            # 只在第一行添加颜色条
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

    # 保存到原始feature_images目录
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    output_path = os.path.join(base_dir, f"{output_name}.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"保存到: {output_path}")

    plt.show()
    return selected_files

def main():
    """创建完整数据集的网格展示图"""
    print("=== 创建完整数据集的4x4网格展示图 ===")

    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"

    complete_datasets = [
        (
            os.path.join(base_dir, "complete_improved_snowflake"),
            "complete_improved_snowflake_16_grid",
            "改进雪花图 (完整79张)",
            "基于扇形设计的极坐标特征可视化 - 完整数据集"
        ),
        (
            os.path.join(base_dir, "complete_time_frequency"),
            "complete_time_frequency_16_grid",
            "时频图 (完整79张)",
            "基于STFT的时间-频率分析 - 完整数据集"
        )
    ]

    results = {}

    for data_dir, output_name, title_name, description in complete_datasets:
        print(f"\n{'='*60}")
        print(f"正在处理: {title_name}")
        print(f"{'='*60}")

        selected_files = create_complete_grid(data_dir, output_name, title_name, description)
        if selected_files:
            results[output_name] = selected_files
            print(f"完成 {title_name}，生成了 {len(selected_files)} 张图像的网格")
        else:
            print(f"失败 {title_name}")

    print(f"\n完整数据集网格创建完成！")
    return results

if __name__ == "__main__":
    main()