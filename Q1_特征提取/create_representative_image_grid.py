#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
选择最具代表性的16张图像，组合成一张综合展示图
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from collections import defaultdict
import random

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_representative_images():
    """加载最具代表性的16张图像"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"

    # 定义要选择的图像类型和数量
    selection_plan = {
        'time_frequency': 4,    # 时频图：4张
        'snowflake': 4,         # 雪花图：4张
        'feature_matrix': 4,    # 特征矩阵：4张
        'circular_features': 4  # 圆形特征：4张
    }

    selected_images = []
    image_info = []

    for img_type, count in selection_plan.items():
        type_dir = os.path.join(base_dir, img_type)

        if not os.path.exists(type_dir):
            print(f"目录不存在: {type_dir}")
            continue

        # 获取该类型的所有NPY文件
        npy_files = [f for f in os.listdir(type_dir) if f.endswith('.npy')]

        if len(npy_files) == 0:
            print(f"未找到NPY文件在: {type_dir}")
            continue

        # 按标签分组
        label_groups = defaultdict(list)
        for npy_file in npy_files:
            # 从文件名提取标签
            parts = npy_file.replace('.npy', '').split('_')
            if len(parts) >= 2:
                label = parts[1]  # B, IR, OR, N
                label_groups[label].append(npy_file)

        # 从每个标签中选择代表性样本
        selected_for_type = []
        labels = list(label_groups.keys())

        if img_type == 'time_frequency':
            # 时频图：选择前4个
            for i, npy_file in enumerate(npy_files[:count]):
                file_path = os.path.join(type_dir, npy_file)
                selected_for_type.append((file_path, npy_file, img_type))

        elif img_type == 'snowflake':
            # 雪花图：每个标签选1-2个
            for label in labels:
                files_for_label = label_groups[label]
                if len(selected_for_type) < count:
                    # 选择该标签的第一个和中间一个
                    indices = [0]
                    if len(files_for_label) > 1 and len(selected_for_type) < count - 1:
                        indices.append(len(files_for_label) // 2)

                    for idx in indices:
                        if len(selected_for_type) < count and idx < len(files_for_label):
                            npy_file = files_for_label[idx]
                            file_path = os.path.join(type_dir, npy_file)
                            selected_for_type.append((file_path, npy_file, img_type))

        else:
            # 特征矩阵和圆形特征：每个标签选1个
            for label in labels:
                if len(selected_for_type) < count:
                    files_for_label = label_groups[label]
                    if files_for_label:
                        # 选择该标签的第一个文件
                        npy_file = files_for_label[0]
                        file_path = os.path.join(type_dir, npy_file)
                        selected_for_type.append((file_path, npy_file, img_type))

        selected_images.extend(selected_for_type)
        print(f"{img_type}: 选择了 {len(selected_for_type)} 张图像")

    # 如果不足16张，从现有的中补充
    while len(selected_images) < 16:
        # 从特征矩阵中选择更多样本
        matrix_dir = os.path.join(base_dir, 'feature_matrix')
        if os.path.exists(matrix_dir):
            npy_files = [f for f in os.listdir(matrix_dir) if f.endswith('.npy')]
            for npy_file in npy_files:
                file_path = os.path.join(matrix_dir, npy_file)
                if (file_path, npy_file, 'feature_matrix') not in selected_images:
                    selected_images.append((file_path, npy_file, 'feature_matrix'))
                    if len(selected_images) >= 16:
                        break
        break

    return selected_images[:16]

def create_representative_grid():
    """创建16张代表性图像的网格展示"""
    print("选择最具代表性的16张图像...")

    selected_images = load_representative_images()

    if len(selected_images) < 16:
        print(f"警告：只找到 {len(selected_images)} 张图像，少于16张")

    # 创建4x4网格
    fig, axes = plt.subplots(4, 4, figsize=(20, 20))
    fig.suptitle('最具代表性的16张特征图像展示\n(时频图、雪花图、特征矩阵、圆形特征)',
                 fontsize=20, fontweight='bold', y=0.98)

    # 类型颜色映射
    type_colors = {
        'time_frequency': '#FF6B6B',    # 红色
        'snowflake': '#4ECDC4',         # 青色
        'feature_matrix': '#45B7D1',    # 蓝色
        'circular_features': '#96CEB4'  # 绿色
    }

    type_names = {
        'time_frequency': '时频图',
        'snowflake': '雪花图',
        'feature_matrix': '特征矩阵',
        'circular_features': '圆形特征'
    }

    for i, (file_path, filename, img_type) in enumerate(selected_images[:16]):
        row = i // 4
        col = i % 4
        ax = axes[row, col]

        try:
            # 加载图像数据
            img_data = np.load(file_path)

            # 根据图像类型选择合适的colormap
            if img_type == 'time_frequency':
                cmap = 'jet'
                aspect = 'auto'
            elif img_type == 'snowflake':
                cmap = 'plasma'
                aspect = 'equal'
            elif img_type == 'feature_matrix':
                cmap = 'viridis'
                aspect = 'equal'
            else:  # circular_features
                cmap = 'plasma'
                aspect = 'equal'

            # 显示图像
            im = ax.imshow(img_data, cmap=cmap, aspect=aspect, origin='lower')

            # 从文件名提取标签和信息
            parts = filename.replace('.npy', '').split('_')
            if len(parts) >= 3:
                label = parts[1]  # B, IR, OR, N
                index = parts[2]
                title = f"{type_names[img_type]}\n{label}_{index}"
            else:
                title = f"{type_names[img_type]}\n{filename[:15]}"

            # 设置标题，使用类型对应的颜色
            ax.set_title(title, fontsize=11, fontweight='bold',
                        color=type_colors[img_type], pad=10)

            # 添加形状信息
            ax.text(0.02, 0.98, f"形状: {img_data.shape}",
                   transform=ax.transAxes, fontsize=8,
                   verticalalignment='top', horizontalalignment='left',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

            # 根据图像类型设置坐标轴
            if img_type == 'time_frequency':
                ax.set_xlabel('时间', fontsize=9)
                ax.set_ylabel('频率', fontsize=9)
            elif img_type in ['feature_matrix', 'circular_features']:
                ax.set_xlabel('像素X', fontsize=9)
                ax.set_ylabel('像素Y', fontsize=9)
            else:
                ax.axis('off')  # 雪花图关闭坐标轴

            # 添加颜色条（仅对前排图像）
            if row == 0:
                cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.ax.tick_params(labelsize=8)

        except Exception as e:
            # 如果加载失败，显示错误信息
            ax.text(0.5, 0.5, f'加载失败\n{str(e)[:30]}...',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, color='red')
            ax.set_title(f"{type_names[img_type]}\n加载失败",
                        fontsize=11, color='red')
            ax.axis('off')

    # 添加图例说明
    legend_elements = []
    for img_type, color in type_colors.items():
        legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color, alpha=0.7,
                                           label=type_names[img_type]))

    fig.legend(handles=legend_elements, loc='lower center', ncol=4,
              fontsize=12, bbox_to_anchor=(0.5, 0.02))

    plt.tight_layout()
    plt.subplots_adjust(top=0.93, bottom=0.08)

    # 保存图像
    output_path = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images\representative_16_images.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n代表性图像网格已保存到: {output_path}")

    plt.show()

    return selected_images

def create_image_summary_table():
    """创建图像摘要表格"""
    print("\n创建图像摘要表格...")

    selected_images = load_representative_images()

    # 按类型统计
    type_count = defaultdict(int)
    label_count = defaultdict(int)

    summary_data = []

    for i, (file_path, filename, img_type) in enumerate(selected_images[:16]):
        try:
            img_data = np.load(file_path)

            # 从文件名提取标签
            parts = filename.replace('.npy', '').split('_')
            label = parts[1] if len(parts) >= 2 else 'Unknown'

            type_count[img_type] += 1
            label_count[label] += 1

            summary_data.append({
                '序号': i + 1,
                '文件名': filename,
                '类型': img_type,
                '标签': label,
                '形状': f"{img_data.shape[0]}×{img_data.shape[1]}",
                '数据范围': f"{img_data.min():.3f}~{img_data.max():.3f}"
            })

        except Exception as e:
            print(f"处理文件 {filename} 时出错: {e}")

    # 打印摘要
    print("\n=== 选择的16张代表性图像摘要 ===")
    print(f"{'序号':<4} {'类型':<15} {'标签':<6} {'形状':<10} {'文件名':<25}")
    print("-" * 70)

    for data in summary_data:
        print(f"{data['序号']:<4} {data['类型']:<15} {data['标签']:<6} {data['形状']:<10} {data['文件名']:<25}")

    print(f"\n类型分布:")
    for img_type, count in type_count.items():
        print(f"  {img_type}: {count} 张")

    print(f"\n标签分布:")
    label_names = {'B': '滚动体故障', 'IR': '内圈故障', 'OR': '外圈故障', 'N': '正常'}
    for label, count in label_count.items():
        label_name = label_names.get(label, label)
        print(f"  {label} ({label_name}): {count} 张")

    return summary_data

def main():
    """主函数"""
    print("=== 创建最具代表性的16张图像展示 ===")

    # 创建代表性图像网格
    selected_images = create_representative_grid()

    # 创建摘要表格
    summary_data = create_image_summary_table()

    print(f"\n✓ 成功创建16张代表性图像的组合展示！")
    print(f"   包含4种类型的图像，每种4张")
    print(f"   涵盖了不同的故障类型标签")
    print(f"   保存位置: representative_16_images.png")

if __name__ == "__main__":
    main()