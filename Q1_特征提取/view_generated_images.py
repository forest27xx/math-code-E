#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
查看生成的时频图和雪花图
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def view_time_frequency_images():
    """查看时频图"""
    image_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    tf_dir = os.path.join(image_dir, "time_frequency")

    if not os.path.exists(tf_dir):
        print(f"时频图目录不存在: {tf_dir}")
        return

    # 获取PNG文件
    png_files = [f for f in os.listdir(tf_dir) if f.endswith('.png')]
    png_files.sort()

    print(f"找到 {len(png_files)} 个时频图PNG文件")

    # 显示前6个时频图
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('生成的时频图展示 (前6个)', fontsize=16, fontweight='bold')

    for i, png_file in enumerate(png_files[:6]):
        row = i // 3
        col = i % 3

        # 加载对应的numpy数组
        npy_file = png_file.replace('.png', '.npy')
        npy_path = os.path.join(tf_dir, npy_file)

        if os.path.exists(npy_path):
            img_data = np.load(npy_path)

            ax = axes[row, col]
            im = ax.imshow(img_data, aspect='auto', cmap='jet', origin='lower')
            ax.set_title(f'{png_file}\n形状: {img_data.shape}')
            ax.set_xlabel('时间')
            ax.set_ylabel('频率')
            plt.colorbar(im, ax=ax)

    plt.tight_layout()
    plt.savefig(os.path.join(image_dir, 'time_frequency_preview.png'), dpi=150, bbox_inches='tight')
    plt.show()

def view_snowflake_images():
    """查看雪花图"""
    image_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"
    snow_dir = os.path.join(image_dir, "snowflake")

    if not os.path.exists(snow_dir):
        print(f"雪花图目录不存在: {snow_dir}")
        return

    # 获取PNG文件
    png_files = [f for f in os.listdir(snow_dir) if f.endswith('.png')]
    png_files.sort()

    print(f"找到 {len(png_files)} 个雪花图PNG文件")

    # 显示前8个雪花图
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('生成的雪花图展示 (前8个)', fontsize=16, fontweight='bold')

    for i, png_file in enumerate(png_files[:8]):
        row = i // 4
        col = i % 4

        # 加载对应的numpy数组
        npy_file = png_file.replace('.png', '.npy')
        npy_path = os.path.join(snow_dir, npy_file)

        if os.path.exists(npy_path):
            img_data = np.load(npy_path)

            ax = axes[row, col]
            im = ax.imshow(img_data, cmap='plasma', origin='lower')

            # 从文件名提取标签
            parts = png_file.split('_')
            if len(parts) >= 2:
                label = parts[1]
                index = parts[2].replace('.png', '')
                title = f'{label}_{index}\n形状: {img_data.shape}'
            else:
                title = f'{png_file}\n形状: {img_data.shape}'

            ax.set_title(title, fontsize=10)
            ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(image_dir, 'snowflake_preview.png'), dpi=150, bbox_inches='tight')
    plt.show()

def create_file_summary():
    """创建文件摘要"""
    image_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"

    print("=== 生成的图像文件摘要 ===\n")

    # 检查各个子目录
    subdirs = ['time_frequency', 'snowflake', 'feature_matrix', 'circular_features']

    for subdir in subdirs:
        subdir_path = os.path.join(image_dir, subdir)
        if os.path.exists(subdir_path):
            png_files = [f for f in os.listdir(subdir_path) if f.endswith('.png')]
            npy_files = [f for f in os.listdir(subdir_path) if f.endswith('.npy')]

            print(f"{subdir}:")
            print(f"   PNG图像: {len(png_files)} 个")
            print(f"   NPY数组: {len(npy_files)} 个")

            if png_files:
                print("   样例文件:")
                for i, f in enumerate(png_files[:3]):
                    print(f"     - {f}")
                if len(png_files) > 3:
                    print(f"     ... 还有 {len(png_files)-3} 个文件")
            print()

    # 总计
    total_png = 0
    total_npy = 0
    for subdir in subdirs:
        subdir_path = os.path.join(image_dir, subdir)
        if os.path.exists(subdir_path):
            png_count = len([f for f in os.listdir(subdir_path) if f.endswith('.png')])
            npy_count = len([f for f in os.listdir(subdir_path) if f.endswith('.npy')])
            total_png += png_count
            total_npy += npy_count

    print(f"总计:")
    print(f"   总PNG图像: {total_png} 个")
    print(f"   总NPY数组: {total_npy} 个")
    print(f"   文件位置: {image_dir}")

def main():
    """主函数"""
    print("=== 查看生成的时频图和雪花图 ===\n")

    # 创建文件摘要
    create_file_summary()

    # 查看时频图
    print("\n显示时频图预览...")
    view_time_frequency_images()

    # 查看雪花图
    print("\n显示雪花图预览...")
    view_snowflake_images()

    print("\n图像预览已生成，保存为:")
    print("  - time_frequency_preview.png")
    print("  - snowflake_preview.png")

if __name__ == "__main__":
    main()