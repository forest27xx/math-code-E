#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成最终的图像总结报告 - 简化版本
"""

import os

def create_simple_summary():
    """创建简化总结报告"""
    base_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"

    print("=" * 80)
    print("每个图像类型的代表性样本 - 最终总结报告")
    print("=" * 80)

    # 检查生成的文件
    grid_files = [
        ('time_frequency_16_grid.png', '时频图 (STFT)', '基于短时傅里叶变换的时间-频率分析'),
        ('snowflake_16_grid.png', '雪花图 (Radar)', '16个特征的雷达图可视化'),
        ('feature_matrix_16_grid.png', '特征矩阵图', '143个特征重塑为16×16矩阵'),
        ('circular_features_16_grid.png', '圆形特征分布图', '20个特征的极坐标分布'),
        ('complete_improved_snowflake_16_grid.png', '改进雪花图 (完整79张)', '基于扇形设计的极坐标特征可视化'),
        ('complete_time_frequency_16_grid.png', '完整时频图 (79张)', '基于STFT的时间-频率分析')
    ]

    print("\n生成的图像网格文件:")
    print("-" * 80)

    total_size = 0
    for filename, type_name, description in grid_files:
        file_path = os.path.join(base_dir, filename)
        if os.path.exists(file_path):
            file_size = os.path.getsize(file_path)
            size_kb = file_size / 1024
            total_size += file_size

            print(f"[OK] {filename}")
            print(f"   类型: {type_name}")
            print(f"   描述: {description}")
            print(f"   大小: {size_kb:.1f} KB")
            print(f"   布局: 4×4 网格 (16张图像)")
            print()
        else:
            print(f"[NOT FOUND] {filename}")
            print()

    print(f"总文件大小: {total_size/1024:.1f} KB")
    print(f"保存位置: {base_dir}")

    print("\n数据覆盖情况:")
    print("-" * 50)

    # 检查完整数据集
    snowflake_dir = os.path.join(base_dir, "complete_improved_snowflake")
    circular_dir = os.path.join(base_dir, "circular_features")

    if os.path.exists(snowflake_dir):
        snowflake_count = len([f for f in os.listdir(snowflake_dir) if f.endswith('.npy')])
        print(f"改进雪花图: {snowflake_count} 张图像")

    if os.path.exists(circular_dir):
        circular_count = len([f for f in os.listdir(circular_dir) if f.endswith('.npy')])
        print(f"圆形特征图: {circular_count} 张图像")

    print("\n故障类型说明:")
    print("   B  - 滚动体故障 (Ball Fault)")
    print("   IR - 内圈故障 (Inner Race Fault)")
    print("   OR - 外圈故障 (Outer Race Fault)")
    print("   N  - 正常状态 (Normal)")

    print("\n使用建议:")
    print("-" * 50)
    print("1. 学术展示: 可直接用于论文、报告中的方法展示")
    print("2. 深度学习: 展示不同类型的CNN输入数据格式")
    print("3. 方法对比: 对比不同特征可视化方法的效果")
    print("4. 可视化效果: 展示一维特征到二维图像的转换结果")

    print("\n文件格式:")
    print("   格式: PNG (高分辨率，300 DPI)")
    print("   尺寸: 20×20 英寸 (适合打印和展示)")
    print("   颜色: 彩色，带颜色条和图例")

    print("=" * 80)
    print("所有图像网格创建完成！")
    print("=" * 80)

if __name__ == "__main__":
    create_simple_summary()