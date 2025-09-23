#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将一维特征转换为二维图像
包括时频图、雪花图、特征矩阵图等多种可视化方式
用于深度学习模型（CNN、LSTM等）的输入
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Circle
import seaborn as sns
from scipy import signal
from scipy.io import loadmat
# import cv2  # 替换为其他方法
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class FeatureToImageConverter:
    def __init__(self, csv_path, data_path=None):
        self.csv_path = csv_path
        self.data_path = data_path  # 原始数据路径（用于生成时频图）
        self.features_df = None
        self.results_dir = os.path.dirname(csv_path)

        # 创建图像输出目录
        self.image_dir = os.path.join(self.results_dir, "feature_images")
        if not os.path.exists(self.image_dir):
            os.makedirs(self.image_dir)
            print(f"创建图像输出目录: {self.image_dir}")

    def load_features(self):
        """加载特征数据"""
        print("加载特征数据...")
        try:
            self.features_df = pd.read_csv(self.csv_path, encoding='utf-8-sig')
            print(
                f"成功加载 {len(self.features_df)} 个样本，{len(self.features_df.columns)} 个特征")
            return True
        except Exception as e:
            print(f"加载特征失败: {e}")
            return False

    def create_time_frequency_images(self, max_samples=10):
        """生成时频图（基于原始信号）"""
        if self.data_path is None:
            print("未提供原始数据路径，跳过时频图生成")
            return

        print("生成时频图...")

        # 创建时频图子目录
        tf_dir = os.path.join(self.image_dir, "time_frequency")
        if not os.path.exists(tf_dir):
            os.makedirs(tf_dir)

        sample_count = 0

        # 遍历数据文件
        for root, dirs, files in os.walk(self.data_path):
            for file in files:
                if file.endswith('.mat') and sample_count < max_samples:
                    file_path = os.path.join(root, file)

                    try:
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

                            # 确定标签
                            if 'OR' in file or 'OR' in root:
                                label = 'OR'
                            elif 'IR' in file or 'IR' in root:
                                label = 'IR'
                            elif 'B' in file or ('B' in root and 'BA' not in root):
                                label = 'B'
                            else:
                                label = 'N'

                            # 生成时频图
                            fs = 12000  # 采样频率

                            # 短时傅里叶变换
                            f, t, Zxx = signal.stft(
                                signal_data, fs, nperseg=256, noverlap=128)

                            # 创建时频图
                            plt.figure(figsize=(8, 6))
                            plt.pcolormesh(t, f[:len(f)//4], np.abs(Zxx[:len(f)//4, :]),
                                           shading='gouraud', cmap='jet')
                            plt.colorbar(label='幅值')
                            plt.title(f'时频图 - {file} ({label})')
                            plt.xlabel('时间 (s)')
                            plt.ylabel('频率 (Hz)')

                            # 保存为图像文件
                            filename = f"stft_{label}_{sample_count:03d}.png"
                            save_path = os.path.join(tf_dir, filename)
                            plt.savefig(save_path, dpi=150,
                                        bbox_inches='tight')
                            plt.close()

                            # 同时保存为numpy数组（用于深度学习）
                            img_array = np.abs(Zxx[:len(f)//4, :])
                            np.save(save_path.replace(
                                '.png', '.npy'), img_array)

                            sample_count += 1
                            print(
                                f"生成时频图 {sample_count}/{max_samples}: {filename}")

                    except Exception as e:
                        print(f"处理文件 {file} 失败: {e}")
                        continue

        print(f"完成时频图生成，共生成 {sample_count} 个图像")

    def create_snowflake_plots(self, max_samples=20):
        """生成雪花图（雷达图）"""
        print("生成雪花图...")

        # 创建雪花图子目录
        snow_dir = os.path.join(self.image_dir, "snowflake")
        if not os.path.exists(snow_dir):
            os.makedirs(snow_dir)

        # 选择重要特征用于雪花图
        exclude_cols = ['filename', 'label', 'rpm',
                        'sampling_rate', 'bearing_type', 'signal_length']
        feature_cols = [
            col for col in self.features_df.columns if col not in exclude_cols]

        # 移除包含NaN的列
        valid_cols = []
        for col in feature_cols:
            if not self.features_df[col].isna().any():
                valid_cols.append(col)

        # 选择前16个特征用于雪花图（可以形成较好的视觉效果）
        selected_features = valid_cols[:16]

        # 标准化特征
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(self.features_df[selected_features])

        sample_count = 0
        for idx, row in self.features_df.iterrows():
            if sample_count >= max_samples:
                break

            label = row['label']
            filename = row['filename']

            # 获取标准化后的特征值
            feature_values = scaled_data[idx]

            # 创建雪花图
            fig = plt.figure(figsize=(8, 8))
            ax = fig.add_subplot(111, projection='polar')

            # 计算角度
            angles = np.linspace(
                0, 2 * np.pi, len(selected_features), endpoint=False)
            angles = np.concatenate((angles, [angles[0]]))  # 闭合图形

            # 添加特征值（闭合）
            values = np.concatenate((feature_values, [feature_values[0]]))

            # 绘制雪花图
            ax.plot(angles, values, 'o-', linewidth=2, markersize=6, alpha=0.8)
            ax.fill(angles, values, alpha=0.25)

            # 设置标签
            feature_names = [f.replace('_', ' ')[:10]
                             for f in selected_features]
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(feature_names, fontsize=10)

            # 设置径向范围
            ax.set_ylim(0, 1)
            ax.set_rticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_rlabel_position(0)

            plt.title(f'雪花图 - {filename} ({label})', pad=20, fontsize=14)

            # 保存图像
            save_filename = f"snowflake_{label}_{sample_count:03d}.png"
            save_path = os.path.join(snow_dir, save_filename)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

            # 保存为numpy数组（转换为笛卡尔坐标）
            x = values * np.cos(angles)
            y = values * np.sin(angles)
            # 创建二维网格图像
            img_size = 64
            img = np.zeros((img_size, img_size))

            # 将极坐标数据映射到图像坐标
            center = img_size // 2
            for i in range(len(x)-1):
                xi = int(center + x[i] * center * 0.8)
                yi = int(center + y[i] * center * 0.8)
                if 0 <= xi < img_size and 0 <= yi < img_size:
                    img[yi, xi] = values[i]

            # 应用简单的平滑处理（替代高斯滤波）
            from scipy.ndimage import gaussian_filter
            img = gaussian_filter(img, sigma=1)
            np.save(save_path.replace('.png', '.npy'), img)

            sample_count += 1
            if sample_count % 5 == 0:
                print(f"生成雪花图 {sample_count}/{max_samples}")

        print(f"完成雪花图生成，共生成 {sample_count} 个图像")

    def create_feature_matrix_images(self, matrix_size=16):
        """生成特征矩阵图像"""
        print("生成特征矩阵图像...")

        # 创建特征矩阵图子目录
        matrix_dir = os.path.join(self.image_dir, "feature_matrix")
        if not os.path.exists(matrix_dir):
            os.makedirs(matrix_dir)

        # 选择特征
        exclude_cols = ['filename', 'label', 'rpm',
                        'sampling_rate', 'bearing_type', 'signal_length']
        feature_cols = [
            col for col in self.features_df.columns if col not in exclude_cols]

        # 移除包含NaN的列
        valid_cols = []
        for col in feature_cols:
            if not self.features_df[col].isna().any():
                valid_cols.append(col)

        # 选择特征数量以填充矩阵
        num_features = matrix_size * matrix_size
        selected_features = valid_cols[:num_features]

        if len(selected_features) < num_features:
            # 如果特征不够，重复使用
            while len(selected_features) < num_features:
                selected_features.extend(
                    valid_cols[:num_features - len(selected_features)])

        # 标准化特征
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(self.features_df[selected_features])

        sample_count = 0
        for idx, row in self.features_df.iterrows():
            label = row['label']
            filename = row['filename']

            # 获取特征值并重塑为矩阵
            feature_values = scaled_data[idx]
            feature_matrix = feature_values.reshape(matrix_size, matrix_size)

            # 创建热力图
            plt.figure(figsize=(8, 8))
            sns.heatmap(feature_matrix, cmap='viridis', cbar=True, square=True)
            plt.title(f'特征矩阵图 - {filename} ({label})')
            plt.xlabel('特征列')
            plt.ylabel('特征行')

            # 保存图像
            save_filename = f"matrix_{label}_{sample_count:03d}.png"
            save_path = os.path.join(matrix_dir, save_filename)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

            # 保存为numpy数组
            np.save(save_path.replace('.png', '.npy'), feature_matrix)

            sample_count += 1
            if sample_count % 10 == 0:
                print(f"生成特征矩阵图 {sample_count}/{len(self.features_df)}")

        print(f"完成特征矩阵图生成，共生成 {sample_count} 个图像")

    def create_circular_feature_images(self, image_size=64):
        """生成圆形特征分布图"""
        print("生成圆形特征分布图...")

        # 创建圆形特征图子目录
        circle_dir = os.path.join(self.image_dir, "circular_features")
        if not os.path.exists(circle_dir):
            os.makedirs(circle_dir)

        # 选择特征
        exclude_cols = ['filename', 'label', 'rpm',
                        'sampling_rate', 'bearing_type', 'signal_length']
        feature_cols = [
            col for col in self.features_df.columns if col not in exclude_cols]

        # 移除包含NaN的列
        valid_cols = []
        for col in feature_cols:
            if not self.features_df[col].isna().any():
                valid_cols.append(col)

        # 选择前20个特征
        selected_features = valid_cols[:20]

        # 标准化特征
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(self.features_df[selected_features])

        sample_count = 0
        for idx, row in self.features_df.iterrows():
            label = row['label']
            filename = row['filename']

            # 获取特征值
            feature_values = scaled_data[idx]

            # 创建空白图像
            img = np.zeros((image_size, image_size))
            center = image_size // 2

            # 在同心圆上分布特征
            for i, value in enumerate(feature_values):
                # 计算角度和半径
                angle = 2 * np.pi * i / len(feature_values)
                radius = int(value * (image_size // 2 - 5)) + 5

                # 计算位置
                x = int(center + radius * np.cos(angle))
                y = int(center + radius * np.sin(angle))

                # 在该位置画一个小圆
                if 0 <= x < image_size and 0 <= y < image_size:
                    # 画一个小的高斯分布
                    for dx in range(-3, 4):
                        for dy in range(-3, 4):
                            nx, ny = x + dx, y + dy
                            if 0 <= nx < image_size and 0 <= ny < image_size:
                                distance = np.sqrt(dx*dx + dy*dy)
                                if distance <= 3:
                                    intensity = value * \
                                        np.exp(-distance**2 / 2)
                                    img[ny, nx] = max(img[ny, nx], intensity)

            # 创建可视化图像
            plt.figure(figsize=(6, 6))
            plt.imshow(img, cmap='plasma', origin='lower')
            plt.colorbar(label='特征强度')
            plt.title(f'圆形特征分布图 - {filename} ({label})')
            plt.axis('off')

            # 保存图像
            save_filename = f"circular_{label}_{sample_count:03d}.png"
            save_path = os.path.join(circle_dir, save_filename)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()

            # 保存为numpy数组
            np.save(save_path.replace('.png', '.npy'), img)

            sample_count += 1
            if sample_count % 10 == 0:
                print(f"生成圆形特征图 {sample_count}/{len(self.features_df)}")

        print(f"完成圆形特征图生成，共生成 {sample_count} 个图像")

    def create_dataset_summary(self):
        """创建数据集摘要"""
        print("创建数据集摘要...")

        # 统计各类型图像数量
        summary = {}
        image_types = ['time_frequency', 'snowflake',
                       'feature_matrix', 'circular_features']

        for img_type in image_types:
            type_dir = os.path.join(self.image_dir, img_type)
            if os.path.exists(type_dir):
                png_files = [f for f in os.listdir(
                    type_dir) if f.endswith('.png')]
                npy_files = [f for f in os.listdir(
                    type_dir) if f.endswith('.npy')]
                summary[img_type] = {'png': len(
                    png_files), 'npy': len(npy_files)}

        # 生成摘要图
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('特征转图像数据集摘要', fontsize=16, fontweight='bold')

        # 1. 各类型图像数量统计
        ax1 = axes[0, 0]
        types = list(summary.keys())
        png_counts = [summary[t]['png'] for t in types]
        npy_counts = [summary[t]['npy'] for t in types]

        x = np.arange(len(types))
        width = 0.35

        ax1.bar(x - width/2, png_counts, width, label='PNG图像', alpha=0.8)
        ax1.bar(x + width/2, npy_counts, width, label='NumPy数组', alpha=0.8)
        ax1.set_xlabel('图像类型')
        ax1.set_ylabel('数量')
        ax1.set_title('各类型图像文件数量统计')
        ax1.set_xticks(x)
        ax1.set_xticklabels([t.replace('_', ' ') for t in types], rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 标签分布
        ax2 = axes[0, 1]
        if 'label' in self.features_df.columns:
            label_counts = self.features_df['label'].value_counts()
            colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']

            wedges, texts, autotexts = ax2.pie(label_counts.values, labels=label_counts.index,
                                               autopct='%1.1f%%', colors=colors[:len(label_counts)])
            ax2.set_title('样本标签分布')

        # 3. 特征数量统计
        ax3 = axes[1, 0]
        exclude_cols = ['filename', 'label', 'rpm',
                        'sampling_rate', 'bearing_type', 'signal_length']
        feature_cols = [
            col for col in self.features_df.columns if col not in exclude_cols]

        feature_types = {
            'VMD特征': len([c for c in feature_cols if 'vmd' in c.lower()]),
            '时域特征': len([c for c in feature_cols if any(x in c.lower() for x in ['mean', 'std', 'rms', 'max', 'min'])]),
            '频域特征': len([c for c in feature_cols if any(x in c.lower() for x in ['freq', 'spectral'])]),
            '包络特征': len([c for c in feature_cols if 'envelope' in c.lower()]),
            '故障频率特征': len([c for c in feature_cols if any(x in c for x in ['BPFO', 'BPFI', 'BSF', 'FTF'])]),
            '其他特征': len([c for c in feature_cols if not any(x in c.lower() for x in ['vmd', 'mean', 'std', 'rms', 'freq', 'spectral', 'envelope']) and not any(x in c for x in ['BPFO', 'BPFI', 'BSF', 'FTF'])])
        }

        ax3.bar(feature_types.keys(), feature_types.values(),
                alpha=0.7, color='skyblue')
        ax3.set_xlabel('特征类型')
        ax3.set_ylabel('数量')
        ax3.set_title('特征类型分布')
        ax3.tick_params(axis='x', rotation=45)
        ax3.grid(True, alpha=0.3)

        # 4. 图像尺寸和格式说明
        ax4 = axes[1, 1]
        ax4.axis('off')

        info_text = f"""数据集信息摘要:

原始样本数: {len(self.features_df)}
总特征数: {len(feature_cols)}

生成的图像类型:
• 时频图: STFT变换结果
• 雪花图: 多维特征雷达图
• 特征矩阵: 16×16特征热力图
• 圆形分布: 极坐标特征图

数据格式:
• PNG: 可视化图像
• NPY: NumPy数组 (用于深度学习)

适用模型:
• CNN: 卷积神经网络
• LSTM: 长短期记忆网络
• ResNet: 残差网络
• Vision Transformer
"""

        ax4.text(0.05, 0.95, info_text, transform=ax4.transAxes, fontsize=11,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()
        plt.savefig(os.path.join(self.image_dir, 'dataset_summary.png'),
                    dpi=300, bbox_inches='tight')
        plt.show()

        # 保存摘要信息到文本文件
        with open(os.path.join(self.image_dir, 'dataset_info.txt'), 'w', encoding='utf-8') as f:
            f.write("特征转图像数据集信息\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"原始数据: {len(self.features_df)} 个样本\n")
            f.write(f"特征数量: {len(feature_cols)}\n\n")

            f.write("生成的图像统计:\n")
            for img_type, counts in summary.items():
                f.write(
                    f"- {img_type}: {counts['png']} PNG, {counts['npy']} NPY\n")

            f.write(f"\n标签分布:\n")
            if 'label' in self.features_df.columns:
                for label, count in self.features_df['label'].value_counts().items():
                    f.write(f"- {label}: {count}\n")

        print("数据集摘要已生成")

    def run_complete_conversion(self):
        """运行完整的特征到图像转换"""
        print("=== 开始特征到图像转换 ===")

        # 1. 加载特征数据
        if not self.load_features():
            return False

        # 2. 生成时频图（需要原始数据）
        if self.data_path:
            self.create_time_frequency_images(max_samples=10)

        # 3. 生成雪花图
        self.create_snowflake_plots(max_samples=20)

        # 4. 生成特征矩阵图
        self.create_feature_matrix_images()

        # 5. 生成圆形特征图
        self.create_circular_feature_images()

        # 6. 创建数据集摘要
        self.create_dataset_summary()

        print(f"\n=== 转换完成！所有图像已保存到 {self.image_dir} ===")
        print("可用于深度学习模型训练的数据格式:")
        print("- PNG文件: 用于可视化和检查")
        print("- NPY文件: 用于直接加载到深度学习框架")

        return True


def main():
    """主函数"""
    # 设置路径
    csv_path = r"E:\Forest\Desktop\数学建模E题\Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv"
    data_path = r"E:\Forest\Desktop\数学建模E题\数据集\mat数据集\源域数据集"  # 可选，用于生成时频图

    # 检查文件
    if not os.path.exists(csv_path):
        print(f"特征文件不存在: {csv_path}")
        return None

    print("=== 特征到图像转换系统 ===")
    print("将一维特征转换为二维图像，用于深度学习模型训练")
    print("=" * 50)

    try:
        # 创建转换器
        converter = FeatureToImageConverter(csv_path, data_path)

        # 运行转换
        success = converter.run_complete_conversion()

        if success:
            print("\n✓ 特征到图像转换成功完成！")
        else:
            print("\n✗ 转换失败！")

        return converter

    except Exception as e:
        print(f"转换失败: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    converter = main()
