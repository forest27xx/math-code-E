#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度学习数据加载器示例
展示如何加载和使用生成的2D特征图像进行CNN/LSTM训练
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class DeepLearningDataLoader:
    def __init__(self, image_dir):
        self.image_dir = image_dir
        self.label_encoder = LabelEncoder()

    def load_image_dataset(self, image_type='feature_matrix'):
        """
        加载指定类型的图像数据集

        参数:
        - image_type: 图像类型 ('time_frequency', 'snowflake', 'feature_matrix', 'circular_features')
        """
        print(f"加载 {image_type} 图像数据...")

        type_dir = os.path.join(self.image_dir, image_type)
        if not os.path.exists(type_dir):
            print(f"目录不存在: {type_dir}")
            return None, None, None

        # 获取所有.npy文件
        npy_files = [f for f in os.listdir(type_dir) if f.endswith('.npy')]

        if len(npy_files) == 0:
            print(f"未找到.npy文件在: {type_dir}")
            return None, None, None

        # 加载图像和标签
        images = []
        labels = []
        filenames = []

        for npy_file in npy_files:
            # 从文件名提取标签
            # 格式: type_label_index.npy
            parts = npy_file.replace('.npy', '').split('_')
            if len(parts) >= 2:
                label = parts[1]  # B, IR, OR, N

                # 加载图像数据
                img_path = os.path.join(type_dir, npy_file)
                img_data = np.load(img_path)

                images.append(img_data)
                labels.append(label)
                filenames.append(npy_file)

        # 转换为numpy数组
        X = np.array(images)
        y = np.array(labels)

        print(f"成功加载 {len(X)} 个图像样本")
        print(f"图像形状: {X.shape}")
        print(f"标签分布: {np.unique(y, return_counts=True)}")

        return X, y, filenames

    def prepare_cnn_data(self, X, y, test_size=0.2):
        """为CNN准备数据"""
        print("为CNN模型准备数据...")

        # 编码标签
        y_encoded = self.label_encoder.fit_transform(y)

        # 添加通道维度 (samples, height, width, channels)
        if len(X.shape) == 3:
            X_cnn = np.expand_dims(X, axis=-1)
        else:
            X_cnn = X

        print(f"CNN数据形状: {X_cnn.shape}")
        print(f"标签编码: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")

        # 分割训练/测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X_cnn, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )

        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def prepare_lstm_data(self, X, y, sequence_length=None, test_size=0.2):
        """为LSTM准备数据"""
        print("为LSTM模型准备数据...")

        # 编码标签
        y_encoded = self.label_encoder.fit_transform(y)

        # 将2D图像转换为序列数据
        if len(X.shape) == 3:  # (samples, height, width)
            samples, height, width = X.shape

            if sequence_length is None:
                sequence_length = height  # 使用高度作为序列长度

            # 重塑为序列格式 (samples, sequence_length, features)
            X_lstm = X.reshape(samples, height, width)  # 每行作为时间步

        elif len(X.shape) == 4:  # (samples, height, width, channels)
            samples, height, width, channels = X.shape
            X_lstm = X.reshape(samples, height, width * channels)

        print(f"LSTM数据形状: {X_lstm.shape}")

        # 分割训练/测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X_lstm, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )

        print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def visualize_samples(self, X, y, filenames, num_samples=8):
        """可视化样本"""
        print("可视化样本数据...")

        # 选择每个类别的样本
        unique_labels = np.unique(y)
        samples_per_class = num_samples // len(unique_labels)

        fig, axes = plt.subplots(len(unique_labels), samples_per_class,
                               figsize=(15, len(unique_labels) * 3))

        if len(unique_labels) == 1:
            axes = axes.reshape(1, -1)

        for i, label in enumerate(unique_labels):
            label_indices = np.where(y == label)[0]
            selected_indices = label_indices[:samples_per_class]

            for j, idx in enumerate(selected_indices):
                if j < samples_per_class:
                    ax = axes[i, j] if len(unique_labels) > 1 else axes[j]

                    # 显示图像
                    img = X[idx]
                    if len(img.shape) == 2:
                        ax.imshow(img, cmap='viridis')
                    elif len(img.shape) == 3:
                        ax.imshow(img[:, :, 0], cmap='viridis')

                    ax.set_title(f'{label} - {filenames[idx]}', fontsize=8)
                    ax.axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(self.image_dir, 'sample_visualization.png'),
                   dpi=150, bbox_inches='tight')
        plt.show()

    def create_data_summary(self):
        """创建数据摘要"""
        print("创建深度学习数据摘要...")

        summary_info = {}
        image_types = ['time_frequency', 'snowflake', 'feature_matrix', 'circular_features']

        for img_type in image_types:
            X, y, filenames = self.load_image_dataset(img_type)
            if X is not None:
                summary_info[img_type] = {
                    'samples': len(X),
                    'shape': X.shape,
                    'labels': np.unique(y, return_counts=True),
                    'file_size_mb': self._get_dir_size(os.path.join(self.image_dir, img_type)) / (1024*1024)
                }

        # 创建摘要图表
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('深度学习数据集摘要', fontsize=16, fontweight='bold')

        # 1. 各类型样本数量
        ax1 = axes[0, 0]
        types = list(summary_info.keys())
        counts = [summary_info[t]['samples'] for t in types]

        bars = ax1.bar(types, counts, alpha=0.7, color='skyblue')
        ax1.set_title('各类型图像样本数量')
        ax1.set_ylabel('样本数')
        ax1.tick_params(axis='x', rotation=45)

        # 添加数值标签
        for bar, count in zip(bars, counts):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                     str(count), ha='center', va='bottom')

        # 2. 图像尺寸对比
        ax2 = axes[0, 1]
        sizes = []
        size_labels = []
        for t in types:
            if summary_info[t]['shape'][1:]:  # 跳过batch维度
                size = np.prod(summary_info[t]['shape'][1:])  # 计算图像像素总数
                sizes.append(size)
                size_labels.append(f"{t}\n{summary_info[t]['shape'][1:]}")

        ax2.bar(range(len(sizes)), sizes, alpha=0.7, color='lightgreen')
        ax2.set_title('图像数据大小对比')
        ax2.set_ylabel('像素总数')
        ax2.set_xticks(range(len(size_labels)))
        ax2.set_xticklabels([s.split('\n')[0] for s in size_labels], rotation=45)

        # 3. 存储空间占用
        ax3 = axes[1, 0]
        file_sizes = [summary_info[t]['file_size_mb'] for t in types]

        ax3.pie(file_sizes, labels=types, autopct='%1.1f%%', startangle=90)
        ax3.set_title('磁盘空间占用 (MB)')

        # 4. 适用模型推荐
        ax4 = axes[1, 1]
        ax4.axis('off')

        recommendations = """
深度学习模型推荐:

时频图 (Time-Frequency):
• CNN (ResNet, VGG)
• Vision Transformer
• 适合时间-频率特征学习

雪花图 (Snowflake):
• CNN (轻量级网络)
• 适合多维特征可视化

特征矩阵 (Feature Matrix):
• CNN (任何架构)
• LSTM (行/列序列)
• 最通用的格式

圆形特征 (Circular):
• CNN (极坐标CNN)
• 适合旋转不变特征
        """

        ax4.text(0.05, 0.95, recommendations, transform=ax4.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

        plt.tight_layout()
        plt.savefig(os.path.join(self.image_dir, 'deep_learning_summary.png'),
                   dpi=300, bbox_inches='tight')
        plt.show()

        return summary_info

    def _get_dir_size(self, directory):
        """计算目录大小"""
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(directory):
            for filename in filenames:
                file_path = os.path.join(dirpath, filename)
                total_size += os.path.getsize(file_path)
        return total_size

def create_simple_cnn_example():
    """创建简单的CNN示例代码"""
    cnn_code = '''
# 简单CNN模型示例 (需要安装 tensorflow/keras)

import tensorflow as tf
from tensorflow.keras import layers, models

def create_simple_cnn(input_shape, num_classes):
    """创建简单的CNN模型"""
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),

        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    return model

# 使用示例:
# model = create_simple_cnn(input_shape=(16, 16, 1), num_classes=4)
# model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))
'''

    return cnn_code

def main():
    """主函数"""
    # 设置图像目录路径
    image_dir = r"E:\Forest\Desktop\数学建模E题\Q1_未重采样_python\feature_images"

    if not os.path.exists(image_dir):
        print(f"图像目录不存在: {image_dir}")
        print("请先运行 feature_to_image_converter.py 生成图像数据")
        return None

    print("=== 深度学习数据加载器 ===")
    print("展示如何使用生成的2D特征图像进行深度学习")
    print("=" * 50)

    # 创建数据加载器
    loader = DeepLearningDataLoader(image_dir)

    # 创建数据摘要
    summary_info = loader.create_data_summary()

    # 示例：加载特征矩阵数据
    print("\n=== 特征矩阵数据示例 ===")
    X, y, filenames = loader.load_image_dataset('feature_matrix')

    if X is not None:
        # 可视化样本
        loader.visualize_samples(X, y, filenames, num_samples=8)

        # 准备CNN数据
        X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn = loader.prepare_cnn_data(X, y)

        # 准备LSTM数据
        X_train_lstm, X_test_lstm, y_train_lstm, y_test_lstm = loader.prepare_lstm_data(X, y)

        print(f"\n数据准备完成！")
        print(f"CNN格式 - 训练集: {X_train_cnn.shape}, 测试集: {X_test_cnn.shape}")
        print(f"LSTM格式 - 训练集: {X_train_lstm.shape}, 测试集: {X_test_lstm.shape}")

        # 保存示例代码
        cnn_example = create_simple_cnn_example()
        with open(os.path.join(image_dir, 'cnn_example.py'), 'w', encoding='utf-8') as f:
            f.write(cnn_example)

        print(f"\n示例CNN代码已保存到: {os.path.join(image_dir, 'cnn_example.py')}")
        print("\n✓ 深度学习数据准备完成！")
        print("现在可以使用以下格式的数据训练深度学习模型:")
        print("- CNN: 使用 X_train_cnn, y_train_cnn")
        print("- LSTM: 使用 X_train_lstm, y_train_lstm")

        return loader, X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn

    else:
        print("数据加载失败")
        return None

if __name__ == "__main__":
    result = main()