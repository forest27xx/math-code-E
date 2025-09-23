import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
import warnings
import time
from collections import Counter
import glob
import json

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class OptimizedDataset(Dataset):
    """优化的数据集"""

    def __init__(self, image_paths, labels, transform=None, extract_features=False):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.extract_features = extract_features

    def __len__(self):
        return len(self.image_paths)

    def load_image(self, path):
        """加载和预处理图像"""
        try:
            if path.endswith('.npy'):
                data = np.load(path)

                # 处理1D数据
                if len(data.shape) == 1:
                    # 重塑为2D
                    size = int(np.sqrt(len(data)))
                    if size * size == len(data):
                        image = data.reshape(size, size)
                    else:
                        # 填充到最近的平方数
                        size = max(64, int(np.sqrt(len(data))) + 1)
                        padded = np.zeros(size * size)
                        padded[:len(data)] = data
                        image = padded.reshape(size, size)
                else:
                    image = data

                # 归一化
                if image.max() > image.min():
                    image = (image - image.min()) / (image.max() - image.min())
                image = (image * 255).astype(np.uint8)

                # 转换为3通道
                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)

            else:
                # 加载图像文件
                image = np.array(Image.open(path).convert('RGB'))

            # 确保是3通道
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=2)

            return Image.fromarray(image.astype(np.uint8))

        except Exception as e:
            print(f"Error loading {path}: {e}")
            return Image.new('RGB', (64, 64), (0, 0, 0))

    def extract_handcrafted_features(self, image_array):
        """提取手工特征"""
        # 转换为灰度
        if len(image_array.shape) == 3:
            gray = np.mean(image_array, axis=2)
        else:
            gray = image_array

        features = []

        # 统计特征
        features.extend([
            np.mean(gray),
            np.std(gray),
            np.var(gray),
            np.min(gray),
            np.max(gray),
            np.median(gray),
            np.percentile(gray, 25),
            np.percentile(gray, 75),
        ])

        # 纹理特征
        flat = gray.flatten()
        features.extend([
            np.sum(np.diff(flat) > 0) / len(flat),  # 上升趋势比例
            np.sum(flat > np.mean(flat)) / len(flat),  # 高于均值比例
            len(np.unique(flat)) / len(flat),  # 唯一值比例
        ])

        # 频域特征
        try:
            fft = np.fft.fft2(gray)
            fft_abs = np.abs(fft)
            features.extend([
                np.mean(fft_abs),
                np.std(fft_abs),
                np.max(fft_abs),
            ])
        except:
            features.extend([0, 0, 0])

        # 形状特征
        features.extend([
            gray.shape[0],  # 高度
            gray.shape[1],  # 宽度
            gray.shape[0] * gray.shape[1],  # 面积
        ])

        return np.array(features)

    def __getitem__(self, idx):
        image = self.load_image(self.image_paths[idx])

        if self.extract_features:
            # 提取手工特征
            image_array = np.array(image)
            handcrafted_features = self.extract_handcrafted_features(image_array)

        if self.transform:
            image = self.transform(image)

        if self.extract_features:
            return image, handcrafted_features, self.labels[idx]
        else:
            return image, self.labels[idx]

class OptimizedCNN(nn.Module):
    """优化的CNN模型"""

    def __init__(self, num_classes, input_size=64):
        super(OptimizedCNN, self).__init__()

        # 卷积特征提取器
        self.features = nn.Sequential(
            # 第一层
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 第二层
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # 第三层
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),  # 输出固定尺寸
        )

        # 特征维度
        self.feature_dim = 128 * 4 * 4

        # 特征投影
        self.feature_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128)
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, return_features=False):
        # 卷积特征
        conv_features = self.features(x)

        # 特征投影
        projected_features = self.feature_proj(conv_features)

        if return_features:
            return projected_features

        # 分类
        output = self.classifier(projected_features)
        return output

class FusionClassifier(nn.Module):
    """融合分类器"""

    def __init__(self, cnn_feature_dim, handcrafted_feature_dim, num_classes):
        super(FusionClassifier, self).__init__()

        # 手工特征处理
        self.handcrafted_proc = nn.Sequential(
            nn.Linear(handcrafted_feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32)
        )

        # 特征融合
        total_dim = cnn_feature_dim + 32
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, cnn_features, handcrafted_features):
        # 处理手工特征
        processed_handcrafted = self.handcrafted_proc(handcrafted_features)

        # 特征融合
        combined = torch.cat([cnn_features, processed_handcrafted], dim=1)
        output = self.fusion(combined)

        return output

class FinalOptimizedDiagnosis:
    """最终优化的轴承故障诊断系统"""

    def __init__(self, feature_images_path, image_size=64):
        self.feature_images_path = feature_images_path
        self.image_size = image_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()

        # 模型组件
        self.cnn_model = None
        self.fusion_model = None
        self.rf_model = None

        # 训练历史
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

        # 结果目录
        self.results_dir = "final_optimized_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def load_data(self):
        """加载数据"""
        print("加载图像数据...")

        all_paths = []
        all_labels = []

        # 搜索特征图像
        search_patterns = [
            'circular_features/*.png',
            'circular_features/*.npy',
            'feature_matrix/*.png',
            'feature_matrix/*.npy',
            'time_frequency/*.png',
            'time_frequency/*.npy'
        ]

        for pattern in search_patterns:
            full_pattern = os.path.join(self.feature_images_path, pattern)
            files = glob.glob(full_pattern)

            for file_path in files:
                filename = os.path.basename(file_path)
                label = self.extract_label(filename)

                if label:
                    all_paths.append(file_path)
                    all_labels.append(label)

        if not all_paths:
            raise ValueError("未找到任何有效的图像文件！")

        print(f"找到 {len(all_paths)} 个文件")

        # 过滤和平衡数据
        label_counts = Counter(all_labels)
        print("原始标签分布:", dict(label_counts))

        # 确保每个类别至少有足够的样本
        min_samples = 8
        valid_labels = {label for label, count in label_counts.items() if count >= min_samples}

        filtered_paths = []
        filtered_labels = []

        for path, label in zip(all_paths, all_labels):
            if label in valid_labels:
                filtered_paths.append(path)
                filtered_labels.append(label)

        print(f"过滤后: {len(filtered_paths)} 个样本")
        print("有效标签分布:", Counter(filtered_labels))

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(filtered_labels)

        return filtered_paths, encoded_labels

    def extract_label(self, filename):
        """从文件名提取标签"""
        filename_upper = filename.upper()

        # 直接匹配
        if '_B_' in filename or filename.startswith('B_') or '_B.' in filename:
            return 'B'
        elif '_IR_' in filename or filename.startswith('IR_') or '_IR.' in filename:
            return 'IR'
        elif '_OR_' in filename or filename.startswith('OR_') or '_OR.' in filename:
            return 'OR'
        elif '_N_' in filename or filename.startswith('N_') or '_N.' in filename:
            return 'N'

        # 关键词匹配
        if 'BALL' in filename_upper:
            return 'B'
        elif 'INNER' in filename_upper:
            return 'IR'
        elif 'OUTER' in filename_upper:
            return 'OR'
        elif 'NORMAL' in filename_upper:
            return 'N'

        # 位置匹配
        parts = filename.replace('.', '_').split('_')
        for part in parts:
            if part.upper() in ['B', 'IR', 'OR', 'N']:
                return part.upper()

        return None

    def create_data_loaders(self, paths, labels, batch_size=32):
        """创建数据加载器"""
        # 数据变换
        train_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # 数据划分
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, test_size=0.3, random_state=42, stratify=labels
        )

        # 创建数据集
        train_dataset = OptimizedDataset(train_paths, train_labels, train_transform, extract_features=True)
        val_dataset = OptimizedDataset(val_paths, val_labels, val_transform, extract_features=True)

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

        return train_loader, val_loader

    def train_models(self, train_loader, val_loader, num_epochs=20):
        """训练模型"""
        print("开始训练模型...")

        num_classes = len(self.label_encoder.classes_)

        # 创建模型
        self.cnn_model = OptimizedCNN(num_classes, self.image_size).to(self.device)

        # 获取手工特征维度
        sample_features = None
        for _, handcrafted_features, _ in train_loader:
            sample_features = handcrafted_features
            break

        handcrafted_dim = sample_features.shape[1]
        cnn_feature_dim = 128  # CNN特征维度

        self.fusion_model = FusionClassifier(
            cnn_feature_dim, handcrafted_dim, num_classes
        ).to(self.device)

        # 优化器和损失函数
        cnn_optimizer = optim.Adam(self.cnn_model.parameters(), lr=0.001, weight_decay=1e-4)
        fusion_optimizer = optim.Adam(self.fusion_model.parameters(), lr=0.001, weight_decay=1e-4)

        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0
        best_cnn_state = None
        best_fusion_state = None

        for epoch in range(num_epochs):
            # 训练阶段
            self.cnn_model.train()
            self.fusion_model.train()

            train_loss = 0
            train_correct = 0
            train_total = 0

            for images, handcrafted_features, labels in train_loader:
                images = images.to(self.device)
                handcrafted_features = handcrafted_features.float().to(self.device)
                labels = labels.to(self.device)

                # CNN特征提取
                cnn_features = self.cnn_model(images, return_features=True)

                # 融合预测
                fusion_outputs = self.fusion_model(cnn_features, handcrafted_features)

                # 损失计算
                loss = criterion(fusion_outputs, labels)

                # 反向传播
                cnn_optimizer.zero_grad()
                fusion_optimizer.zero_grad()
                loss.backward()
                cnn_optimizer.step()
                fusion_optimizer.step()

                train_loss += loss.item()
                _, predicted = fusion_outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()

            # 验证阶段
            self.cnn_model.eval()
            self.fusion_model.eval()

            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, handcrafted_features, labels in val_loader:
                    images = images.to(self.device)
                    handcrafted_features = handcrafted_features.float().to(self.device)
                    labels = labels.to(self.device)

                    cnn_features = self.cnn_model(images, return_features=True)
                    fusion_outputs = self.fusion_model(cnn_features, handcrafted_features)

                    loss = criterion(fusion_outputs, labels)
                    val_loss += loss.item()

                    _, predicted = fusion_outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

            # 计算准确率
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total

            # 记录历史
            self.history['train_loss'].append(train_loss / len(train_loader))
            self.history['val_loss'].append(val_loss / len(val_loader))
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_cnn_state = self.cnn_model.state_dict().copy()
                best_fusion_state = self.fusion_model.state_dict().copy()

            if epoch % 5 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%')

        # 加载最佳模型
        self.cnn_model.load_state_dict(best_cnn_state)
        self.fusion_model.load_state_dict(best_fusion_state)

        print(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%')

        # 训练随机森林作为备选
        self.train_random_forest(train_loader)

    def train_random_forest(self, train_loader):
        """训练随机森林模型"""
        print("训练随机森林模型...")

        # 收集特征和标签
        all_cnn_features = []
        all_handcrafted_features = []
        all_labels = []

        self.cnn_model.eval()
        with torch.no_grad():
            for images, handcrafted_features, labels in train_loader:
                images = images.to(self.device)
                cnn_features = self.cnn_model(images, return_features=True)

                all_cnn_features.append(cnn_features.cpu().numpy())
                all_handcrafted_features.append(handcrafted_features.numpy())
                all_labels.extend(labels.numpy())

        # 合并特征
        cnn_features = np.vstack(all_cnn_features)
        handcrafted_features = np.vstack(all_handcrafted_features)
        combined_features = np.hstack([cnn_features, handcrafted_features])

        # 训练随机森林
        self.rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.rf_model.fit(combined_features, all_labels)

    def evaluate_models(self, val_loader):
        """评估模型"""
        print("评估模型性能...")

        self.cnn_model.eval()
        self.fusion_model.eval()

        all_fusion_preds = []
        all_rf_preds = []
        all_labels = []

        all_cnn_features = []
        all_handcrafted_features = []

        with torch.no_grad():
            for images, handcrafted_features, labels in val_loader:
                images = images.to(self.device)
                handcrafted_features_tensor = handcrafted_features.float().to(self.device)

                # CNN特征
                cnn_features = self.cnn_model(images, return_features=True)

                # 融合预测
                fusion_outputs = self.fusion_model(cnn_features, handcrafted_features_tensor)
                _, fusion_preds = fusion_outputs.max(1)

                all_fusion_preds.extend(fusion_preds.cpu().numpy())
                all_labels.extend(labels.numpy())

                # 收集特征用于随机森林
                all_cnn_features.append(cnn_features.cpu().numpy())
                all_handcrafted_features.append(handcrafted_features.numpy())

        # 随机森林预测
        cnn_features = np.vstack(all_cnn_features)
        handcrafted_features = np.vstack(all_handcrafted_features)
        combined_features = np.hstack([cnn_features, handcrafted_features])
        rf_preds = self.rf_model.predict(combined_features)

        # 集成预测（投票）
        ensemble_preds = []
        for i in range(len(all_labels)):
            votes = [all_fusion_preds[i], rf_preds[i]]
            ensemble_pred = Counter(votes).most_common(1)[0][0]
            ensemble_preds.append(ensemble_pred)

        # 评估指标
        fusion_metrics = self.calculate_metrics(all_labels, all_fusion_preds, "融合模型")
        rf_metrics = self.calculate_metrics(all_labels, rf_preds, "随机森林")
        ensemble_metrics = self.calculate_metrics(all_labels, ensemble_preds, "集成模型")

        return {
            'fusion': fusion_metrics,
            'rf': rf_metrics,
            'ensemble': ensemble_metrics,
            'labels': all_labels,
            'fusion_preds': all_fusion_preds,
            'rf_preds': rf_preds,
            'ensemble_preds': ensemble_preds
        }

    def calculate_metrics(self, y_true, y_pred, model_name):
        """计算评估指标"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted')
        }

        print(f"\n{model_name}评估结果:")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1分数: {metrics['f1_score']:.4f}")

        return metrics

    def plot_comprehensive_results(self, results):
        """绘制综合结果"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('最终优化的轴承故障诊断系统评估结果', fontsize=16)

        # 1. 训练历史
        axes[0, 0].plot(self.history['train_loss'], label='训练损失', color='blue')
        axes[0, 0].plot(self.history['val_loss'], label='验证损失', color='red')
        axes[0, 0].set_title('训练历史 - 损失')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(self.history['train_acc'], label='训练准确率', color='blue')
        axes[0, 1].plot(self.history['val_acc'], label='验证准确率', color='red')
        axes[0, 1].set_title('训练历史 - 准确率')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('准确率 (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 2. 模型对比
        model_names = ['融合模型', '随机森林', '集成模型']
        accuracies = [results['fusion']['accuracy'],
                     results['rf']['accuracy'],
                     results['ensemble']['accuracy']]
        f1_scores = [results['fusion']['f1_score'],
                    results['rf']['f1_score'],
                    results['ensemble']['f1_score']]

        x = np.arange(len(model_names))
        width = 0.35

        axes[0, 2].bar(x - width/2, accuracies, width, label='准确率', alpha=0.8)
        axes[0, 2].bar(x + width/2, f1_scores, width, label='F1分数', alpha=0.8)
        axes[0, 2].set_title('模型性能对比')
        axes[0, 2].set_xlabel('模型')
        axes[0, 2].set_ylabel('分数')
        axes[0, 2].set_xticks(x)
        axes[0, 2].set_xticklabels(model_names)
        axes[0, 2].legend()
        axes[0, 2].set_ylim(0, 1)

        # 3. 混淆矩阵 - 集成模型
        cm = confusion_matrix(results['labels'], results['ensemble_preds'])
        class_names = self.label_encoder.classes_

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=axes[1, 0])
        axes[1, 0].set_title('集成模型混淆矩阵')
        axes[1, 0].set_xlabel('预测标签')
        axes[1, 0].set_ylabel('真实标签')

        # 4. 类别分布
        unique_labels, counts = np.unique(results['labels'], return_counts=True)
        label_names = [class_names[i] for i in unique_labels]

        axes[1, 1].bar(label_names, counts, alpha=0.8)
        axes[1, 1].set_title('测试集类别分布')
        axes[1, 1].set_ylabel('样本数量')

        # 5. 各类别准确率
        correct_mask = np.array(results['labels']) == np.array(results['ensemble_preds'])
        class_accuracies = []

        for i, class_name in enumerate(class_names):
            class_mask = np.array(results['labels']) == i
            if np.any(class_mask):
                class_acc = np.sum(correct_mask & class_mask) / np.sum(class_mask)
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0)

        axes[1, 2].bar(class_names, class_accuracies, alpha=0.8, color='green')
        axes[1, 2].set_title('各类别准确率（集成模型）')
        axes[1, 2].set_ylabel('准确率')
        axes[1, 2].set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/final_comprehensive_results.png',
                   dpi=300, bbox_inches='tight')
        plt.show()

    def save_results(self, results):
        """保存结果"""
        # 保存模型
        torch.save({
            'cnn_model': self.cnn_model.state_dict(),
            'fusion_model': self.fusion_model.state_dict(),
            'label_encoder': self.label_encoder,
            'image_size': self.image_size
        }, f'{self.results_dir}/final_models.pth')

        # 保存随机森林
        import pickle
        with open(f'{self.results_dir}/rf_model.pkl', 'wb') as f:
            pickle.dump(self.rf_model, f)

        # 保存结果
        save_data = {
            'fusion_metrics': results['fusion'],
            'rf_metrics': results['rf'],
            'ensemble_metrics': results['ensemble'],
            'class_names': self.label_encoder.classes_.tolist()
        }

        with open(f'{self.results_dir}/final_results.json', 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        print(f"结果已保存到: {self.results_dir}")

    def run_final_diagnosis(self):
        """运行最终诊断"""
        print("=== 开始最终优化的轴承故障诊断 ===")

        try:
            # 1. 加载数据
            paths, labels = self.load_data()

            # 2. 创建数据加载器
            train_loader, val_loader = self.create_data_loaders(paths, labels)

            # 3. 训练模型
            self.train_models(train_loader, val_loader)

            # 4. 评估模型
            results = self.evaluate_models(val_loader)

            # 5. 可视化结果
            self.plot_comprehensive_results(results)

            # 6. 保存结果
            self.save_results(results)

            print(f"\n=== 最终诊断完成！结果保存在 {self.results_dir} ===")
            print(f"\n最佳性能（集成模型）:")
            print(f"准确率: {results['ensemble']['accuracy']:.4f}")
            print(f"F1分数: {results['ensemble']['f1_score']:.4f}")

            return results

        except Exception as e:
            print(f"诊断过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    # 创建最终优化的诊断系统
    diagnosis_system = FinalOptimizedDiagnosis(
        feature_images_path=feature_images_path,
        image_size=64  # 使用较小的图像尺寸以提高速度
    )

    # 运行诊断
    results = diagnosis_system.run_final_diagnosis()

    return diagnosis_system, results

if __name__ == "__main__":
    diagnosis_system, results = main()