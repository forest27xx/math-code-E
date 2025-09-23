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
from torchvision import transforms, models
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.ensemble import VotingClassifier
import warnings
import time
from collections import defaultdict, Counter
import glob
import json
# import cv2  # 如果没有安装opencv，注释掉这行

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class EnhancedBearingDataset(Dataset):
    """增强的轴承图像数据集"""

    def __init__(self, image_paths, labels, transform=None, image_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def load_and_preprocess_image(self, path):
        """加载和预处理图像"""
        try:
            if path.endswith('.npy'):
                # 加载numpy文件
                image = np.load(path)

                # 处理不同维度的数组
                if len(image.shape) == 1:
                    # 1D数组，重塑为2D
                    size = int(np.sqrt(len(image)))
                    if size * size == len(image):
                        image = image.reshape(size, size)
                    else:
                        # 如果不是完全平方数，填充到最近的平方数
                        size = int(np.sqrt(len(image))) + 1
                        padded = np.zeros(size * size)
                        padded[:len(image)] = image
                        image = padded.reshape(size, size)

                if len(image.shape) == 2:
                    # 2D灰度图像，转换为RGB
                    image = np.stack([image] * 3, axis=2)

                # 归一化到0-255
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)

            else:
                # 加载图像文件
                try:
                    image = np.array(Image.open(path).convert('RGB'))
                except Exception:
                    # 如果PIL无法加载，使用numpy创建默认图像
                    image = np.zeros((224, 224, 3), dtype=np.uint8)

            # 确保是3通道
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=2)
            elif image.shape[2] == 1:
                image = np.repeat(image, 3, axis=2)

            # 转换为PIL图像
            image = Image.fromarray(image.astype(np.uint8))

            return image

        except Exception as e:
            print(f"Error loading image {path}: {e}")
            # 返回黑色图像作为后备
            return Image.new('RGB', self.image_size, (0, 0, 0))

    def __getitem__(self, idx):
        image = self.load_and_preprocess_image(self.image_paths[idx])

        if self.transform:
            image = self.transform(image)

        return image, self.labels[idx]

class ImprovedResNet(nn.Module):
    """改进的ResNet模型"""

    def __init__(self, num_classes, pretrained=True, dropout_rate=0.5):
        super(ImprovedResNet, self).__init__()

        # 使用ResNet50作为骨干网络
        self.backbone = models.resnet50(pretrained=pretrained)

        # 获取特征维度
        feature_dim = self.backbone.fc.in_features

        # 移除原始分类层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # 添加注意力机制
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, feature_dim // 16),
            nn.ReLU(),
            nn.Linear(feature_dim // 16, feature_dim),
            nn.Sigmoid()
        )

        # 改进的分类头
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.BatchNorm1d(feature_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # 提取特征
        features = self.backbone(x)  # [batch_size, 2048, 7, 7]

        # 注意力机制
        attention_weights = self.attention(features)  # [batch_size, 2048]
        attention_weights = attention_weights.unsqueeze(2).unsqueeze(3)  # [batch_size, 2048, 1, 1]

        # 应用注意力权重
        weighted_features = features * attention_weights

        # 分类
        output = self.classifier(weighted_features)

        return output

class MultiScaleFeatureExtractor(nn.Module):
    """多尺度特征提取器"""

    def __init__(self, num_classes):
        super(MultiScaleFeatureExtractor, self).__init__()

        # 多个不同尺度的分支
        self.branch1 = self._make_branch(3, 64, kernel_size=3)
        self.branch2 = self._make_branch(3, 64, kernel_size=5)
        self.branch3 = self._make_branch(3, 64, kernel_size=7)

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(192, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def _make_branch(self, in_channels, out_channels, kernel_size):
        padding = kernel_size // 2
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x):
        # 多尺度特征提取
        feat1 = self.branch1(x)
        feat2 = self.branch2(x)
        feat3 = self.branch3(x)

        # 特征融合
        combined = torch.cat([feat1, feat2, feat3], dim=1)
        fused = self.fusion(combined)

        # 分类
        output = self.classifier(fused)

        return output

class ImprovedBearingDiagnosis:
    """改进的轴承故障诊断系统"""

    def __init__(self, feature_images_path, image_size=(224, 224), model_type='resnet'):
        self.feature_images_path = feature_images_path
        self.image_size = image_size
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.models = {}

        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'lr': []
        }

        # 结果目录
        self.results_dir = "improved_diagnosis_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def load_and_analyze_data(self):
        """加载和分析数据"""
        print("正在分析和加载图像数据...")

        all_paths = []
        all_labels = []

        # 搜索所有特征图像
        feature_dirs = ['circular_features', 'feature_matrix', 'time_frequency',
                       'complete_time_frequency', 'snowflake', 'complete_improved_snowflake']

        for feature_dir in feature_dirs:
            dir_path = os.path.join(self.feature_images_path, feature_dir)
            if not os.path.exists(dir_path):
                continue

            # 查找PNG和NPY文件
            png_files = glob.glob(os.path.join(dir_path, "*.png"))
            npy_files = glob.glob(os.path.join(dir_path, "*.npy"))

            all_files = png_files + npy_files

            for file_path in all_files:
                filename = os.path.basename(file_path)

                # 多种策略提取标签
                label = self.extract_label_from_filename(filename)

                if label:
                    all_paths.append(file_path)
                    all_labels.append(label)

        if not all_paths:
            raise ValueError("未找到任何有效的图像文件！")

        print(f"总共找到 {len(all_paths)} 个图像文件")

        # 分析标签分布
        label_counts = Counter(all_labels)
        print("\n标签分布:")
        for label, count in sorted(label_counts.items()):
            print(f"  {label}: {count} 个样本")

        # 过滤数据
        min_samples = 10
        valid_labels = set()

        while len(valid_labels) < 2 and min_samples > 1:
            valid_labels = {label for label, count in label_counts.items()
                           if count >= min_samples}
            if len(valid_labels) < 2:
                min_samples -= 1

        # 过滤样本
        filtered_paths = []
        filtered_labels = []

        for path, label in zip(all_paths, all_labels):
            if label in valid_labels:
                filtered_paths.append(path)
                filtered_labels.append(label)

        print(f"\n过滤后: {len(filtered_paths)} 个样本")
        print(f"有效类别: {sorted(valid_labels)}")

        # 数据平衡分析
        final_counts = Counter(filtered_labels)
        max_count = max(final_counts.values())
        min_count = min(final_counts.values())
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')

        print(f"数据不平衡比例: {imbalance_ratio:.2f}")

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(filtered_labels)

        return filtered_paths, encoded_labels

    def extract_label_from_filename(self, filename):
        """从文件名提取标签的多种策略"""
        parts = filename.replace('.', '_').split('_')

        # 常见的故障类型
        fault_types = ['B', 'IR', 'OR', 'N', 'Normal', 'Ball', 'Inner', 'Outer']

        # 策略1: 直接匹配
        for part in parts:
            if part in ['B', 'IR', 'OR', 'N']:
                return part

        # 策略2: 部分匹配
        for part in parts:
            part_upper = part.upper()
            if 'BALL' in part_upper or part_upper == 'B':
                return 'B'
            elif 'INNER' in part_upper or part_upper == 'IR':
                return 'IR'
            elif 'OUTER' in part_upper or part_upper == 'OR':
                return 'OR'
            elif 'NORMAL' in part_upper or part_upper == 'N':
                return 'N'

        # 策略3: 位置推断
        if len(parts) >= 3:
            if parts[1] in ['B', 'IR', 'OR', 'N']:
                return parts[1]
            elif parts[2] in ['B', 'IR', 'OR', 'N']:
                return parts[2]

        return None

    def get_advanced_transforms(self):
        """获取高级数据变换"""

        # 训练时的数据增强
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(self.image_size, scale=(0.85, 1.0)),
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
        ])

        # 验证时的变换
        val_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        return train_transform, val_transform

    def create_balanced_dataloaders(self, image_paths, labels, batch_size=16, val_split=0.25):
        """创建平衡的数据加载器"""

        train_transform, val_transform = self.get_advanced_transforms()

        # 分层划分
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            image_paths, labels, test_size=val_split, random_state=42, stratify=labels
        )

        # 创建数据集
        train_dataset = EnhancedBearingDataset(train_paths, train_labels, train_transform)
        val_dataset = EnhancedBearingDataset(val_paths, val_labels, val_transform)

        # 计算类别权重用于加权采样
        class_counts = Counter(train_labels)
        total_samples = len(train_labels)

        # 计算每个样本的权重
        sample_weights = []
        for label in train_labels:
            weight = total_samples / (len(class_counts) * class_counts[label])
            sample_weights.append(weight)

        # 创建加权采样器
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )

        print(f"训练集: {len(train_dataset)} 个样本")
        print(f"验证集: {len(val_dataset)} 个样本")

        return train_loader, val_loader

    def create_model(self, num_classes):
        """创建模型"""
        if self.model_type == 'resnet':
            model = ImprovedResNet(num_classes, pretrained=True, dropout_rate=0.5)
        elif self.model_type == 'multiscale':
            model = MultiScaleFeatureExtractor(num_classes)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")

        return model.to(self.device)

    def train_model(self, train_loader, val_loader, num_epochs=40, learning_rate=0.001):
        """训练模型"""
        print(f"开始训练{self.model_type}模型...")

        num_classes = len(self.label_encoder.classes_)
        model = self.create_model(num_classes)

        # 计算类别权重
        train_labels = []
        for _, labels in train_loader:
            train_labels.extend(labels.numpy())

        class_counts = Counter(train_labels)
        total = len(train_labels)
        class_weights = torch.tensor([
            total / class_counts[i] for i in range(num_classes)
        ]).float().to(self.device)

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

        # 学习率调度
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=learning_rate * 10,
            steps_per_epoch=len(train_loader),
            epochs=num_epochs,
            pct_start=0.3,
            anneal_strategy='cos'
        )

        best_val_acc = 0.0
        best_model_state = None
        patience = 15
        patience_counter = 0

        for epoch in range(num_epochs):
            start_time = time.time()

            # 训练阶段
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()

                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()
                scheduler.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()

                if batch_idx % 20 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], '
                          f'Loss: {loss.item():.4f}, LR: {scheduler.get_last_lr()[0]:.6f}')

            # 验证阶段
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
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
            self.history['lr'].append(scheduler.get_last_lr()[0])

            # 早停检查
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1

            epoch_time = time.time() - start_time
            print(f'Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.1f}s')
            print(f'Train: Loss={train_loss/len(train_loader):.4f}, Acc={train_acc:.2f}%')
            print(f'Val: Loss={val_loss/len(val_loader):.4f}, Acc={val_acc:.2f}%')
            print(f'Best Val Acc: {best_val_acc:.2f}%')
            print('-' * 80)

            # 早停
            if patience_counter >= patience:
                print(f"早停：验证准确率连续 {patience} 个epoch未改善")
                break

        # 加载最佳模型
        model.load_state_dict(best_model_state)
        self.models[self.model_type] = model

        print(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%')
        return model

    def comprehensive_evaluation(self, model, val_loader):
        """综合评估"""
        print("进行综合评估...")

        model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = model(images)
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        # 计算指标
        metrics = {
            'accuracy': accuracy_score(all_labels, all_predictions),
            'precision': precision_score(all_labels, all_predictions, average='weighted'),
            'recall': recall_score(all_labels, all_predictions, average='weighted'),
            'f1_score': f1_score(all_labels, all_predictions, average='weighted'),
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }

        # 详细分类报告
        class_names = self.label_encoder.classes_
        report = classification_report(all_labels, all_predictions,
                                     target_names=class_names, output_dict=True)

        print(f"模型评估结果:")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1分数: {metrics['f1_score']:.4f}")

        print("\n详细分类报告:")
        print(classification_report(all_labels, all_predictions, target_names=class_names))

        metrics['class_report'] = report
        return metrics

    def plot_comprehensive_results(self, results):
        """绘制综合结果"""
        fig = plt.figure(figsize=(20, 16))

        # 创建网格布局
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

        # 1. 训练历史 - 损失
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(self.history['train_loss'], label='训练损失', color='blue', linewidth=2)
        ax1.plot(self.history['val_loss'], label='验证损失', color='red', linewidth=2)
        ax1.set_title('训练和验证损失', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. 训练历史 - 准确率
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(self.history['train_acc'], label='训练准确率', color='blue', linewidth=2)
        ax2.plot(self.history['val_acc'], label='验证准确率', color='red', linewidth=2)
        ax2.set_title('训练和验证准确率', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('准确率 (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. 学习率变化
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(self.history['lr'], color='green', linewidth=2)
        ax3.set_title('学习率变化', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Step')
        ax3.set_ylabel('学习率')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)

        # 4. 性能指标总结
        ax4 = fig.add_subplot(gs[0, 3])
        metrics_values = [results['accuracy'], results['precision'],
                         results['recall'], results['f1_score']]
        metrics_names = ['准确率', '精确率', '召回率', 'F1分数']
        bars = ax4.bar(metrics_names, metrics_values, alpha=0.8,
                      color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
        ax4.set_title('模型性能总结', fontsize=12, fontweight='bold')
        ax4.set_ylabel('分数')
        ax4.set_ylim(0, 1)

        # 添加数值标签
        for bar, value in zip(bars, metrics_values):
            ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

        # 5. 混淆矩阵
        ax5 = fig.add_subplot(gs[1, :2])
        cm = confusion_matrix(results['labels'], results['predictions'])
        class_names = self.label_encoder.classes_
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=ax5)
        ax5.set_title('混淆矩阵', fontsize=12, fontweight='bold')
        ax5.set_xlabel('预测标签')
        ax5.set_ylabel('真实标签')

        # 6. 各类别性能指标
        ax6 = fig.add_subplot(gs[1, 2:])
        class_metrics = []
        class_names_list = []

        for class_name in class_names:
            if class_name in results['class_report']:
                class_metrics.append([
                    results['class_report'][class_name]['precision'],
                    results['class_report'][class_name]['recall'],
                    results['class_report'][class_name]['f1-score']
                ])
                class_names_list.append(class_name)

        if class_metrics:
            class_metrics = np.array(class_metrics)
            x = np.arange(len(class_names_list))
            width = 0.25

            ax6.bar(x - width, class_metrics[:, 0], width, label='精确率', alpha=0.8)
            ax6.bar(x, class_metrics[:, 1], width, label='召回率', alpha=0.8)
            ax6.bar(x + width, class_metrics[:, 2], width, label='F1分数', alpha=0.8)

            ax6.set_xlabel('类别')
            ax6.set_ylabel('分数')
            ax6.set_title('各类别性能指标', fontsize=12, fontweight='bold')
            ax6.set_xticks(x)
            ax6.set_xticklabels(class_names_list)
            ax6.legend()
            ax6.grid(True, alpha=0.3)

        # 7. 预测置信度分布
        ax7 = fig.add_subplot(gs[2, :2])
        if results['probabilities'] is not None:
            max_probs = np.max(results['probabilities'], axis=1)
            correct_mask = np.array(results['predictions']) == np.array(results['labels'])

            ax7.hist(max_probs[correct_mask], bins=20, alpha=0.7,
                    label='正确预测', color='green', density=True)
            ax7.hist(max_probs[~correct_mask], bins=20, alpha=0.7,
                    label='错误预测', color='red', density=True)
            ax7.set_xlabel('最大预测概率')
            ax7.set_ylabel('密度')
            ax7.set_title('预测置信度分布', fontsize=12, fontweight='bold')
            ax7.legend()
            ax7.grid(True, alpha=0.3)

        # 8. ROC曲线（多分类情况下为每个类别）
        ax8 = fig.add_subplot(gs[2, 2:])
        if len(class_names) <= 6:  # 只为较少类别绘制ROC
            for i, class_name in enumerate(class_names):
                y_binary = (np.array(results['labels']) == i).astype(int)
                y_scores = np.array(results['probabilities'])[:, i]

                fpr, tpr, _ = roc_curve(y_binary, y_scores)
                roc_auc = auc(fpr, tpr)

                ax8.plot(fpr, tpr, label=f'{class_name} (AUC={roc_auc:.3f})', linewidth=2)

            ax8.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax8.set_xlabel('假正率')
            ax8.set_ylabel('真正率')
            ax8.set_title('ROC曲线', fontsize=12, fontweight='bold')
            ax8.legend()
            ax8.grid(True, alpha=0.3)

        # 9. 类别样本分布
        ax9 = fig.add_subplot(gs[3, :2])
        unique_labels, counts = np.unique(results['labels'], return_counts=True)
        label_names = [class_names[i] for i in unique_labels]

        bars = ax9.bar(label_names, counts, alpha=0.8, color='lightblue')
        ax9.set_title('测试集类别分布', fontsize=12, fontweight='bold')
        ax9.set_ylabel('样本数量')

        # 添加数值标签
        for bar, count in zip(bars, counts):
            ax9.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontweight='bold')

        # 10. 错误分析
        ax10 = fig.add_subplot(gs[3, 2:])
        error_matrix = np.zeros((len(class_names), len(class_names)))

        for true_label, pred_label in zip(results['labels'], results['predictions']):
            if true_label != pred_label:
                error_matrix[true_label, pred_label] += 1

        sns.heatmap(error_matrix, annot=True, fmt='.0f', cmap='Reds',
                   xticklabels=class_names, yticklabels=class_names, ax=ax10)
        ax10.set_title('错误分类分析', fontsize=12, fontweight='bold')
        ax10.set_xlabel('预测类别')
        ax10.set_ylabel('真实类别')

        plt.suptitle(f'改进的{self.model_type.upper()}模型 - 轴承故障诊断综合评估',
                    fontsize=16, fontweight='bold')

        plt.savefig(f'{self.results_dir}/comprehensive_evaluation.png',
                   dpi=300, bbox_inches='tight')
        plt.show()

    def save_results(self, model, results):
        """保存模型和结果"""
        # 保存模型
        model_path = f'{self.results_dir}/improved_{self.model_type}_model.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'label_encoder': self.label_encoder,
            'model_type': self.model_type,
            'image_size': self.image_size,
            'num_classes': len(self.label_encoder.classes_),
            'class_names': self.label_encoder.classes_.tolist()
        }, model_path)

        # 保存训练历史
        history_df = pd.DataFrame(self.history)
        history_df.to_csv(f'{self.results_dir}/training_history.csv', index=False)

        # 保存评估结果
        results_data = {
            'model_type': self.model_type,
            'accuracy': float(results['accuracy']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1_score': float(results['f1_score']),
            'class_names': self.label_encoder.classes_.tolist(),
            'class_report': results['class_report']
        }

        with open(f'{self.results_dir}/evaluation_results.json', 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)

        print(f"模型已保存到: {model_path}")
        print(f"结果已保存到: {self.results_dir}")

    def run_improved_diagnosis(self, batch_size=8, num_epochs=30, learning_rate=0.001):
        """运行改进的诊断流程"""
        print("=== 开始改进的轴承故障诊断 ===")

        try:
            # 1. 加载和分析数据
            image_paths, labels = self.load_and_analyze_data()

            # 2. 创建数据加载器
            train_loader, val_loader = self.create_balanced_dataloaders(
                image_paths, labels, batch_size=batch_size
            )

            # 3. 训练模型
            model = self.train_model(train_loader, val_loader,
                                   num_epochs=num_epochs, learning_rate=learning_rate)

            # 4. 评估模型
            results = self.comprehensive_evaluation(model, val_loader)

            # 5. 可视化结果
            self.plot_comprehensive_results(results)

            # 6. 保存结果
            self.save_results(model, results)

            print(f"\n=== 改进诊断完成！结果保存在 {self.results_dir} ===")

            return results

        except Exception as e:
            print(f"诊断过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    # 创建改进的诊断系统
    diagnosis_system = ImprovedBearingDiagnosis(
        feature_images_path=feature_images_path,
        image_size=(224, 224),
        model_type='resnet'  # 或 'multiscale'
    )

    # 运行诊断
    results = diagnosis_system.run_improved_diagnosis(
        batch_size=8,
        num_epochs=25,
        learning_rate=0.001
    )

    if results:
        print(f"\n最终结果:")
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"F1分数: {results['f1_score']:.4f}")

    return diagnosis_system, results

if __name__ == "__main__":
    diagnosis_system, results = main()