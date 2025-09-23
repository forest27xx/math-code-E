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
import warnings
import time
from collections import defaultdict, Counter
import glob
import json
from torch.cuda.amp import autocast, GradScaler

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class ResNetFeatureExtractor(nn.Module):
    """基于ResNet的特征提取器"""

    def __init__(self, feature_dim=512, pretrained=True):
        super(ResNetFeatureExtractor, self).__init__()

        # 使用预训练的ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)

        # 移除最后的全连接层
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # 添加自定义的特征投影层
        self.feature_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        features = self.backbone(x)
        features = self.feature_projection(features)
        return features

class MultiScaleCNN(nn.Module):
    """多尺度CNN特征提取器"""

    def __init__(self, input_channels=3, feature_dim=512):
        super(MultiScaleCNN, self).__init__()

        # 多个尺度的卷积分支
        self.branch1 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.branch2 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7))
        )

        # 特征投影
        self.feature_projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        # 多尺度特征提取
        feat1 = self.branch1(x)
        feat2 = self.branch2(x)
        feat3 = self.branch3(x)

        # 特征融合
        combined = torch.cat([feat1, feat2, feat3], dim=1)
        fused = self.fusion(combined)

        # 特征投影
        features = self.feature_projection(fused)

        return features

class AdvancedCNNLSTMClassifier(nn.Module):
    """高级CNN+LSTM分类器"""

    def __init__(self, num_classes, feature_extractor_type='resnet',
                 cnn_feature_dim=512, lstm_hidden_dim=256, lstm_layers=2,
                 dropout=0.5, use_attention=True):
        super(AdvancedCNNLSTMClassifier, self).__init__()

        # 选择特征提取器
        if feature_extractor_type == 'resnet':
            self.feature_extractor = ResNetFeatureExtractor(feature_dim=cnn_feature_dim)
        elif feature_extractor_type == 'multiscale':
            self.feature_extractor = MultiScaleCNN(feature_dim=cnn_feature_dim)
        else:
            raise ValueError("Unsupported feature extractor type")

        # 双向LSTM
        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )

        self.use_attention = use_attention

        if use_attention:
            # 自注意力机制
            self.attention = nn.MultiheadAttention(
                embed_dim=lstm_hidden_dim * 2,
                num_heads=8,
                dropout=dropout
            )

            # 位置编码
            self.pos_encoding = nn.Parameter(torch.randn(100, lstm_hidden_dim * 2))

        # 分类头
        classifier_input_dim = lstm_hidden_dim * 2

        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, lstm_hidden_dim),
            nn.BatchNorm1d(lstm_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_dim, lstm_hidden_dim // 2),
            nn.BatchNorm1d(lstm_hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_dim // 2, num_classes)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()

        # CNN特征提取
        x = x.view(batch_size * seq_len, c, h, w)
        cnn_features = self.feature_extractor(x)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)

        # LSTM处理
        lstm_out, (hidden, cell) = self.lstm(cnn_features)

        if self.use_attention:
            # 添加位置编码
            seq_len = lstm_out.size(1)
            pos_enc = self.pos_encoding[:seq_len, :].unsqueeze(0).expand(batch_size, -1, -1)
            lstm_out = lstm_out + pos_enc

            # 自注意力
            lstm_out_transposed = lstm_out.transpose(0, 1)
            attended_out, attention_weights = self.attention(
                lstm_out_transposed, lstm_out_transposed, lstm_out_transposed
            )
            attended_out = attended_out.transpose(0, 1)

            # 全局平均池化
            pooled_features = torch.mean(attended_out, dim=1)
        else:
            # 简单的全局平均池化
            pooled_features = torch.mean(lstm_out, dim=1)
            attention_weights = None

        # 分类
        output = self.classifier(pooled_features)

        return output, attention_weights

class AdvancedBearingImageDataset(Dataset):
    """高级轴承图像数据集"""

    def __init__(self, sequence_paths, sequence_labels, transform=None,
                 image_size=(224, 224), augment_minority=True):
        self.sequence_paths = sequence_paths
        self.sequence_labels = sequence_labels
        self.transform = transform
        self.image_size = image_size
        self.augment_minority = augment_minority

    def __len__(self):
        return len(self.sequence_paths)

    def __getitem__(self, idx):
        sequence_images = []
        paths = self.sequence_paths[idx]

        for path in paths:
            try:
                # 加载图像
                if path.endswith('.npy'):
                    image = np.load(path)
                    if len(image.shape) == 2:
                        image = np.stack([image] * 3, axis=2)
                    # 归一化到0-255范围
                    if image.max() <= 1.0:
                        image = (image * 255).astype(np.uint8)
                else:
                    image = Image.open(path).convert('RGB')
                    image = np.array(image)

                # 确保是3通道
                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)

                # 转换为PIL图像
                image = Image.fromarray(image.astype(np.uint8))

                if self.transform:
                    image = self.transform(image)

                sequence_images.append(image)

            except Exception as e:
                print(f"Error loading image {path}: {e}")
                # 创建一个黑色图像作为替代
                black_image = torch.zeros(3, self.image_size[0], self.image_size[1])
                sequence_images.append(black_image)

        # 堆叠为序列张量
        sequence_tensor = torch.stack(sequence_images)
        label = self.sequence_labels[idx]

        return sequence_tensor, label

class AdvancedDeepLearningDiagnosis:
    """高级深度学习轴承故障诊断系统"""

    def __init__(self, feature_images_path, image_size=(224, 224), sequence_length=10,
                 feature_extractor_type='resnet'):
        self.feature_images_path = feature_images_path
        self.image_size = image_size
        self.sequence_length = sequence_length
        self.feature_extractor_type = feature_extractor_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.model = None
        self.scaler = GradScaler() if torch.cuda.is_available() else None

        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []

        # 创建结果目录
        self.results_dir = "advanced_deep_learning_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            print(f"使用混合精度训练: {self.scaler is not None}")

    def load_and_prepare_data(self, min_samples_per_class=5):
        """加载和准备图像数据"""
        print("正在加载图像数据...")

        # 查找所有特征图像类型
        feature_types = ['circular_features', 'feature_matrix', 'time_frequency',
                        'complete_time_frequency', 'snowflake', 'complete_improved_snowflake']

        all_image_paths = []
        all_labels = []

        for feature_type in feature_types:
            feature_dir = os.path.join(self.feature_images_path, feature_type)
            if not os.path.exists(feature_dir):
                continue

            # 获取该特征类型下的所有图像
            png_files = glob.glob(os.path.join(feature_dir, "*.png"))
            npy_files = glob.glob(os.path.join(feature_dir, "*.npy"))

            # 优先使用PNG文件
            image_files = png_files if png_files else npy_files

            for img_path in image_files:
                filename = os.path.basename(img_path)
                # 从文件名提取标签
                parts = filename.split('_')
                if len(parts) >= 2:
                    # 尝试不同的标签提取策略
                    label = None
                    for part in parts:
                        if part in ['B', 'IR', 'OR', 'N']:
                            label = part
                            break

                    if label is None and len(parts) >= 3:
                        if parts[1] in ['B', 'IR', 'OR', 'N']:
                            label = parts[1]
                        elif parts[2] in ['B', 'IR', 'OR', 'N']:
                            label = parts[2]

                    if label:
                        all_image_paths.append(img_path)
                        all_labels.append(label)

        if not all_image_paths:
            raise ValueError("未找到任何有效的图像文件！")

        print(f"找到 {len(all_image_paths)} 个图像文件")

        # 统计标签分布并过滤小类
        label_counts = Counter(all_labels)
        print("\n原始标签分布:")
        for label, count in label_counts.items():
            print(f"  {label}: {count} 个样本")

        # 过滤样本数量少的类别
        valid_labels = {label for label, count in label_counts.items()
                       if count >= min_samples_per_class}

        if len(valid_labels) < 2:
            raise ValueError(f"有效类别数量少于2个，请降低min_samples_per_class参数")

        # 过滤数据
        filtered_paths = []
        filtered_labels = []
        for path, label in zip(all_image_paths, all_labels):
            if label in valid_labels:
                filtered_paths.append(path)
                filtered_labels.append(label)

        print(f"\n过滤后的数据: {len(filtered_paths)} 个样本")
        print("过滤后的标签分布:")
        filtered_counts = Counter(filtered_labels)
        for label, count in filtered_counts.items():
            print(f"  {label}: {count} 个样本")

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(filtered_labels)

        return filtered_paths, encoded_labels

    def create_balanced_sequences(self, image_paths, labels):
        """创建平衡的序列数据"""
        print(f"创建长度为 {self.sequence_length} 的平衡序列...")

        # 按标签分组
        label_groups = defaultdict(list)
        for path, label in zip(image_paths, labels):
            label_groups[label].append(path)

        # 计算每个类别可以创建的序列数
        min_sequences = min(len(paths) // self.sequence_length
                          for paths in label_groups.values())

        print(f"每个类别最多可创建 {min_sequences} 个序列")

        sequence_paths = []
        sequence_labels = []

        for label, paths in label_groups.items():
            # 随机打乱
            np.random.shuffle(paths)

            # 创建序列
            for i in range(min_sequences):
                start_idx = i * self.sequence_length
                end_idx = start_idx + self.sequence_length
                sequence_paths.append(paths[start_idx:end_idx])
                sequence_labels.append(label)

        print(f"创建了 {len(sequence_paths)} 个平衡序列")
        print("序列标签分布:")
        seq_counts = Counter(sequence_labels)
        for label, count in seq_counts.items():
            class_name = self.label_encoder.classes_[label]
            print(f"  {class_name}: {count} 个序列")

        return sequence_paths, sequence_labels

    def get_advanced_transforms(self):
        """获取高级数据变换"""
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3))
        ])

        val_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        return train_transform, val_transform

    def create_weighted_dataloader(self, sequence_paths, sequence_labels,
                                 batch_size=16, val_split=0.3):
        """创建加权数据加载器"""
        train_transform, val_transform = self.get_advanced_transforms()

        # 分层划分
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            sequence_paths, sequence_labels, test_size=val_split,
            random_state=42, stratify=sequence_labels
        )

        # 创建数据集
        train_dataset = AdvancedBearingImageDataset(
            train_paths, train_labels, train_transform
        )
        val_dataset = AdvancedBearingImageDataset(
            val_paths, val_labels, val_transform
        )

        # 计算类别权重
        class_counts = Counter(train_labels)
        total_samples = len(train_labels)
        class_weights = {cls: total_samples / count for cls, count in class_counts.items()}

        # 创建样本权重
        sample_weights = [class_weights[label] for label in train_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        # 创建数据加载器
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler,
            num_workers=4, pin_memory=True, drop_last=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )

        print(f"训练集: {len(train_dataset)} 个序列")
        print(f"验证集: {len(val_dataset)} 个序列")
        print("类别权重:", {self.label_encoder.classes_[cls]: weight
                          for cls, weight in class_weights.items()})

        return train_loader, val_loader

    def create_advanced_model(self, num_classes):
        """创建高级CNN+LSTM模型"""
        model = AdvancedCNNLSTMClassifier(
            num_classes=num_classes,
            feature_extractor_type=self.feature_extractor_type,
            cnn_feature_dim=512,
            lstm_hidden_dim=256,
            lstm_layers=2,
            dropout=0.5,
            use_attention=True
        )

        return model.to(self.device)

    def train_with_advanced_techniques(self, train_loader, val_loader, num_epochs=50,
                                     learning_rate=0.001, weight_decay=1e-4):
        """使用高级技术训练模型"""
        print("开始高级训练...")

        num_classes = len(self.label_encoder.classes_)
        self.model = self.create_advanced_model(num_classes)

        # 计算类别权重用于损失函数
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
        optimizer = optim.AdamW(self.model.parameters(), lr=learning_rate,
                               weight_decay=weight_decay)

        # 学习率调度器
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=learning_rate * 3,
            steps_per_epoch=len(train_loader),
            epochs=num_epochs,
            pct_start=0.3
        )

        best_val_acc = 0.0
        best_model_state = None
        patience = 10
        patience_counter = 0

        for epoch in range(num_epochs):
            start_time = time.time()

            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_idx, (sequences, labels) in enumerate(train_loader):
                sequences, labels = sequences.to(self.device), labels.to(self.device)

                optimizer.zero_grad()

                if self.scaler:  # 混合精度训练
                    with autocast():
                        outputs, _ = self.model(sequences)
                        loss = criterion(outputs, labels)

                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    outputs, _ = self.model(sequences)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                scheduler.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()

                if batch_idx % 10 == 0:
                    current_lr = scheduler.get_last_lr()[0]
                    print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], '
                          f'Loss: {loss.item():.4f}, LR: {current_lr:.6f}')

            # 验证阶段
            val_results = self.validate_model(val_loader, criterion)

            # 计算准确率
            train_acc = 100. * train_correct / train_total
            val_acc = val_results['accuracy'] * 100

            # 记录历史
            self.train_losses.append(train_loss / len(train_loader))
            self.val_losses.append(val_results['loss'])
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.learning_rates.append(scheduler.get_last_lr()[0])

            # 早停和最佳模型保存
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1

            epoch_time = time.time() - start_time
            print(f'Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.1f}s')
            print(f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_results["loss"]:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Best Val Acc: {best_val_acc:.2f}%')
            print('-' * 80)

            # 早停
            if patience_counter >= patience:
                print(f"早停：验证准确率在 {patience} 个epoch内没有改善")
                break

        # 加载最佳模型
        self.model.load_state_dict(best_model_state)
        print(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%')

        return self.model

    def validate_model(self, val_loader, criterion):
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences, labels = sequences.to(self.device), labels.to(self.device)

                if self.scaler:
                    with autocast():
                        outputs, _ = self.model(sequences)
                        loss = criterion(outputs, labels)
                else:
                    outputs, _ = self.model(sequences)
                    loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        return {
            'loss': val_loss / len(val_loader),
            'accuracy': val_correct / val_total
        }

    def comprehensive_evaluation(self, val_loader):
        """综合评估模型"""
        print("进行综合模型评估...")

        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []

        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences, labels = sequences.to(self.device), labels.to(self.device)

                if self.scaler:
                    with autocast():
                        outputs, attention_weights = self.model(sequences)
                else:
                    outputs, attention_weights = self.model(sequences)

                probabilities = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        # 计算评估指标
        metrics = {
            'accuracy': accuracy_score(all_labels, all_predictions),
            'precision': precision_score(all_labels, all_predictions, average='weighted'),
            'recall': recall_score(all_labels, all_predictions, average='weighted'),
            'f1_score': f1_score(all_labels, all_predictions, average='weighted'),
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities
        }

        # 计算每个类别的指标
        class_names = self.label_encoder.classes_
        class_report = classification_report(
            all_labels, all_predictions, target_names=class_names, output_dict=True
        )

        print(f"综合评估结果:")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1分数: {metrics['f1_score']:.4f}")

        print("\n详细分类报告:")
        print(classification_report(all_labels, all_predictions, target_names=class_names))

        metrics['class_report'] = class_report
        return metrics

    def plot_comprehensive_results(self, results):
        """绘制综合结果"""
        fig = plt.figure(figsize=(20, 15))

        # 1. 训练历史 (2x2的子图)
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # 损失曲线
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(self.train_losses, label='训练损失', color='blue')
        ax1.plot(self.val_losses, label='验证损失', color='red')
        ax1.set_title('训练和验证损失')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('损失')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 准确率曲线
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(self.train_accuracies, label='训练准确率', color='blue')
        ax2.plot(self.val_accuracies, label='验证准确率', color='red')
        ax2.set_title('训练和验证准确率')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('准确率 (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 学习率曲线
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(self.learning_rates, color='green')
        ax3.set_title('学习率变化')
        ax3.set_xlabel('步数')
        ax3.set_ylabel('学习率')
        ax3.grid(True, alpha=0.3)

        # 混淆矩阵
        ax4 = fig.add_subplot(gs[0, 3])
        cm = confusion_matrix(results['labels'], results['predictions'])
        class_names = self.label_encoder.classes_
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=ax4)
        ax4.set_title('混淆矩阵')
        ax4.set_xlabel('预测标签')
        ax4.set_ylabel('真实标签')

        # 2. 各类别性能指标
        ax5 = fig.add_subplot(gs[1, :2])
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

            ax5.bar(x - width, class_metrics[:, 0], width, label='精确率', alpha=0.8)
            ax5.bar(x, class_metrics[:, 1], width, label='召回率', alpha=0.8)
            ax5.bar(x + width, class_metrics[:, 2], width, label='F1分数', alpha=0.8)

            ax5.set_xlabel('类别')
            ax5.set_ylabel('分数')
            ax5.set_title('各类别性能指标')
            ax5.set_xticks(x)
            ax5.set_xticklabels(class_names_list)
            ax5.legend()
            ax5.grid(True, alpha=0.3)

        # 3. 预测置信度分布
        ax6 = fig.add_subplot(gs[1, 2:])
        if results['probabilities'] is not None:
            max_probs = np.max(results['probabilities'], axis=1)
            correct_mask = np.array(results['predictions']) == np.array(results['labels'])

            ax6.hist(max_probs[correct_mask], bins=20, alpha=0.7,
                    label='正确预测', color='green', density=True)
            ax6.hist(max_probs[~correct_mask], bins=20, alpha=0.7,
                    label='错误预测', color='red', density=True)
            ax6.set_xlabel('最大预测概率')
            ax6.set_ylabel('密度')
            ax6.set_title('预测置信度分布')
            ax6.legend()
            ax6.grid(True, alpha=0.3)

        # 4. ROC曲线（如果是二分类或多分类）
        if len(class_names) <= 4:  # 只为少数类别绘制ROC
            ax7 = fig.add_subplot(gs[2, :])

            for i, class_name in enumerate(class_names):
                # 二分类ROC
                y_binary = (np.array(results['labels']) == i).astype(int)
                y_scores = np.array(results['probabilities'])[:, i]

                fpr, tpr, _ = roc_curve(y_binary, y_scores)
                roc_auc = auc(fpr, tpr)

                ax7.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.3f})')

            ax7.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax7.set_xlabel('假正率')
            ax7.set_ylabel('真正率')
            ax7.set_title('ROC 曲线')
            ax7.legend()
            ax7.grid(True, alpha=0.3)

        plt.suptitle('高级CNN+LSTM模型综合评估结果', fontsize=16)
        plt.savefig(f'{self.results_dir}/comprehensive_results.png',
                   dpi=300, bbox_inches='tight')
        plt.show()

    def save_advanced_model(self, results):
        """保存高级模型和结果"""
        # 保存模型
        model_path = f'{self.results_dir}/advanced_cnn_lstm_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'label_encoder': self.label_encoder,
            'image_size': self.image_size,
            'sequence_length': self.sequence_length,
            'feature_extractor_type': self.feature_extractor_type,
            'model_config': {
                'num_classes': len(self.label_encoder.classes_),
                'cnn_feature_dim': 512,
                'lstm_hidden_dim': 256,
                'lstm_layers': 2,
                'dropout': 0.5
            }
        }, model_path)

        # 保存结果
        results_path = f'{self.results_dir}/evaluation_results.json'
        save_results = {
            'accuracy': float(results['accuracy']),
            'precision': float(results['precision']),
            'recall': float(results['recall']),
            'f1_score': float(results['f1_score']),
            'class_report': results['class_report']
        }

        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(save_results, f, ensure_ascii=False, indent=2)

        print(f"模型已保存到: {model_path}")
        print(f"结果已保存到: {results_path}")

    def run_advanced_diagnosis(self, batch_size=4, num_epochs=30, learning_rate=0.001):
        """运行高级诊断流程"""
        print("=== 开始高级深度学习轴承故障诊断 ===")

        try:
            # 1. 加载数据
            image_paths, labels = self.load_and_prepare_data()

            # 2. 创建平衡序列
            sequence_paths, sequence_labels = self.create_balanced_sequences(image_paths, labels)

            # 3. 创建数据加载器
            train_loader, val_loader = self.create_weighted_dataloader(
                sequence_paths, sequence_labels, batch_size=batch_size
            )

            # 4. 训练模型
            self.train_with_advanced_techniques(
                train_loader, val_loader, num_epochs=num_epochs,
                learning_rate=learning_rate
            )

            # 5. 综合评估
            results = self.comprehensive_evaluation(val_loader)

            # 6. 可视化结果
            self.plot_comprehensive_results(results)

            # 7. 保存模型和结果
            self.save_advanced_model(results)

            print(f"\n=== 高级诊断完成！结果保存在 {self.results_dir} 文件夹 ===")

            return results

        except Exception as e:
            print(f"诊断过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    # 设置参数
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    # 创建高级诊断系统
    diagnosis_system = AdvancedDeepLearningDiagnosis(
        feature_images_path=feature_images_path,
        image_size=(224, 224),
        sequence_length=3,  # 每个序列包含3张图像
        feature_extractor_type='resnet'  # 或 'multiscale'
    )

    # 运行高级诊断
    results = diagnosis_system.run_advanced_diagnosis(
        batch_size=2,  # 根据GPU内存调整
        num_epochs=25,
        learning_rate=0.001
    )

    return diagnosis_system, results

if __name__ == "__main__":
    diagnosis_system, results = main()