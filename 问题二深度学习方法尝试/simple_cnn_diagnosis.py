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

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class BearingImageDataset(Dataset):
    """轴承图像数据集（单图像版本）"""

    def __init__(self, image_paths, labels, transform=None, image_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            # 加载图像
            if self.image_paths[idx].endswith('.npy'):
                image = np.load(self.image_paths[idx])
                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)
                # 归一化到0-255范围
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
            else:
                image = Image.open(self.image_paths[idx]).convert('RGB')
                image = np.array(image)

            # 确保是3通道
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=2)

            # 转换为PIL图像
            image = Image.fromarray(image.astype(np.uint8))

            if self.transform:
                image = self.transform(image)

            label = self.labels[idx]
            return image, label

        except Exception as e:
            print(f"Error loading image {self.image_paths[idx]}: {e}")
            # 创建一个黑色图像作为替代
            black_image = torch.zeros(3, self.image_size[0], self.image_size[1])
            return black_image, self.labels[idx]

class SimpleCNNClassifier(nn.Module):
    """简单的CNN分类器"""

    def __init__(self, num_classes, use_pretrained=True):
        super(SimpleCNNClassifier, self).__init__()

        if use_pretrained:
            # 使用预训练的ResNet18
            self.backbone = models.resnet18(pretrained=True)
            # 修改最后的全连接层
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        else:
            # 自定义CNN
            self.conv_layers = nn.Sequential(
                # 第一个卷积块
                nn.Conv2d(3, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),

                # 第二个卷积块
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),

                # 第三个卷积块
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),

                # 第四个卷积块
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((7, 7))
            )

            # 分类头
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 7 * 7, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, num_classes)
            )

            self.backbone = None

    def forward(self, x):
        if self.backbone is not None:
            return self.backbone(x)
        else:
            features = self.conv_layers(x)
            output = self.classifier(features)
            return output

class SimpleCNNDiagnosis:
    """简单CNN轴承故障诊断系统"""

    def __init__(self, feature_images_path, image_size=(224, 224), use_pretrained=True):
        self.feature_images_path = feature_images_path
        self.image_size = image_size
        self.use_pretrained = use_pretrained
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.model = None

        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []

        # 创建结果目录
        self.results_dir = "simple_cnn_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def load_and_prepare_data(self, min_samples_per_class=10):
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
            # 如果类别太少，降低要求
            min_samples_per_class = max(1, min_samples_per_class // 2)
            valid_labels = {label for label, count in label_counts.items()
                           if count >= min_samples_per_class}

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

    def get_data_transforms(self):
        """获取数据变换"""
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(self.image_size, scale=(0.8, 1.0)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        return train_transform, val_transform

    def create_data_loaders(self, image_paths, labels, batch_size=16, val_split=0.2):
        """创建数据加载器"""
        train_transform, val_transform = self.get_data_transforms()

        # 分层划分
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            image_paths, labels, test_size=val_split,
            random_state=42, stratify=labels
        )

        # 创建数据集
        train_dataset = BearingImageDataset(train_paths, train_labels, train_transform)
        val_dataset = BearingImageDataset(val_paths, val_labels, val_transform)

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
            num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )

        print(f"训练集: {len(train_dataset)} 个图像")
        print(f"验证集: {len(val_dataset)} 个图像")
        print("类别权重:", {self.label_encoder.classes_[cls]: weight
                          for cls, weight in class_weights.items()})

        return train_loader, val_loader

    def train_model(self, train_loader, val_loader, num_epochs=30, learning_rate=0.001):
        """训练模型"""
        print("开始训练模型...")

        num_classes = len(self.label_encoder.classes_)
        self.model = SimpleCNNClassifier(num_classes, self.use_pretrained).to(self.device)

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
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )

        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(num_epochs):
            start_time = time.time()

            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_idx, (images, labels) in enumerate(train_loader):
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()

                if batch_idx % 10 == 0:
                    print(f'Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx}/{len(train_loader)}], '
                          f'Loss: {loss.item():.4f}')

            # 验证阶段
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

            # 计算准确率
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total

            # 记录历史
            self.train_losses.append(train_loss / len(train_loader))
            self.val_losses.append(val_loss / len(val_loader))
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)

            # 更新学习率
            scheduler.step(val_loss / len(val_loader))

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()

            epoch_time = time.time() - start_time
            print(f'Epoch [{epoch+1}/{num_epochs}] - {epoch_time:.1f}s')
            print(f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Best Val Acc: {best_val_acc:.2f}%')
            print('-' * 60)

        # 加载最佳模型
        self.model.load_state_dict(best_model_state)
        print(f'训练完成！最佳验证准确率: {best_val_acc:.2f}%')

        return self.model

    def evaluate_model(self, val_loader):
        """评估模型"""
        print("评估模型性能...")

        self.model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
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

        # 生成详细报告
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

    def plot_results(self, results):
        """绘制结果"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('简单CNN模型评估结果', fontsize=16)

        # 1. 损失曲线
        axes[0, 0].plot(self.train_losses, label='训练损失', color='blue')
        axes[0, 0].plot(self.val_losses, label='验证损失', color='red')
        axes[0, 0].set_title('训练和验证损失')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 2. 准确率曲线
        axes[0, 1].plot(self.train_accuracies, label='训练准确率', color='blue')
        axes[0, 1].plot(self.val_accuracies, label='验证准确率', color='red')
        axes[0, 1].set_title('训练和验证准确率')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('准确率 (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 混淆矩阵
        cm = confusion_matrix(results['labels'], results['predictions'])
        class_names = self.label_encoder.classes_
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=axes[0, 2])
        axes[0, 2].set_title('混淆矩阵')
        axes[0, 2].set_xlabel('预测标签')
        axes[0, 2].set_ylabel('真实标签')

        # 4. 各类别性能指标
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

            axes[1, 0].bar(x - width, class_metrics[:, 0], width, label='精确率', alpha=0.8)
            axes[1, 0].bar(x, class_metrics[:, 1], width, label='召回率', alpha=0.8)
            axes[1, 0].bar(x + width, class_metrics[:, 2], width, label='F1分数', alpha=0.8)

            axes[1, 0].set_xlabel('类别')
            axes[1, 0].set_ylabel('分数')
            axes[1, 0].set_title('各类别性能指标')
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(class_names_list)
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 5. 预测置信度分布
        if results['probabilities'] is not None:
            max_probs = np.max(results['probabilities'], axis=1)
            correct_mask = np.array(results['predictions']) == np.array(results['labels'])

            axes[1, 1].hist(max_probs[correct_mask], bins=20, alpha=0.7,
                           label='正确预测', color='green', density=True)
            axes[1, 1].hist(max_probs[~correct_mask], bins=20, alpha=0.7,
                           label='错误预测', color='red', density=True)
            axes[1, 1].set_xlabel('最大预测概率')
            axes[1, 1].set_ylabel('密度')
            axes[1, 1].set_title('预测置信度分布')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        # 6. 性能总结
        metrics_summary = [
            results['accuracy'],
            results['precision'],
            results['recall'],
            results['f1_score']
        ]
        metric_names = ['准确率', '精确率', '召回率', 'F1分数']

        bars = axes[1, 2].bar(metric_names, metrics_summary, alpha=0.8)
        axes[1, 2].set_title('模型性能总结')
        axes[1, 2].set_ylabel('分数')
        axes[1, 2].set_ylim(0, 1)

        # 添加数值标签
        for bar, value in zip(bars, metrics_summary):
            axes[1, 2].text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/evaluation_results.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_model(self, results):
        """保存模型和结果"""
        # 保存模型
        model_path = f'{self.results_dir}/simple_cnn_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'label_encoder': self.label_encoder,
            'image_size': self.image_size,
            'use_pretrained': self.use_pretrained,
            'num_classes': len(self.label_encoder.classes_)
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

    def run_diagnosis(self, batch_size=16, num_epochs=30, learning_rate=0.001):
        """运行完整诊断流程"""
        print("=== 开始简单CNN轴承故障诊断 ===")

        try:
            # 1. 加载数据
            image_paths, labels = self.load_and_prepare_data(min_samples_per_class=5)

            # 2. 创建数据加载器
            train_loader, val_loader = self.create_data_loaders(
                image_paths, labels, batch_size=batch_size
            )

            # 3. 训练模型
            self.train_model(train_loader, val_loader, num_epochs=num_epochs,
                           learning_rate=learning_rate)

            # 4. 评估模型
            results = self.evaluate_model(val_loader)

            # 5. 可视化结果
            self.plot_results(results)

            # 6. 保存模型
            self.save_model(results)

            print(f"\n=== 诊断完成！结果保存在 {self.results_dir} 文件夹 ===")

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

    # 创建简单CNN诊断系统
    diagnosis_system = SimpleCNNDiagnosis(
        feature_images_path=feature_images_path,
        image_size=(224, 224),
        use_pretrained=True  # 使用预训练模型
    )

    # 运行诊断
    results = diagnosis_system.run_diagnosis(
        batch_size=16,  # 根据GPU内存调整
        num_epochs=25,
        learning_rate=0.001
    )

    return diagnosis_system, results

if __name__ == "__main__":
    diagnosis_system, results = main()