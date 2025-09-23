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
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
import time
from collections import defaultdict
import glob

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class BearingImageDataset(Dataset):
    """轴承图像数据集"""

    def __init__(self, image_paths, labels, transform=None, image_size=(224, 224)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 加载图像
        if self.image_paths[idx].endswith('.npy'):
            # 如果是numpy文件，直接加载
            image = np.load(self.image_paths[idx])
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=2)  # 转换为3通道
        else:
            # 如果是图像文件
            image = Image.open(self.image_paths[idx]).convert('RGB')
            image = np.array(image)

        # 确保图像是3通道的
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=2)

        # 转换为PIL图像以便应用transform
        image = Image.fromarray(image.astype(np.uint8))

        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label

class CNNFeatureExtractor(nn.Module):
    """CNN特征提取器"""

    def __init__(self, input_channels=3, feature_dim=512):
        super(CNNFeatureExtractor, self).__init__()

        # 卷积层
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)

        # 批标准化
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        # 池化层
        self.pool = nn.MaxPool2d(2, 2)
        self.adaptive_pool = nn.AdaptiveAvgPool2d((7, 7))

        # Dropout
        self.dropout = nn.Dropout(0.5)

        # 全连接层
        self.fc = nn.Linear(256 * 7 * 7, feature_dim)

    def forward(self, x):
        # 第一个卷积块
        x = self.pool(F.relu(self.bn1(self.conv1(x))))

        # 第二个卷积块
        x = self.pool(F.relu(self.bn2(self.conv2(x))))

        # 第三个卷积块
        x = self.pool(F.relu(self.bn3(self.conv3(x))))

        # 第四个卷积块
        x = self.pool(F.relu(self.bn4(self.conv4(x))))

        # 自适应池化
        x = self.adaptive_pool(x)

        # 展平
        x = x.view(x.size(0), -1)

        # 特征提取
        x = self.dropout(x)
        features = F.relu(self.fc(x))

        return features

class CNNLSTMClassifier(nn.Module):
    """CNN+LSTM混合分类器"""

    def __init__(self, num_classes, cnn_feature_dim=512, lstm_hidden_dim=256,
                 lstm_layers=2, dropout=0.5):
        super(CNNLSTMClassifier, self).__init__()

        # CNN特征提取器
        self.cnn_feature_extractor = CNNFeatureExtractor(feature_dim=cnn_feature_dim)

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=True
        )

        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_hidden_dim * 2,  # 双向LSTM
            num_heads=8,
            dropout=dropout
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden_dim * 2, lstm_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden_dim, num_classes)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()

        # 重塑输入以便CNN处理
        x = x.view(batch_size * seq_len, c, h, w)

        # CNN特征提取
        cnn_features = self.cnn_feature_extractor(x)

        # 重塑为序列格式 (batch_size, seq_len, feature_dim)
        cnn_features = cnn_features.view(batch_size, seq_len, -1)

        # LSTM处理
        lstm_out, (hidden, cell) = self.lstm(cnn_features)

        # 注意力机制
        # 转换维度以适应注意力层 (seq_len, batch_size, feature_dim)
        lstm_out_transposed = lstm_out.transpose(0, 1)
        attended_out, attention_weights = self.attention(
            lstm_out_transposed, lstm_out_transposed, lstm_out_transposed
        )

        # 转换回 (batch_size, seq_len, feature_dim)
        attended_out = attended_out.transpose(0, 1)

        # 全局平均池化
        pooled_features = torch.mean(attended_out, dim=1)

        # 分类
        output = self.classifier(pooled_features)

        return output, attention_weights

class DeepLearningBearingDiagnosis:
    """基于深度学习的轴承故障诊断系统"""

    def __init__(self, feature_images_path, image_size=(224, 224), sequence_length=10):
        self.feature_images_path = feature_images_path
        self.image_size = image_size
        self.sequence_length = sequence_length
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.model = None
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []

        # 创建结果目录
        self.results_dir = "deep_learning_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def load_and_prepare_data(self):
        """加载和准备图像数据"""
        print("正在加载图像数据...")

        # 查找所有特征图像类型
        feature_types = ['circular_features', 'feature_matrix', 'time_frequency', 'complete_time_frequency']

        all_image_paths = []
        all_labels = []

        for feature_type in feature_types:
            feature_dir = os.path.join(self.feature_images_path, feature_type)
            if not os.path.exists(feature_dir):
                continue

            # 获取该特征类型下的所有图像
            png_files = glob.glob(os.path.join(feature_dir, "*.png"))
            npy_files = glob.glob(os.path.join(feature_dir, "*.npy"))

            # 优先使用PNG文件，如果没有则使用NPY文件
            image_files = png_files if png_files else npy_files

            for img_path in image_files:
                filename = os.path.basename(img_path)
                # 从文件名提取标签 (假设格式为 feature_type_LABEL_XXX.ext)
                parts = filename.split('_')
                if len(parts) >= 3:
                    label = parts[-2] if parts[-2] in ['B', 'IR', 'OR', 'N'] else parts[1]
                    all_image_paths.append(img_path)
                    all_labels.append(label)

        if not all_image_paths:
            raise ValueError("未找到任何图像文件！")

        print(f"找到 {len(all_image_paths)} 个图像文件")

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(all_labels)

        # 统计标签分布
        unique_labels, counts = np.unique(all_labels, return_counts=True)
        print("\n标签分布:")
        for label, count in zip(unique_labels, counts):
            print(f"  {label}: {count} 个样本")

        return all_image_paths, encoded_labels

    def create_sequences(self, image_paths, labels):
        """创建序列数据"""
        print(f"创建长度为 {self.sequence_length} 的序列...")

        # 按标签分组
        label_groups = defaultdict(list)
        for path, label in zip(image_paths, labels):
            label_groups[label].append(path)

        sequence_paths = []
        sequence_labels = []

        for label, paths in label_groups.items():
            # 为每个标签创建序列
            num_sequences = len(paths) // self.sequence_length
            for i in range(num_sequences):
                start_idx = i * self.sequence_length
                end_idx = start_idx + self.sequence_length
                sequence_paths.append(paths[start_idx:end_idx])
                sequence_labels.append(label)

        print(f"创建了 {len(sequence_paths)} 个序列")
        return sequence_paths, sequence_labels

    def get_data_transforms(self):
        """获取数据变换"""
        train_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.RandomRotation(10),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        return train_transform, val_transform

    class SequenceDataset(Dataset):
        """序列数据集"""

        def __init__(self, sequence_paths, sequence_labels, transform=None, image_size=(224, 224)):
            self.sequence_paths = sequence_paths
            self.sequence_labels = sequence_labels
            self.transform = transform
            self.image_size = image_size

        def __len__(self):
            return len(self.sequence_paths)

        def __getitem__(self, idx):
            sequence_images = []
            paths = self.sequence_paths[idx]

            for path in paths:
                # 加载图像
                if path.endswith('.npy'):
                    image = np.load(path)
                    if len(image.shape) == 2:
                        image = np.stack([image] * 3, axis=2)
                else:
                    image = Image.open(path).convert('RGB')
                    image = np.array(image)

                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)

                image = Image.fromarray(image.astype(np.uint8))

                if self.transform:
                    image = self.transform(image)

                sequence_images.append(image)

            # 堆叠为序列张量
            sequence_tensor = torch.stack(sequence_images)
            label = self.sequence_labels[idx]

            return sequence_tensor, label

    def create_data_loaders(self, sequence_paths, sequence_labels, batch_size=16, val_split=0.2):
        """创建数据加载器"""
        train_transform, val_transform = self.get_data_transforms()

        # 划分训练和验证集
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            sequence_paths, sequence_labels, test_size=val_split,
            random_state=42, stratify=sequence_labels
        )

        # 创建数据集
        train_dataset = self.SequenceDataset(train_paths, train_labels, train_transform)
        val_dataset = self.SequenceDataset(val_paths, val_labels, val_transform)

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

        print(f"训练集: {len(train_dataset)} 个序列")
        print(f"验证集: {len(val_dataset)} 个序列")

        return train_loader, val_loader

    def create_model(self, num_classes):
        """创建CNN+LSTM模型"""
        model = CNNLSTMClassifier(
            num_classes=num_classes,
            cnn_feature_dim=512,
            lstm_hidden_dim=256,
            lstm_layers=2,
            dropout=0.5
        )

        return model.to(self.device)

    def train_model(self, train_loader, val_loader, num_epochs=50, learning_rate=0.001):
        """训练模型"""
        print("开始训练模型...")

        num_classes = len(self.label_encoder.classes_)
        self.model = self.create_model(num_classes)

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                       patience=5, verbose=True)

        best_val_acc = 0.0
        best_model_state = None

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
                outputs, _ = self.model(sequences)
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
                for sequences, labels in val_loader:
                    sequences, labels = sequences.to(self.device), labels.to(self.device)
                    outputs, _ = self.model(sequences)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

            # 计算准确率
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total

            # 记录损失和准确率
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
            for sequences, labels in val_loader:
                sequences, labels = sequences.to(self.device), labels.to(self.device)
                outputs, attention_weights = self.model(sequences)
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())

        # 计算评估指标
        accuracy = accuracy_score(all_labels, all_predictions)
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        f1 = f1_score(all_labels, all_predictions, average='weighted')

        print(f"模型评估结果:")
        print(f"准确率: {accuracy:.4f}")
        print(f"精确率: {precision:.4f}")
        print(f"召回率: {recall:.4f}")
        print(f"F1分数: {f1:.4f}")

        # 生成详细报告
        class_names = self.label_encoder.classes_
        report = classification_report(all_labels, all_predictions,
                                     target_names=class_names, output_dict=True)

        print("\n详细分类报告:")
        print(classification_report(all_labels, all_predictions, target_names=class_names))

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': all_predictions,
            'labels': all_labels,
            'probabilities': all_probabilities,
            'report': report
        }

    def plot_training_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # 损失曲线
        axes[0].plot(self.train_losses, label='训练损失', color='blue')
        axes[0].plot(self.val_losses, label='验证损失', color='red')
        axes[0].set_title('训练和验证损失')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('损失')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # 准确率曲线
        axes[1].plot(self.train_accuracies, label='训练准确率', color='blue')
        axes[1].plot(self.val_accuracies, label='验证准确率', color='red')
        axes[1].set_title('训练和验证准确率')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('准确率 (%)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrix(self, results):
        """绘制混淆矩阵"""
        cm = confusion_matrix(results['labels'], results['predictions'])
        class_names = self.label_encoder.classes_

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('混淆矩阵')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_model(self):
        """保存模型"""
        model_path = f'{self.results_dir}/best_cnn_lstm_model.pth'
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'label_encoder': self.label_encoder,
            'image_size': self.image_size,
            'sequence_length': self.sequence_length
        }, model_path)
        print(f"模型已保存到: {model_path}")

    def run_complete_diagnosis(self, batch_size=8, num_epochs=50, learning_rate=0.001):
        """运行完整的诊断流程"""
        print("=== 开始深度学习轴承故障诊断 ===")

        # 1. 加载数据
        image_paths, labels = self.load_and_prepare_data()

        # 2. 创建序列
        sequence_paths, sequence_labels = self.create_sequences(image_paths, labels)

        # 3. 创建数据加载器
        train_loader, val_loader = self.create_data_loaders(
            sequence_paths, sequence_labels, batch_size=batch_size
        )

        # 4. 训练模型
        self.train_model(train_loader, val_loader, num_epochs=num_epochs,
                        learning_rate=learning_rate)

        # 5. 评估模型
        results = self.evaluate_model(val_loader)

        # 6. 可视化结果
        self.plot_training_history()
        self.plot_confusion_matrix(results)

        # 7. 保存模型
        self.save_model()

        print(f"\n=== 诊断完成！结果保存在 {self.results_dir} 文件夹 ===")

        return results

def main():
    """主函数"""
    # 设置参数
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    # 创建诊断系统
    diagnosis_system = DeepLearningBearingDiagnosis(
        feature_images_path=feature_images_path,
        image_size=(224, 224),
        sequence_length=5  # 每个序列包含5张图像
    )

    # 运行完整诊断
    results = diagnosis_system.run_complete_diagnosis(
        batch_size=4,  # 根据GPU内存调整
        num_epochs=30,
        learning_rate=0.001
    )

    return diagnosis_system, results

if __name__ == "__main__":
    diagnosis_system, results = main()