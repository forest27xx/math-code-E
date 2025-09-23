import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
from collections import Counter

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class BearingDataset(Dataset):
    """轴承图像数据集"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            path = self.image_paths[idx]

            # 加载图像
            if path.endswith('.npy'):
                image = np.load(path)
                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
            else:
                image = Image.open(path).convert('RGB')
                image = np.array(image)

            # 确保是3通道
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=2)

            image = Image.fromarray(image.astype(np.uint8))

            if self.transform:
                image = self.transform(image)

            return image, self.labels[idx]

        except Exception as e:
            print(f"Error loading {path}: {e}")
            # 返回黑色图像
            if self.transform:
                black_img = self.transform(Image.new('RGB', (224, 224), (0, 0, 0)))
            else:
                black_img = torch.zeros(3, 224, 224)
            return black_img, self.labels[idx]

class SimpleCNN(nn.Module):
    """简单有效的CNN模型"""

    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()

        # 特征提取层
        self.features = nn.Sequential(
            # 第一个卷积块
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 第二个卷积块
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 第三个卷积块
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # 第四个卷积块
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))  # 自适应池化到固定尺寸
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.classifier(x)
        return x

class SimpleCNNDiagnosis:
    """简单CNN诊断系统"""

    def __init__(self, feature_images_path):
        self.feature_images_path = feature_images_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.model = None

        print(f"使用设备: {self.device}")

        # 创建结果目录
        self.results_dir = os.path.join(os.getcwd(), "simple_cnn_results")
        os.makedirs(self.results_dir, exist_ok=True)
        print(f"结果将保存到: {self.results_dir}")

    def load_data(self):
        """加载数据"""
        print("加载图像数据...")

        all_paths = []
        all_labels = []

        # 搜索所有图像文件
        for root, dirs, files in os.walk(self.feature_images_path):
            for file in files:
                if file.endswith(('.png', '.jpg', '.jpeg', '.npy')):
                    path = os.path.join(root, file)
                    filename = os.path.basename(file)

                    # 从文件名提取标签
                    for part in filename.split('_'):
                        if part in ['B', 'IR', 'OR', 'N']:
                            all_paths.append(path)
                            all_labels.append(part)
                            break

        print(f"找到 {len(all_paths)} 个图像")

        # 统计标签分布
        label_counts = Counter(all_labels)
        print("标签分布:", dict(label_counts))

        # 过滤少数类（至少要有15个样本）
        min_samples = 15
        valid_labels = {label for label, count in label_counts.items() if count >= min_samples}

        filtered_paths = []
        filtered_labels = []
        for path, label in zip(all_paths, all_labels):
            if label in valid_labels:
                filtered_paths.append(path)
                filtered_labels.append(label)

        print(f"过滤后: {len(filtered_paths)} 个图像")
        final_counts = Counter(filtered_labels)
        print("最终标签分布:", dict(final_counts))

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(filtered_labels)

        return filtered_paths, encoded_labels

    def create_dataloaders(self, paths, labels, batch_size=16):
        """创建数据加载器"""

        # 数据增强和预处理
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # 划分数据集
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, test_size=0.2, random_state=42, stratify=labels
        )

        print(f"训练集: {len(train_paths)}, 验证集: {len(val_paths)}")

        # 创建数据集
        train_dataset = BearingDataset(train_paths, train_labels, train_transform)
        val_dataset = BearingDataset(val_paths, val_labels, val_transform)

        # 计算类别权重用于加权采样
        class_counts = Counter(train_labels)
        weights = [1.0 / class_counts[label] for label in train_labels]
        sampler = WeightedRandomSampler(weights, len(weights))

        # 创建数据加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader

    def train(self, train_loader, val_loader, num_epochs=20):
        """训练模型"""
        print("开始训练简单CNN模型...")

        num_classes = len(self.label_encoder.classes_)
        self.model = SimpleCNN(num_classes).to(self.device)

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

        best_acc = 0
        train_losses = []
        val_accuracies = []

        for epoch in range(num_epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0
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

            # 验证阶段
            self.model.eval()
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()

            # 计算准确率
            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total

            train_losses.append(train_loss / len(train_loader))
            val_accuracies.append(val_acc)

            # 保存最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                model_path = os.path.join(self.results_dir, "best_model.pth")
                torch.save(self.model.state_dict(), model_path)

            # 更新学习率
            scheduler.step()

            print(f'Epoch {epoch+1}/{num_epochs}: '
                  f'Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%, '
                  f'Loss={train_loss/len(train_loader):.4f}')

        print(f'\n最佳验证准确率: {best_acc:.2f}%')

        # 加载最佳模型
        best_model_path = os.path.join(self.results_dir, "best_model.pth")
        self.model.load_state_dict(torch.load(best_model_path))

        return train_losses, val_accuracies, best_acc

    def evaluate(self, val_loader):
        """评估模型"""
        print("评估模型性能...")

        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 计算准确率
        accuracy = accuracy_score(all_labels, all_preds)
        print(f"最终测试准确率: {accuracy:.4f}")

        # 分类报告
        class_names = self.label_encoder.classes_
        print("\n详细分类报告:")
        print(classification_report(all_labels, all_preds, target_names=class_names))

        return accuracy, all_preds, all_labels

    def plot_results(self, train_losses, val_accuracies, predictions, labels):
        """绘制结果"""
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 训练损失曲线
        axes[0].plot(train_losses, 'b-', linewidth=2)
        axes[0].set_title('训练损失曲线', fontsize=14)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('损失')
        axes[0].grid(True)

        # 验证准确率曲线
        axes[1].plot(val_accuracies, 'r-', linewidth=2)
        axes[1].set_title('验证准确率曲线', fontsize=14)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('准确率 (%)')
        axes[1].grid(True)

        # 混淆矩阵
        cm = confusion_matrix(labels, predictions)
        class_names = self.label_encoder.classes_
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=axes[2])
        axes[2].set_title('混淆矩阵', fontsize=14)
        axes[2].set_xlabel('预测标签')
        axes[2].set_ylabel('真实标签')

        plt.tight_layout()
        result_path = os.path.join(self.results_dir, 'training_results.png')
        plt.savefig(result_path, dpi=300, bbox_inches='tight')
        plt.show()

    def run_diagnosis(self):
        """运行完整诊断流程"""
        try:
            print("=== 开始轴承故障诊断 ===\n")

            # 1. 加载数据
            paths, labels = self.load_data()

            if len(paths) == 0:
                print("未找到有效的图像数据！")
                return None

            # 2. 创建数据加载器
            train_loader, val_loader = self.create_dataloaders(paths, labels)

            # 3. 训练模型
            train_losses, val_accuracies, best_acc = self.train(train_loader, val_loader)

            # 4. 评估模型
            final_acc, predictions, labels = self.evaluate(val_loader)

            # 5. 绘制结果
            self.plot_results(train_losses, val_accuracies, predictions, labels)

            print(f"\n=== 诊断完成！ ===")
            print(f"最终准确率: {final_acc:.4f}")
            print(f"结果保存在: {self.results_dir}")

            return {
                'final_accuracy': final_acc,
                'best_validation_accuracy': best_acc,
                'num_classes': len(self.label_encoder.classes_),
                'class_names': list(self.label_encoder.classes_)
            }

        except Exception as e:
            print(f"错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    print("初始化简单CNN诊断系统...")
    diagnosis = SimpleCNNDiagnosis(feature_images_path)

    # 运行诊断
    results = diagnosis.run_diagnosis()

    if results:
        print(f"\n=== 最终结果 ===")
        print(f"准确率: {results['final_accuracy']:.4f}")
        print(f"类别数量: {results['num_classes']}")
        print(f"类别名称: {results['class_names']}")

    return diagnosis, results

if __name__ == "__main__":
    diagnosis, results = main()