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
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings
import time
from collections import Counter
import glob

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

            if path.endswith('.npy'):
                # 加载numpy文件
                image = np.load(path)
                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
            else:
                # 加载图像文件
                image = Image.open(path).convert('RGB')
                image = np.array(image)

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

class LightweightCNN(nn.Module):
    """轻量级CNN模型"""

    def __init__(self, num_classes):
        super(LightweightCNN, self).__init__()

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
            nn.MaxPool2d(2),

            # 全局平均池化
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class LightweightDiagnosis:
    """轻量级诊断系统"""

    def __init__(self, feature_images_path):
        self.feature_images_path = feature_images_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.model = None

        print(f"使用设备: {self.device}")

        # 创建结果目录
        self.results_dir = "lightweight_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

    def load_data(self):
        """加载数据"""
        print("加载图像数据...")

        all_paths = []
        all_labels = []

        # 搜索所有PNG文件
        for root, dirs, files in os.walk(self.feature_images_path):
            for file in files:
                if file.endswith('.png'):
                    path = os.path.join(root, file)
                    # 从文件名提取标签
                    filename = os.path.basename(file)
                    for part in filename.split('_'):
                        if part in ['B', 'IR', 'OR', 'N']:
                            all_paths.append(path)
                            all_labels.append(part)
                            break

        print(f"找到 {len(all_paths)} 个图像")

        # 统计标签
        label_counts = Counter(all_labels)
        print("标签分布:", dict(label_counts))

        # 过滤少数类
        min_samples = 5
        valid_labels = {label for label, count in label_counts.items() if count >= min_samples}

        filtered_paths = []
        filtered_labels = []
        for path, label in zip(all_paths, all_labels):
            if label in valid_labels:
                filtered_paths.append(path)
                filtered_labels.append(label)

        print(f"过滤后: {len(filtered_paths)} 个图像")
        print("有效标签:", Counter(filtered_labels))

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(filtered_labels)

        return filtered_paths, encoded_labels

    def create_dataloaders(self, paths, labels, batch_size=8):
        """创建数据加载器"""

        # 数据变换
        transform = transforms.Compose([
            transforms.Resize((128, 128)),  # 使用较小的图像尺寸
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        # 划分数据
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, test_size=0.3, random_state=42, stratify=labels
        )

        # 创建数据集
        train_dataset = BearingDataset(train_paths, train_labels, transform)
        val_dataset = BearingDataset(val_paths, val_labels, transform)

        # 创建加载器
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

        return train_loader, val_loader

    def train(self, train_loader, val_loader, num_epochs=20):
        """训练模型"""
        print("开始训练...")

        num_classes = len(self.label_encoder.classes_)
        self.model = LightweightCNN(num_classes).to(self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        train_losses = []
        val_accuracies = []
        best_acc = 0

        for epoch in range(num_epochs):
            # 训练
            self.model.train()
            train_loss = 0
            for images, labels in train_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            # 验证
            self.model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    _, predicted = outputs.max(1)
                    total += labels.size(0)
                    correct += predicted.eq(labels).sum().item()

            val_acc = 100. * correct / total
            train_losses.append(train_loss / len(train_loader))
            val_accuracies.append(val_acc)

            if val_acc > best_acc:
                best_acc = val_acc

            print(f'Epoch {epoch+1}/{num_epochs}: Loss={train_loss/len(train_loader):.4f}, Val Acc={val_acc:.2f}%')

        print(f'最佳验证准确率: {best_acc:.2f}%')
        return train_losses, val_accuracies

    def evaluate(self, val_loader):
        """评估模型"""
        print("评估模型...")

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

        # 计算指标
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, average='weighted')
        recall = recall_score(all_labels, all_preds, average='weighted')
        f1 = f1_score(all_labels, all_preds, average='weighted')

        print(f"准确率: {accuracy:.4f}")
        print(f"精确率: {precision:.4f}")
        print(f"召回率: {recall:.4f}")
        print(f"F1分数: {f1:.4f}")

        # 分类报告
        class_names = self.label_encoder.classes_
        print("\n分类报告:")
        print(classification_report(all_labels, all_preds, target_names=class_names))

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'predictions': all_preds,
            'labels': all_labels
        }

    def plot_results(self, train_losses, val_accuracies, results):
        """绘制结果"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 训练损失
        axes[0].plot(train_losses)
        axes[0].set_title('训练损失')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('损失')

        # 验证准确率
        axes[1].plot(val_accuracies)
        axes[1].set_title('验证准确率')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('准确率 (%)')

        # 混淆矩阵
        cm = confusion_matrix(results['labels'], results['predictions'])
        class_names = self.label_encoder.classes_
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names,
                   yticklabels=class_names, ax=axes[2])
        axes[2].set_title('混淆矩阵')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/results.png', dpi=300, bbox_inches='tight')
        plt.show()

    def run_diagnosis(self):
        """运行完整诊断"""
        try:
            # 1. 加载数据
            paths, labels = self.load_data()

            # 2. 创建数据加载器
            train_loader, val_loader = self.create_dataloaders(paths, labels)

            # 3. 训练
            train_losses, val_accuracies = self.train(train_loader, val_loader)

            # 4. 评估
            results = self.evaluate(val_loader)

            # 5. 可视化
            self.plot_results(train_losses, val_accuracies, results)

            # 6. 保存模型
            torch.save(self.model.state_dict(), f'{self.results_dir}/model.pth')

            print(f"\n=== 诊断完成！结果保存在 {self.results_dir} ===")
            return results

        except Exception as e:
            print(f"错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    diagnosis = LightweightDiagnosis(feature_images_path)
    results = diagnosis.run_diagnosis()

    return diagnosis, results

if __name__ == "__main__":
    diagnosis, results = main()