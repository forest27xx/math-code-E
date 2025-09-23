import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
import time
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

            if path.endswith('.npy'):
                image = np.load(path)
                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
            else:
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
            if self.transform:
                black_img = self.transform(Image.new('RGB', (64, 64), (0, 0, 0)))
            else:
                black_img = torch.zeros(3, 64, 64)
            return black_img, self.labels[idx]

class QuickCNN(nn.Module):
    """快速CNN模型"""

    def __init__(self, num_classes):
        super(QuickCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class QuickDiagnosis:
    """快速诊断系统"""

    def __init__(self, feature_images_path):
        self.feature_images_path = feature_images_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()
        self.model = None

        print(f"使用设备: {self.device}")

        # 创建结果目录
        self.results_dir = "quick_results"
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
        min_samples = 10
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

    def create_dataloaders(self, paths, labels, batch_size=16):
        """创建数据加载器"""

        # 数据变换 - 使用更小的图像尺寸
        transform = transforms.Compose([
            transforms.Resize((64, 64)),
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

    def train(self, train_loader, val_loader, num_epochs=10):
        """训练模型"""
        print("开始训练...")

        num_classes = len(self.label_encoder.classes_)
        self.model = QuickCNN(num_classes).to(self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)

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

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), f'{self.results_dir}/best_model.pth')

            print(f'Epoch {epoch+1}/{num_epochs}: Loss={train_loss/len(train_loader):.4f}, Val Acc={val_acc:.2f}%')

        print(f'最佳验证准确率: {best_acc:.2f}%')
        return best_acc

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

        print(f"最终准确率: {accuracy:.4f}")

        # 分类报告
        class_names = self.label_encoder.classes_
        print("\n分类报告:")
        print(classification_report(all_labels, all_preds, target_names=class_names))

        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names)
        plt.title('混淆矩阵')
        plt.savefig(f'{self.results_dir}/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        return accuracy

    def run_diagnosis(self):
        """运行完整诊断"""
        try:
            start_time = time.time()

            # 1. 加载数据
            paths, labels = self.load_data()

            # 2. 创建数据加载器
            train_loader, val_loader = self.create_dataloaders(paths, labels)

            # 3. 训练
            best_acc = self.train(train_loader, val_loader)

            # 4. 评估
            final_acc = self.evaluate(val_loader)

            end_time = time.time()
            print(f"\n=== 诊断完成！用时 {end_time - start_time:.2f} 秒 ===")
            print(f"最终准确率: {final_acc:.4f}")

            return final_acc

        except Exception as e:
            print(f"错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    diagnosis = QuickDiagnosis(feature_images_path)
    accuracy = diagnosis.run_diagnosis()

    return diagnosis, accuracy

if __name__ == "__main__":
    diagnosis, accuracy = main()