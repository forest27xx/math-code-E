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
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_curve, auc
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
import warnings
import time
from collections import defaultdict, Counter
import glob
import json
import pickle

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class FeatureExtractorDataset(Dataset):
    """特征提取数据集"""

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
                if len(image.shape) == 1:
                    size = int(np.sqrt(len(image)))
                    if size * size == len(image):
                        image = image.reshape(size, size)
                    else:
                        size = int(np.sqrt(len(image))) + 1
                        padded = np.zeros(size * size)
                        padded[:len(image)] = image
                        image = padded.reshape(size, size)

                if len(image.shape) == 2:
                    image = np.stack([image] * 3, axis=2)

                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = ((image - image.min()) / (image.max() - image.min()) * 255).astype(np.uint8)
            else:
                image = np.array(Image.open(path).convert('RGB'))

            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=2)

            image = Image.fromarray(image.astype(np.uint8))

            if self.transform:
                image = self.transform(image)

            return image, self.labels[idx]

        except Exception as e:
            print(f"Error loading {path}: {e}")
            if self.transform:
                return self.transform(Image.new('RGB', (224, 224), (0, 0, 0))), self.labels[idx]
            else:
                return torch.zeros(3, 224, 224), self.labels[idx]

class EfficientNetBackbone(nn.Module):
    """EfficientNet骨干网络"""

    def __init__(self, num_classes, dropout_rate=0.5):
        super(EfficientNetBackbone, self).__init__()

        # 使用ResNet34作为轻量级骨干
        self.backbone = models.resnet34(pretrained=False)
        feature_dim = self.backbone.fc.in_features
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

        # 自适应池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 特征提取层
        self.feature_extractor = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(feature_dim),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate)
        )

        # 分类器
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x, return_features=False):
        # 特征提取
        features = self.backbone(x)
        pooled = self.global_pool(features).flatten(1)
        processed_features = self.feature_extractor(pooled)

        # 分类
        output = self.classifier(processed_features)

        if return_features:
            return output, processed_features
        return output

class MultiViewCNN(nn.Module):
    """多视图CNN"""

    def __init__(self, num_classes):
        super(MultiViewCNN, self).__init__()

        # 多个视图分支
        self.view1 = self._make_view_branch(3, 64)  # 原始视图
        self.view2 = self._make_view_branch(3, 64)  # 增强视图
        self.view3 = self._make_view_branch(3, 64)  # 变换视图

        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # 分类器
        self.classifier = nn.Linear(64, num_classes)

    def _make_view_branch(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )

    def forward(self, x, return_features=False):
        # 创建多个视图
        view1_out = self.view1(x)
        view2_out = self.view2(torch.flip(x, dims=[3]))  # 水平翻转
        view3_out = self.view3(torch.rot90(x, k=1, dims=[2, 3]))  # 旋转90度

        # 融合特征
        combined = torch.cat([view1_out, view2_out, view3_out], dim=1)
        fused_features = self.fusion(combined)

        # 分类
        output = self.classifier(fused_features)

        if return_features:
            return output, fused_features
        return output

class EnsembleBearingDiagnosis:
    """集成轴承故障诊断系统"""

    def __init__(self, feature_images_path, image_size=(224, 224)):
        self.feature_images_path = feature_images_path
        self.image_size = image_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoder = LabelEncoder()

        # 深度学习模型
        self.dl_models = {}
        # 传统机器学习模型
        self.ml_models = {}

        # 特征和标签
        self.deep_features = None
        self.ml_features = None

        # 结果目录
        self.results_dir = "ensemble_diagnosis_results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

        print(f"使用设备: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")

    def load_data(self):
        """加载数据"""
        print("加载数据...")

        all_paths = []
        all_labels = []

        # 搜索特征图像
        feature_dirs = ['circular_features', 'feature_matrix', 'time_frequency']

        for feature_dir in feature_dirs:
            dir_path = os.path.join(self.feature_images_path, feature_dir)
            if not os.path.exists(dir_path):
                continue

            files = glob.glob(os.path.join(dir_path, "*.png")) + \
                   glob.glob(os.path.join(dir_path, "*.npy"))

            for file_path in files:
                filename = os.path.basename(file_path)
                label = self.extract_label(filename)

                if label:
                    all_paths.append(file_path)
                    all_labels.append(label)

        print(f"找到 {len(all_paths)} 个文件")

        # 过滤数据
        label_counts = Counter(all_labels)
        valid_labels = {label for label, count in label_counts.items() if count >= 8}

        filtered_paths = []
        filtered_labels = []

        for path, label in zip(all_paths, all_labels):
            if label in valid_labels:
                filtered_paths.append(path)
                filtered_labels.append(label)

        print(f"有效样本: {len(filtered_paths)}")
        print("标签分布:", Counter(filtered_labels))

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(filtered_labels)

        return filtered_paths, encoded_labels

    def extract_label(self, filename):
        """提取标签"""
        parts = filename.replace('.', '_').split('_')

        for part in parts:
            if part in ['B', 'IR', 'OR', 'N']:
                return part

        for part in parts:
            if 'ball' in part.lower() or part.upper() == 'B':
                return 'B'
            elif 'inner' in part.lower() or part.upper() == 'IR':
                return 'IR'
            elif 'outer' in part.lower() or part.upper() == 'OR':
                return 'OR'
            elif 'normal' in part.lower() or part.upper() == 'N':
                return 'N'

        return None

    def create_data_loaders(self, paths, labels, batch_size=16):
        """创建数据加载器"""
        transform = transforms.Compose([
            transforms.Resize((128, 128)),  # 使用较小尺寸以加快训练
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        train_paths, val_paths, train_labels, val_labels = train_test_split(
            paths, labels, test_size=0.3, random_state=42, stratify=labels
        )

        train_dataset = FeatureExtractorDataset(train_paths, train_labels, transform)
        val_dataset = FeatureExtractorDataset(val_paths, val_labels, transform)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        print(f"训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")

        return train_loader, val_loader

    def train_deep_models(self, train_loader, val_loader, num_epochs=15):
        """训练深度学习模型"""
        print("训练深度学习模型...")

        num_classes = len(self.label_encoder.classes_)

        # 模型配置
        model_configs = {
            'efficientnet': EfficientNetBackbone(num_classes),
            'multiview': MultiViewCNN(num_classes)
        }

        for model_name, model in model_configs.items():
            print(f"\n训练 {model_name} 模型...")

            model = model.to(self.device)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

            best_acc = 0
            best_state = None

            for epoch in range(num_epochs):
                # 训练
                model.train()
                train_loss = 0
                train_correct = 0
                train_total = 0

                for images, labels in train_loader:
                    images, labels = images.to(self.device), labels.to(self.device)

                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    _, predicted = outputs.max(1)
                    train_total += labels.size(0)
                    train_correct += predicted.eq(labels).sum().item()

                # 验证
                model.eval()
                val_correct = 0
                val_total = 0

                with torch.no_grad():
                    for images, labels in val_loader:
                        images, labels = images.to(self.device), labels.to(self.device)
                        outputs = model(images)
                        _, predicted = outputs.max(1)
                        val_total += labels.size(0)
                        val_correct += predicted.eq(labels).sum().item()

                train_acc = 100. * train_correct / train_total
                val_acc = 100. * val_correct / val_total

                scheduler.step()

                if val_acc > best_acc:
                    best_acc = val_acc
                    best_state = model.state_dict().copy()

                if epoch % 3 == 0:
                    print(f'Epoch {epoch+1}: Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%')

            # 加载最佳模型
            model.load_state_dict(best_state)
            self.dl_models[model_name] = model

            print(f'{model_name} 最佳验证准确率: {best_acc:.2f}%')

    def extract_deep_features(self, data_loader):
        """提取深度特征"""
        print("提取深度特征...")

        all_features = []
        all_labels = []

        for model_name, model in self.dl_models.items():
            model.eval()
            model_features = []

            with torch.no_grad():
                for images, labels in data_loader:
                    images = images.to(self.device)
                    outputs, features = model(images, return_features=True)
                    model_features.append(features.cpu().numpy())

                    if model_name == list(self.dl_models.keys())[0]:  # 只保存一次标签
                        all_labels.extend(labels.numpy())

            model_features = np.vstack(model_features)
            all_features.append(model_features)

        # 拼接所有模型的特征
        combined_features = np.hstack(all_features)

        return combined_features, np.array(all_labels)

    def extract_handcrafted_features(self, paths, labels):
        """提取手工特征"""
        print("提取手工特征...")

        features = []

        for path in paths:
            try:
                if path.endswith('.npy'):
                    data = np.load(path)
                else:
                    img = np.array(Image.open(path).convert('L'))
                    data = img.flatten()

                # 计算统计特征
                feat = [
                    np.mean(data),
                    np.std(data),
                    np.var(data),
                    np.min(data),
                    np.max(data),
                    np.median(data),
                    np.percentile(data, 25),
                    np.percentile(data, 75),
                    np.sum(data > np.mean(data)) / len(data),  # 高于均值的比例
                    np.sum(data < np.mean(data)) / len(data),  # 低于均值的比例
                ]

                # 频域特征
                if len(data) > 1:
                    fft_data = np.fft.fft(data)
                    feat.extend([
                        np.mean(np.abs(fft_data)),
                        np.std(np.abs(fft_data)),
                        np.max(np.abs(fft_data)),
                        np.sum(np.abs(fft_data[:len(fft_data)//4])),  # 低频能量
                        np.sum(np.abs(fft_data[len(fft_data)//4:]))   # 高频能量
                    ])

                features.append(feat)

            except Exception as e:
                print(f"Error extracting features from {path}: {e}")
                features.append([0] * 15)  # 默认特征

        return np.array(features)

    def train_ml_models(self, X_train, y_train):
        """训练传统机器学习模型"""
        print("训练传统机器学习模型...")

        # 特征标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        # 模型配置
        models = {
            'rf': RandomForestClassifier(n_estimators=100, random_state=42),
            'gb': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'svm': SVC(kernel='rbf', probability=True, random_state=42)
        }

        for name, model in models.items():
            print(f"训练 {name} 模型...")
            model.fit(X_train_scaled, y_train)
            self.ml_models[name] = model

        self.scaler = scaler

    def ensemble_predict(self, deep_features, handcrafted_features):
        """集成预测"""
        print("进行集成预测...")

        # 深度学习模型预测
        dl_predictions = []
        dl_probabilities = []

        # 转换为张量
        test_tensor = torch.FloatTensor(deep_features).to(self.device)

        for model_name, model in self.dl_models.items():
            model.eval()
            with torch.no_grad():
                outputs = model.classifier(test_tensor)
                probas = F.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1)

                dl_predictions.append(preds.cpu().numpy())
                dl_probabilities.append(probas.cpu().numpy())

        # 传统机器学习模型预测
        ml_predictions = []
        ml_probabilities = []

        handcrafted_scaled = self.scaler.transform(handcrafted_features)

        for name, model in self.ml_models.items():
            preds = model.predict(handcrafted_scaled)
            probas = model.predict_proba(handcrafted_scaled)

            ml_predictions.append(preds)
            ml_probabilities.append(probas)

        # 集成预测 - 投票
        all_predictions = dl_predictions + ml_predictions
        ensemble_preds = []

        for i in range(len(all_predictions[0])):
            votes = [pred[i] for pred in all_predictions]
            ensemble_pred = Counter(votes).most_common(1)[0][0]
            ensemble_preds.append(ensemble_pred)

        # 集成概率 - 平均
        all_probabilities = dl_probabilities + ml_probabilities
        ensemble_probas = np.mean(all_probabilities, axis=0)

        return np.array(ensemble_preds), ensemble_probas

    def comprehensive_evaluation(self, y_true, y_pred, y_proba):
        """综合评估"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1_score': f1_score(y_true, y_pred, average='weighted')
        }

        print(f"集成模型评估结果:")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1分数: {metrics['f1_score']:.4f}")

        # 详细报告
        class_names = self.label_encoder.classes_
        print("\n详细分类报告:")
        print(classification_report(y_true, y_pred, target_names=class_names))

        return metrics

    def plot_results(self, y_true, y_pred, metrics):
        """绘制结果"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('集成学习轴承故障诊断结果', fontsize=16)

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)
        class_names = self.label_encoder.classes_

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names, ax=axes[0, 0])
        axes[0, 0].set_title('混淆矩阵')
        axes[0, 0].set_xlabel('预测标签')
        axes[0, 0].set_ylabel('真实标签')

        # 性能指标
        metrics_values = [metrics['accuracy'], metrics['precision'],
                         metrics['recall'], metrics['f1_score']]
        metrics_names = ['准确率', '精确率', '召回率', 'F1分数']

        bars = axes[0, 1].bar(metrics_names, metrics_values, alpha=0.8)
        axes[0, 1].set_title('性能指标')
        axes[0, 1].set_ylabel('分数')
        axes[0, 1].set_ylim(0, 1)

        for bar, value in zip(bars, metrics_values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')

        # 标签分布
        unique_labels, counts = np.unique(y_true, return_counts=True)
        label_names = [class_names[i] for i in unique_labels]

        axes[1, 0].bar(label_names, counts, alpha=0.8)
        axes[1, 0].set_title('测试集标签分布')
        axes[1, 0].set_ylabel('样本数量')

        # 预测准确性
        correct_mask = y_true == y_pred
        correct_counts = [np.sum(correct_mask[y_true == i]) for i in range(len(class_names))]
        total_counts = [np.sum(y_true == i) for i in range(len(class_names))]
        accuracies = [c/t if t > 0 else 0 for c, t in zip(correct_counts, total_counts)]

        axes[1, 1].bar(class_names, accuracies, alpha=0.8, color='green')
        axes[1, 1].set_title('各类别准确率')
        axes[1, 1].set_ylabel('准确率')
        axes[1, 1].set_ylim(0, 1)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/ensemble_results.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_models(self, metrics):
        """保存模型"""
        # 保存深度学习模型
        for name, model in self.dl_models.items():
            torch.save(model.state_dict(), f'{self.results_dir}/{name}_model.pth')

        # 保存传统机器学习模型
        with open(f'{self.results_dir}/ml_models.pkl', 'wb') as f:
            pickle.dump({
                'models': self.ml_models,
                'scaler': self.scaler,
                'label_encoder': self.label_encoder
            }, f)

        # 保存结果
        with open(f'{self.results_dir}/ensemble_results.json', 'w') as f:
            json.dump(metrics, f, indent=2)

        print(f"模型已保存到: {self.results_dir}")

    def run_ensemble_diagnosis(self):
        """运行集成诊断"""
        print("=== 开始集成学习轴承故障诊断 ===")

        try:
            # 1. 加载数据
            paths, labels = self.load_data()

            # 2. 划分数据
            train_paths, test_paths, train_labels, test_labels = train_test_split(
                paths, labels, test_size=0.3, random_state=42, stratify=labels
            )

            # 3. 创建数据加载器
            train_loader, val_loader = self.create_data_loaders(train_paths, train_labels)

            # 4. 训练深度学习模型
            self.train_deep_models(train_loader, val_loader)

            # 5. 提取深度特征
            test_loader = DataLoader(
                FeatureExtractorDataset(test_paths, test_labels,
                                      transforms.Compose([
                                          transforms.Resize((128, 128)),
                                          transforms.ToTensor(),
                                          transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                                      ])),
                batch_size=16, shuffle=False
            )

            test_deep_features, test_labels_array = self.extract_deep_features(test_loader)

            # 6. 提取手工特征
            train_handcrafted = self.extract_handcrafted_features(train_paths, train_labels)
            test_handcrafted = self.extract_handcrafted_features(test_paths, test_labels)

            # 7. 训练传统机器学习模型
            self.train_ml_models(train_handcrafted, train_labels)

            # 8. 集成预测
            ensemble_preds, ensemble_probas = self.ensemble_predict(
                test_deep_features, test_handcrafted
            )

            # 9. 评估
            metrics = self.comprehensive_evaluation(test_labels_array, ensemble_preds, ensemble_probas)

            # 10. 可视化
            self.plot_results(test_labels_array, ensemble_preds, metrics)

            # 11. 保存模型
            self.save_models(metrics)

            print(f"\n=== 集成诊断完成！结果保存在 {self.results_dir} ===")

            return metrics

        except Exception as e:
            print(f"诊断过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    """主函数"""
    feature_images_path = r"E:\Forest\Desktop\数学建模E题\Q1_特征提取\feature_images"

    # 创建集成诊断系统
    ensemble_system = EnsembleBearingDiagnosis(feature_images_path)

    # 运行诊断
    results = ensemble_system.run_ensemble_diagnosis()

    if results:
        print(f"\n最终集成结果:")
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"F1分数: {results['f1_score']:.4f}")

    return ensemble_system, results

if __name__ == "__main__":
    ensemble_system, results = main()