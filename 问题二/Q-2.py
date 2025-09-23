import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class BearingDiagnosisModel:
    def __init__(self, features_path=r'E:\Forest\Desktop\数学建模E题\Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv'):
        """初始化诊断模型"""
        self.features_df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.models = {}
        self.model_scores = {}
        self.best_model = None
        self.features_path = features_path

    def load_features(self):
        """加载特征数据"""
        try:
            self.features_df = pd.read_csv(
                self.features_path, encoding='utf-8-sig')
            print(f"成功加载特征数据，共 {len(self.features_df)} 个样本")
            print(f"数据形状: {self.features_df.shape}")
            print(f"列名: {list(self.features_df.columns)}")
            print(f"标签分布:\n{self.features_df['label'].value_counts()}")

            # 检查数据类型
            print(f"\n数据类型信息:")
            print(self.features_df.dtypes.value_counts())

            # 检查非数值列
            non_numeric_cols = self.features_df.select_dtypes(exclude=[np.number]).columns.tolist()
            print(f"\n非数值列: {non_numeric_cols}")

            return True
        except Exception as e:
            print(f"加载特征数据失败: {e}")
            return False

    def preprocess_data(self, feature_selection_method='rfe', n_features=50):
        """数据预处理"""
        if self.features_df is None:
            print("请先加载特征数据！")
            return False

        # 首先识别所有非数值列
        non_numeric_cols = self.features_df.select_dtypes(exclude=[np.number]).columns.tolist()
        print(f"识别的非数值列: {non_numeric_cols}")

        # 排除所有非数值列和标签列
        exclude_cols = non_numeric_cols + ['label']
        feature_cols = [
            col for col in self.features_df.columns if col not in exclude_cols]

        print(f"选择的特征列数量: {len(feature_cols)}")
        print(f"前10个特征列: {feature_cols[:10]}")

        X = self.features_df[feature_cols].copy()
        y = self.features_df['label'].copy()

        # 再次确保X中只有数值列（双重保险）
        X = X.select_dtypes(include=[np.number])

        print(f"最终特征矩阵形状: {X.shape}")

        # 检查是否还有非数值数据
        for col in X.columns:
            if not pd.api.types.is_numeric_dtype(X[col]):
                print(f"警告: 列 '{col}' 仍然包含非数值数据，类型: {X[col].dtype}")
                print(f"样本数据: {X[col].head()}")
                # 尝试转换为数值
                X[col] = pd.to_numeric(X[col], errors='coerce')

        # 处理缺失值
        print("处理缺失值...")
        X = X.fillna(X.mean())

        # 移除无穷大值
        print("处理无穷大值...")
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.mean())

        # 最终检查
        print(f"处理后的特征矩阵形状: {X.shape}")
        print(f"是否包含NaN: {X.isnull().any().any()}")
        print(f"是否包含inf: {np.isinf(X.values).any()}")

        # 编码标签
        y_encoded = self.label_encoder.fit_transform(y)

        # 划分训练测试集
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
        )

        # 特征缩放
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        # 特征选择
        if feature_selection_method == 'selectk':
            selector = SelectKBest(score_func=f_classif,
                                   k=min(n_features, X.shape[1]))
            self.X_train_selected = selector.fit_transform(
                self.X_train_scaled, self.y_train)
            self.X_test_selected = selector.transform(self.X_test_scaled)
            self.selected_features = [feature_cols[i]
                                      for i in selector.get_support(indices=True)]

        elif feature_selection_method == 'rfe':
            # 使用随机森林进行递归特征消除
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            selector = RFE(estimator=rf, n_features_to_select=min(
                n_features, X.shape[1]))
            self.X_train_selected = selector.fit_transform(
                self.X_train_scaled, self.y_train)
            self.X_test_selected = selector.transform(self.X_test_scaled)
            self.selected_features = [feature_cols[i]
                                      for i in selector.get_support(indices=True)]

        elif feature_selection_method == 'pca':
            pca = PCA(n_components=min(n_features, X.shape[1]))
            self.X_train_selected = pca.fit_transform(self.X_train_scaled)
            self.X_test_selected = pca.transform(self.X_test_scaled)
            self.pca = pca
            self.selected_features = [
                f'PC_{i + 1}' for i in range(pca.n_components_)]

        else:
            # 不进行特征选择
            self.X_train_selected = self.X_train_scaled
            self.X_test_selected = self.X_test_scaled
            self.selected_features = feature_cols

        print(f"\n数据预处理完成:")
        print(f"训练集大小: {self.X_train_selected.shape}")
        print(f"测试集大小: {self.X_test_selected.shape}")
        print(f"选择的特征数: {len(self.selected_features)}")

        return True

    def build_models(self):
        """构建多种诊断模型"""
        print("\n开始构建诊断模型...")

        # 1. 随机森林
        self.models['RandomForest'] = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        # 2. 梯度提升
        self.models['GradientBoosting'] = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=6,
            random_state=42
        )

        # 3. 支持向量机
        self.models['SVM'] = SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            probability=True,
            random_state=42
        )

        # 4. 多层感知机
        self.models['MLP'] = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            learning_rate_init=0.001,
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1
        )

        print(f"构建了 {len(self.models)} 个模型")

    def train_models(self):
        """训练所有模型"""
        print("\n开始训练模型...")

        for name, model in self.models.items():
            print(f"训练 {name}...")

            try:
                # 训练模型
                model.fit(self.X_train_selected, self.y_train)

                # 预测
                y_pred = model.predict(self.X_test_selected)
                y_pred_proba = model.predict_proba(self.X_test_selected) if hasattr(
                    model, 'predict_proba') else None

                # 计算评估指标
                accuracy = accuracy_score(self.y_test, y_pred)
                precision = precision_score(
                    self.y_test, y_pred, average='weighted')
                recall = recall_score(self.y_test, y_pred, average='weighted')
                f1 = f1_score(self.y_test, y_pred, average='weighted')

                # 计算AUC（多分类）
                if y_pred_proba is not None:
                    try:
                        auc = roc_auc_score(
                            self.y_test, y_pred_proba, multi_class='ovr', average='weighted')
                    except:
                        auc = 0.0
                else:
                    auc = 0.0

                # 交叉验证
                cv_scores = cross_val_score(
                    model, self.X_train_selected, self.y_train, cv=5)

                # 保存结果
                self.model_scores[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'auc': auc,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }

                print(
                    f"{name} - 准确率: {accuracy:.4f}, F1: {f1:.4f}, CV: {cv_scores.mean():.4f}±{cv_scores.std():.4f}")

            except Exception as e:
                print(f"训练 {name} 时出错: {e}")

    def evaluate_models(self):
        """评估模型性能"""
        print("\n=== 模型性能评估 ===")

        # 创建性能比较表
        results_df = pd.DataFrame(self.model_scores).T
        results_df = results_df[['accuracy', 'precision',
                                 'recall', 'f1_score', 'auc', 'cv_mean', 'cv_std']]

        print(results_df.round(4))

        # 选择最佳模型（基于F1分数）
        best_model_name = results_df['f1_score'].idxmax()
        self.best_model = self.models[best_model_name]

        print(f"\n最佳模型: {best_model_name}")
        print(f"F1分数: {results_df.loc[best_model_name, 'f1_score']:.4f}")

        return results_df, best_model_name

    def visualize_results(self):
        """可视化结果"""
        # 1. 模型性能比较
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 准确率比较
        model_names = list(self.model_scores.keys())
        accuracies = [self.model_scores[name]['accuracy']
                      for name in model_names]
        f1_scores = [self.model_scores[name]['f1_score']
                     for name in model_names]
        cv_means = [self.model_scores[name]['cv_mean'] for name in model_names]
        cv_stds = [self.model_scores[name]['cv_std'] for name in model_names]

        axes[0, 0].bar(model_names, accuracies)
        axes[0, 0].set_title('模型准确率比较')
        axes[0, 0].set_ylabel('准确率')
        axes[0, 0].tick_params(axis='x', rotation=45)

        axes[0, 1].bar(model_names, f1_scores)
        axes[0, 1].set_title('模型F1分数比较')
        axes[0, 1].set_ylabel('F1分数')
        axes[0, 1].tick_params(axis='x', rotation=45)

        # 交叉验证结果
        axes[1, 0].errorbar(model_names, cv_means,
                            yerr=cv_stds, fmt='o-', capsize=5)
        axes[1, 0].set_title('交叉验证结果')
        axes[1, 0].set_ylabel('CV分数')
        axes[1, 0].tick_params(axis='x', rotation=45)

        # 综合性能雷达图
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
        best_model_name = max(self.model_scores.keys(),
                              key=lambda x: self.model_scores[x]['f1_score'])
        best_scores = [self.model_scores[best_model_name][metric]
                       for metric in metrics]

        angles = np.linspace(0, 2 * np.pi, len(metrics),
                             endpoint=False).tolist()
        best_scores += best_scores[:1]
        angles += angles[:1]

        axes[1, 1].plot(angles, best_scores, 'o-', linewidth=2)
        axes[1, 1].fill(angles, best_scores, alpha=0.25)
        axes[1, 1].set_xticks(angles[:-1])
        axes[1, 1].set_xticklabels(metrics)
        axes[1, 1].set_title(f'最佳模型 ({best_model_name}) 性能雷达图')
        axes[1, 1].set_ylim(0, 1)

        plt.tight_layout()
        plt.show()

        # 2. 混淆矩阵
        best_predictions = self.model_scores[best_model_name]['predictions']

        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(self.y_test, best_predictions)

        # 转换标签
        class_names = self.label_encoder.classes_

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f'混淆矩阵 - {best_model_name}')
        plt.xlabel('预测标签')
        plt.ylabel('真实标签')
        plt.show()

        # 3. 特征重要性（如果是树模型）
        if hasattr(self.best_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': self.selected_features,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)

            plt.figure(figsize=(10, 8))
            top_features = feature_importance.head(20)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('重要性')
            plt.title('前20个重要特征')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.show()

            print("\n前10个重要特征:")
            print(feature_importance.head(10))

    def detailed_classification_report(self):
        """详细分类报告"""
        best_model_name = max(self.model_scores.keys(),
                              key=lambda x: self.model_scores[x]['f1_score'])
        best_predictions = self.model_scores[best_model_name]['predictions']

        print(f"\n=== {best_model_name} 详细分类报告 ===")

        class_names = self.label_encoder.classes_
        report = classification_report(self.y_test, best_predictions,
                                       target_names=class_names,
                                       output_dict=True)

        # 转换为DataFrame并打印
        report_df = pd.DataFrame(report).transpose()
        print(report_df.round(4))

        # 各类别预测情况分析
        print("\n=== 各类别预测分析 ===")
        for i, class_name in enumerate(class_names):
            class_mask = (self.y_test == i)
            class_predictions = best_predictions[class_mask]
            correct_predictions = np.sum(class_predictions == i)
            total_samples = np.sum(class_mask)

            print(f"\n{class_name} 类别:")
            print(f"  样本数: {total_samples}")
            print(f"  正确预测: {correct_predictions}")
            print(f"  准确率: {correct_predictions / total_samples:.4f}")

            # 误分类分析
            if total_samples > correct_predictions:
                misclassified = class_predictions[class_predictions != i]
                for pred_class in np.unique(misclassified):
                    count = np.sum(misclassified == pred_class)
                    print(f"  误分类为 {class_names[pred_class]}: {count} 个")

    def save_model(self, model_path='best_bearing_model.pkl'):
        """保存最佳模型"""
        import pickle

        if self.best_model is None:
            print("没有训练好的模型可以保存！")
            return

        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'selected_features': self.selected_features,
            'model_scores': self.model_scores
        }

        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"模型已保存到 {model_path}")

    def predict_sample(self, features):
        """预测单个样本"""
        if self.best_model is None:
            print("请先训练模型！")
            return None

        # 特征预处理
        features_scaled = self.scaler.transform([features])

        # 特征选择（如果有的话）
        if hasattr(self, 'selector'):
            features_selected = self.selector.transform(features_scaled)
        else:
            features_selected = features_scaled

        # 预测
        prediction = self.best_model.predict(features_selected)[0]
        probability = self.best_model.predict_proba(features_selected)[0] if hasattr(self.best_model,
                                                                                     'predict_proba') else None

        # 转换回原始标签
        predicted_label = self.label_encoder.inverse_transform([prediction])[0]

        return predicted_label, probability


class DeepLearningModel:
    """深度学习模型"""

    def __init__(self, input_size, hidden_sizes=[128, 64, 32], num_classes=4, dropout=0.2):
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.num_classes = num_classes
        self.dropout = dropout
        self.model = self.build_model()
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def build_model(self):
        """构建深度神经网络"""
        layers = []

        # 输入层
        layers.append(nn.Linear(self.input_size, self.hidden_sizes[0]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(self.dropout))

        # 隐藏层
        for i in range(len(self.hidden_sizes) - 1):
            layers.append(
                nn.Linear(self.hidden_sizes[i], self.hidden_sizes[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout))

        # 输出层
        layers.append(nn.Linear(self.hidden_sizes[-1], self.num_classes))

        return nn.Sequential(*layers)

    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=100, batch_size=32, lr=0.001):
        """训练模型"""
        # 转换为张量
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)

        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True)

        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        # 训练历史
        train_losses = []
        train_accuracies = []

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            correct = 0
            total = 0

            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()

            avg_loss = total_loss / len(train_loader)
            accuracy = correct / total

            train_losses.append(avg_loss)
            train_accuracies.append(accuracy)

            if epoch % 10 == 0:
                print(
                    f'Epoch {epoch}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}')

        return train_losses, train_accuracies

    def predict(self, X_test):
        """预测"""
        self.model.eval()
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)

        with torch.no_grad():
            outputs = self.model(X_test_tensor)
            _, predicted = torch.max(outputs, 1)
            probabilities = torch.softmax(outputs, dim=1)

        return predicted.cpu().numpy(), probabilities.cpu().numpy()


def main():
    # 创建诊断模型
    diagnosis_model = BearingDiagnosisModel()

    # 加载特征数据
    if not diagnosis_model.load_features():
        print("请先运行特征提取代码生成 bearing_features.csv 文件")
        return

    # 数据预处理
    diagnosis_model.preprocess_data(
        feature_selection_method='rfe', n_features=50)

    # 构建和训练传统机器学习模型
    diagnosis_model.build_models()
    diagnosis_model.train_models()

    # 评估模型
    results_df, best_model_name = diagnosis_model.evaluate_models()

    # 可视化结果
    diagnosis_model.visualize_results()

    # 详细分类报告
    diagnosis_model.detailed_classification_report()

    # 保存最佳模型
    diagnosis_model.save_model()

    # 训练深度学习模型
    print("\n=== 训练深度学习模型 ===")
    dl_model = DeepLearningModel(
        input_size=diagnosis_model.X_train_selected.shape[1],
        hidden_sizes=[128, 64, 32],
        num_classes=len(np.unique(diagnosis_model.y_train))
    )

    # 训练深度学习模型
    train_losses, train_accuracies = dl_model.train(
        diagnosis_model.X_train_selected,
        diagnosis_model.y_train,
        epochs=100,
        batch_size=32,
        lr=0.001
    )

    # 评估深度学习模型
    dl_predictions, dl_probabilities = dl_model.predict(
        diagnosis_model.X_test_selected)
    dl_accuracy = accuracy_score(diagnosis_model.y_test, dl_predictions)
    dl_f1 = f1_score(diagnosis_model.y_test,
                     dl_predictions, average='weighted')

    print(f"\n深度学习模型性能:")
    print(f"准确率: {dl_accuracy:.4f}")
    print(f"F1分数: {dl_f1:.4f}")

    # 绘制训练历史
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('训练损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies)
    plt.title('训练准确率')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')

    plt.tight_layout()
    plt.show()

    # 比较所有模型的性能
    print("\n=== 所有模型性能总结 ===")
    all_results = results_df.copy()
    all_results.loc['DeepLearning'] = [dl_accuracy, 0, 0, dl_f1, 0, 0, 0]
    print(all_results[['accuracy', 'f1_score']].round(4))

    return diagnosis_model, dl_model


if __name__ == "__main__":
    diagnosis_model, dl_model = main()
