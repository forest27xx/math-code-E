import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.multiclass import OneVsRestClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFE, mutual_info_classif
from sklearn.inspection import permutation_importance
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pickle
import os
import warnings

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class EnhancedBearingDiagnosisModel:
    def __init__(self, features_path=None):
        """初始化增强诊断模型"""
        if features_path is None:
            # 默认路径，使用完整路径
            self.features_path = r'E:\Forest\Desktop\数学建模E题\Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv'
        else:
            self.features_path = features_path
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
        self.feature_selector = None
        self.selected_features = None

        # 创建结果文件夹
        self.results_dir = "results"
        if not os.path.exists(self.results_dir):
            os.makedirs(self.results_dir)

    def load_features(self):
        """加载特征数据"""
        try:
            self.features_df = pd.read_csv(
                self.features_path, encoding='utf-8-sig')
            print(f"成功加载特征数据，共 {len(self.features_df)} 个样本")
            print(f"标签分布:\n{self.features_df['label'].value_counts()}")
            return True
        except Exception as e:
            print(f"加载特征数据失败: {e}")
            return False

    def preprocess_data(self, feature_selection_method='rfe', n_features=50, test_size=0.3):
        """数据预处理"""
        if self.features_df is None:
            print("请先加载特征数据！")
            return False

        # 选择特征列
        exclude_cols = ['label', 'filename', 'rpm',
                        'sampling_rate', 'bearing_type', 'signal_length']
        feature_cols = [
            col for col in self.features_df.columns if col not in exclude_cols]

        X = self.features_df[feature_cols].copy()
        y = self.features_df['label'].copy()

        # 处理缺失值和异常值
        X = X.fillna(X.mean())
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.mean())

        # 编码标签
        y_encoded = self.label_encoder.fit_transform(y)

        # 划分训练测试集
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )

        # 特征缩放
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        # 特征选择
        self.X_train_selected, self.X_test_selected = self.perform_feature_selection(
            self.X_train_scaled, self.X_test_scaled, self.y_train,
            feature_cols, feature_selection_method, n_features
        )

        print(f"\n数据预处理完成:")
        print(f"训练集大小: {self.X_train_selected.shape}")
        print(f"测试集大小: {self.X_test_selected.shape}")
        print(f"选择的特征数: {len(self.selected_features)}")

        return True

    def perform_feature_selection(self, X_train, X_test, y_train, feature_cols, method='rfe', n_features=50):
        """执行特征选择"""
        n_features = min(n_features, X_train.shape[1])

        if method == 'selectk':
            selector = SelectKBest(score_func=f_classif, k=n_features)
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_test_selected = selector.transform(X_test)
            self.selected_features = [feature_cols[i]
                                      for i in selector.get_support(indices=True)]

        elif method == 'mutual_info':
            selector = SelectKBest(
                score_func=mutual_info_classif, k=n_features)
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_test_selected = selector.transform(X_test)
            self.selected_features = [feature_cols[i]
                                      for i in selector.get_support(indices=True)]

        elif method == 'rfe':
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            selector = RFE(estimator=rf, n_features_to_select=n_features)
            X_train_selected = selector.fit_transform(X_train, y_train)
            X_test_selected = selector.transform(X_test)
            self.selected_features = [feature_cols[i]
                                      for i in selector.get_support(indices=True)]

        elif method == 'pca':
            pca = PCA(n_components=n_features)
            X_train_selected = pca.fit_transform(X_train)
            X_test_selected = pca.transform(X_test)
            self.pca = pca
            self.selected_features = [
                f'PC_{i + 1}' for i in range(pca.n_components_)]

        else:
            X_train_selected = X_train
            X_test_selected = X_test
            self.selected_features = feature_cols

        self.feature_selector = selector if method != 'none' else None
        return X_train_selected, X_test_selected

    def build_comprehensive_models(self):
        """构建全面的诊断模型"""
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

        # 3. 极端随机树
        self.models['ExtraTrees'] = ExtraTreesClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        # 4. 支持向量机
        self.models['SVM'] = SVC(
            kernel='rbf',
            C=10,
            gamma='scale',
            probability=True,
            random_state=42
        )

        # 5. 多层感知机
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

        # 6. 逻辑回归
        self.models['LogisticRegression'] = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            multi_class='ovr'
        )

        # 7. K近邻
        self.models['KNN'] = KNeighborsClassifier(
            n_neighbors=5,
            weights='distance'
        )

        # 8. 朴素贝叶斯
        self.models['NaiveBayes'] = GaussianNB()

        print(f"构建了 {len(self.models)} 个模型")

    def train_and_evaluate_models(self):
        """训练和评估所有模型"""
        print("\n开始训练和评估模型...")

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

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
                    model, self.X_train_selected, self.y_train, cv=cv, scoring='f1_weighted')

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
                    'probabilities': y_pred_proba,
                    'model': model
                }

                print(
                    f"{name} - 准确率: {accuracy:.4f}, F1: {f1:.4f}, CV: {cv_scores.mean():.4f}±{cv_scores.std():.4f}")

            except Exception as e:
                print(f"训练 {name} 时出错: {e}")

    def select_best_model(self):
        """选择最佳模型"""
        if not self.model_scores:
            print("请先训练模型！")
            return None

        # 基于F1分数选择最佳模型
        best_model_name = max(self.model_scores.keys(),
                              key=lambda x: self.model_scores[x]['f1_score'])
        self.best_model = self.model_scores[best_model_name]['model']

        print(f"\n最佳模型: {best_model_name}")
        print(f"F1分数: {self.model_scores[best_model_name]['f1_score']:.4f}")

        return best_model_name

    def plot_model_comparison(self):
        """绘制模型性能对比"""
        if not self.model_scores:
            print("请先训练模型！")
            return

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('模型性能全面对比分析', fontsize=16)

        model_names = list(self.model_scores.keys())

        # 1. 准确率对比
        accuracies = [self.model_scores[name]['accuracy']
                      for name in model_names]
        bars = axes[0, 0].bar(model_names, accuracies, alpha=0.7)
        axes[0, 0].set_title('模型准确率对比')
        axes[0, 0].set_ylabel('准确率')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].set_ylim(0, 1)

        # 添加数值标签
        for bar, acc in zip(bars, accuracies):
            axes[0, 0].text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                            f'{acc:.3f}', ha='center', va='bottom')

        # 2. F1分数对比
        f1_scores = [self.model_scores[name]['f1_score']
                     for name in model_names]
        bars = axes[0, 1].bar(model_names, f1_scores,
                              alpha=0.7, color='orange')
        axes[0, 1].set_title('模型F1分数对比')
        axes[0, 1].set_ylabel('F1分数')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].set_ylim(0, 1)

        for bar, f1 in zip(bars, f1_scores):
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                            f'{f1:.3f}', ha='center', va='bottom')

        # 3. 交叉验证结果
        cv_means = [self.model_scores[name]['cv_mean'] for name in model_names]
        cv_stds = [self.model_scores[name]['cv_std'] for name in model_names]

        axes[0, 2].errorbar(range(len(model_names)), cv_means, yerr=cv_stds,
                            fmt='o-', capsize=5, capthick=2, linewidth=2)
        axes[0, 2].set_title('交叉验证结果')
        axes[0, 2].set_ylabel('CV F1分数')
        axes[0, 2].set_xticks(range(len(model_names)))
        axes[0, 2].set_xticklabels(model_names, rotation=45)
        axes[0, 2].grid(True, alpha=0.3)

        # 4. 精确率vs召回率
        precisions = [self.model_scores[name]['precision']
                      for name in model_names]
        recalls = [self.model_scores[name]['recall'] for name in model_names]

        scatter = axes[1, 0].scatter(recalls, precisions, s=100, alpha=0.7)
        for i, name in enumerate(model_names):
            axes[1, 0].annotate(name, (recalls[i], precisions[i]),
                                xytext=(5, 5), textcoords='offset points', fontsize=8)
        axes[1, 0].set_xlabel('召回率')
        axes[1, 0].set_ylabel('精确率')
        axes[1, 0].set_title('精确率 vs 召回率')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_xlim(0, 1)
        axes[1, 0].set_ylim(0, 1)

        # 5. AUC对比
        aucs = [self.model_scores[name]['auc'] for name in model_names]
        bars = axes[1, 1].bar(model_names, aucs, alpha=0.7, color='green')
        axes[1, 1].set_title('模型AUC对比')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].set_ylim(0, 1)

        for bar, auc in zip(bars, aucs):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                            f'{auc:.3f}', ha='center', va='bottom')

        # 6. 综合性能雷达图
        best_model_name = self.select_best_model()
        if best_model_name:
            metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc']
            values = [self.model_scores[best_model_name][metric]
                      for metric in metrics]

            angles = np.linspace(0, 2 * np.pi, len(metrics),
                                 endpoint=False).tolist()
            values += values[:1]
            angles += angles[:1]

            axes[1, 2].plot(angles, values, 'o-', linewidth=2, color='red')
            axes[1, 2].fill(angles, values, alpha=0.25, color='red')
            axes[1, 2].set_xticks(angles[:-1])
            axes[1, 2].set_xticklabels(['准确率', '精确率', '召回率', 'F1分数', 'AUC'])
            axes[1, 2].set_title(f'最佳模型 ({best_model_name}) 性能雷达图')
            axes[1, 2].set_ylim(0, 1)
            axes[1, 2].grid(True)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/model_comparison.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_confusion_matrices(self):
        """绘制混淆矩阵"""
        n_models = len(self.model_scores)
        n_cols = 3
        n_rows = (n_models + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        fig.suptitle('各模型混淆矩阵', fontsize=16)

        class_names = self.label_encoder.classes_

        for i, (model_name, scores) in enumerate(self.model_scores.items()):
            row, col = i // n_cols, i % n_cols

            cm = confusion_matrix(self.y_test, scores['predictions'])

            # 绘制混淆矩阵
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names,
                        ax=axes[row, col])
            axes[row, col].set_title(
                f'{model_name}\nF1: {scores["f1_score"]:.3f}')
            axes[row, col].set_xlabel('预测标签')
            axes[row, col].set_ylabel('真实标签')

        # 隐藏多余的子图
        for i in range(n_models, n_rows * n_cols):
            row, col = i // n_cols, i % n_cols
            axes[row, col].axis('off')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/confusion_matrices.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_feature_importance_analysis(self):
        """特征重要性分析"""
        if self.best_model is None:
            self.select_best_model()

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('特征重要性分析', fontsize=16)

        # 1. 基于模型的特征重要性（如果支持）
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[::-1][:20]

            axes[0, 0].barh(range(len(indices)), importances[indices])
            axes[0, 0].set_yticks(range(len(indices)))
            axes[0, 0].set_yticklabels(
                [self.selected_features[i] for i in indices], fontsize=8)
            axes[0, 0].set_xlabel('重要性')
            axes[0, 0].set_title('基于模型的特征重要性')
            axes[0, 0].invert_yaxis()

        # 2. 排列重要性
        try:
            perm_importance = permutation_importance(
                self.best_model, self.X_test_selected, self.y_test,
                n_repeats=10, random_state=42
            )

            indices = np.argsort(perm_importance.importances_mean)[::-1][:20]

            axes[0, 1].barh(range(len(indices)),
                            perm_importance.importances_mean[indices])
            axes[0, 1].set_yticks(range(len(indices)))
            axes[0, 1].set_yticklabels(
                [self.selected_features[i] for i in indices], fontsize=8)
            axes[0, 1].set_xlabel('排列重要性')
            axes[0, 1].set_title('排列重要性分析')
            axes[0, 1].invert_yaxis()
        except:
            axes[0, 1].text(0.5, 0.5, '排列重要性计算失败', ha='center', va='center')
            axes[0, 1].set_title('排列重要性分析')

        # 3. 特征重要性分布
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            axes[1, 0].hist(importances, bins=20, alpha=0.7, edgecolor='black')
            axes[1, 0].axvline(np.mean(importances), color='red', linestyle='--',
                               label=f'均值: {np.mean(importances):.4f}')
            axes[1, 0].set_xlabel('特征重要性')
            axes[1, 0].set_ylabel('频次')
            axes[1, 0].set_title('特征重要性分布')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 4. 累积重要性
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            sorted_importances = np.sort(importances)[::-1]
            cumulative_importances = np.cumsum(sorted_importances)

            axes[1, 1].plot(
                range(1, len(cumulative_importances) + 1), cumulative_importances, 'o-')
            axes[1, 1].axhline(y=0.8, color='red',
                               linestyle='--', label='80%阈值')
            axes[1, 1].axhline(y=0.9, color='orange',
                               linestyle='--', label='90%阈值')
            axes[1, 1].set_xlabel('特征数量')
            axes[1, 1].set_ylabel('累积重要性')
            axes[1, 1].set_title('累积特征重要性')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/feature_importance_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_roc_curves(self):
        """绘制ROC曲线"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle('ROC曲线分析', fontsize=16)

        # 为每个类别绘制ROC曲线
        class_names = self.label_encoder.classes_
        colors = ['red', 'blue', 'green', 'orange']

        for i, class_name in enumerate(class_names):
            ax = axes[i // 2, i % 2]

            # 为每个模型绘制该类别的ROC曲线
            for model_name, scores in self.model_scores.items():
                if scores['probabilities'] is not None:
                    # 二分类ROC
                    y_binary = (self.y_test == i).astype(int)
                    y_prob = scores['probabilities'][:, i]

                    fpr, tpr, _ = roc_curve(y_binary, y_prob)
                    auc_score = roc_auc_score(y_binary, y_prob)

                    ax.plot(
                        fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})', alpha=0.8)

            ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
            ax.set_xlabel('假正率')
            ax.set_ylabel('真正率')
            ax.set_title(f'{class_name} 类别 ROC 曲线')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/roc_curves.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_learning_curves(self):
        """绘制学习曲线"""
        from sklearn.model_selection import learning_curve

        # 选择几个代表性模型
        selected_models = {
            'RandomForest': self.models['RandomForest'],
            'SVM': self.models['SVM'],
            'MLP': self.models['MLP']
        }

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('学习曲线分析', fontsize=16)

        train_sizes = np.linspace(0.1, 1.0, 10)

        for i, (name, model) in enumerate(selected_models.items()):
            try:
                train_sizes_abs, train_scores, val_scores = learning_curve(
                    model, self.X_train_selected, self.y_train,
                    cv=5, train_sizes=train_sizes, scoring='f1_weighted',
                    random_state=42, n_jobs=-1
                )

                train_mean = np.mean(train_scores, axis=1)
                train_std = np.std(train_scores, axis=1)
                val_mean = np.mean(val_scores, axis=1)
                val_std = np.std(val_scores, axis=1)

                axes[i].plot(train_sizes_abs, train_mean,
                             'o-', color='blue', label='训练分数')
                axes[i].fill_between(train_sizes_abs, train_mean - train_std,
                                     train_mean + train_std, alpha=0.2, color='blue')

                axes[i].plot(train_sizes_abs, val_mean,
                             'o-', color='red', label='验证分数')
                axes[i].fill_between(train_sizes_abs, val_mean - val_std,
                                     val_mean + val_std, alpha=0.2, color='red')

                axes[i].set_xlabel('训练样本数')
                axes[i].set_ylabel('F1分数')
                axes[i].set_title(f'{name} 学习曲线')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)

            except Exception as e:
                axes[i].text(0.5, 0.5, f'学习曲线生成失败\n{str(e)}',
                             ha='center', va='center', transform=axes[i].transAxes)
                axes[i].set_title(f'{name} 学习曲线')

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/learning_curves.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def plot_prediction_analysis(self):
        """预测结果分析"""
        if self.best_model is None:
            self.select_best_model()

        best_model_name = max(self.model_scores.keys(),
                              key=lambda x: self.model_scores[x]['f1_score'])
        best_predictions = self.model_scores[best_model_name]['predictions']
        best_probabilities = self.model_scores[best_model_name]['probabilities']

        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        fig.suptitle(f'预测结果分析 - {best_model_name}', fontsize=16)

        class_names = self.label_encoder.classes_

        # 1. 预测置信度分布
        if best_probabilities is not None:
            max_probabilities = np.max(best_probabilities, axis=1)
            axes[0, 0].hist(max_probabilities, bins=20,
                            alpha=0.7, edgecolor='black')
            axes[0, 0].axvline(np.mean(max_probabilities), color='red', linestyle='--',
                               label=f'均值: {np.mean(max_probabilities):.3f}')
            axes[0, 0].set_xlabel('最大预测概率')
            axes[0, 0].set_ylabel('频次')
            axes[0, 0].set_title('预测置信度分布')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # 2. 各类别预测准确率
        class_accuracies = []
        for i, class_name in enumerate(class_names):
            class_mask = self.y_test == i
            if np.any(class_mask):
                class_acc = accuracy_score(
                    self.y_test[class_mask], best_predictions[class_mask])
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0)

        bars = axes[0, 1].bar(class_names, class_accuracies, alpha=0.7)
        axes[0, 1].set_title('各类别预测准确率')
        axes[0, 1].set_ylabel('准确率')
        axes[0, 1].set_ylim(0, 1)

        for bar, acc in zip(bars, class_accuracies):
            axes[0, 1].text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.01,
                            f'{acc:.3f}', ha='center', va='bottom')

        # 3. 错误分类分析
        misclassified_mask = self.y_test != best_predictions
        if np.any(misclassified_mask) and best_probabilities is not None:
            misclassified_probs = np.max(
                best_probabilities[misclassified_mask], axis=1)
            correct_probs = np.max(
                best_probabilities[~misclassified_mask], axis=1)

            axes[1, 0].hist(correct_probs, bins=15, alpha=0.7,
                            label='正确分类', color='green')
            axes[1, 0].hist(misclassified_probs, bins=15,
                            alpha=0.7, label='错误分类', color='red')
            axes[1, 0].set_xlabel('预测置信度')
            axes[1, 0].set_ylabel('频次')
            axes[1, 0].set_title('正确vs错误分类的置信度对比')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)

        # 4. 类别预测概率分布
        if best_probabilities is not None:
            for i, class_name in enumerate(class_names):
                class_probs = best_probabilities[:, i]
                axes[1, 1].hist(class_probs, bins=15,
                                alpha=0.6, label=class_name)

            axes[1, 1].set_xlabel('预测概率')
            axes[1, 1].set_ylabel('频次')
            axes[1, 1].set_title('各类别预测概率分布')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/prediction_analysis.png',
                    dpi=300, bbox_inches='tight')
        plt.show()

    def generate_classification_report(self):
        """生成详细的分类报告"""
        if self.best_model is None:
            best_model_name = self.select_best_model()
        else:
            best_model_name = max(self.model_scores.keys(
            ), key=lambda x: self.model_scores[x]['f1_score'])

        best_predictions = self.model_scores[best_model_name]['predictions']

        print(f"\n=== {best_model_name} 详细分类报告 ===")

        class_names = self.label_encoder.classes_
        report = classification_report(self.y_test, best_predictions,
                                       target_names=class_names,
                                       output_dict=True)

        # 转换为DataFrame并保存
        report_df = pd.DataFrame(report).transpose()
        report_df.to_csv(
            f'{self.results_dir}/classification_report.csv', index=True)

        print("\n分类报告:")
        print(classification_report(self.y_test,
              best_predictions, target_names=class_names))

        # 各类别详细分析
        print("\n=== 各类别详细分析 ===")
        for i, class_name in enumerate(class_names):
            class_mask = (self.y_test == i)
            class_predictions = best_predictions[class_mask]
            total_samples = np.sum(class_mask)
            correct_predictions = np.sum(class_predictions == i)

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

    def save_best_model(self):
        """保存最佳模型"""
        if self.best_model is None:
            self.select_best_model()

        model_data = {
            'model': self.best_model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'selected_features': self.selected_features,
            'feature_selector': self.feature_selector,
            'model_scores': self.model_scores
        }

        model_path = f'{self.results_dir}/best_bearing_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"最佳模型已保存到 {model_path}")

    def run_complete_analysis(self):
        """运行完整的模型分析"""
        print("=== 开始完整的模型训练和分析 ===")

        # 1. 加载数据
        if not self.load_features():
            return

        # 2. 数据预处理
        if not self.preprocess_data():
            return

        # 3. 构建模型
        self.build_comprehensive_models()

        # 4. 训练和评估
        self.train_and_evaluate_models()

        # 5. 选择最佳模型
        self.select_best_model()

        # 6. 可视化分析
        print("\n开始可视化分析...")
        self.plot_model_comparison()
        self.plot_confusion_matrices()
        self.plot_feature_importance_analysis()
        self.plot_roc_curves()
        self.plot_learning_curves()
        self.plot_prediction_analysis()

        # 7. 生成报告
        self.generate_classification_report()

        # 8. 保存模型
        self.save_best_model()

        print(f"\n=== 分析完成！所有结果已保存到 {self.results_dir} 文件夹 ===")

        return self.best_model


def main():
    # 创建诊断模型，使用默认路径
    diagnosis_model = EnhancedBearingDiagnosisModel()

    # 运行完整分析
    best_model = diagnosis_model.run_complete_analysis()

    return diagnosis_model, best_model


if __name__ == "__main__":
    diagnosis_model, best_model = main()
