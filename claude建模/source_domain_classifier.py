import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.feature_selection import SelectKBest, f_classif
import joblib

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class SourceDomainClassifier:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_selector = None
        self.best_model = None

    def load_data(self):
        """加载特征数据"""
        print("正在加载特征数据...")

        # 加载之前提取的特征
        features_df = pd.read_csv(r'E:\Forest\Desktop\数学建模E题\简化特征数据.csv')
        labels = np.load(r'E:\Forest\Desktop\数学建模E题\简化标签.npy')

        print(f"数据形状: {features_df.shape}")
        print(f"标签分布: {pd.Series(labels).value_counts().to_dict()}")

        return features_df, labels

    def preprocess_data(self, features_df, labels):
        """数据预处理"""
        print("正在进行数据预处理...")

        # 编码标签
        encoded_labels = self.label_encoder.fit_transform(labels)

        # 特征选择（选择最重要的特征）
        selector = SelectKBest(f_classif, k=min(50, features_df.shape[1]))
        selected_features = selector.fit_transform(features_df, encoded_labels)

        # 获取选中的特征名称
        selected_feature_names = features_df.columns[selector.get_support()].tolist()
        print(f"选择了 {len(selected_feature_names)} 个重要特征")

        # 标准化特征
        scaled_features = self.scaler.fit_transform(selected_features)

        self.feature_selector = selector
        self.selected_feature_names = selected_feature_names

        return scaled_features, encoded_labels

    def train_models(self, X_train, y_train):
        """训练多个模型"""
        print("正在训练多个分类模型...")

        # 定义模型
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', random_state=42, probability=True),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'MLP': MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        }

        # 训练和评估每个模型
        model_scores = {}

        for name, model in models.items():
            print(f"正在训练 {name}...")

            # 交叉验证
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            model_scores[name] = {
                'mean_cv_score': cv_scores.mean(),
                'std_cv_score': cv_scores.std()
            }

            # 训练模型
            model.fit(X_train, y_train)
            self.models[name] = model

            print(f"{name} - CV准确率: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

        # 选择最佳模型
        best_model_name = max(model_scores.keys(), key=lambda x: model_scores[x]['mean_cv_score'])
        self.best_model = self.models[best_model_name]
        self.best_model_name = best_model_name

        print(f"\n最佳模型: {best_model_name}")

        return model_scores

    def evaluate_models(self, X_test, y_test):
        """评估模型性能"""
        print("\n正在评估模型性能...")

        results = {}

        for name, model in self.models.items():
            # 预测
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            results[name] = {
                'accuracy': accuracy,
                'predictions': y_pred,
                'classification_report': classification_report(y_test, y_pred,
                                                             target_names=self.label_encoder.classes_)
            }

            print(f"\n{name} 测试准确率: {accuracy:.3f}")
            print(f"分类报告:")
            print(results[name]['classification_report'])

        return results

    def visualize_results(self, X_test, y_test, results):
        """可视化结果"""
        print("正在生成可视化结果...")

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # 1. 模型准确率对比
        ax1 = axes[0, 0]
        model_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in model_names]

        bars = ax1.bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'lightcoral', 'gold'])
        ax1.set_title('模型准确率对比')
        ax1.set_ylabel('准确率')
        ax1.set_ylim(0, 1)

        # 在柱状图上显示数值
        for bar, acc in zip(bars, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')

        # 2. 最佳模型的混淆矩阵
        ax2 = axes[0, 1]
        best_pred = results[self.best_model_name]['predictions']
        cm = confusion_matrix(y_test, best_pred)

        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_, ax=ax2)
        ax2.set_title(f'{self.best_model_name} 混淆矩阵')
        ax2.set_xlabel('预测标签')
        ax2.set_ylabel('真实标签')

        # 3. 特征重要性（针对随机森林）
        ax3 = axes[0, 2]
        if 'RandomForest' in self.models:
            rf_model = self.models['RandomForest']
            feature_importance = pd.DataFrame({
                'feature': self.selected_feature_names,
                'importance': rf_model.feature_importances_
            }).sort_values('importance', ascending=False).head(10)

            ax3.barh(feature_importance['feature'], feature_importance['importance'])
            ax3.set_title('随机森林特征重要性 (前10)')
            ax3.set_xlabel('重要性')

        # 4. 各类别的分类性能
        ax4 = axes[1, 0]
        if 'RandomForest' in results:
            from sklearn.metrics import precision_recall_fscore_support
            precision, recall, f1, _ = precision_recall_fscore_support(y_test,
                                                                      results['RandomForest']['predictions'],
                                                                      average=None)

            x = np.arange(len(self.label_encoder.classes_))
            width = 0.25

            ax4.bar(x - width, precision, width, label='Precision', alpha=0.8)
            ax4.bar(x, recall, width, label='Recall', alpha=0.8)
            ax4.bar(x + width, f1, width, label='F1-Score', alpha=0.8)

            ax4.set_xlabel('故障类型')
            ax4.set_ylabel('分数')
            ax4.set_title('各类别性能指标')
            ax4.set_xticks(x)
            ax4.set_xticklabels(self.label_encoder.classes_)
            ax4.legend()

        # 5. 学习曲线（针对最佳模型）
        ax5 = axes[1, 1]
        from sklearn.model_selection import learning_curve

        train_sizes, train_scores, val_scores = learning_curve(
            self.best_model, X_test, y_test, cv=3,
            train_sizes=np.linspace(0.1, 1.0, 10))

        ax5.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', label='训练分数')
        ax5.plot(train_sizes, np.mean(val_scores, axis=1), 'o-', label='验证分数')
        ax5.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                        np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.1)
        ax5.fill_between(train_sizes, np.mean(val_scores, axis=1) - np.std(val_scores, axis=1),
                        np.mean(val_scores, axis=1) + np.std(val_scores, axis=1), alpha=0.1)
        ax5.set_xlabel('训练样本数')
        ax5.set_ylabel('准确率')
        ax5.set_title(f'{self.best_model_name} 学习曲线')
        ax5.legend()

        # 6. 预测概率分布
        ax6 = axes[1, 2]
        if hasattr(self.best_model, 'predict_proba'):
            proba = self.best_model.predict_proba(X_test)
            max_proba = np.max(proba, axis=1)

            ax6.hist(max_proba, bins=20, alpha=0.7, edgecolor='black')
            ax6.set_xlabel('最大预测概率')
            ax6.set_ylabel('样本数量')
            ax6.set_title('预测置信度分布')
            ax6.axvline(np.mean(max_proba), color='red', linestyle='--', label=f'均值: {np.mean(max_proba):.3f}')
            ax6.legend()

        plt.tight_layout()
        plt.savefig(r'E:\Forest\Desktop\数学建模E题\源域模型评估结果.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_models(self):
        """保存训练好的模型"""
        print("正在保存模型...")

        # 保存最佳模型
        joblib.dump(self.best_model, r'E:\Forest\Desktop\数学建模E题\best_source_model.pkl')
        joblib.dump(self.scaler, r'E:\Forest\Desktop\数学建模E题\feature_scaler.pkl')
        joblib.dump(self.label_encoder, r'E:\Forest\Desktop\数学建模E题\label_encoder.pkl')
        joblib.dump(self.feature_selector, r'E:\Forest\Desktop\数学建模E题\feature_selector.pkl')

        # 保存模型信息
        model_info = {
            'best_model_name': self.best_model_name,
            'selected_features': self.selected_feature_names,
            'label_classes': self.label_encoder.classes_.tolist()
        }

        import json
        with open(r'E:\Forest\Desktop\数学建模E题\model_info.json', 'w', encoding='utf-8') as f:
            json.dump(model_info, f, ensure_ascii=False, indent=2)

        print("模型保存完成！")

def main():
    print("开始构建源域故障诊断模型...")

    # 创建分类器
    classifier = SourceDomainClassifier()

    # 加载数据
    features_df, labels = classifier.load_data()

    # 数据预处理
    X, y = classifier.preprocess_data(features_df, labels)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)

    print(f"训练集大小: {X_train.shape}")
    print(f"测试集大小: {X_test.shape}")

    # 训练模型
    model_scores = classifier.train_models(X_train, y_train)

    # 评估模型
    results = classifier.evaluate_models(X_test, y_test)

    # 可视化结果
    classifier.visualize_results(X_test, y_test, results)

    # 保存模型
    classifier.save_models()

    print("\n源域故障诊断模型构建完成！")

    return classifier, results

if __name__ == "__main__":
    classifier, results = main()