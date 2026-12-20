# src/utils.py
"""
工具函数模块
提供数据生成、评估指标、绘图和分类报告等功能。
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


# ==================== 数据生成 ====================
def generate_data(n_samples=500, n_features=4, n_classes=3, random_state=42):
    """
    生成一个合成多分类数据集，并划分为训练集和测试集。

    参数:
        n_samples (int): 总样本数。
        n_features (int): 特征维度。
        n_classes (int): 类别数。
        random_state (int): 随机种子，保证可复现。

    返回:
        X_train, X_test, y_train, y_test: 训练/测试集的特征和标签。
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        n_redundant=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=random_state
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    print(f"数据集信息:")
    print(f"  总样本数: {n_samples}")
    print(f"  训练集: {len(X_train)}，测试集: {len(X_test)}")
    print(f"  特征维度: {n_features}")
    print(f"  类别数: {n_classes}，类别: {np.unique(y)}")
    print(f"  各类别样本数: {dict(zip(*np.unique(y, return_counts=True)))}")
    return X_train, X_test, y_train, y_test


def accuracy(y_true, y_pred):
    """
    计算分类准确率。

    参数:
        y_true: 真实标签。
        y_pred: 预测标签。

    返回:
        float: 准确率。
    """
    return np.mean(y_true == y_pred)


def plot_training_curves(results, save_path="results/training_curves.png"):
    """
    绘制训练过程中的损失和准确率曲线（用于单次训练对比）。

    参数:
        results (dict): 包含 'loss' 和 'acc' 历史记录的字典，键为方法名。
        save_path (str): 图片保存路径。
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax1 = axes[0]
    for name, data in results.items():
        ax1.plot(data['loss'], label=name, linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('训练损失对比')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    for name, data in results.items():
        ax2.plot(data['acc'], label=name, linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('训练准确率对比')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"训练曲线已保存: {save_path}")
    plt.show()


def print_results(results):
    """
    打印各方法的最终损失和准确率。

    参数:
        results (dict): 包含 'loss', 'acc', 'test_acc' 的字典。
    """
    print("\n" + "=" * 50)
    print("最终性能对比")
    print("=" * 50)
    for name, data in results.items():
        final_loss = data['loss'][-1]
        final_acc = data['acc'][-1]
        test_acc = data.get('test_acc', 'N/A')
        print(f"{name:12s} | 最终Loss: {final_loss:.4f} | 训练Acc: {final_acc:.4f} | 测试Acc: {test_acc}")
    print("=" * 50)


# ==================== 混淆矩阵与分类报告 ====================
def manual_confusion_matrix(y_true, y_pred, classes):
    """
    手动计算混淆矩阵。

    参数:
        y_true: 真实标签。
        y_pred: 预测标签。
        classes: 类别列表（有序）。

    返回:
        np.ndarray: 混淆矩阵 (n_classes x n_classes)。
    """
    n = len(classes)
    cm = np.zeros((n, n), dtype=int)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    for t, p in zip(y_true, y_pred):
        i = class_to_idx[t]
        j = class_to_idx[p]
        cm[i, j] += 1
    return cm


def classification_report_manual(y_true, y_pred, classes):
    """
    手动计算每个类别的 Precision, Recall, F1 及宏平均。

    参数:
        y_true: 真实标签。
        y_pred: 预测标签。
        classes: 类别列表。

    返回:
        report (dict): 包含每类指标和宏平均的字典。
        cm (np.ndarray): 混淆矩阵。
    """
    cm = manual_confusion_matrix(y_true, y_pred, classes)
    n = len(classes)
    report = {}
    for i, c in enumerate(classes):
        TP = cm[i, i]
        FP = np.sum(cm[:, i]) - TP
        FN = np.sum(cm[i, :]) - TP
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        report[c] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': TP + FN
        }
    # 宏平均
    avg_precision = np.mean([report[c]['precision'] for c in classes])
    avg_recall = np.mean([report[c]['recall'] for c in classes])
    avg_f1 = np.mean([report[c]['f1'] for c in classes])
    report['macro_avg'] = {
        'precision': avg_precision,
        'recall': avg_recall,
        'f1': avg_f1
    }
    return report, cm


def plot_confusion_matrix(cm, classes, title='Confusion Matrix', save_path=None):
    """
    绘制混淆矩阵热力图（优先使用 seaborn，否则使用 matplotlib）。

    参数:
        cm (np.ndarray): 混淆矩阵。
        classes: 类别标签列表。
        title (str): 图表标题。
        save_path (str, optional): 图片保存路径。
    """
    # 尝试导入 seaborn 美化
    try:
        import seaborn as sns
        has_seaborn = True
    except ImportError:
        has_seaborn = False
        print("提示: 未安装 seaborn，使用 matplotlib 基础绘图。")

    plt.figure(figsize=(6, 5))
    if has_seaborn:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes)
    else:
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes)
        plt.yticks(tick_marks, classes)
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"混淆矩阵已保存: {save_path}")
    plt.show()


# 定义公开接口（可选）
__all__ = [
    'generate_data',
    'accuracy',
    'plot_training_curves',
    'print_results',
    'manual_confusion_matrix',
    'classification_report_manual',
    'plot_confusion_matrix'
]